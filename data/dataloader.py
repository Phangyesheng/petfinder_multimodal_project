from __future__ import annotations

import os
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

try:
    from kaggle import api as kaggle_api  # type: ignore
except Exception:  # pragma: no cover - kaggle is optional for tests
    kaggle_api = None


KAGGLE_COMPETITION = "petfinder-adoption-prediction"
_DEFAULT_LABEL = "AdoptionSpeed"
_DEFAULT_ID = "PetID"


class PetFinderDataset(Dataset):
    """PyTorch dataset for PetFinder samples with optional cached embeddings."""

    def __init__(
        self,
        csv_path: Union[str, Path],
        image_embeddings: Optional[Union[str, Path, np.ndarray]] = None,
        text_embeddings: Optional[Union[str, Path, np.ndarray]] = None,
        tabular_features: Optional[Union[str, Path, np.ndarray]] = None,
        label_column: str = _DEFAULT_LABEL,
        id_column: str = _DEFAULT_ID,
        tabular_columns: Optional[Sequence[str]] = None,
        dtype: torch.dtype = torch.float32,
        return_ids: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)
        if label_column not in self.df.columns:
            raise ValueError(f"Label column '{label_column}' missing in {self.csv_path}")
        if id_column not in self.df.columns:
            raise ValueError(f"ID column '{id_column}' missing in {self.csv_path}")

        self.label_column = label_column
        self.id_column = id_column
        self.tabular_columns = list(tabular_columns) if tabular_columns else None
        self.dtype = dtype
        self.return_ids = return_ids

        self._labels = self.df[label_column].to_numpy()
        self._ids = self.df[id_column].astype(str).tolist()

        self.image_embeddings = self._load_aligned_array(image_embeddings, "image_embeddings")
        self.text_embeddings = self._load_aligned_array(text_embeddings, "text_embeddings")
        self.tabular_features = self._load_aligned_array(tabular_features, "tabular_features")

        if self.tabular_columns:
            missing = set(self.tabular_columns) - set(self.df.columns)
            if missing:
                raise ValueError(f"Missing tabular columns in CSV: {sorted(missing)}")

    @property
    def has_image_embeddings(self) -> bool:
        return self.image_embeddings is not None

    @property
    def has_text_embeddings(self) -> bool:
        return self.text_embeddings is not None

    @property
    def has_tabular_features(self) -> bool:
        return self.tabular_features is not None or self.tabular_columns is not None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        sample: Dict[str, Any] = {}

        if self.image_embeddings is not None:
            sample["image_emb"] = torch.as_tensor(self.image_embeddings[idx], dtype=self.dtype)

        if self.text_embeddings is not None:
            sample["text_emb"] = torch.as_tensor(self.text_embeddings[idx], dtype=self.dtype)

        if self.tabular_features is not None:
            sample["tabular"] = torch.as_tensor(self.tabular_features[idx], dtype=self.dtype)
        elif self.tabular_columns:
            sample["tabular"] = torch.as_tensor(row[self.tabular_columns].to_numpy(), dtype=self.dtype)

        sample["label"] = torch.tensor(self._labels[idx], dtype=torch.long)

        if self.return_ids:
            sample["id"] = self._ids[idx]

        return sample

    def _load_aligned_array(
        self,
        resource: Optional[Union[str, Path, np.ndarray]],
        name: str,
    ) -> Optional[np.ndarray]:
        if resource is None:
            return None
        if isinstance(resource, np.ndarray):
            array = resource
        else:
            array = _read_array(resource)
        if array.shape[0] != len(self.df):
            raise ValueError(
                f"{name} length ({array.shape[0]}) does not match CSV rows ({len(self.df)})"
            )
        return array


def collate_petfinder(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate function that stacks available tensors and preserves optional ids."""
    if not batch:
        raise ValueError("Empty batch provided to collate_petfinder")

    collated: Dict[str, Any] = {}
    keys = batch[0].keys()

    for key in keys:
        values = [example[key] for example in batch]
        if isinstance(values[0], torch.Tensor):
            collated[key] = torch.stack(values)
        else:
            collated[key] = values

    return collated


def download_petfinder_dataset(
    destination: Union[str, Path],
    *,
    files: Optional[Sequence[str]] = None,
    force: bool = False,
    extract: bool = True,
    competition: str = KAGGLE_COMPETITION,
    quiet: bool = False,
) -> Path:
    """Download PetFinder competition data via Kaggle API or CLI."""
    dest = Path(destination).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    if kaggle_api is not None:
        _download_with_sdk(dest, files=files, force=force, extract=extract, competition=competition, quiet=quiet)
    else:
        _download_with_cli(dest, files=files, force=force, competition=competition, quiet=quiet)
        if extract:
            _extract_archives(dest, quiet=quiet)

    return dest


def _read_array(resource: Union[str, Path]) -> np.ndarray:
    path = Path(resource)
    if not path.exists():
        raise FileNotFoundError(f"Array resource not found: {path}")

    if path.suffix == ".npz":
        npz = np.load(path, allow_pickle=True)
        candidate_keys = ["features", "embeddings", "array", "data"]
        for key in candidate_keys:
            if key in npz.files:
                array = npz[key]
                break
        else:
            if len(npz.files) == 1:
                array = npz[npz.files[0]]
            else:
                raise ValueError(f"Ambiguous npz structure in {path}; expected one array-like entry.")
    else:
        array = np.load(path, allow_pickle=True)

    return np.asarray(array)


def _download_with_sdk(
    destination: Path,
    *,
    files: Optional[Sequence[str]],
    force: bool,
    extract: bool,
    competition: str,
    quiet: bool,
) -> None:
    if files:
        for filename in files:
            kaggle_api.competition_download_file(
                competition,
                file_name=filename,
                path=str(destination),
                force=force,
                quiet=quiet,
            )
        if extract:
            _extract_archives(destination, quiet=quiet)
    else:
        zip_path = destination / f"{competition}.zip"
        kaggle_api.competition_download_files(
            competition,
            path=str(destination),
            force=force,
            quiet=quiet,
        )
        if extract:
            _extract_archives(zip_path, quiet=quiet)


def _download_with_cli(
    destination: Path,
    *,
    files: Optional[Sequence[str]],
    force: bool,
    competition: str,
    quiet: bool,
) -> None:
    base_cmd = ["kaggle", "competitions", "download", "-c", competition, "-p", str(destination)]
    if force:
        base_cmd.append("--force")

    if files:
        for filename in files:
            cmd = base_cmd + ["-f", filename]
            run_command(cmd, quiet=quiet)
    else:
        run_command(base_cmd, quiet=quiet)


def run_command(command: Sequence[str], *, quiet: bool) -> None:
    env = os.environ.copy()
    try:
        subprocess.run(
            command,
            check=True,
            env=env,
            stdout=subprocess.PIPE if quiet else None,
            stderr=subprocess.PIPE if quiet else None,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Kaggle CLI is not installed or not on PATH. Install it via 'pip install kaggle' "
            "and ensure you have configured API credentials."
        ) from exc


def _extract_archives(path: Union[Path, str], quiet: bool) -> None:
    path = Path(path)
    archives: Iterable[Path]

    if path.is_dir():
        archives = [p for p in path.glob("*.zip")]
    elif path.suffix == ".zip":
        archives = [path]
    else:
        return

    for archive in archives:
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(archive.parent)
        if not quiet:
            print(f"Extracted {archive.name} -> {archive.parent}")


@dataclass
class DataModuleConfig:
    train_csv: Path
    val_csv: Optional[Path] = None
    test_csv: Optional[Path] = None
    image_embeddings: Optional[Path] = None
    text_embeddings: Optional[Path] = None
    tabular_features: Optional[Path] = None
    label_column: str = _DEFAULT_LABEL
    id_column: str = _DEFAULT_ID
    tabular_columns: Optional[Sequence[str]] = None


def create_dataset(config: DataModuleConfig, split: str) -> PetFinderDataset:
    split_map = {
        "train": config.train_csv,
        "val": config.val_csv,
        "test": config.test_csv,
    }
    csv_path = split_map.get(split)
    if csv_path is None:
        raise ValueError(f"No CSV configured for split '{split}'")

    return PetFinderDataset(
        csv_path=csv_path,
        image_embeddings=config.image_embeddings,
        text_embeddings=config.text_embeddings,
        tabular_features=config.tabular_features,
        label_column=config.label_column,
        id_column=config.id_column,
        tabular_columns=config.tabular_columns,
    )

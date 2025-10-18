Awesome—here’s a drop-in **Codex project context** you can paste into a file like `CODEx_CONTEXT.md` (or your Codex CLI “instructions” panel) at the root of your repo. It’s written as a clear brief for an AI code assistant so it can immediately scaffold code, follow conventions, and help you iterate fast.

---

# Project: Multimodal Transformer for Adoption Speed (PetFinder) → transferable to Refund-Fraud

## 1) Mission (what we’re building)

Build a **multimodal machine-learning pipeline** that predicts **AdoptionSpeed** on the PetFinder dataset using **images + text + tabular** inputs. Start with a **frozen-embedding baseline** (precompute image/text embeddings; train tabular + fusion head) and evolve to a **full transformer fusion** (cross-attention, joint fine-tuning). This codebase must be **modular, configurable, and production-friendly**, so it can later be repurposed to detect **malicious return/refund** behavior (two images + text + user/order features).

## 2) Success criteria (deliverables)

* Reproducible training with config files; clean separation of **data / models / training / utils**.
* Baselines: tabular-only, text-only, image-only; then **late-fusion frozen embedding**; then **transformer fusion**.
* Metrics: **Quadratic Weighted Kappa (QWK)** (primary), plus accuracy, macro-F1; calibration report.
* Artifacts: saved checkpoints, inference script, W&B/TensorBoard logs, attention/feature importance viz.
* Clean API: `train.py`, `validate.py`, `predict.py`, `preprocess/*.py`, `configs/*.yaml`, tests in `tests/`.

## 3) Timeline milestones (internal targets)

* **Nov 15**: Integrate “logistics signals” analogue in PetFinder = create **behavioral tokens** from tabular history (for now: static tabular embeddings + optional synthetic sequences).
* **Dec 15**: Build **embedding libraries** (image & text) and a **feature library** for tabular; finalize data splits.
* **Jan 15**: Implement **multimodal transformer fusion** (per-modality CLS tokens + type embeddings + time encodings).
* **Feb 15**: Full evaluation + ablations + calibration.
* **Mar 15**: “Launch” models (frozen baseline + fusion model) with documented inference.

## 4) Dataset spec (PetFinder)

* Source: Kaggle “PetFinder.my Adoption Prediction”.
* Target: `AdoptionSpeed` ∈ {0,1,2,3,4} (ordinal; lower = faster adoption).
* Modalities:

  * **Images**: pet photos (multiple per pet). Use first N or average features over all.
  * **Text**: `Description` field.
  * **Tabular** (examples): `Type, Age, Breed1, Gender, Color1/2/3, MaturitySize, FurLength, Vaccinated, Dewormed, Sterilized, Health, Quantity, Fee, State, VideoAmt, PhotoAmt`, etc.
* Splits: create **train/val/test** CSVs in `data/splits/`.

## 5) Modeling plan

### Stage A — Frozen-embedding late-fusion (baseline, fast)

* **Image encoder**: CLIP ViT-B/16 (or SigLIP-Base). Precompute `[D_img]` per sample. Optional: average over multiple images.
* **Text encoder**: DistilBERT / MiniLM / Sentence-Transformer. Precompute `[D_txt]` per sample (mean pooled).
* **Tabular**: embed categoricals; normalize numerics; small MLP → `[D_fuse]`.
* **Fusion head**: project image/text to `[D_fuse]`, concat `[img_fuse || txt_fuse || tab_fuse]` → MLP → **ordinal head**.
* Train only: tabular MLP, projections, fusion head. Image/Text embeddings are **fixed**.

### Stage B — Transformer fusion (research grade)

* Tokens:

  * `[CLS_img] + image patch tokens`
  * `[CLS_txt] + text tokens`
  * `[CLS_tab] + tabular tokens` (1 token per feature or a single pooled tab token)
* **Type embeddings**: add to each token (img / txt / tab).
* **Positional encodings**: 2D for image patches, 1D for text, fixed index for tab.
* **Fusion encoder**: 4–8 Transformer layers (multi-head self-attention across all tokens).
* **Pooling**: attention over `[CLS_img, CLS_txt, CLS_tab]` (not just a single global CLS).
* **Loss**: ordinal cross-entropy (CORN/CLM acceptable) + optional calibration on val set.

### Optional boosts

* **Image pair handling** (for refund analogue): siamese encoders for (listing, claim) with light **cross-attention** before global fusion.
* **Behavior sequences**: tokenize historical events with **time encodings**; for PetFinder we can simulate or treat `PhotoAmt`, `Age`, etc., as separate tokens.
* **Imbalance**: class weights or focal loss; monitor PR-AUC and precision@k.
* **Calibration**: temperature scaling or isotonic regression on held-out val set.

## 6) Repository layout (Codex: create files & stubs as needed)

```
petfinder-mm-transformer/
├── README.md
├── requirements.txt
├── setup.py
├── .gitignore
├── configs/
│   ├── base.yaml
│   ├── frozen_fusion.yaml
│   ├── transformer_fusion.yaml
│   └── sweep/lr_sweep.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   ├── splits/
│   └── dataloader.py
├── preprocess/
│   ├── build_image_embeddings.py
│   ├── build_text_embeddings.py
│   ├── build_tabular_features.py
│   └── make_splits.py
├── models/
│   ├── tabular_encoder.py
│   ├── fusion_baseline.py
│   ├── fusion_transformer.py
│   ├── heads.py
│   ├── vision_backbones.py
│   ├── text_backbones.py
│   └── __init__.py
├── training/
│   ├── train.py
│   ├── validate.py
│   ├── predict.py
│   ├── losses.py
│   ├── metrics.py   # includes QWK
│   ├── optimizer.py
│   └── callbacks.py
├── utils/
│   ├── config.py
│   ├── seed.py
│   ├── logging.py   # W&B or TensorBoard
│   ├── checkpoint.py
│   └── viz.py       # attention maps, feature importances
├── scripts/
│   ├── download_kaggle.sh
│   ├── run_frozen_baseline.sh
│   ├── run_transformer_fusion.sh
│   └── evaluate.sh
├── outputs/ (gitignored)
│   ├── checkpoints/
│   ├── logs/
│   ├── metrics/
│   └── predictions/
└── tests/
    ├── test_dataloader.py
    ├── test_forward_baseline.py
    └── test_metrics_qwk.py
```

## 7) Config examples (Codex: generate)

**`configs/frozen_fusion.yaml`**

```yaml
experiment_name: frozen_fusion_baseline
seed: 42
precision: "bf16"

data:
  csv_train: data/splits/train.csv
  csv_val: data/splits/val.csv
  image_embs: data/processed/image_embs.npy
  text_embs: data/processed/text_embs.npy
  tabular_npz: data/processed/tabular_features.npz
  batch_size: 128
  num_workers: 8

model:
  fusion_dim: 512
  img_proj_dim: 512
  txt_proj_dim: 512
  tab_hidden: [256, 512]
  head: { type: "ordinal", num_classes: 5 }

training:
  optimizer: adamw
  lr: 1e-3
  weight_decay: 0.01
  epochs: 20
  early_stop_patience: 3
  scheduler: cosine
```

**`configs/transformer_fusion.yaml`**

```yaml
experiment_name: transformer_fusion
seed: 42
precision: "bf16"

data:
  img_dir: data/raw/train_images
  csv_train: data/splits/train.csv
  csv_val: data/splits/val.csv
  max_text_len: 128
  img_size: 224
  batch_size: 32
  num_workers: 8

model:
  vision_backbone: "vit_base_patch16_224"
  text_backbone: "distilbert-base-uncased"
  d_model: 512
  n_heads: 8
  n_layers: 6
  dropout: 0.1
  type_embeddings: true
  use_modality_cls_tokens: true
  head: { type: "ordinal", num_classes: 5 }

training:
  optimizer: adamw
  lr_backbone: 1e-5
  lr_fusion: 2e-4
  weight_decay: 0.05
  epochs: 20
  warmup_steps: 800
  scheduler: cosine
  grad_checkpointing: true
```

## 8) CLI contracts (Codex: implement)

* **Preprocessing**

  * `python preprocess/build_image_embeddings.py --img_dir data/raw/train_images --out data/processed/image_embs.npy --model clip-vit-b16`
  * `python preprocess/build_text_embeddings.py --csv data/splits/train.csv --text_col Description --out data/processed/text_embs.npy --model distilbert-base-uncased`
  * `python preprocess/build_tabular_features.py --csv data/splits/train.csv --schema configs/tabular_schema.yaml --out data/processed/tabular_features.npz`
  * `python preprocess/make_splits.py --csv data/raw/train.csv --val_ratio 0.1 --seed 42 --out_dir data/splits/`
* **Training**

  * `python training/train.py --config configs/frozen_fusion.yaml`
  * `python training/train.py --config configs/transformer_fusion.yaml`
* **Validation / Prediction**

  * `python training/validate.py --ckpt outputs/checkpoints/best.ckpt --csv data/splits/val.csv`
  * `python training/predict.py --ckpt ... --csv data/splits/test.csv --out outputs/predictions/test_preds.csv`

## 9) Coding standards & dependencies

* Python 3.10+, PyTorch 2.3+, torchvision, transformers, timm, numpy, pandas, scikit-learn, wandb or tensorboardX, albumentations.
* Style: black + isort; type hints where practical.
* Tests: pytest; each model forward pass has a smoke test with random shapes.

## 10) Evaluation & reporting

* Primary: **QWK** (`sklearn.metrics.cohen_kappa_score(..., weights="quadratic")`).
* Also report accuracy, macro-F1, confusion matrix.
* Ablations: **modal drops** (img only / txt only / tab only / fused).
* Calibration: **temperature scaling** or **isotonic** on a held-out validation set; save calibrated thresholds.

## 11) Imbalance & thresholds (fraud-analogue ready)

* Use class weights or focal loss for skew.
* Save precision-recall curves, precision@k.
* Provide utility-weighted thresholding hook (cost of false accept/reject).

## 12) Security/robustness hooks (simple)

* Missing modality masking; mean/zero impute for tabular.
* Validate image/text length; skip bad rows with logging.
* Deterministic seeds; save exact config with each checkpoint.

## 13) Issue seeds (Codex: generate tasks as TODOs)

* **#1 Data loaders**: implement `PetFinderDataset` with joint batch (img path(s), text, tabular, label).
* **#2 Precompute embeddings**: CLIP/DistiBERT scripts + cache.
* **#3 Baseline trainer**: frozen fusion path + QWK eval.
* **#4 Transformer fusion**: modality tokens, type embeddings, pooling.
* **#5 Ordinal head**: CORN or cumulative link loss.
* **#6 Calibration**: temp scaling on val, save calibrated thresholds.
* **#7 Viz**: attention rollout, SHAP for tabular baseline.
* **#8 Inference**: `predict.py` that reads raw CSV/paths and outputs predictions.

---

## What I want Codex to do now

1. **Create the full folder scaffolding** exactly as above.
2. Generate **minimal working stubs** for:

   * `data/dataloader.py` (PetFinder dataset class + collate_fn).
   * `preprocess/build_image_embeddings.py`, `build_text_embeddings.py`, `build_tabular_features.py`.
   * `training/train.py` that accepts `--config` and runs a frozen-fusion experiment end-to-end.
   * `training/metrics.py` with QWK; `training/losses.py` with ordinal CE (and plain CE fallback).
   * `models/fusion_baseline.py` (frozen-embedding late-fusion network).
3. Add `configs/frozen_fusion.yaml` and `configs/transformer_fusion.yaml` from this brief.
4. Add `tests/test_dataloader.py` and `tests/test_forward_baseline.py` quick smoke tests.
5. Produce a concise `README.md` with **setup**, **preprocess**, **train**, **eval** commands.

**Important constraints**

* Keep **I/O paths** and **config keys** consistent with this document.
* Prefer **bf16/fp16** support where possible (PyTorch AMP).
* Code should run on apple silicone


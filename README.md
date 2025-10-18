# Multimodal Transformer for PetFinder Adoption Speed

## Prerequisites
- Python 3.10 or newer
- [uv](https://github.com/astral-sh/uv) (package and environment manager)

Install uv (one time):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Environment Setup
Create the virtual environment and install dependencies:
```bash
uv venv .venv
uv sync
```

Activate the environment (macOS/Linux):
```bash
source .venv/bin/activate
```

For Apple Silicon GPUs, install the Metal-optimized PyTorch wheels:
```bash
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

## Workflow Tips
- Add and pin dependencies in `pyproject.toml`.
- Run `uv sync` after editing dependencies to update the lockfile.
- Use `uv run <command>` (e.g., `uv run python training/train.py --config configs/frozen_fusion.yaml`) when invoking project scripts.
- Use `uv add <package>` or `uv remove <package>` to manage packages.
- For development tooling, adjust the `dependency-groups.dev` section as needed.

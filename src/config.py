"""Global configuration, paths and reproducibility utilities.

All scripts and notebooks import constants and `set_seed` from this module
so that everyone uses identical splits and deterministic runs.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED: int = 42

# ---------------------------------------------------------------------------
# Dataset & Task Schema
# ---------------------------------------------------------------------------
ID_COL: str = "id"
TEXT_COL: str = "comment_text"
LABELS: list[str] = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]
NUM_LABELS: int = len(LABELS)

# Stratified split ratios (must sum to 1.0)
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# ---------------------------------------------------------------------------
# Modeling Defaults
# ---------------------------------------------------------------------------
# Max subword tokens per comment for the Transformer (see notebooks/01_eda.ipynb,
# section 3): 256 keeps ~95% of toxic comments untruncated (87% at 128, 97.6% at 512).
MAX_LEN: int = 256

# Default probability threshold prior to per-label Validation tuning
DEFAULT_THRESHOLD: float = 0.50

# Baseline TF-IDF + One-vs-Rest Logistic Regression defaults (aligned with EDA findings)
BASELINE_NGRAM_RANGE: tuple[int, int] = (1, 2)
BASELINE_MAX_FEATURES: int = 50_000
BASELINE_MIN_DF: int = 2
BASELINE_MAX_ITER: int = 1_000

# Transformer defaults. Full training is the default; set a stratified cap
# explicitly when GPU runtime is limited.
TRANSFORMER_MODEL_NAME: str = "distilroberta-base"
TRANSFORMER_EPOCHS: int = 2
TRANSFORMER_BATCH_SIZE: int = 16
TRANSFORMER_EVAL_BATCH_SIZE: int = 32
TRANSFORMER_LR: float = 2e-5
TRANSFORMER_MAX_GRAD_NORM: float = 1.0
TRANSFORMER_TRAIN_SUBSET: Optional[int] = None
TRANSFORMER_WARMUP_RATIO: float = 0.10
TRANSFORMER_WEIGHT_DECAY: float = 0.01

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
VAL_DATA_PATH: Path = PROCESSED_DATA_DIR / "val.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test.csv"

MODELS_DIR: Path = PROJECT_ROOT / "models"
BASELINE_MODEL_DIR: Path = MODELS_DIR / "baseline"
TRANSFORMER_MODEL_DIR: Path = MODELS_DIR / "transformer"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
RESULTS_TABLE_PATH: Path = REPORTS_DIR / "results_table.csv"


def load_env(env_path: Optional[Path] = None) -> None:
    """Load environment variables from a local `.env` file if present."""
    target_path = env_path or (PROJECT_ROOT / ".env")
    load_dotenv(dotenv_path=target_path, override=False)


def get_env_var(key: str, default: Optional[str] = None) -> Optional[str]:
    """Retrieve a secret (e.g. HF_TOKEN, KAGGLE_KEY) from environment variables."""
    load_env()
    value = os.getenv(key)
    return value if value else default


def ensure_directories() -> None:
    """Create expected runtime data, model, and report directories if missing."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        BASELINE_MODEL_DIR,
        TRANSFORMER_MODEL_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds for Python, NumPy, and PyTorch (when installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except (ImportError, OSError):
        pass

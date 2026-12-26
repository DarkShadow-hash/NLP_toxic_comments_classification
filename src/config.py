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

# ---------------------------------------------------------------------------
# Data Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
VAL_DATA_PATH: Path = PROCESSED_DATA_DIR / "val.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test.csv"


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
    """Create the data directories if they do not exist."""
    for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds for Python and NumPy."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
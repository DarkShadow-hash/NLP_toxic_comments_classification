"""Reproducible download and stratified multi-label splitting for Jigsaw data.

Fetches the Jigsaw Toxic Comment Classification Challenge dataset (~159,571
labeled Wikipedia talk-page comments) from Hugging Face, Kaggle, or a local CSV,
then creates a locked Train (70%) / Validation (15%) / Test (15%) split using
`iterative-stratification` with global `SEED = 42`.

Usage examples:
    python data/download_data.py --source huggingface
    python data/download_data.py --source kaggle
    python data/download_data.py --source local --local-csv data/raw/train.csv
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

# Ensure `src` imports work when invoked as `python data/download_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ID_COL,
    LABELS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SEED,
    TEST_DATA_PATH,
    TEST_RATIO,
    TEXT_COL,
    TRAIN_DATA_PATH,
    TRAIN_RATIO,
    VAL_DATA_PATH,
    VAL_RATIO,
    ensure_directories,
    get_env_var,
    set_seed,
)

DEFAULT_HF_DATASET: str = "thesofakillers/jigsaw-toxic-comment-classification-challenge"
KAGGLE_COMPETITION: str = "jigsaw-toxic-comment-classification-challenge"


def _load_from_huggingface(dataset_name: str = DEFAULT_HF_DATASET) -> pd.DataFrame:
    """Download the Jigsaw training split from Hugging Face Datasets.

    Args:
        dataset_name: Hugging Face dataset repository identifier.

    Returns:
        Raw DataFrame containing comment text and the 6 binary toxicity labels.
    """
    from datasets import load_dataset

    hf_token = get_env_var("HF_TOKEN")
    print(f"[download_data] Loading Hugging Face dataset: {dataset_name}")
    dataset = load_dataset(dataset_name, token=hf_token)

    split_name = "train" if "train" in dataset else next(iter(dataset.keys()))
    df = dataset[split_name].to_pandas()
    return df


def _load_from_kaggle(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Download and extract the Jigsaw training CSV via the Kaggle CLI.

    Requires `KAGGLE_USERNAME` and `KAGGLE_KEY` in `.env` (or `~/.kaggle/kaggle.json`)
    and acceptance of the competition rules on Kaggle.

    Args:
        raw_dir: Directory where raw archives and CSV files are stored.

    Returns:
        Raw DataFrame loaded from `train.csv`.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_csv = raw_dir / "train.csv"

    if not train_csv.exists():
        # Ensure environment variables from .env are loaded into process env
        get_env_var("KAGGLE_KEY")
        print(f"[download_data] Downloading Kaggle competition: {KAGGLE_COMPETITION}")
        subprocess.run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                KAGGLE_COMPETITION,
                "-p",
                str(raw_dir),
            ],
            check=True,
        )

        # Extract top-level competition zip and nested train.csv.zip if present
        comp_zip = raw_dir / f"{KAGGLE_COMPETITION}.zip"
        if comp_zip.exists():
            with zipfile.ZipFile(comp_zip, "r") as zf:
                zf.extractall(raw_dir)

        train_zip = raw_dir / "train.csv.zip"
        if train_zip.exists() and not train_csv.exists():
            with zipfile.ZipFile(train_zip, "r") as zf:
                zf.extractall(raw_dir)

    if not train_csv.exists():
        raise FileNotFoundError(
            f"Expected {train_csv} after Kaggle download, but it was not found."
        )
    return pd.read_csv(train_csv)


def _load_from_local(csv_path: Path) -> pd.DataFrame:
    """Load the Jigsaw dataset from a user-provided local CSV path.

    Args:
        csv_path: Path to the local `train.csv` file.

    Returns:
        Raw DataFrame loaded from disk.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Local CSV not found: {csv_path}")
    print(f"[download_data] Loading local CSV: {csv_path}")
    return pd.read_csv(csv_path)


def validate_and_standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and standardize types without dropping raw rows.

    Args:
        df: Raw loaded DataFrame.

    Returns:
        Standardized DataFrame with columns `[id, comment_text, *LABELS]`.
    """
    df = df.copy()

    # Standardize ID column if absent in a third-party mirror
    if ID_COL not in df.columns:
        df[ID_COL] = [f"row_{idx:06d}" for idx in range(len(df))]

    missing_cols = [col for col in [TEXT_COL, *LABELS] if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    # Keep only valid labeled rows (Jigsaw test labels sometimes contain -1)
    valid_mask = df[LABELS].isin([0, 1]).all(axis=1)
    n_dropped = int((~valid_mask).sum())
    if n_dropped > 0:
        print(f"[download_data] Dropping {n_dropped} rows with invalid/unlabeled targets.")
        df = df.loc[valid_mask].reset_index(drop=True)

    df[ID_COL] = df[ID_COL].astype(str)
    df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str)
    for label in LABELS:
        df[label] = df[label].astype(int)

    return df[[ID_COL, TEXT_COL, *LABELS]]


def stratified_multilabel_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform a reproducible stratified multi-label 70/15/15 split.

    Uses two-stage `MultilabelStratifiedShuffleSplit` so that rare classes
    (e.g., `threat` ~0.3%, `identity_hate` ~0.9%) and multi-label co-occurrence
    patterns are balanced consistently across Train, Validation, and Test.

    Args:
        df: Standardized DataFrame containing `[id, comment_text, *LABELS]`.
        train_ratio: Fraction allocated to training (default 0.70).
        val_ratio: Fraction allocated to validation (default 0.15).
        test_ratio: Fraction allocated to test (default 0.15).
        seed: Random seed for reproducibility (default `SEED = 42`).

    Returns:
        Tuple of `(train_df, val_df, test_df)`.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    indices = np.arange(len(df))
    y_all = df[LABELS].values

    # Stage 1: Split into Train (70%) and Temp (30%)
    temp_ratio = val_ratio + test_ratio
    msss_train = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=temp_ratio,
        random_state=seed,
    )
    train_idx, temp_idx = next(msss_train.split(indices, y_all))

    # Stage 2: Split Temp (30%) into Validation (15%) and Test (15%)
    relative_test_ratio = test_ratio / temp_ratio
    msss_val_test = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=relative_test_ratio,
        random_state=seed,
    )
    y_temp = y_all[temp_idx]
    val_rel_idx, test_rel_idx = next(msss_val_test.split(temp_idx, y_temp))
    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]

    # Integrity verification: splits must be strictly disjoint and cover all rows
    assert len(set(train_idx) & set(val_idx)) == 0, "Overlap between train and val!"
    assert len(set(train_idx) & set(test_idx)) == 0, "Overlap between train and test!"
    assert len(set(val_idx) & set(test_idx)) == 0, "Overlap between val and test!"
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(df)

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    return train_df, val_df, test_df


def print_split_summary(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Print row counts and per-label prevalence across all three splits."""
    total = len(train_df) + len(val_df) + len(test_df)
    print("\n=== Reproducible Stratified Multi-Label Split Summary ===")
    print(f"Total rows : {total:,}")
    print(f"Train      : {len(train_df):,} ({len(train_df) / total:.2%})")
    print(f"Validation : {len(val_df):,} ({len(val_df) / total:.2%})")
    print(f"Test       : {len(test_df):,} ({len(test_df) / total:.2%})\n")

    summary = pd.DataFrame(
        {
            "train_pos_%": (train_df[LABELS].mean() * 100).round(3),
            "val_pos_%": (val_df[LABELS].mean() * 100).round(3),
            "test_pos_%": (test_df[LABELS].mean() * 100).round(3),
        }
    )
    print(summary.to_string())
    print()


def prepare_dataset(
    source: str = "huggingface",
    dataset_name: str = DEFAULT_HF_DATASET,
    local_csv: Optional[Path] = None,
    output_dir: Path = PROCESSED_DATA_DIR,
    seed: int = SEED,
) -> tuple[Path, Path, Path]:
    """End-to-end dataset download, validation, stratification, and export.

    Args:
        source: Data source (`"huggingface"`, `"kaggle"`, or `"local"`).
        dataset_name: Hugging Face dataset name when `source="huggingface"`.
        local_csv: Path to local CSV when `source="local"`.
        output_dir: Destination folder for `train.csv`, `val.csv`, `test.csv`.
        seed: Random seed for stratified splitting.

    Returns:
        Paths to `(train_path, val_path, test_path)`.
    """
    set_seed(seed)
    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    if source == "huggingface":
        raw_df = _load_from_huggingface(dataset_name=dataset_name)
    elif source == "kaggle":
        raw_df = _load_from_kaggle(raw_dir=RAW_DATA_DIR)
    elif source == "local":
        csv_target = local_csv or (RAW_DATA_DIR / "train.csv")
        raw_df = _load_from_local(csv_path=csv_target)
    else:
        raise ValueError(f"Unsupported source: {source!r}")

    clean_df = validate_and_standardize(raw_df)
    train_df, val_df, test_df = stratified_multilabel_split(clean_df, seed=seed)
    print_split_summary(train_df, val_df, test_df)

    train_path = output_dir / TRAIN_DATA_PATH.name
    val_path = output_dir / VAL_DATA_PATH.name
    test_path = output_dir / TEST_DATA_PATH.name

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"[download_data] Saved splits to: {output_dir}")
    return train_path, val_path, test_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Download and split the Jigsaw Toxicity dataset reproducibly (SEED=42)."
    )
    parser.add_argument(
        "--source",
        choices=("huggingface", "kaggle", "local"),
        default="huggingface",
        help="Where to fetch the raw Jigsaw training set.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=DEFAULT_HF_DATASET,
        help="Hugging Face dataset ID (used when --source huggingface).",
    )
    parser.add_argument(
        "--local-csv",
        type=Path,
        default=None,
        help="Path to raw train.csv (used when --source local).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Output directory for train.csv, val.csv, test.csv.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed for stratified splitting (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(
        source=args.source,
        dataset_name=args.dataset_name,
        local_csv=args.local_csv,
        output_dir=args.output_dir,
        seed=args.seed,
    )

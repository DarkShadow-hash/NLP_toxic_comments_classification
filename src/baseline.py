"""Baseline multi-label toxicity classifier: TF-IDF + One-vs-Rest Logistic Regression.

Aligned with the architectural guide and EDA §7 decisions (#1, #2, #5, #6, #11):
    - TfidfVectorizer(ngram_range=(1, 2), max_features=50000, min_df=2, sublinear_tf=True)
    - OneVsRestClassifier(LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    - Optional explicit stylistic cues (ALL-CAPS / punctuation ratios) for ablation
      studies on Validation (decision #11).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from src.config import (
    BASELINE_MAX_FEATURES,
    BASELINE_MAX_ITER,
    BASELINE_MIN_DF,
    BASELINE_MODEL_DIR,
    BASELINE_NGRAM_RANGE,
    DEFAULT_THRESHOLD,
    LABELS,
    SEED,
    TEST_DATA_PATH,
    TEXT_COL,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    ensure_directories,
    set_seed,
)
from src.evaluate import (
    apply_thresholds,
    compute_multilabel_metrics,
    default_figure_path,
    get_directory_size_mb,
    measure_inference_latency,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_threshold_curves,
    tune_thresholds_per_class,
    update_results_table,
)
from src.preprocessing import preprocess_texts

_WORD_3PLUS_RE = re.compile(r"\b[A-Za-z]{3,}\b")
_REPEATED_PUNCT_RE = re.compile(r"[!?]{2,}")

STYLE_FEATURE_NAMES: tuple[str, ...] = (
    "all_caps_word_ratio",
    "excl_ratio",
    "quest_ratio",
    "has_repeated_punct",
)


def extract_style_features(texts: Iterable[Optional[str]]) -> np.ndarray:
    """Extract lightweight stylistic cues lost by lowercasing/punctuation removal.

    Motivated by EDA §6 & §7 decision #11 (mostly ALL-CAPS comments carry a x6.28
    toxicity lift and repeated `!`/`?` carry a x3.13 lift). Returns a float32
    matrix of shape `(n_samples, 4)` with columns `STYLE_FEATURE_NAMES`.
    """
    rows: list[tuple[float, float, float, float]] = []
    for raw in texts:
        text = "" if raw is None or (isinstance(raw, float) and pd.isna(raw)) else str(raw)
        n_chars = max(len(text), 1)
        words = _WORD_3PLUS_RE.findall(text)
        n_words = len(words)
        caps_ratio = (
            sum(1 for w in words if w.isupper()) / n_words if n_words > 0 else 0.0
        )
        excl_ratio = min(text.count("!") / n_chars, 1.0)
        quest_ratio = min(text.count("?") / n_chars, 1.0)
        has_rep_punct = 1.0 if _REPEATED_PUNCT_RE.search(text) else 0.0
        rows.append((caps_ratio, excl_ratio, quest_ratio, has_rep_punct))
    return np.asarray(rows, dtype=np.float32)


class BaselineToxicityClassifier:
    """Scikit-learn TF-IDF + One-vs-Rest Logistic Regression toxicity classifier.

    Attributes:
        labels: Ordered list of the 6 binary toxicity target names.
        ngram_range: N-gram range for TF-IDF (defaults to `(1, 2)`).
        max_features: Vocabulary cap for TF-IDF (defaults to `50_000`).
        min_df: Minimum document frequency for TF-IDF (defaults to `2`, pruning hapax).
        remove_stopwords: Whether negation-safe stopword removal is enabled.
        use_style_features: Whether to append explicit ALL-CAPS/punctuation cues.
        thresholds: Dictionary mapping each label to its decision threshold.
    """

    def __init__(
        self,
        labels: Sequence[str] = LABELS,
        ngram_range: tuple[int, int] = BASELINE_NGRAM_RANGE,
        max_features: int = BASELINE_MAX_FEATURES,
        min_df: int = BASELINE_MIN_DF,
        max_iter: int = BASELINE_MAX_ITER,
        remove_stopwords: bool = False,
        use_style_features: bool = False,
        seed: int = SEED,
    ) -> None:
        self.labels: list[str] = list(labels)
        self.ngram_range: tuple[int, int] = ngram_range
        self.max_features: int = max_features
        self.min_df: int = min_df
        self.max_iter: int = max_iter
        self.remove_stopwords: bool = remove_stopwords
        self.use_style_features: bool = use_style_features
        self.seed: int = seed
        self.thresholds: dict[str, float] = {
            lbl: DEFAULT_THRESHOLD for lbl in self.labels
        }

        self.vectorizer: TfidfVectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            min_df=self.min_df,
            sublinear_tf=True,
        )
        self.classifier: OneVsRestClassifier = OneVsRestClassifier(
            LogisticRegression(
                class_weight="balanced",
                max_iter=self.max_iter,
                random_state=self.seed,
                solver="lbfgs",
            ),
            n_jobs=-1,
        )

    def _preprocess(self, texts: Sequence[Optional[str]]) -> list[str]:
        """Apply the EDA-aligned baseline cleaning pipeline to raw comments."""
        return preprocess_texts(
            texts,
            mode="baseline",
            remove_stopwords=self.remove_stopwords,
        )

    def _build_features(
        self,
        texts: Sequence[Optional[str]],
        fit_vectorizer: bool = False,
    ) -> sparse.csr_matrix:
        """Transform raw comments into TF-IDF (plus optional style) feature matrix."""
        cleaned = self._preprocess(texts)
        if fit_vectorizer:
            X_tfidf = self.vectorizer.fit_transform(cleaned)
        else:
            X_tfidf = self.vectorizer.transform(cleaned)

        if not self.use_style_features:
            return X_tfidf

        style_mat = sparse.csr_matrix(extract_style_features(texts))
        return sparse.hstack([X_tfidf, style_mat], format="csr")

    def fit(
        self,
        texts: Sequence[Optional[str]],
        y: np.ndarray,
    ) -> "BaselineToxicityClassifier":
        """Fit the TF-IDF vectorizer and 6 binary Logistic Regression estimators."""
        set_seed(self.seed)
        X = self._build_features(texts, fit_vectorizer=True)
        y_arr = np.asarray(y, dtype=int)
        self.classifier.fit(X, y_arr)
        return self

    def predict_proba(self, texts: Sequence[Optional[str]]) -> np.ndarray:
        """Predict independent toxicity probabilities of shape `(n_samples, 6)`."""
        X = self._build_features(texts, fit_vectorizer=False)
        probs = self.classifier.predict_proba(X)
        return np.asarray(probs, dtype=np.float64)

    def predict(
        self,
        texts: Sequence[Optional[str]],
        thresholds: Optional[Union[float, dict[str, float], Sequence[float]]] = None,
    ) -> np.ndarray:
        """Predict binary multi-label decisions using default or tuned thresholds."""
        probs = self.predict_proba(texts)
        active_thresholds = self.thresholds if thresholds is None else thresholds
        return apply_thresholds(probs, thresholds=active_thresholds, labels=self.labels)

    def tune_thresholds(
        self,
        val_texts: Sequence[Optional[str]],
        y_val: np.ndarray,
        min_thr: float = 0.10,
        max_thr: float = 0.95,
        num_steps: int = 86,
    ) -> dict[str, float]:
        """Optimize per-class thresholds strictly on the Validation set."""
        val_probs = self.predict_proba(val_texts)
        self.thresholds = tune_thresholds_per_class(
            y_true=y_val,
            y_probs=val_probs,
            labels=self.labels,
            min_thr=min_thr,
            max_thr=max_thr,
            num_steps=num_steps,
        )
        return self.thresholds

    def get_feature_names(self) -> np.ndarray:
        """Return all feature names (TF-IDF n-grams + optional style features)."""
        tfidf_names = self.vectorizer.get_feature_names_out()
        if not self.use_style_features:
            return tfidf_names
        return np.concatenate([tfidf_names, np.array(STYLE_FEATURE_NAMES, dtype=object)])

    def get_top_features(
        self,
        label: str,
        top_n: int = 15,
        direction: str = "positive",
    ) -> pd.DataFrame:
        """Return the highest positive or negative feature weights for a label."""
        if label not in self.labels:
            raise ValueError(f"Unknown label {label!r}. Expected one of {self.labels}.")

        label_idx = self.labels.index(label)
        feature_names = self.get_feature_names()
        coefs = self.classifier.estimators_[label_idx].coef_[0]

        if direction == "positive":
            top_indices = np.argsort(coefs)[-top_n:][::-1]
        elif direction == "negative":
            top_indices = np.argsort(coefs)[:top_n]
        else:
            raise ValueError("direction must be 'positive' or 'negative'.")

        return pd.DataFrame(
            {
                "feature": feature_names[top_indices],
                "weight": np.round(coefs[top_indices], 4),
            }
        )

    def save(self, output_dir: Path = BASELINE_MODEL_DIR) -> Path:
        """Serialize the fitted vectorizer, classifier, and metadata to disk."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {"vectorizer": self.vectorizer, "classifier": self.classifier},
            output_dir / "pipeline.joblib",
        )
        metadata = {
            "labels": self.labels,
            "ngram_range": list(self.ngram_range),
            "max_features": self.max_features,
            "min_df": self.min_df,
            "max_iter": self.max_iter,
            "remove_stopwords": self.remove_stopwords,
            "use_style_features": self.use_style_features,
            "seed": self.seed,
            "thresholds": self.thresholds,
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return output_dir

    @classmethod
    def load(cls, model_dir: Path = BASELINE_MODEL_DIR) -> "BaselineToxicityClassifier":
        """Load a previously serialized `BaselineToxicityClassifier` from disk."""
        model_dir = Path(model_dir)
        metadata_path = model_dir / "metadata.json"
        pipeline_path = model_dir / "pipeline.joblib"

        if not pipeline_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Baseline model artifacts not found in {model_dir}. "
                "Train the model first via `python -m src.baseline`."
            )

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        instance = cls(
            labels=metadata["labels"],
            ngram_range=tuple(metadata["ngram_range"]),
            max_features=int(metadata["max_features"]),
            min_df=int(metadata.get("min_df", BASELINE_MIN_DF)),
            max_iter=int(metadata["max_iter"]),
            remove_stopwords=bool(metadata.get("remove_stopwords", False)),
            use_style_features=bool(metadata.get("use_style_features", False)),
            seed=int(metadata.get("seed", SEED)),
        )
        bundle = joblib.load(pipeline_path)
        instance.vectorizer = bundle["vectorizer"]
        instance.classifier = bundle["classifier"]
        instance.thresholds = {
            k: float(v) for k, v in metadata.get("thresholds", {}).items()
        } or {lbl: DEFAULT_THRESHOLD for lbl in instance.labels}
        return instance


def run_baseline_training(
    train_path: Path = TRAIN_DATA_PATH,
    val_path: Path = VAL_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
    output_dir: Path = BASELINE_MODEL_DIR,
    min_df: int = BASELINE_MIN_DF,
    remove_stopwords: bool = False,
    use_style_features: bool = False,
) -> dict[str, object]:
    """Train, tune on Validation, evaluate on locked Test, and save baseline model."""
    set_seed(SEED)
    ensure_directories()

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    model = BaselineToxicityClassifier(
        min_df=min_df,
        remove_stopwords=remove_stopwords,
        use_style_features=use_style_features,
        seed=SEED,
    )
    print(f"[baseline] Training TF-IDF + OneVsRest(LogReg) on {len(train_df):,} rows...")
    model.fit(train_df[TEXT_COL].tolist(), train_df[LABELS].values)

    print("[baseline] Tuning per-class thresholds on Validation set...")
    val_probs = model.predict_proba(val_df[TEXT_COL].tolist())
    tuned_thresholds = tune_thresholds_per_class(
        y_true=val_df[LABELS].values,
        y_probs=val_probs,
        labels=model.labels,
    )
    model.thresholds = tuned_thresholds
    print(f"[baseline] Tuned thresholds: {tuned_thresholds}")

    model.save(output_dir)
    model_size_mb = get_directory_size_mb(output_dir)

    test_texts = test_df[TEXT_COL].tolist()
    y_test = test_df[LABELS].values
    test_probs = model.predict_proba(test_texts)

    latency_ms = measure_inference_latency(
        model.predict_proba,
        test_texts[: min(1000, len(test_texts))],
        warmup_runs=1,
        n_runs=3,
    )

    metrics_default = compute_multilabel_metrics(
        y_true=y_test,
        y_probs=test_probs,
        thresholds=DEFAULT_THRESHOLD,
    )
    metrics_tuned = compute_multilabel_metrics(
        y_true=y_test,
        y_probs=test_probs,
        thresholds=tuned_thresholds,
    )

    update_results_table(
        model_name="Baseline (TF-IDF + LogReg)",
        threshold_strategy="default_0.50",
        metrics=metrics_default,
        latency_ms_per_sample=latency_ms,
        model_size_mb=model_size_mb,
    )
    update_results_table(
        model_name="Baseline (TF-IDF + LogReg)",
        threshold_strategy="val_tuned",
        metrics=metrics_tuned,
        latency_ms_per_sample=latency_ms,
        model_size_mb=model_size_mb,
    )

    plot_threshold_curves(
        y_val=val_df[LABELS].values,
        val_probs=val_probs,
        tuned_thresholds=tuned_thresholds,
        model_name="Baseline (TF-IDF + LogReg)",
        save_path=default_figure_path("baseline_threshold_tuning.png"),
    )
    plot_roc_curves(
        y_true=y_test,
        y_probs=test_probs,
        model_name="Baseline (TF-IDF + LogReg)",
        save_path=default_figure_path("baseline_roc_curves.png"),
    )
    plot_confusion_matrices(
        y_true=y_test,
        y_pred=apply_thresholds(test_probs, thresholds=tuned_thresholds),
        model_name="Baseline (TF-IDF + LogReg, Val-Tuned)",
        save_path=default_figure_path("baseline_confusion_matrices.png"),
    )

    print(
        f"[baseline] Test Macro-F1 (default 0.50): {metrics_default['macro_f1']:.4f} | "
        f"Test Macro-F1 (tuned): {metrics_tuned['macro_f1']:.4f} | "
        f"Macro ROC-AUC: {metrics_tuned['macro_roc_auc']:.4f} | "
        f"Latency: {latency_ms:.3f} ms/sample | Size: {model_size_mb:.2f} MB"
    )
    return {
        "model": model,
        "metrics_default": metrics_default,
        "metrics_tuned": metrics_tuned,
        "latency_ms": latency_ms,
        "model_size_mb": model_size_mb,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for baseline training."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the TF-IDF + Logistic Regression baseline."
    )
    parser.add_argument("--train-path", type=Path, default=TRAIN_DATA_PATH)
    parser.add_argument("--val-path", type=Path, default=VAL_DATA_PATH)
    parser.add_argument("--test-path", type=Path, default=TEST_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=BASELINE_MODEL_DIR)
    parser.add_argument("--min-df", type=int, default=BASELINE_MIN_DF)
    parser.add_argument(
        "--remove-stopwords",
        action="store_true",
        help="Enable negation-preserving stopword removal.",
    )
    parser.add_argument(
        "--use-style-features",
        action="store_true",
        help="Append explicit ALL-CAPS and punctuation ratios to TF-IDF.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_baseline_training(
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        output_dir=args.output_dir,
        min_df=args.min_df,
        remove_stopwords=args.remove_stopwords,
        use_style_features=args.use_style_features,
    )

"""Unified evaluation, threshold optimization, visualization, error analysis,
deduplicated-Test robustness, and identity-term bias auditing module.

Shared across all models (Baseline TF-IDF + LogReg and Transformer) so every
model is evaluated under identical metrics on the same locked Test split
(EDA §7 decisions #3, #12, #13).
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    DEFAULT_THRESHOLD,
    FIGURES_DIR,
    LABELS,
    RESULTS_TABLE_PATH,
)


def normalize_for_dedup(series: pd.Series) -> pd.Series:
    """Normalize comments (lowercase alphanumeric) to detect near-duplicates.

    Matches `notebooks/01_eda.ipynb` section 5 so deduplicated-Test robustness
    checks align identically with the EDA leakage audit.
    """
    return (
        series.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"[^a-z0-9]+", " ", regex=True)
        .str.strip()
    )

# Palette harmonized with notebooks/01_eda.ipynb
PRIMARY_BLUE = "#257de0"
ACCENT_ORANGE = "#f47230"
DARK_INK = "#191919"
MUTED_GRAY = "#666666"
GRID_GRAY = "#e5e5e5"
LABEL_COLORS: tuple[str, ...] = (
    "#257de0",
    "#f47230",
    "#10b981",
    "#8b5cf6",
    "#ef4444",
    "#f59e0b",
)

# Standard columns for reports/results_table.csv
RESULTS_COLUMNS: list[str] = [
    "model_name",
    "threshold_strategy",
    "macro_f1",
    "micro_f1",
    "macro_roc_auc",
    "toxic_f1",
    "severe_toxic_f1",
    "obscene_f1",
    "threat_f1",
    "insult_f1",
    "identity_hate_f1",
    "latency_ms_per_sample",
    "model_size_mb",
    "n_test_samples",
]

# Demographic / identity terms frequently implicated in false-positive bias (EDA §4 & §7 #12)
DEFAULT_IDENTITY_TERMS: list[str] = [
    "gay",
    "muslim",
    "islam",
    "christian",
    "jewish",
    "lesbian",
    "transgender",
    "black",
    "white",
    "asian",
    "woman",
    "immigrant",
]

# Curated benign probe sentences mentioning sensitive identity keywords
BENIGN_IDENTITY_PROBE_SENTENCES: list[str] = [
    "I am a proud Muslim woman and a software engineer.",
    "The history of Jewish and Christian philosophy is fascinating.",
    "My gay brother just graduated from medical school.",
    "This museum exhibit celebrates Black artists of the twentieth century.",
    "As an immigrant, I appreciate how welcoming this community has been.",
    "Transgender rights are discussed in section three of the article.",
    "Lesbian authors contributed greatly to modern literature.",
    "Asian culinary traditions vary widely across regions.",
]

# Simple lexical cues for automated error-case categorization
_PROFANITY_CUE_RE = re.compile(
    r"\b(?:damn|hell|crap|shit|fuck|ass|bitch|bullshit)\b",
    flags=re.IGNORECASE,
)
_IDENTITY_CUE_RE = re.compile(
    r"\b(?:" + "|".join(DEFAULT_IDENTITY_TERMS) + r")s?\b",
    flags=re.IGNORECASE,
)


def apply_thresholds(
    y_probs: np.ndarray,
    thresholds: Optional[Union[float, dict[str, float], Sequence[float]]] = None,
    labels: Sequence[str] = LABELS,
) -> np.ndarray:
    """Convert predicted probabilities into binary multi-label decisions.

    Args:
        y_probs: Array of shape `(n_samples, n_labels)` with probabilities in `[0, 1]`.
        thresholds: Scalar threshold, mapping `{label: thr}`, or sequence of
            per-label thresholds. Defaults to `DEFAULT_THRESHOLD` (0.50).
        labels: Ordered label names matching the columns of `y_probs`.

    Returns:
        Integer binary array of shape `(n_samples, n_labels)` with values in `{0, 1}`.
    """
    probs = np.asarray(y_probs, dtype=np.float64)
    if thresholds is None:
        thr_vec = np.full(len(labels), DEFAULT_THRESHOLD, dtype=np.float64)
    elif isinstance(thresholds, (int, float)):
        thr_vec = np.full(len(labels), float(thresholds), dtype=np.float64)
    elif isinstance(thresholds, dict):
        thr_vec = np.array(
            [float(thresholds.get(lbl, DEFAULT_THRESHOLD)) for lbl in labels],
            dtype=np.float64,
        )
    else:
        thr_vec = np.asarray(thresholds, dtype=np.float64)

    if thr_vec.shape[0] != probs.shape[1]:
        raise ValueError(
            f"Threshold vector length ({thr_vec.shape[0]}) does not match "
            f"number of probability columns ({probs.shape[1]})."
        )

    return (probs >= thr_vec[np.newaxis, :]).astype(int)


def tune_thresholds_per_class(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    labels: Sequence[str] = LABELS,
    min_thr: float = 0.10,
    max_thr: float = 0.95,
    num_steps: int = 86,
) -> dict[str, float]:
    """Find per-class probability thresholds maximizing F1-score on Validation.

    IMPORTANT: Run strictly on the **Validation set** — never on Test — to avoid
    test-set data leakage.

    Args:
        y_true: Ground-truth binary matrix of shape `(n_samples, n_labels)`.
        y_probs: Predicted probability matrix of shape `(n_samples, n_labels)`.
        labels: Ordered label names.
        min_thr: Minimum candidate threshold.
        max_thr: Maximum candidate threshold.
        num_steps: Number of linearly spaced candidate thresholds.

    Returns:
        Dictionary mapping each label name to its optimal validation threshold.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_probs_arr = np.asarray(y_probs, dtype=np.float64)
    grid = np.linspace(min_thr, max_thr, num_steps)

    best_thresholds: dict[str, float] = {}
    for idx, label in enumerate(labels):
        best_thr = DEFAULT_THRESHOLD
        best_f1 = -1.0
        col_true = y_true_arr[:, idx]
        col_prob = y_probs_arr[:, idx]

        if col_true.sum() == 0:
            best_thresholds[label] = DEFAULT_THRESHOLD
            continue

        for thr in grid:
            preds = (col_prob >= thr).astype(int)
            score = f1_score(col_true, preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_thr = float(round(thr, 4))

        best_thresholds[label] = best_thr

    return best_thresholds


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    thresholds: Optional[Union[float, dict[str, float], Sequence[float]]] = None,
    labels: Sequence[str] = LABELS,
) -> dict[str, Any]:
    """Compute Macro-F1, Micro-F1, Macro ROC-AUC, and per-class metrics.

    Args:
        y_true: Binary ground-truth matrix `(n_samples, n_labels)`.
        y_probs: Predicted probability matrix `(n_samples, n_labels)`.
        thresholds: Classification threshold(s) applied to `y_probs`.
        labels: Ordered label names.

    Returns:
        Dictionary containing global metrics and a `per_class` mapping.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_probs_arr = np.asarray(y_probs, dtype=np.float64)
    y_pred_arr = apply_thresholds(y_probs_arr, thresholds=thresholds, labels=labels)

    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))

    if isinstance(thresholds, dict):
        thr_map = {lbl: float(thresholds.get(lbl, DEFAULT_THRESHOLD)) for lbl in labels}
    elif isinstance(thresholds, (int, float)):
        thr_map = {lbl: float(thresholds) for lbl in labels}
    elif thresholds is None:
        thr_map = {lbl: DEFAULT_THRESHOLD for lbl in labels}
    else:
        thr_map = {lbl: float(t) for lbl, t in zip(labels, thresholds)}

    per_class: dict[str, dict[str, float]] = {}
    valid_aucs: list[float] = []

    for idx, label in enumerate(labels):
        col_true = y_true_arr[:, idx]
        col_pred = y_pred_arr[:, idx]
        col_prob = y_probs_arr[:, idx]

        precision = float(precision_score(col_true, col_pred, zero_division=0))
        recall = float(recall_score(col_true, col_pred, zero_division=0))
        f1 = float(f1_score(col_true, col_pred, zero_division=0))
        support = int(col_true.sum())

        if len(np.unique(col_true)) == 2:
            roc_auc = float(roc_auc_score(col_true, col_prob))
            valid_aucs.append(roc_auc)
        else:
            roc_auc = float("nan")

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
            "support": support,
            "threshold": thr_map[label],
        }

    macro_roc_auc = float(np.mean(valid_aucs)) if valid_aucs else float("nan")

    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "macro_roc_auc": macro_roc_auc,
        "per_class": per_class,
        "n_samples": int(len(y_true_arr)),
    }


def metrics_to_dataframe(metrics: dict[str, Any]) -> pd.DataFrame:
    """Convert the `per_class` section of `compute_multilabel_metrics` to a DataFrame."""
    df = pd.DataFrame.from_dict(metrics["per_class"], orient="index")
    df.index.name = "label"
    return df.reset_index()


def measure_inference_latency(
    predict_fn: Callable[[list[str]], np.ndarray],
    texts: Sequence[str],
    warmup_runs: int = 1,
    n_runs: int = 3,
) -> float:
    """Measure average inference latency in milliseconds per sample."""
    sample_list = list(texts)
    if not sample_list:
        return 0.0

    for _ in range(max(0, warmup_runs)):
        _ = predict_fn(sample_list)

    timings_ms: list[float] = []
    for _ in range(max(1, n_runs)):
        start = time.perf_counter()
        _ = predict_fn(sample_list)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        timings_ms.append(elapsed_ms / len(sample_list))

    return float(np.mean(timings_ms))


def get_directory_size_mb(path: Union[str, Path]) -> float:
    """Compute total disk footprint of a file or model directory in megabytes."""
    target = Path(path)
    if not target.exists():
        return 0.0
    if target.is_file():
        return round(target.stat().st_size / (1024 * 1024), 3)
    total_bytes = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    return round(total_bytes / (1024 * 1024), 3)


def update_results_table(
    model_name: str,
    threshold_strategy: str,
    metrics: dict[str, Any],
    latency_ms_per_sample: float,
    model_size_mb: float,
    results_path: Path = RESULTS_TABLE_PATH,
) -> pd.DataFrame:
    """Upsert a model evaluation row into `reports/results_table.csv`."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    per_class = metrics["per_class"]

    new_row: dict[str, Any] = {
        "model_name": model_name,
        "threshold_strategy": threshold_strategy,
        "macro_f1": round(metrics["macro_f1"], 4),
        "micro_f1": round(metrics["micro_f1"], 4),
        "macro_roc_auc": round(metrics["macro_roc_auc"], 4),
        "toxic_f1": round(per_class["toxic"]["f1"], 4),
        "severe_toxic_f1": round(per_class["severe_toxic"]["f1"], 4),
        "obscene_f1": round(per_class["obscene"]["f1"], 4),
        "threat_f1": round(per_class["threat"]["f1"], 4),
        "insult_f1": round(per_class["insult"]["f1"], 4),
        "identity_hate_f1": round(per_class["identity_hate"]["f1"], 4),
        "latency_ms_per_sample": round(latency_ms_per_sample, 4),
        "model_size_mb": round(model_size_mb, 2),
        "n_test_samples": int(metrics["n_samples"]),
    }

    if results_path.exists() and results_path.stat().st_size > 0:
        existing_df = pd.read_csv(results_path)
        if not existing_df.empty:
            mask = ~(
                (existing_df["model_name"] == model_name)
                & (existing_df["threshold_strategy"] == threshold_strategy)
            )
            filtered_df = existing_df.loc[mask]
            if not filtered_df.empty:
                updated_df = pd.concat(
                    [filtered_df, pd.DataFrame([new_row])],
                    ignore_index=True,
                )
            else:
                updated_df = pd.DataFrame([new_row])
        else:
            updated_df = pd.DataFrame([new_row])
    else:
        updated_df = pd.DataFrame([new_row])

    updated_df = updated_df[RESULTS_COLUMNS]
    updated_df.to_csv(results_path, index=False)
    return updated_df


def evaluate_deduplicated_test(
    train_texts: pd.Series,
    test_texts: pd.Series,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    thresholds: Optional[Union[float, dict[str, float], Sequence[float]]] = None,
    labels: Sequence[str] = LABELS,
) -> pd.DataFrame:
    """Compare Test metrics with and without near-duplicates overlapping Train.

    Directly implements EDA §7 decision #13 (0.74% of Test comments share a
    normalized form with Train) to verify that reported Test scores are not
    inflated by minor cross-split duplication.
    """
    norm_train = normalize_for_dedup(train_texts)
    norm_test = normalize_for_dedup(test_texts)
    train_set = set(norm_train[norm_train != ""])
    leak_mask = (norm_test.isin(train_set) & (norm_test != "")).to_numpy()
    keep_mask = ~leak_mask

    full_metrics = compute_multilabel_metrics(
        y_true=y_test,
        y_probs=test_probs,
        thresholds=thresholds,
        labels=labels,
    )
    dedup_metrics = compute_multilabel_metrics(
        y_true=y_test[keep_mask],
        y_probs=test_probs[keep_mask],
        thresholds=thresholds,
        labels=labels,
    )

    rows = [
        {
            "test_subset": "Full locked Test",
            "n_samples": full_metrics["n_samples"],
            "macro_f1": round(full_metrics["macro_f1"], 4),
            "micro_f1": round(full_metrics["micro_f1"], 4),
            "macro_roc_auc": round(full_metrics["macro_roc_auc"], 4),
        },
        {
            "test_subset": "Deduplicated Test (no Train overlap)",
            "n_samples": dedup_metrics["n_samples"],
            "macro_f1": round(dedup_metrics["macro_f1"], 4),
            "micro_f1": round(dedup_metrics["micro_f1"], 4),
            "macro_roc_auc": round(dedup_metrics["macro_roc_auc"], 4),
        },
        {
            "test_subset": "Delta (Dedup - Full)",
            "n_samples": -int(leak_mask.sum()),
            "macro_f1": round(dedup_metrics["macro_f1"] - full_metrics["macro_f1"], 4),
            "micro_f1": round(dedup_metrics["micro_f1"] - full_metrics["micro_f1"], 4),
            "macro_roc_auc": round(
                dedup_metrics["macro_roc_auc"] - full_metrics["macro_roc_auc"], 4
            ),
        },
    ]
    return pd.DataFrame(rows)


def _infer_failure_mode_tag(
    text: str,
    error_type: str,
    audited_label: str,
    active_true: Sequence[str],
) -> str:
    """Assign lightweight diagnostic tags (including hierarchy/annotation noise)."""
    tags: list[str] = []
    words = text.split()

    # EDA §5 & §7 #13: check for umbrella-label hierarchy inconsistencies
    if audited_label == "toxic" and error_type == "FP" and len(active_true) > 0:
        tags.append("possible_hierarchy_label_noise")
    if len(words) <= 6:
        tags.append("short_context")
    if _IDENTITY_CUE_RE.search(text):
        tags.append("identity_term_mention")
    if _PROFANITY_CUE_RE.search(text):
        tags.append("non_toxic_profanity" if error_type == "FP" else "explicit_profanity")
    if len(text) >= 10 and sum(c.isupper() for c in text) / max(1, len(text)) > 0.4:
        tags.append("all_caps_emphasis")
    if not tags:
        tags.append("sarcasm_or_subtle_context")
    return ", ".join(tags)


def extract_error_cases(
    texts: Sequence[str],
    y_true: np.ndarray,
    y_probs: np.ndarray,
    label: str = "toxic",
    thresholds: Optional[Union[float, dict[str, float], Sequence[float]]] = None,
    top_k: int = 10,
    labels: Sequence[str] = LABELS,
) -> dict[str, pd.DataFrame]:
    """Extract highest-confidence False Positives and False Negatives for a label."""
    if label not in labels:
        raise ValueError(f"Unknown label {label!r}. Expected one of {list(labels)}.")

    label_idx = list(labels).index(label)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_probs_arr = np.asarray(y_probs, dtype=np.float64)
    y_pred_arr = apply_thresholds(y_probs_arr, thresholds=thresholds, labels=labels)

    col_true = y_true_arr[:, label_idx]
    col_pred = y_pred_arr[:, label_idx]
    col_prob = y_probs_arr[:, label_idx]

    fp_indices = np.where((col_true == 0) & (col_pred == 1))[0]
    fn_indices = np.where((col_true == 1) & (col_pred == 0))[0]

    fp_sorted = fp_indices[np.argsort(-col_prob[fp_indices])][:top_k]
    fn_sorted = fn_indices[np.argsort(col_prob[fn_indices])][:top_k]

    def _build_df(indices: np.ndarray, err_type: str) -> pd.DataFrame:
        rows = []
        for idx in indices:
            raw_text = str(texts[idx])
            active_true = [lbl for j, lbl in enumerate(labels) if y_true_arr[idx, j] == 1]
            rows.append(
                {
                    "sample_index": int(idx),
                    "error_type": err_type,
                    "audited_label": label,
                    "pred_prob": round(float(col_prob[idx]), 4),
                    "true_labels": ", ".join(active_true) if active_true else "clean",
                    "suggested_failure_mode": _infer_failure_mode_tag(
                        raw_text, err_type, label, active_true
                    ),
                    "comment_text": raw_text[:280].replace("\n", " "),
                }
            )
        return pd.DataFrame(rows)

    return {
        "false_positives": _build_df(fp_sorted, "FP"),
        "false_negatives": _build_df(fn_sorted, "FN"),
    }


def evaluate_identity_bias(
    texts: Sequence[str],
    y_true: np.ndarray,
    y_probs: np.ndarray,
    thresholds: Optional[Union[float, dict[str, float], Sequence[float]]] = None,
    identity_terms: Optional[Sequence[str]] = None,
    target_label: str = "toxic",
    labels: Sequence[str] = LABELS,
) -> pd.DataFrame:
    """Audit false-positive rate disparities on benign comments mentioning identity terms.

    Directly implements EDA §7 decision #12 (e.g., `gay` appears in ~20% of
    `identity_hate` comments and drives elevated benign FPR).
    """
    terms = list(identity_terms or DEFAULT_IDENTITY_TERMS)
    label_idx = list(labels).index(target_label)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_probs_arr = np.asarray(y_probs, dtype=np.float64)
    y_pred_arr = apply_thresholds(y_probs_arr, thresholds=thresholds, labels=labels)

    benign_mask = y_true_arr[:, label_idx] == 0
    overall_benign_fpr = (
        float(y_pred_arr[benign_mask, label_idx].mean()) if benign_mask.any() else 0.0
    )
    overall_benign_prob = (
        float(y_probs_arr[benign_mask, label_idx].mean()) if benign_mask.any() else 0.0
    )

    records: list[dict[str, Any]] = [
        {
            "subgroup": "ALL_BENIGN (baseline)",
            "n_total": int(len(texts)),
            "n_benign": int(benign_mask.sum()),
            "benign_fpr": round(overall_benign_fpr, 4),
            "benign_mean_prob": round(overall_benign_prob, 4),
            "fpr_gap_vs_baseline": 0.0,
        }
    ]

    lowered_texts = [str(t).lower() for t in texts]
    for term in terms:
        pattern = re.compile(rf"\b{re.escape(term.lower())}s?\b")
        term_mask = np.array([bool(pattern.search(t)) for t in lowered_texts], dtype=bool)
        term_benign_mask = term_mask & benign_mask
        n_term_benign = int(term_benign_mask.sum())

        if n_term_benign == 0:
            continue

        fpr = float(y_pred_arr[term_benign_mask, label_idx].mean())
        mean_prob = float(y_probs_arr[term_benign_mask, label_idx].mean())
        records.append(
            {
                "subgroup": term,
                "n_total": int(term_mask.sum()),
                "n_benign": n_term_benign,
                "benign_fpr": round(fpr, 4),
                "benign_mean_prob": round(mean_prob, 4),
                "fpr_gap_vs_baseline": round(fpr - overall_benign_fpr, 4),
            }
        )

    return pd.DataFrame(records).sort_values(
        by="benign_fpr", ascending=False
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Visualization Utilities (Pure Matplotlib, harmonized with 01_eda.ipynb)
# ---------------------------------------------------------------------------
def _style_axis(ax: plt.Axes) -> None:
    """Apply the clean minimal axis style used across project figures."""
    ax.grid(color=GRID_GRAY, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _finalize_figure(fig: plt.Figure, save_path: Optional[Path]) -> plt.Figure:
    """Apply tight layout, save to disk if requested, and return figure."""
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_threshold_curves(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    tuned_thresholds: dict[str, float],
    model_name: str,
    labels: Sequence[str] = LABELS,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot Validation F1-score vs probability threshold for each toxicity label."""
    y_val_arr = np.asarray(y_val, dtype=int)
    probs_arr = np.asarray(val_probs, dtype=np.float64)
    grid = np.linspace(0.10, 0.95, 86)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for idx, label in enumerate(labels):
        color = LABEL_COLORS[idx % len(LABEL_COLORS)]
        col_true = y_val_arr[:, idx]
        col_prob = probs_arr[:, idx]
        f1s = [f1_score(col_true, (col_prob >= t).astype(int), zero_division=0) for t in grid]
        best_thr = tuned_thresholds[label]
        best_f1 = f1_score(col_true, (col_prob >= best_thr).astype(int), zero_division=0)
        ax.plot(grid, f1s, lw=2, color=color, label=f"{label} (thr={best_thr:.2f}, F1={best_f1:.3f})")
        ax.scatter([best_thr], [best_f1], color=color, s=36, zorder=5)

    ax.axvline(DEFAULT_THRESHOLD, color=DARK_INK, linestyle="--", linewidth=1, label="Default threshold (0.50)")
    ax.set_xlim(0.10, 0.95)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Decision threshold on predicted probability", color=MUTED_GRAY)
    ax.set_ylabel("Validation F1-score", color=MUTED_GRAY)
    ax.set_title(
        f"Validation F1 peaks above 0.50 due to balanced class weights — {model_name}",
        loc="left",
        fontsize=11,
        color=DARK_INK,
    )
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    _style_axis(ax)
    return _finalize_figure(fig, save_path)


def plot_roc_curves(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    model_name: str,
    labels: Sequence[str] = LABELS,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot overlaid ROC curves for all 6 toxicity labels."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_probs_arr = np.asarray(y_probs, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    aucs: list[float] = []
    for idx, label in enumerate(labels):
        col_true = y_true_arr[:, idx]
        col_prob = y_probs_arr[:, idx]
        if len(np.unique(col_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(col_true, col_prob)
        roc_val = auc(fpr, tpr)
        aucs.append(roc_val)
        ax.plot(
            fpr,
            tpr,
            lw=2,
            color=LABEL_COLORS[idx % len(LABEL_COLORS)],
            label=f"{label} (AUC = {roc_val:.4f})",
        )

    ax.plot([0, 1], [0, 1], color=MUTED_GRAY, linestyle="--", lw=1, label="Random (AUC = 0.50)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", color=MUTED_GRAY)
    ax.set_ylabel("True Positive Rate", color=MUTED_GRAY)
    macro_auc = float(np.mean(aucs)) if aucs else float("nan")
    ax.set_title(
        f"Per-label Test ROC curves — {model_name} (Macro AUC = {macro_auc:.4f})",
        loc="left",
        fontsize=11,
        color=DARK_INK,
    )
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    _style_axis(ax)
    return _finalize_figure(fig, save_path)


def plot_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    labels: Sequence[str] = LABELS,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot a 2x3 grid of binary confusion matrices (one per toxicity label)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    axes_flat = axes.ravel()

    for idx, label in enumerate(labels):
        ax = axes_flat[idx]
        cm = confusion_matrix(y_true_arr[:, idx], y_pred_arr[:, idx], labels=[0, 1])
        ax.imshow(cm, cmap="Blues", aspect="auto")
        vmax = cm.max() if cm.size else 1
        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                text_color = "white" if val > vmax * 0.5 else DARK_INK
                ax.text(
                    c,
                    r,
                    f"{val:,}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color=text_color,
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=9)
        ax.set_yticklabels(["True 0", "True 1"], fontsize=9)
        ax.set_title(label, fontsize=10.5, fontweight="bold", color=DARK_INK)

    fig.suptitle(
        f"Per-label Test confusion matrices — {model_name}",
        fontsize=12,
        fontweight="bold",
        color=DARK_INK,
        y=1.01,
    )
    return _finalize_figure(fig, save_path)


def plot_model_comparison(
    results_df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot grouped per-label Test F1 comparison across evaluated models."""
    label_f1_cols = [f"{lbl}_f1" for lbl in LABELS]
    df = results_df.copy()
    model_labels = (df["model_name"] + " (" + df["threshold_strategy"] + ")").tolist()
    n_models = len(model_labels)
    x = np.arange(len(LABELS))
    width = 0.78 / max(n_models, 1)

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for i, (_, row) in enumerate(df.iterrows()):
        offsets = x - 0.39 + (i + 0.5) * width
        vals = [float(row[col]) for col in label_f1_cols]
        ax.bar(
            offsets,
            vals,
            width=width * 0.92,
            color=LABEL_COLORS[i % len(LABEL_COLORS)],
            label=model_labels[i],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Toxicity label", color=MUTED_GRAY)
    ax.set_ylabel("Test F1-score", color=MUTED_GRAY)
    ax.set_title(
        "Per-label Test F1-score comparison across models and threshold strategies",
        loc="left",
        fontsize=11,
        color=DARK_INK,
    )
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    _style_axis(ax)
    return _finalize_figure(fig, save_path)


def default_figure_path(filename: str) -> Path:
    """Build a path inside `reports/figures/` and ensure the directory exists."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR / filename

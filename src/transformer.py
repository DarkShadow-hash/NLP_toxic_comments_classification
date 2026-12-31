"""Pretrained Transformer fine-tuning and inference for multi-label toxicity.

Implements:
    - `ToxicityDataset`: PyTorch Dataset applying minimal Transformer cleaning
      and Hugging Face subword tokenization (`distilroberta-base` / `roberta-base`).
    - `compute_pos_weights`: Optional positive-class weighting for `BCEWithLogitsLoss`.
    - `sample_stratified_subset`: Optional stratified training subsampling for
      constrained free-GPU compute budgets (keeps Val & Test intact).
    - `TransformerToxicityClassifier`: Full PyTorch training loop with AdamW,
      linear warmup scheduler, mixed precision (AMP), best-checkpoint saving,
      validation threshold tuning, and clean disk serialization.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, Union

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _venv_bin = Path(sys.executable).resolve().parent
    if _venv_bin.is_dir():
        os.add_dll_directory(str(_venv_bin))

import numpy as np
import pandas as pd
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.config import (
    DEFAULT_THRESHOLD,
    LABELS,
    MAX_LEN,
    SEED,
    TEST_DATA_PATH,
    TEXT_COL,
    TRAIN_DATA_PATH,
    TRANSFORMER_BATCH_SIZE,
    TRANSFORMER_EPOCHS,
    TRANSFORMER_EVAL_BATCH_SIZE,
    TRANSFORMER_LR,
    TRANSFORMER_MAX_GRAD_NORM,
    TRANSFORMER_MODEL_DIR,
    TRANSFORMER_MODEL_NAME,
    TRANSFORMER_TRAIN_SUBSET,
    TRANSFORMER_WARMUP_RATIO,
    TRANSFORMER_WEIGHT_DECAY,
    VAL_DATA_PATH,
    ensure_directories,
    get_env_var,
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
    tune_thresholds_per_class,
    update_results_table,
)
from src.preprocessing import preprocess_texts


class ToxicityDataset(Dataset):
    """PyTorch Dataset wrapping minimally cleaned text and 6 binary labels."""

    def __init__(
        self,
        texts: Sequence[Optional[str]],
        tokenizer: Any,
        max_len: int = MAX_LEN,
        labels: Optional[np.ndarray] = None,
    ) -> None:
        self.texts: list[str] = preprocess_texts(texts, mode="transformer")
        self.tokenizer = tokenizer
        self.max_len: int = max_len
        self.labels: Optional[np.ndarray] = (
            np.asarray(labels, dtype=np.float32) if labels is not None else None
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding=False,
        )
        item: dict[str, Any] = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


def _build_dynamic_collate_fn(tokenizer: Any):
    """Create a dynamic-padding collate function for PyTorch DataLoader.

    Pads each mini-batch only to the longest sequence in that batch (up to
    `MAX_LEN`), avoiding wasted attention computation on padding tokens.
    """

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        features = [
            {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]}
            for x in batch
        ]
        padded = tokenizer.pad(features, padding=True, return_tensors="pt")
        if "labels" in batch[0]:
            padded["labels"] = torch.tensor(
                np.asarray([x["labels"] for x in batch], dtype=np.float32),
                dtype=torch.float32,
            )
        return padded

    return _collate


def compute_pos_weights(
    y_train: np.ndarray,
    max_weight: float = 20.0,
) -> torch.Tensor:
    """Compute per-class positive weights `(n_neg / n_pos)` for `BCEWithLogitsLoss`.

    Clamping to `max_weight` prevents extreme gradient spikes on ultra-rare
    labels such as `threat` (~0.3% prevalence).

    Args:
        y_train: Binary training label matrix `(n_samples, n_labels)`.
        max_weight: Upper bound for any class's positive weight.

    Returns:
        Float32 tensor of shape `(n_labels,)`.
    """
    y_arr = np.asarray(y_train, dtype=np.float64)
    n_samples = len(y_arr)
    pos_counts = np.maximum(y_arr.sum(axis=0), 1.0)
    neg_counts = np.maximum(n_samples - pos_counts, 1.0)
    weights = np.clip(neg_counts / pos_counts, 1.0, max_weight)
    return torch.tensor(weights, dtype=torch.float32)


def sample_stratified_subset(
    df: pd.DataFrame,
    max_samples: int,
    labels: Sequence[str] = LABELS,
    seed: int = SEED,
) -> pd.DataFrame:
    """Draw a reproducible multi-label stratified training subset for GPU budgets.

    Args:
        df: Full training DataFrame.
        max_samples: Desired subset size (if >= len(df), returns `df` unchanged).
        labels: Ordered label columns used for stratification.
        seed: Global random seed.

    Returns:
        Stratified subset DataFrame with reset index.
    """
    if max_samples >= len(df):
        return df.reset_index(drop=True)

    train_frac = max_samples / len(df)
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        train_size=train_frac,
        test_size=1.0 - train_frac,
        random_state=seed,
    )
    indices = np.arange(len(df))
    sub_idx, _ = next(splitter.split(indices, df[list(labels)].values))
    return df.iloc[sub_idx].reset_index(drop=True)


class TransformerToxicityClassifier:
    """Hugging Face + PyTorch multi-label toxicity classifier (`BCEWithLogitsLoss`)."""

    def __init__(
        self,
        model_name: str = TRANSFORMER_MODEL_NAME,
        max_len: int = MAX_LEN,
        labels: Sequence[str] = LABELS,
        device: Optional[str] = None,
        seed: int = SEED,
    ) -> None:
        self.model_name: str = model_name
        self.max_len: int = max_len
        self.labels: list[str] = list(labels)
        self.seed: int = seed
        self.device: torch.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.thresholds: dict[str, float] = {
            lbl: DEFAULT_THRESHOLD for lbl in self.labels
        }

        set_seed(seed)
        hf_token = get_env_var("HF_TOKEN")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(self.labels),
            problem_type="multi_label_classification",
            token=hf_token,
        )
        self.model.to(self.device)

    def _build_optimizer(
        self,
        lr: float,
        weight_decay: float,
    ) -> torch.optim.AdamW:
        """Create AdamW optimizer excluding bias and LayerNorm weights from decay."""
        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
        param_groups = [
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        return torch.optim.AdamW(param_groups, lr=lr)

    def fit(
        self,
        train_texts: Sequence[Optional[str]],
        y_train: np.ndarray,
        val_texts: Sequence[Optional[str]],
        y_val: np.ndarray,
        epochs: int = TRANSFORMER_EPOCHS,
        batch_size: int = TRANSFORMER_BATCH_SIZE,
        eval_batch_size: int = TRANSFORMER_EVAL_BATCH_SIZE,
        lr: float = TRANSFORMER_LR,
        weight_decay: float = TRANSFORMER_WEIGHT_DECAY,
        warmup_ratio: float = TRANSFORMER_WARMUP_RATIO,
        max_grad_norm: float = TRANSFORMER_MAX_GRAD_NORM,
        use_pos_weight: bool = False,
        max_pos_weight: float = 20.0,
        save_best_dir: Optional[Path] = TRANSFORMER_MODEL_DIR,
    ) -> list[dict[str, float]]:
        """Fine-tune the Transformer with `BCEWithLogitsLoss` and best-epoch checkpointing.

        Args:
            train_texts: Raw training comment texts.
            y_train: Binary training label matrix `(n_train, 6)`.
            val_texts: Raw validation comment texts.
            y_val: Binary validation label matrix `(n_val, 6)`.
            epochs: Number of fine-tuning epochs.
            batch_size: Training mini-batch size.
            eval_batch_size: Evaluation mini-batch size.
            lr: Peak learning rate for AdamW.
            weight_decay: L2 weight decay applied to non-bias parameters.
            warmup_ratio: Fraction of total training steps used for linear warmup.
            max_grad_norm: Gradient clipping L2 norm ceiling.
            use_pos_weight: Whether to weight positive examples in `BCEWithLogitsLoss`.
            max_pos_weight: Clamp value for `pos_weight` when `use_pos_weight=True`.
            save_best_dir: Directory where the best validation checkpoint is saved.

        Returns:
            List of per-epoch training and validation metric dictionaries.
        """
        set_seed(self.seed)
        self.thresholds = {lbl: DEFAULT_THRESHOLD for lbl in self.labels}
        self._best_val_probs = None

        train_dataset = ToxicityDataset(
            texts=train_texts,
            tokenizer=self.tokenizer,
            max_len=self.max_len,
            labels=y_train,
        )
        train_generator = torch.Generator()
        train_generator.manual_seed(self.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=train_generator,
            collate_fn=_build_dynamic_collate_fn(self.tokenizer),
            pin_memory=(self.device.type == "cuda"),
        )

        pos_weight_tensor = (
            compute_pos_weights(y_train, max_weight=max_pos_weight).to(self.device)
            if use_pos_weight
            else None
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

        optimizer = self._build_optimizer(lr=lr, weight_decay=weight_decay)
        total_steps = max(1, len(train_loader) * epochs)
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        use_amp = self.device.type == "cuda"
        amp_device = "cuda" if use_amp else "cpu"
        scaler = torch.amp.GradScaler(amp_device, enabled=use_amp)

        history: list[dict[str, float]] = []
        best_val_score = -1.0
        best_state = None

        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss = 0.0

            progress = tqdm(
                train_loader,
                desc=f"Epoch {epoch}/{epochs}",
                leave=False,
            )
            n_steps = len(train_loader)
            for step, batch in enumerate(progress, start=1):
                optimizer.zero_grad(set_to_none=True)
                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
                targets = batch["labels"].to(self.device, non_blocking=True)

                with torch.amp.autocast(amp_device, enabled=use_amp):
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(outputs.logits, targets)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                running_loss += float(loss.item())
                progress.set_postfix(loss=f"{loss.item():.4f}")
                if step % 50 == 0 or step == n_steps:
                    print(
                        f"[transformer] Epoch {epoch}/{epochs} | "
                        f"step {step}/{n_steps} | loss={loss.item():.4f}",
                        flush=True,
                    )

            avg_train_loss = running_loss / max(1, len(train_loader))

            # Evaluate on Validation split
            val_probs = self.predict_proba(val_texts, batch_size=eval_batch_size)
            val_metrics = compute_multilabel_metrics(
                y_true=y_val,
                y_probs=val_probs,
                thresholds=DEFAULT_THRESHOLD,
                labels=self.labels,
            )
            val_auc = val_metrics["macro_roc_auc"]
            val_f1 = val_metrics["macro_f1"]

            epoch_summary = {
                "epoch": float(epoch),
                "train_loss": round(avg_train_loss, 5),
                "val_macro_f1": round(val_f1, 4),
                "val_micro_f1": round(val_metrics["micro_f1"], 4),
                "val_macro_roc_auc": round(val_auc, 4) if not np.isnan(val_auc) else float("nan"),
            }
            history.append(epoch_summary)
            print(
                f"[transformer] Epoch {epoch}/{epochs} | "
                f"train_loss={avg_train_loss:.4f} | "
                f"val_macro_f1={val_f1:.4f} | "
                f"val_macro_roc_auc={val_auc:.4f}"
            )

            # Use Macro ROC-AUC (threshold-independent) when defined, else Macro-F1
            selection_metric = val_auc if not np.isnan(val_auc) else val_f1
            if selection_metric > best_val_score:
                best_val_score = selection_metric
                self._best_val_probs = val_probs
                self._best_val_count = len(val_texts)
                if save_best_dir is not None:
                    self.save(save_best_dir)
                else:
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        # Reload best checkpoint weights before returning
        if save_best_dir is not None and (Path(save_best_dir) / "config.json").exists():
            best_loaded = AutoModelForSequenceClassification.from_pretrained(save_best_dir)
            self.model = best_loaded.to(self.device)
        elif best_state is not None:
            self.model.load_state_dict(best_state)

        return history

    @torch.no_grad()
    def predict_proba(
        self,
        texts: Sequence[Optional[str]],
        batch_size: int = TRANSFORMER_EVAL_BATCH_SIZE,
    ) -> np.ndarray:
        """Run length-sorted dynamic-padded batched inference with sigmoid.

        Sorting by character length before batching groups short comments together
        so dynamic padding avoids padding short sequences up to `MAX_LEN`;
        outputs are restored to the exact original input order.

        Args:
            texts: Raw comment texts.
            batch_size: Inference batch size.

        Returns:
            Float NumPy array of shape `(n_samples, 6)` with probabilities in `[0, 1]`.
        """
        self.model.eval()
        n_samples = len(texts)
        if n_samples == 0:
            return np.empty((0, len(self.labels)), dtype=np.float64)

        order = np.argsort([len(str(t)) if t is not None else 0 for t in texts])
        sorted_texts = [texts[int(i)] for i in order]

        dataset = ToxicityDataset(
            texts=sorted_texts,
            tokenizer=self.tokenizer,
            max_len=self.max_len,
            labels=None,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=_build_dynamic_collate_fn(self.tokenizer),
            pin_memory=(self.device.type == "cuda"),
        )

        use_amp = self.device.type == "cuda"
        amp_device = "cuda" if use_amp else "cpu"
        all_probs: list[np.ndarray] = []
        n_batches = len(loader)

        for batch_idx, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
            with torch.amp.autocast(amp_device, enabled=use_amp):
                logits = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits
            probs = torch.sigmoid(logits.float()).cpu().numpy()
            all_probs.append(probs)
            if n_samples >= 5000 and (batch_idx % 100 == 0 or batch_idx == n_batches):
                print(
                    f"[transformer] Inference {batch_idx}/{n_batches} batches "
                    f"({min(batch_idx * batch_size, n_samples):,}/{n_samples:,} rows)",
                    flush=True,
                )

        sorted_probs = np.vstack(all_probs).astype(np.float64)
        restored = np.empty_like(sorted_probs)
        restored[order] = sorted_probs
        return restored

    def predict(
        self,
        texts: Sequence[Optional[str]],
        thresholds: Optional[Union[float, dict[str, float], Sequence[float]]] = None,
        batch_size: int = TRANSFORMER_EVAL_BATCH_SIZE,
    ) -> np.ndarray:
        """Predict binary multi-label outputs using stored or provided thresholds."""
        probs = self.predict_proba(texts, batch_size=batch_size)
        active_thresholds = self.thresholds if thresholds is None else thresholds
        return apply_thresholds(probs, thresholds=active_thresholds, labels=self.labels)

    def tune_thresholds(
        self,
        val_texts: Sequence[Optional[str]],
        y_val: np.ndarray,
        batch_size: int = TRANSFORMER_EVAL_BATCH_SIZE,
        min_thr: float = 0.10,
        max_thr: float = 0.95,
        num_steps: int = 86,
        val_probs: Optional[np.ndarray] = None,
    ) -> dict[str, float]:
        """Tune per-class decision thresholds on Validation probabilities to maximize F1."""
        if val_probs is None:
            val_probs = self.predict_proba(val_texts, batch_size=batch_size)
        self.thresholds = tune_thresholds_per_class(
            y_true=y_val,
            y_probs=val_probs,
            labels=self.labels,
            min_thr=min_thr,
            max_thr=max_thr,
            num_steps=num_steps,
        )
        return self.thresholds

    def save(self, output_dir: Path = TRANSFORMER_MODEL_DIR) -> Path:
        """Save model weights, tokenizer, and threshold metadata to disk."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        metadata = {
            "model_name": self.model_name,
            "max_len": self.max_len,
            "labels": self.labels,
            "seed": self.seed,
            "thresholds": self.thresholds,
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return output_dir

    @classmethod
    def load(
        cls,
        model_dir: Path = TRANSFORMER_MODEL_DIR,
        device: Optional[str] = None,
    ) -> "TransformerToxicityClassifier":
        """Load a fine-tuned `TransformerToxicityClassifier` checkpoint from disk."""
        model_dir = Path(model_dir)
        metadata_path = model_dir / "metadata.json"
        if not metadata_path.exists() or not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"Fine-tuned Transformer checkpoint not found in {model_dir}. "
                "Train the model first via `python -m src.transformer`."
            )

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        instance = cls.__new__(cls)
        instance.model_name = metadata.get("model_name", TRANSFORMER_MODEL_NAME)
        instance.max_len = int(metadata.get("max_len", MAX_LEN))
        instance.labels = list(metadata.get("labels", LABELS))
        instance.seed = int(metadata.get("seed", SEED))
        instance.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        instance.thresholds = {
            k: float(v) for k, v in metadata.get("thresholds", {}).items()
        } or {lbl: DEFAULT_THRESHOLD for lbl in instance.labels}

        instance.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        instance.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        instance.model.to(instance.device)
        instance.model.eval()
        return instance


def run_transformer_training(
    train_path: Path = TRAIN_DATA_PATH,
    val_path: Path = VAL_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
    output_dir: Path = TRANSFORMER_MODEL_DIR,
    model_name: str = TRANSFORMER_MODEL_NAME,
    max_len: int = MAX_LEN,
    epochs: int = TRANSFORMER_EPOCHS,
    batch_size: int = TRANSFORMER_BATCH_SIZE,
    eval_batch_size: int = TRANSFORMER_EVAL_BATCH_SIZE,
    lr: float = TRANSFORMER_LR,
    use_pos_weight: bool = True,
    max_train_samples: Optional[int] = TRANSFORMER_TRAIN_SUBSET,
) -> dict[str, Any]:
    """End-to-end fine-tuning, validation threshold tuning, and locked test evaluation."""
    set_seed(SEED)
    ensure_directories()

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    if max_train_samples is not None and max_train_samples < len(train_df):
        print(
            f"[transformer] Subsampling training split to {max_train_samples:,} "
            f"stratified rows (full Val={len(val_df):,} & Test={len(test_df):,} kept intact)."
        )
        train_df = sample_stratified_subset(train_df, max_samples=max_train_samples, seed=SEED)

    classifier = TransformerToxicityClassifier(
        model_name=model_name,
        max_len=max_len,
        seed=SEED,
    )
    print(f"[transformer] Fine-tuning {model_name} on device={classifier.device}...")

    history = classifier.fit(
        train_texts=train_df[TEXT_COL].tolist(),
        y_train=train_df[LABELS].values,
        val_texts=val_df[TEXT_COL].tolist(),
        y_val=val_df[LABELS].values,
        epochs=epochs,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        lr=lr,
        use_pos_weight=use_pos_weight,
        max_pos_weight=10.0,
        save_best_dir=output_dir,
    )

    print("[transformer] Tuning per-class thresholds on Validation split...")
    tuned_thresholds = classifier.tune_thresholds(
        val_texts=val_df[TEXT_COL].tolist(),
        y_val=val_df[LABELS].values,
        batch_size=eval_batch_size,
    )
    print(f"[transformer] Tuned thresholds: {tuned_thresholds}")

    # Persist tuned thresholds into metadata.json
    classifier.save(output_dir)
    model_size_mb = get_directory_size_mb(output_dir)

    test_texts = test_df[TEXT_COL].tolist()
    y_test = test_df[LABELS].values
    test_probs = classifier.predict_proba(test_texts, batch_size=eval_batch_size)

    latency_ms = measure_inference_latency(
        lambda batch: classifier.predict_proba(batch, batch_size=eval_batch_size),
        test_texts[: min(256, len(test_texts))],
        warmup_runs=1,
        n_runs=2,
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

    display_name = f"Transformer ({model_name})"
    update_results_table(
        model_name=display_name,
        threshold_strategy="default_0.50",
        metrics=metrics_default,
        latency_ms_per_sample=latency_ms,
        model_size_mb=model_size_mb,
    )
    update_results_table(
        model_name=display_name,
        threshold_strategy="val_tuned",
        metrics=metrics_tuned,
        latency_ms_per_sample=latency_ms,
        model_size_mb=model_size_mb,
    )

    plot_roc_curves(
        y_true=y_test,
        y_probs=test_probs,
        model_name=display_name,
        save_path=default_figure_path("transformer_roc_curves.png"),
    )
    plot_confusion_matrices(
        y_true=y_test,
        y_pred=apply_thresholds(test_probs, thresholds=tuned_thresholds),
        model_name=f"{display_name}, Tuned",
        save_path=default_figure_path("transformer_confusion_matrices.png"),
    )

    print(
        f"[transformer] Test Macro-F1 (default 0.50): {metrics_default['macro_f1']:.4f} | "
        f"Test Macro-F1 (tuned): {metrics_tuned['macro_f1']:.4f} | "
        f"Macro ROC-AUC: {metrics_tuned['macro_roc_auc']:.4f} | "
        f"Latency: {latency_ms:.3f} ms/sample | Size: {model_size_mb:.2f} MB"
    )
    return {
        "model": classifier,
        "history": history,
        "metrics_default": metrics_default,
        "metrics_tuned": metrics_tuned,
        "latency_ms": latency_ms,
        "model_size_mb": model_size_mb,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Transformer fine-tuning."""
    parser = argparse.ArgumentParser(
        description="Fine-tune a pretrained Transformer for multi-label toxicity classification."
    )
    parser.add_argument("--train-path", type=Path, default=TRAIN_DATA_PATH)
    parser.add_argument("--val-path", type=Path, default=VAL_DATA_PATH)
    parser.add_argument("--test-path", type=Path, default=TEST_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=TRANSFORMER_MODEL_DIR)
    parser.add_argument("--model-name", type=str, default=TRANSFORMER_MODEL_NAME)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--epochs", type=int, default=TRANSFORMER_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=TRANSFORMER_BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=TRANSFORMER_EVAL_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=TRANSFORMER_LR)
    parser.add_argument(
        "--use-pos-weight",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply positive class weighting inside BCEWithLogitsLoss.",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=TRANSFORMER_TRAIN_SUBSET,
        help="Optional stratified training subset size for free GPU compute limits.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_transformer_training(
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        output_dir=args.output_dir,
        model_name=args.model_name,
        max_len=args.max_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        use_pos_weight=args.use_pos_weight,
        max_train_samples=args.max_train_samples,
    )

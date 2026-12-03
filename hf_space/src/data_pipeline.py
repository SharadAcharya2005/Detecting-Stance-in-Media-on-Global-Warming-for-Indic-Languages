"""Shared data loading, label resolution, and evaluation utilities for the 3-layer pipeline."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

LABEL_NAMES = {0: "Against", 1: "Favour", 2: "Neutral"}
WORKER_TO_ID = {"disagrees": 0, "agrees": 1, "neutral": 2}
WORKER_COLS = [f"worker_{i}" for i in range(8)]
DEFAULT_DATASET_PATH = Path("NewDatasetCombined/combined_hindi_bengali.csv")


def normalize_text(text: Any) -> str:
    """Apply Unicode NFC normalization and collapse whitespace."""
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def _resolve_row_target(row: pd.Series) -> tuple[int, float, float, float]:
    """Return (hard_label, p_against, p_favour, p_neutral) for a dataset row."""
    if pd.notna(row["label_id"]):
        lbl = int(row["label_id"])
        probs = [0.0, 0.0, 0.0]
        probs[lbl] = 1.0
        return lbl, probs[0], probs[1], probs[2]

    counts = {0: 0, 1: 0, 2: 0}
    for col in WORKER_COLS:
        val = row.get(col)
        if pd.notna(val):
            mapped = WORKER_TO_ID.get(str(val).strip().lower())
            if mapped is not None:
                counts[mapped] += 1

    total = sum(counts.values())
    if total == 0:
        return 2, 0.0, 0.0, 1.0

    # Break ties deterministically toward Neutral (2), then Against (0), then Favour (1).
    hard_label = max(counts, key=lambda k: (counts[k], 1 if k == 2 else 0, -k))
    return (
        hard_label,
        counts[0] / total,
        counts[1] / total,
        counts[2] / total,
    )


def load_splits(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    synthetic_weight: float = 0.45,
    dedup_train: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load combined_hindi_bengali.csv, resolve labels/weights, and return train/val/test DataFrames."""
    df = pd.read_csv(dataset_path)
    df["text_norm"] = df["sentence"].map(normalize_text)

    resolved = df.apply(_resolve_row_target, axis=1, result_type="expand")
    resolved.columns = ["target_label", "prob_against", "prob_favour", "prob_neutral"]
    df = pd.concat([df, resolved], axis=1)
    df["target_label"] = df["target_label"].astype(int)

    df["is_synthetic"] = df["source_type"].eq("synthetic")
    df["sample_weight"] = np.where(df["is_synthetic"], synthetic_weight, 1.0)

    train_df = df[df["split"] == "train"].copy()
    if dedup_train:
        # Prefer keeping non-synthetic rows when exact (language, text_norm) duplicates exist in train.
        train_df = (
            train_df.sort_values(by=["is_synthetic", "record_id"], ascending=[True, True])
            .drop_duplicates(subset=["language", "text_norm"], keep="first")
            .sort_values(by="record_id")
            .reset_index(drop=True)
        )
    else:
        train_df = train_df.reset_index(drop=True)

    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    return {"train": train_df, "val": val_df, "test": test_df}


def evaluate_predictions(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    split_name: str = "val",
) -> dict[str, Any]:
    """Compute overall, non-synthetic, and per-language metrics."""
    y_true = df["target_label"].to_numpy()
    metrics: dict[str, Any] = {
        "split": split_name,
        "n_samples": int(len(df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    non_syn_mask = (~df["is_synthetic"]).to_numpy()
    if non_syn_mask.any():
        metrics["non_synthetic_macro_f1"] = float(
            f1_score(y_true[non_syn_mask], y_pred[non_syn_mask], average="macro", zero_division=0)
        )
        metrics["non_synthetic_accuracy"] = float(
            accuracy_score(y_true[non_syn_mask], y_pred[non_syn_mask])
        )

    for lang in ("Hindi", "Bengali"):
        lang_mask = (df["language"] == lang).to_numpy()
        if lang_mask.any():
            metrics[f"{lang.lower()}_macro_f1"] = float(
                f1_score(y_true[lang_mask], y_pred[lang_mask], average="macro", zero_division=0)
            )
            metrics[f"{lang.lower()}_accuracy"] = float(
                accuracy_score(y_true[lang_mask], y_pred[lang_mask])
            )

    metrics["classification_report"] = classification_report(
        y_true,
        y_pred,
        target_names=[LABEL_NAMES[i] for i in range(3)],
        digits=4,
        zero_division=0,
    )
    return metrics

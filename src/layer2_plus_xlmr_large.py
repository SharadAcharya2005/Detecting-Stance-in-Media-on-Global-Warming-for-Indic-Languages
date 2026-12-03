"""Layer 2+ Upgraded Transformer: XLM-RoBERTa-Large (Bilingual + Hard Negative Weighting)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data_pipeline import load_splits
from src.transformer_utils import TrainConfig, train_sequence_classifier

OUTPUT_DIR = Path("outputs/layer2_plus")
LAYER2_TRAIN_PROBS = Path("outputs/layer2/ensemble_train_probs.npy")
XLMR_LARGE_MODEL = "FacebookAI/xlm-roberta-large"


def compute_hard_negative_weights(
    y_true: np.ndarray,
    layer2_probs: np.ndarray,
    hard_boost: float = 1.75,
    borderline_boost: float = 1.35,
) -> tuple[np.ndarray, dict[str, int]]:
    """Upweight misclassified and borderline training examples from Layer 2."""
    preds = layer2_probs.argmax(axis=1)
    true_probs = layer2_probs[np.arange(len(y_true)), y_true]

    weights = np.ones(len(y_true), dtype=np.float32)
    misclassified = preds != y_true
    borderline = (~misclassified) & (true_probs < 0.65)

    weights[misclassified] = hard_boost
    weights[borderline] = borderline_boost

    stats = {
        "total_train": int(len(y_true)),
        "hard_misclassified": int(misclassified.sum()),
        "borderline": int(borderline.sum()),
    }
    return weights, stats


def main() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits(synthetic_weight=0.45, dedup_train=True)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]

    if not LAYER2_TRAIN_PROBS.exists():
        raise FileNotFoundError(
            f"Expected Layer 2 train probs at {LAYER2_TRAIN_PROBS}. Run layer2_transformers first."
        )

    layer2_train_probs = np.load(LAYER2_TRAIN_PROBS)
    hard_weights, hn_stats = compute_hard_negative_weights(
        train_df["target_label"].to_numpy(),
        layer2_train_probs,
    )
    print(f"Hard-negative mining stats: {hn_stats}")

    res = train_sequence_classifier(
        TrainConfig(
            model_name=XLMR_LARGE_MODEL,
            output_dir=OUTPUT_DIR / "xlmr_large",
            epochs=4,
            batch_size=16,
            grad_accum=1,
            lr=2e-4,
            weight_decay=0.01,
            max_length=160,
            seed=42,
            gradient_checkpointing=False,
            label_smoothing=0.03,
            use_lora=True,
            lora_r=16,
            lora_alpha=32,
            use_8bit_adam=False,
        ),
        train_df,
        val_df,
        test_df,
        extra_train_weights=hard_weights,
    )

    def strip_report(m: dict) -> dict:
        return {k: v for k, v in m.items() if k != "classification_report"}

    summary = {
        "layer": "Layer 2+: Upgraded Transformer",
        "model": "XLM-RoBERTa-Large (Bilingual + Hard Negs)",
        "hard_negative_stats": hn_stats,
        "val": strip_report(res["val_metrics"]),
        "test": strip_report(res["test_metrics"]),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    m = res["test_metrics"]
    print("\n=== Layer 2+ XLM-RoBERTa-Large (Test Split) ===")
    print(
        f"Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
        f"Non-Syn F1={m['non_synthetic_macro_f1']:.4f} | "
        f"HI={m['hindi_macro_f1']:.4f} | BN={m['bengali_macro_f1']:.4f}"
    )
    print(m["classification_report"])
    return summary


if __name__ == "__main__":
    main()

"""Layer 2 Base Transformers: IndicBERTv2, XLM-R-Base, and Soft Ensemble."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data_pipeline import evaluate_predictions, load_splits
from src.transformer_utils import TrainConfig, train_sequence_classifier

OUTPUT_DIR = Path("outputs/layer2")
INDIC_MODEL = "ai4bharat/IndicBERTv2-MLM-only"
XLMR_BASE_MODEL = "FacebookAI/xlm-roberta-base"


def find_best_blend_weight(
    val_df,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
) -> tuple[float, dict]:
    """Search blend weight w in [0, 1] maximizing val non_synthetic_macro_f1."""
    best_w = 0.5
    best_score = -1.0
    best_metrics = None

    for w in np.linspace(0.0, 1.0, 21):
        blended = w * probs_a + (1.0 - w) * probs_b
        metrics = evaluate_predictions(val_df, blended.argmax(axis=1), split_name="val")
        score = metrics["non_synthetic_macro_f1"]
        if score > best_score:
            best_score = score
            best_w = float(round(w, 4))
            best_metrics = metrics

    assert best_metrics is not None
    return best_w, best_metrics


def main() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits(synthetic_weight=0.45, dedup_train=True)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]

    print("=== Training Layer 2 Model 1: IndicBERTv2 ===")
    indic_res = train_sequence_classifier(
        TrainConfig(
            model_name=INDIC_MODEL,
            output_dir=OUTPUT_DIR / "indicbertv2",
            epochs=4,
            batch_size=16,
            grad_accum=1,
            lr=3e-5,
            max_length=160,
            seed=42,
        ),
        train_df,
        val_df,
        test_df,
    )

    print("\n=== Training Layer 2 Model 2: XLM-R-Base ===")
    xlmr_res = train_sequence_classifier(
        TrainConfig(
            model_name=XLMR_BASE_MODEL,
            output_dir=OUTPUT_DIR / "xlmr_base",
            epochs=4,
            batch_size=16,
            grad_accum=1,
            lr=2e-5,
            max_length=160,
            seed=42,
        ),
        train_df,
        val_df,
        test_df,
    )

    best_w, ens_val_metrics = find_best_blend_weight(
        val_df, indic_res["val_probs"], xlmr_res["val_probs"]
    )
    ens_train_probs = best_w * indic_res["train_probs"] + (1.0 - best_w) * xlmr_res["train_probs"]
    ens_val_probs = best_w * indic_res["val_probs"] + (1.0 - best_w) * xlmr_res["val_probs"]
    ens_test_probs = best_w * indic_res["test_probs"] + (1.0 - best_w) * xlmr_res["test_probs"]

    ens_test_metrics = evaluate_predictions(test_df, ens_test_probs.argmax(axis=1), split_name="test")

    np.save(OUTPUT_DIR / "ensemble_train_probs.npy", ens_train_probs)
    np.save(OUTPUT_DIR / "ensemble_val_probs.npy", ens_val_probs)
    np.save(OUTPUT_DIR / "ensemble_test_probs.npy", ens_test_probs)

    def strip_report(m: dict) -> dict:
        return {k: v for k, v in m.items() if k != "classification_report"}

    summary = {
        "layer": "Layer 2: Base Transformers",
        "blend_weight_indicbertv2": best_w,
        "blend_weight_xlmr_base": round(1.0 - best_w, 4),
        "indicbertv2_val": strip_report(indic_res["val_metrics"]),
        "indicbertv2_test": strip_report(indic_res["test_metrics"]),
        "xlmr_base_val": strip_report(xlmr_res["val_metrics"]),
        "xlmr_base_test": strip_report(xlmr_res["test_metrics"]),
        "soft_ensemble_val": strip_report(ens_val_metrics),
        "soft_ensemble_test": strip_report(ens_test_metrics),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Layer 2 Summary (Test Split) ===")
    for name, m in [
        ("IndicBERTv2", indic_res["test_metrics"]),
        ("XLM-R-Base", xlmr_res["test_metrics"]),
        (f"Soft Ensemble (w_indic={best_w:.2f})", ens_test_metrics),
    ]:
        print(
            f"{name:32s} | Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
            f"Non-Syn F1={m['non_synthetic_macro_f1']:.4f} | "
            f"HI={m['hindi_macro_f1']:.4f} | BN={m['bengali_macro_f1']:.4f}"
        )
    print("\nSoft Ensemble Test Classification Report:")
    print(ens_test_metrics["classification_report"])

    return summary


if __name__ == "__main__":
    main()

"""Final Production Model: XLM-R-Large + Soft Ensemble (+ optional QLoRA LLM) with val-tuned tau."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_pipeline import LABEL_NAMES, evaluate_predictions, load_splits

OUTPUT_DIR = Path("outputs/final_production")


def apply_tau_threshold(probs: np.ndarray, tau: float) -> np.ndarray:
    """Predict Neutral (2) if confidence for Against/Favour is below tau, else argmax."""
    preds = probs.argmax(axis=1).copy()
    if tau > 0.0:
        max_non_neutral = np.maximum(probs[:, 0], probs[:, 1])
        low_conf = max_non_neutral < tau
        preds[low_conf] = 2
    return preds


def main() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits(synthetic_weight=0.45, dedup_train=True)
    val_df, test_df = splits["val"], splits["test"]

    l2_val = np.load("outputs/layer2/ensemble_val_probs.npy")
    l2_test = np.load("outputs/layer2/ensemble_test_probs.npy")
    large_val = np.load("outputs/layer2_plus/xlmr_large/val_probs.npy")
    large_test = np.load("outputs/layer2_plus/xlmr_large/test_probs.npy")

    l3_val_path = Path("outputs/layer3/val_probs.npy")
    l3_test_path = Path("outputs/layer3/test_probs.npy")
    has_l3 = l3_val_path.exists() and l3_test_path.exists()
    l3_val = np.load(l3_val_path) if has_l3 else None
    l3_test = np.load(l3_test_path) if has_l3 else None

    best_score = -1.0
    best_weights = (0.5, 0.5, 0.0)
    best_tau = 0.0
    best_val_metrics = None

    w_grid = np.linspace(0.0, 1.0, 11)
    tau_grid = [0.0, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

    for w_large in w_grid:
        for w_l2 in w_grid:
            if has_l3:
                w_l3 = round(1.0 - w_large - w_l2, 4)
                if w_l3 < -1e-6:
                    continue
                w_l3 = max(0.0, w_l3)
            else:
                if abs(w_large + w_l2 - 1.0) > 1e-6:
                    continue
                w_l3 = 0.0

            val_blend = w_large * large_val + w_l2 * l2_val
            if has_l3 and l3_val is not None:
                val_blend = val_blend + w_l3 * l3_val

            for tau in tau_grid:
                preds = apply_tau_threshold(val_blend, tau)
                metrics = evaluate_predictions(val_df, preds, split_name="val")
                score = metrics["non_synthetic_macro_f1"]
                if score > best_score:
                    best_score = score
                    best_weights = (float(round(w_large, 4)), float(round(w_l2, 4)), float(round(w_l3, 4)))
                    best_tau = float(tau)
                    best_val_metrics = metrics

    assert best_val_metrics is not None
    w_large, w_l2, w_l3 = best_weights
    final_val_probs = w_large * large_val + w_l2 * l2_val + (w_l3 * l3_val if l3_val is not None else 0.0)
    final_test_probs = w_large * large_test + w_l2 * l2_test + (w_l3 * l3_test if l3_test is not None else 0.0)

    final_test_preds = apply_tau_threshold(final_test_probs, best_tau)
    final_test_metrics = evaluate_predictions(test_df, final_test_preds, split_name="test")

    np.save(OUTPUT_DIR / "val_probs.npy", final_val_probs)
    np.save(OUTPUT_DIR / "test_probs.npy", final_test_probs)

    pred_df = test_df[["record_id", "language", "source_type", "sentence", "target_label"]].copy()
    pred_df["pred_label"] = final_test_preds
    pred_df["pred_name"] = [LABEL_NAMES[int(x)] for x in final_test_preds]
    pred_df["prob_against"] = final_test_probs[:, 0]
    pred_df["prob_favour"] = final_test_probs[:, 1]
    pred_df["prob_neutral"] = final_test_probs[:, 2]
    pred_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    def strip_report(m: dict) -> dict:
        return {k: v for k, v in m.items() if k != "classification_report"}

    summary = {
        "layer": "Final Production Model",
        "weights": {"xlmr_large": w_large, "layer2_soft_ensemble": w_l2, "layer3_qwen_qlora": w_l3},
        "tau": best_tau,
        "val": strip_report(best_val_metrics),
        "test": strip_report(final_test_metrics),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Final Production Model ===")
    print(f"Weights -> XLM-R-Large={w_large:.2f}, Layer2-SoftEns={w_l2:.2f}, Qwen-QLoRA={w_l3:.2f} | tau={best_tau:.2f}")
    print(
        f"Test Acc={final_test_metrics['accuracy']:.4f} | "
        f"Macro-F1={final_test_metrics['macro_f1']:.4f} | "
        f"Non-Syn F1={final_test_metrics['non_synthetic_macro_f1']:.4f} | "
        f"HI={final_test_metrics['hindi_macro_f1']:.4f} | "
        f"BN={final_test_metrics['bengali_macro_f1']:.4f}"
    )
    print(final_test_metrics["classification_report"])
    return summary


if __name__ == "__main__":
    main()

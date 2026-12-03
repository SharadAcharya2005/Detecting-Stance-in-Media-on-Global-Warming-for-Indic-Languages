"""Run all trained layers (Layer 1, 2, 2+, 3, Final Production) on unseen_data.csv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from gensim.models import Word2Vec
from peft import PeftModel
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from src.data_pipeline import DEFAULT_DATASET_PATH, LABEL_NAMES, load_splits, normalize_text
from src.final_production_ensemble import apply_tau_threshold
from src.layer1_baseline import build_w2v_features, tokenize_indic
from src.layer3_qlora_llm import QWEN_MODEL, QLoRAStanceDataset, make_right_pad_collate, predict_llm_probs
from src.transformer_utils import StanceDataset, make_collate_fn, predict_probs

UNSEEN_PATH = Path("NewDatasetCombined/unseen_data.csv")
OUTPUT_CSV = Path("outputs/unseen_predictions.csv")
OUTPUT_JSON = Path("outputs/unseen_summary.json")


def infer_seq_cls(model_dir: Path, df: pd.DataFrame, device: torch.device, is_peft: bool = False) -> np.ndarray:
    """Load sequence classifier (or PEFT LoRA classifier) and return (N, 3) probabilities."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ds = StanceDataset(df, tokenizer, max_length=160)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=make_collate_fn(pad_id))

    if is_peft:
        base = AutoModelForSequenceClassification.from_pretrained(
            "FacebookAI/xlm-roberta-large",
            num_labels=3,
            ignore_mismatched_sizes=True,
        )
        model = PeftModel.from_pretrained(base, model_dir)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    model.to(device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    probs = predict_probs(model, loader, device, use_bf16=use_bf16)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probs


def infer_qwen_qlora(adapter_dir: Path, df: pd.DataFrame, device: torch.device) -> np.ndarray:
    """Load Qwen2.5-1.5B 4-bit QLoRA adapter and return (N, 3) probabilities."""
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    label_token_ids = torch.tensor(
        [
            tokenizer.encode(" 0", add_special_tokens=False)[-1],
            tokenizer.encode(" 1", add_special_tokens=False)[-1],
            tokenizer.encode(" 2", add_special_tokens=False)[-1],
        ],
        dtype=torch.long,
        device=device,
    )
    ds = QLoRAStanceDataset(df, tokenizer, max_length=192)
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=make_right_pad_collate(tokenizer.pad_token_id))

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    probs = predict_llm_probs(model, loader, label_token_ids, device)

    del model, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probs


def cross_lingual_consistency(df: pd.DataFrame, preds: np.ndarray) -> float | None:
    """Compute fraction of (base_id_hi, base_id_bn) pairs with identical predicted stance."""
    id_col = "Id" if "Id" in df.columns else "id"
    pair_map: dict[str, dict[str, int]] = {}
    for row_id, pred in zip(df[id_col], preds):
        if "_" not in str(row_id):
            continue
        base, lang = str(row_id).rsplit("_", 1)
        pair_map.setdefault(base, {})[lang] = int(pred)
    both = [v for v in pair_map.values() if "hi" in v and "bn" in v]
    if not both:
        return None
    same = sum(1 for v in both if v["hi"] == v["bn"])
    return same / len(both)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=UNSEEN_PATH)
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    args = parser.parse_args()

    unseen_raw = pd.read_csv(args.input)
    df = unseen_raw.copy()
    if "language" not in df.columns:
        id_col = "Id" if "Id" in df.columns else "id"
        df["language"] = df[id_col].astype(str).str.endswith("_bn").map({False: "Hindi", True: "Bengali"})
    df["text_norm"] = df["text"].map(normalize_text)
    df["prob_against"] = 0.0
    df["prob_favour"] = 0.0
    df["prob_neutral"] = 1.0
    df["sample_weight"] = 1.0

    # Check exact normalized overlap against combined_hindi_bengali.csv
    orig_df = pd.read_csv(DEFAULT_DATASET_PATH)
    orig_norms = set(orig_df["sentence"].map(normalize_text))
    overlap_count = int(df["text_norm"].isin(orig_norms).sum())
    print(f"Unseen rows: {len(df)} (Hindi={(df['language']=='Hindi').sum()}, Bengali={(df['language']=='Bengali').sum()})")
    print(f"Exact normalized text overlap with combined_hindi_bengali.csv: {overlap_count}/{len(df)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Layer 1: Word2Vec + Linear SVM
    splits = load_splits(synthetic_weight=0.45, dedup_train=True)
    tfidf_for_w2v = TfidfVectorizer(tokenizer=tokenize_indic, token_pattern=None, lowercase=False, min_df=2)
    tfidf_for_w2v.fit(splits["train"]["text_norm"])
    idf_map = dict(zip(tfidf_for_w2v.get_feature_names_out(), tfidf_for_w2v.idf_))
    w2v = Word2Vec.load("outputs/layer1/word2vec.model")
    svm = joblib.load("outputs/layer1/w2v_linear_svm.joblib")
    X_unseen_w2v = build_w2v_features(df["text_norm"].tolist(), w2v, idf_map)
    p_l1 = svm.predict_proba(X_unseen_w2v)

    # 2. Layer 2: IndicBERTv2, XLM-R-Base, Soft Ensemble
    l2_meta = json.loads(Path("outputs/layer2/metrics.json").read_text(encoding="utf-8"))
    w_indic = float(l2_meta["blend_weight_indicbertv2"])
    p_indic = infer_seq_cls(Path("outputs/layer2/indicbertv2/best_model"), df, device, is_peft=False)
    p_xlmr_base = infer_seq_cls(Path("outputs/layer2/xlmr_base/best_model"), df, device, is_peft=False)
    p_l2_ens = w_indic * p_indic + (1.0 - w_indic) * p_xlmr_base

    # 3. Layer 2+: XLM-RoBERTa-Large (LoRA)
    p_xlmr_large = infer_seq_cls(Path("outputs/layer2_plus/xlmr_large/best_model"), df, device, is_peft=True)

    # 4. Layer 3: Qwen2.5-1.5B QLoRA
    p_qwen = infer_qwen_qlora(Path("outputs/layer3/qwen25_15b_qlora"), df, device)

    # 5. Final Production Model
    prod_meta = json.loads(Path("outputs/final_production/metrics.json").read_text(encoding="utf-8"))
    w_large = float(prod_meta["weights"]["xlmr_large"])
    w_l2 = float(prod_meta["weights"]["layer2_soft_ensemble"])
    w_l3 = float(prod_meta["weights"]["layer3_qwen_qlora"])
    tau = float(prod_meta["tau"])
    p_final = w_large * p_xlmr_large + w_l2 * p_l2_ens + w_l3 * p_qwen

    models = {
        "L1_W2V_SVM": p_l1.argmax(axis=1),
        "L2_IndicBERTv2": p_indic.argmax(axis=1),
        "L2_XLMR_Base": p_xlmr_base.argmax(axis=1),
        "L2_SoftEnsemble": p_l2_ens.argmax(axis=1),
        "L2+_XLMR_Large": p_xlmr_large.argmax(axis=1),
        "L3_Qwen_QLoRA": p_qwen.argmax(axis=1),
        "Final_Production": apply_tau_threshold(p_final, tau),
    }

    out = unseen_raw.copy()
    out["language"] = df["language"]
    for name, preds in models.items():
        out[name] = [LABEL_NAMES[int(x)] for x in preds]
    out["Final_Confidence"] = p_final.max(axis=1).round(4)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False, encoding="utf-8-sig")

    summary: dict[str, dict] = {
        "n_rows": int(len(df)),
        "overlap_with_dataset": overlap_count,
        "models": {},
    }
    print("\n=== Unseen Data Summary Across All Models ===")
    for name, preds in models.items():
        counts = {LABEL_NAMES[i]: int((preds == i).sum()) for i in range(3)}
        cons = cross_lingual_consistency(df, preds)
        agree_final = float((preds == models["Final_Production"]).mean())
        summary["models"][name] = {
            "counts": counts,
            "cross_lingual_consistency_hi_bn": round(cons, 4) if cons is not None else None,
            "agreement_with_final": round(agree_final, 4),
        }
        cons_str = f"{cons:.2%}" if cons is not None else "N/A"
        print(
            f"{name:18s} | Against={counts['Against']:3d} Favour={counts['Favour']:3d} Neutral={counts['Neutral']:3d} | "
            f"HI-BN Consistency={cons_str:7s} | Agree w/ Final={agree_final:.2%}"
        )

    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved predictions to {args.output_csv}")


if __name__ == "__main__":
    main()

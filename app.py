"""Clean, simple Gradio Web UI & API for Hindi-Bengali Climate Stance Prediction."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\hf_cache") if (os.name == "nt" and Path(r"D:\hf_cache").exists()) else None

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data_pipeline import LABEL_NAMES, load_splits, normalize_text
from src.final_production_ensemble import apply_tau_threshold
from src.layer1_baseline import build_w2v_features, tokenize_indic
from src.predict_unseen import infer_qwen_qlora, infer_seq_cls

OUTPUT_DIR = Path("outputs/ui_predictions")

MODEL_CHOICES = [
    "Final Production (Best — XLM-R-Large + Layer 2 Ensemble)",
    "All of Above (Compare All Models)",
    "Layer 1: Word2Vec + Linear SVM",
    "Layer 2: IndicBERTv2",
    "Layer 2: XLM-R-Base",
    "Layer 2: Soft Ensemble",
    "Layer 2+: XLM-RoBERTa-Large",
    "Layer 3: Qwen2.5-1.5B QLoRA",
]


def _detect_id_column(df: pd.DataFrame) -> str | None:
    for candidate in ("Id", "id", "ID"):
        if candidate in df.columns:
            return candidate
    return None


def _detect_text_column(df: pd.DataFrame, requested: str) -> str:
    req = (requested or "").strip()
    if req and req.lower() != "auto":
        if req not in df.columns:
            raise gr.Error(f"Column '{req}' not found. Available columns: {list(df.columns)}")
        return req
    for candidate in ("text", "sentence", "Text", "Sentence", "tweet", "content"):
        if candidate in df.columns:
            return candidate
    for col in df.columns:
        if df[col].dtype == object:
            return col
    raise gr.Error(f"Could not auto-detect text column. Available columns: {list(df.columns)}")


def _run_layer1(df_work: pd.DataFrame) -> np.ndarray:
    idf_path = Path("outputs/layer1/tfidf_idf.joblib")
    if idf_path.exists():
        idf_map = joblib.load(idf_path)
    else:
        splits = load_splits(synthetic_weight=0.45, dedup_train=True)
        tfidf_for_w2v = TfidfVectorizer(
            tokenizer=tokenize_indic, token_pattern=None, lowercase=False, min_df=2
        )
        tfidf_for_w2v.fit(splits["train"]["text_norm"])
        idf_map = dict(zip(tfidf_for_w2v.get_feature_names_out(), tfidf_for_w2v.idf_))
    w2v = Word2Vec.load("outputs/layer1/word2vec.model")
    svm = joblib.load("outputs/layer1/w2v_linear_svm.joblib")
    X = build_w2v_features(df_work["text_norm"].tolist(), w2v, idf_map)
    return svm.predict_proba(X)


def _format_labels(preds: np.ndarray, label_style: str) -> list:
    if label_style.startswith("Numeric"):
        return [int(x) for x in preds]
    return [LABEL_NAMES[int(x)] for x in preds]


def predict_csv(
    csv_file,
    group_id: str,
    model_choice: str,
    output_format: str,
    label_style: str,
    text_col_input: str,
):
    if csv_file is None:
        raise gr.Error("Please upload an input CSV file (e.g., input.csv).")

    clean_group = re.sub(r"[^A-Za-z0-9_-]+", "_", (group_id or "group_1").strip()) or "group_1"

    file_path = Path(csv_file.name if hasattr(csv_file, "name") else csv_file)
    try:
        raw_df = pd.read_csv(file_path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw_df = pd.read_csv(file_path, encoding="latin-1")

    if raw_df.empty:
        raise gr.Error("The uploaded CSV file is empty.")

    id_col = _detect_id_column(raw_df)
    text_col = _detect_text_column(raw_df, text_col_input)

    df_work = pd.DataFrame()
    df_work["text_norm"] = raw_df[text_col].map(normalize_text)
    if "language" in raw_df.columns:
        df_work["language"] = raw_df["language"].fillna("Hindi")
    elif id_col is not None:
        df_work["language"] = (
            raw_df[id_col].astype(str).str.endswith("_bn").map({False: "Hindi", True: "Bengali"})
        )
    else:
        df_work["language"] = df_work["text_norm"].map(
            lambda s: "Bengali" if any("\u0980" <= ch <= "\u09FF" for ch in s) else "Hindi"
        )
    df_work["prob_against"] = 0.0
    df_work["prob_favour"] = 0.0
    df_work["prob_neutral"] = 1.0
    df_work["sample_weight"] = 1.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_all = model_choice.startswith("All of Above")
    need_final = model_choice.startswith("Final Production") or run_all
    need_l1 = model_choice.startswith("Layer 1") or run_all
    need_indic = (
        model_choice.startswith("Layer 2: IndicBERTv2")
        or model_choice.startswith("Layer 2: Soft Ensemble")
        or need_final
    )
    need_xlmr_base = (
        model_choice.startswith("Layer 2: XLM-R-Base")
        or model_choice.startswith("Layer 2: Soft Ensemble")
        or need_final
    )
    need_l2_ens = model_choice.startswith("Layer 2: Soft Ensemble") or need_final
    need_xlmr_large = model_choice.startswith("Layer 2+") or need_final
    need_qwen = model_choice.startswith("Layer 3") or run_all

    probs_map: dict[str, np.ndarray] = {}
    if need_l1:
        probs_map["L1_W2V_SVM"] = _run_layer1(df_work)
    if need_indic:
        probs_map["L2_IndicBERTv2"] = infer_seq_cls(
            Path("outputs/layer2/indicbertv2/best_model"), df_work, device, is_peft=False
        )
    if need_xlmr_base:
        probs_map["L2_XLMR_Base"] = infer_seq_cls(
            Path("outputs/layer2/xlmr_base/best_model"), df_work, device, is_peft=False
        )
    if need_l2_ens:
        l2_meta = json.loads(Path("outputs/layer2/metrics.json").read_text(encoding="utf-8"))
        w_indic = float(l2_meta["blend_weight_indicbertv2"])
        probs_map["L2_SoftEnsemble"] = (
            w_indic * probs_map["L2_IndicBERTv2"] + (1.0 - w_indic) * probs_map["L2_XLMR_Base"]
        )
    if need_xlmr_large:
        probs_map["L2+_XLMR_Large"] = infer_seq_cls(
            Path("outputs/layer2_plus/xlmr_large/best_model"), df_work, device, is_peft=True
        )
    skipped_notes: list[str] = []
    if need_qwen:
        if torch.cuda.is_available():
            probs_map["L3_Qwen_QLoRA"] = infer_qwen_qlora(
                Path("outputs/layer3/qwen25_15b_qlora"), df_work, device
            )
        elif run_all:
            skipped_notes.append("`L3_Qwen_QLoRA` skipped on CPU (requires CUDA GPU for 4-bit QLoRA).")
        else:
            raise gr.Error(
                "Layer 3 (Qwen2.5-1.5B QLoRA) requires a CUDA GPU. "
                "Please select Final Production, Layer 2, or Layer 1 on CPU."
            )

    if need_final:
        prod_meta = json.loads(Path("outputs/final_production/metrics.json").read_text(encoding="utf-8"))
        w_large = float(prod_meta["weights"]["xlmr_large"])
        w_l2 = float(prod_meta["weights"]["layer2_soft_ensemble"])
        tau = float(prod_meta["tau"])
        p_primary = w_large * probs_map["L2+_XLMR_Large"] + w_l2 * probs_map["L2_SoftEnsemble"]
        primary_preds = apply_tau_threshold(p_primary, tau)
    else:
        selected_key = "L2_SoftEnsemble" if "Soft Ensemble" in model_choice else next(iter(probs_map.keys()))
        p_primary = probs_map[selected_key]
        primary_preds = p_primary.argmax(axis=1)

    ids_series = raw_df[id_col] if id_col is not None else pd.Series(range(len(raw_df)), name="Id")
    primary_labels = _format_labels(primary_preds, label_style)

    submission_mode = output_format.startswith("Submission")
    if submission_mode and not run_all:
        out_df = pd.DataFrame({"Id": ids_series, "label": primary_labels})
    elif submission_mode and run_all:
        out_df = pd.DataFrame({"Id": ids_series, "label": primary_labels})
        for name, p in probs_map.items():
            out_df[name] = _format_labels(p.argmax(axis=1), label_style)
    else:
        out_df = raw_df.copy()
        if run_all:
            for name, p in probs_map.items():
                out_df[name] = _format_labels(p.argmax(axis=1), label_style)
            out_df["label"] = primary_labels
            out_df["confidence"] = p_primary.max(axis=1).round(4)
        else:
            out_df["label"] = primary_labels
            out_df["confidence"] = p_primary.max(axis=1).round(4)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_filename = f"output_{clean_group}.csv"
    out_path = OUTPUT_DIR / out_filename
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    vc = pd.Series([LABEL_NAMES[int(x)] for x in primary_preds]).value_counts()
    summary_lines = [
        f"### Ready: `{out_filename}` ({len(out_df)} rows)",
        f"- **Against:** {vc.get('Against', 0)} &nbsp;|&nbsp; **Favour:** {vc.get('Favour', 0)} &nbsp;|&nbsp; **Neutral:** {vc.get('Neutral', 0)}",
    ]
    for note in skipped_notes:
        summary_lines.append(f"- *Note:* {note}")
    if run_all:
        summary_lines.append("")
        summary_lines.append("| Model / Layer | Against | Favour | Neutral |")
        summary_lines.append("| :--- | :---: | :---: | :---: |")
        for name, p in probs_map.items():
            mvc = pd.Series([LABEL_NAMES[int(x)] for x in p.argmax(axis=1)]).value_counts()
            summary_lines.append(
                f"| `{name}` | {mvc.get('Against', 0)} | {mvc.get('Favour', 0)} | {mvc.get('Neutral', 0)} |"
            )

    return "\n".join(summary_lines), out_df.head(50), str(out_path)


def build_ui() -> gr.Blocks:
    gpu_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    with gr.Blocks(title="Detecting Stance in Media on Global Warming for Indic Languages") as demo:
        gr.Markdown(
            "# Detecting Stance in Media on Global Warming for Indic Languages\n"
            "Upload **`input.csv`** (`Id`, `text`) and download **`output_<group_id>.csv`** (`Id`, `label`)."
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=290):
                gr.Markdown("### Settings")
                group_id_input = gr.Textbox(
                    value="group_1",
                    label="Group ID",
                    placeholder="e.g. group_1",
                    info="Output file name: output_<group_id>.csv",
                )
                model_choice = gr.Dropdown(
                    choices=MODEL_CHOICES,
                    value=MODEL_CHOICES[0],
                    label="Model / Technique",
                )
                with gr.Accordion("Advanced Options", open=False):
                    output_format = gr.Radio(
                        choices=[
                            "Submission Format (Id, label only)",
                            "Detailed Format (all columns + confidence)",
                        ],
                        value="Submission Format (Id, label only)",
                        label="Output CSV Format",
                    )
                    label_style = gr.Radio(
                        choices=[
                            "Text (Against / Favour / Neutral)",
                            "Numeric (0 / 1 / 2)",
                        ],
                        value="Text (Against / Favour / Neutral)",
                        label="Label Format",
                    )
                    text_col_input = gr.Textbox(
                        value="auto",
                        label="Text Column",
                        info="Auto-detects 'text' or 'sentence'.",
                    )
                gr.Markdown(f"*Hardware: `{gpu_info}`*")

            with gr.Column(scale=2):
                csv_input = gr.File(
                    label="1. Upload input.csv",
                    file_types=[".csv"],
                )
                run_btn = gr.Button("2. Predict & Create Output CSV", variant="primary", size="lg")
                summary_md = gr.Markdown()
                download_file = gr.File(label="3. Download output_<group_id>.csv")
                preview_df = gr.Dataframe(
                    label="Preview (first 50 rows)",
                    wrap=True,
                )

        run_btn.click(
            fn=predict_csv,
            inputs=[csv_input, group_id_input, model_choice, output_format, label_style, text_col_input],
            outputs=[summary_md, preview_df, download_file],
        )

    return demo


if __name__ == "__main__":
    import sys

    demo = build_ui()
    on_hf_spaces = bool(os.environ.get("SPACE_ID"))
    use_share = ("--share" in sys.argv) or (os.environ.get("GRADIO_SHARE") == "1")
    demo.launch(
        server_name="0.0.0.0" if (on_hf_spaces or use_share) else "127.0.0.1",
        server_port=int(os.environ.get("PORT", 7860)) if (on_hf_spaces or use_share) else None,
        share=use_share,
        inbrowser=False,
    )

"""Hugging Face Space Gradio App for Hindi-Bengali Climate Stance Detection."""

from __future__ import annotations

import json
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

if os.name == "nt" and Path(r"D:\hf_cache").exists():
    os.environ.setdefault("HF_HOME", r"D:\hf_cache")

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from gensim.models import Word2Vec
from huggingface_hub import snapshot_download
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data_pipeline import LABEL_NAMES, normalize_text
from src.final_production_ensemble import apply_tau_threshold
from src.layer1_baseline import build_w2v_features
from src.transformer_utils import StanceDataset, make_collate_fn

DEFAULT_WEIGHTS_REPO = "sharad241205/indic-climate-stance-weights"
MAX_CSV_ROWS = int(os.environ.get("MAX_CSV_ROWS", "500"))
TMP_OUT_DIR = Path(tempfile.gettempdir()) / "indic_stance_outputs"

try:
    import bitsandbytes  # noqa: F401
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from src.layer3_qlora_llm import QWEN_MODEL, QLoRAStanceDataset, make_right_pad_collate, predict_llm_probs

    HAS_L3_GPU = torch.cuda.is_available()
except Exception:
    HAS_L3_GPU = False

MODEL_CHOICES = [
    "Final Production (Best — XLM-R-Large + Layer 2 Ensemble)",
    "All of Above (Compare All Models)",
    "Layer 1: Word2Vec + Linear SVM",
    "Layer 2: IndicBERTv2",
    "Layer 2: XLM-R-Base",
    "Layer 2: Soft Ensemble",
    "Layer 2+: XLM-RoBERTa-Large",
    "Layer 3: Qwen2.5-1.5B QLoRA (GPU Only)",
]

_MODEL_CACHE: dict[str, Any] = {}


@lru_cache(maxsize=1)
def get_weights_root() -> Path:
    """Resolve local outputs/ if present, else download from HF Model repo."""
    for candidate in (Path("outputs"), Path("../outputs")):
        if (candidate / "final_production" / "metrics.json").exists():
            return candidate.parent.resolve()
    repo_id = os.environ.get("WEIGHTS_REPO", DEFAULT_WEIGHTS_REPO)
    local_dir = snapshot_download(repo_id=repo_id, token=os.environ.get("HF_TOKEN"))
    return Path(local_dir)


def _wpath(*parts: str) -> Path:
    return get_weights_root().joinpath("outputs", *parts)


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_layer1():
    if "layer1" not in _MODEL_CACHE:
        w2v = Word2Vec.load(str(_wpath("layer1", "word2vec.model")))
        svm = joblib.load(_wpath("layer1", "w2v_linear_svm.joblib"))
        idf_map = joblib.load(_wpath("layer1", "tfidf_idf.joblib"))
        _MODEL_CACHE["layer1"] = (w2v, svm, idf_map)
    return _MODEL_CACHE["layer1"]


def _load_seq_cls(key: str, model_dir: Path, is_peft: bool = False):
    if key not in _MODEL_CACHE:
        device = _get_device()
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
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
        model.eval()
        _MODEL_CACHE[key] = (tokenizer, model)
    return _MODEL_CACHE[key]


def _predict_seq_cls_cached(key: str, model_dir: Path, df: pd.DataFrame, is_peft: bool = False) -> np.ndarray:
    tokenizer, model = _load_seq_cls(key, model_dir, is_peft=is_peft)
    device = _get_device()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ds = StanceDataset(df, tokenizer, max_length=160)
    bs = 16 if device.type == "cuda" else 8
    loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=make_collate_fn(pad_id))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    all_probs = []
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            all_probs.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.vstack(all_probs)


def _predict_qwen_cached(df: pd.DataFrame) -> np.ndarray:
    device = _get_device()
    adapter_dir = _wpath("layer3", "qwen25_15b_qlora")
    if "layer3" not in _MODEL_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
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
        model.eval()
        _MODEL_CACHE["layer3"] = (tokenizer, model)

    tokenizer, model = _MODEL_CACHE["layer3"]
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
    return predict_llm_probs(model, loader, label_token_ids, device)


def _run_models(df_work: pd.DataFrame, model_choice: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list[str]]:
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
        w2v, svm, idf_map = _load_layer1()
        X = build_w2v_features(df_work["text_norm"].tolist(), w2v, idf_map)
        probs_map["L1_W2V_SVM"] = svm.predict_proba(X)
    if need_indic:
        probs_map["L2_IndicBERTv2"] = _predict_seq_cls_cached(
            "indicbertv2", _wpath("layer2", "indicbertv2", "best_model"), df_work, is_peft=False
        )
    if need_xlmr_base:
        probs_map["L2_XLMR_Base"] = _predict_seq_cls_cached(
            "xlmr_base", _wpath("layer2", "xlmr_base", "best_model"), df_work, is_peft=False
        )
    if need_l2_ens:
        l2_meta = json.loads(_wpath("layer2", "metrics.json").read_text(encoding="utf-8"))
        w_indic = float(l2_meta["blend_weight_indicbertv2"])
        probs_map["L2_SoftEnsemble"] = (
            w_indic * probs_map["L2_IndicBERTv2"] + (1.0 - w_indic) * probs_map["L2_XLMR_Base"]
        )
    if need_xlmr_large:
        probs_map["L2+_XLMR_Large"] = _predict_seq_cls_cached(
            "xlmr_large", _wpath("layer2_plus", "xlmr_large", "best_model"), df_work, is_peft=True
        )

    skipped_notes: list[str] = []
    if need_qwen:
        if HAS_L3_GPU:
            probs_map["L3_Qwen_QLoRA"] = _predict_qwen_cached(df_work)
        elif run_all:
            skipped_notes.append("Layer 3 requires GPU and was skipped.")
        else:
            raise gr.Error(
                "Layer 3 (Qwen2.5-1.5B QLoRA) requires a GPU Space. "
                "Please select Final Production, Layer 2, Layer 2+, or Layer 1 on CPU."
            )

    if need_final:
        prod_meta = json.loads(_wpath("final_production", "metrics.json").read_text(encoding="utf-8"))
        w_large = float(prod_meta["weights"]["xlmr_large"])
        w_l2 = float(prod_meta["weights"]["layer2_soft_ensemble"])
        tau = float(prod_meta["tau"])
        p_primary = w_large * probs_map["L2+_XLMR_Large"] + w_l2 * probs_map["L2_SoftEnsemble"]
        primary_preds = apply_tau_threshold(p_primary, tau)
    else:
        selected_key = "L2_SoftEnsemble" if "Soft Ensemble" in model_choice else next(iter(probs_map.keys()))
        p_primary = probs_map[selected_key]
        primary_preds = p_primary.argmax(axis=1)

    return probs_map, p_primary, primary_preds, skipped_notes


def _prepare_df_work(texts: pd.Series, languages: pd.Series | None = None) -> pd.DataFrame:
    df_work = pd.DataFrame()
    df_work["text_norm"] = texts.map(normalize_text)
    if languages is not None:
        df_work["language"] = languages.fillna("Hindi")
    else:
        df_work["language"] = df_work["text_norm"].map(
            lambda s: "Bengali" if any("\u0980" <= ch <= "\u09FF" for ch in s) else "Hindi"
        )
    df_work["prob_against"] = 0.0
    df_work["prob_favour"] = 0.0
    df_work["prob_neutral"] = 1.0
    df_work["sample_weight"] = 1.0
    return df_work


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


def _format_labels(preds: np.ndarray, label_style: str) -> list:
    if label_style.startswith("Numeric"):
        return [int(x) for x in preds]
    return [LABEL_NAMES[int(x)] for x in preds]


def predict_single(text: str, model_choice: str) -> tuple[str, dict[str, float]]:
    if not text or not text.strip():
        raise gr.Error("Please enter a Hindi or Bengali sentence.")
    df_work = _prepare_df_work(pd.Series([text]))
    _, p_primary, primary_preds, skipped = _run_models(df_work, model_choice)
    lbl = LABEL_NAMES[int(primary_preds[0])]
    probs = {
        "Against": float(round(p_primary[0, 0], 4)),
        "Favour": float(round(p_primary[0, 1], 4)),
        "Neutral": float(round(p_primary[0, 2], 4)),
    }
    note = f"\n\n*Note: {skipped[0]}*" if skipped else ""
    return f"**Predicted Stance:** `{lbl}`{note}", probs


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
    if len(raw_df) > MAX_CSV_ROWS:
        raise gr.Error(f"Uploaded CSV has {len(raw_df)} rows, exceeding the CPU limit of {MAX_CSV_ROWS} rows.")

    id_col = _detect_id_column(raw_df)
    text_col = _detect_text_column(raw_df, text_col_input)
    langs = raw_df["language"] if "language" in raw_df.columns else None
    df_work = _prepare_df_work(raw_df[text_col], langs)

    probs_map, p_primary, primary_preds, skipped_notes = _run_models(df_work, model_choice)

    ids_series = raw_df[id_col] if id_col is not None else pd.Series(range(len(raw_df)), name="Id")
    primary_labels = _format_labels(primary_preds, label_style)
    run_all = model_choice.startswith("All of Above")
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

    TMP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_filename = f"output_{clean_group}.csv"
    out_path = TMP_OUT_DIR / out_filename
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
    hw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (Layer 3 disabled)"
    with gr.Blocks(title="Detecting Stance in Media on Global Warming for Indic Languages") as demo:
        gr.Markdown(
            "# Detecting Stance in Media on Global Warming for Indic Languages\n"
            "Bilingual Hindi & Bengali climate stance detection (`Against`, `Favour`, `Neutral`)."
        )

        with gr.Tab("Batch CSV (input.csv -> output_<group_id>.csv)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=290):
                    gr.Markdown("### Settings")
                    group_id_input = gr.Textbox(
                        value="group_1",
                        label="Group ID",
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
                    gr.Markdown(f"*Hardware: `{hw}`*")

                with gr.Column(scale=2):
                    csv_input = gr.File(
                        label=f"1. Upload input.csv (max {MAX_CSV_ROWS} rows)",
                        file_types=[".csv"],
                    )
                    run_btn = gr.Button("2. Predict & Create Output CSV", variant="primary", size="lg")
                    summary_md = gr.Markdown()
                    download_file = gr.File(label="3. Download output_<group_id>.csv")
                    preview_df = gr.Dataframe(label="Preview (first 50 rows)", wrap=True)

            run_btn.click(
                fn=predict_csv,
                inputs=[csv_input, group_id_input, model_choice, output_format, label_style, text_col_input],
                outputs=[summary_md, preview_df, download_file],
            )

        with gr.Tab("Single Sentence"):
            single_text = gr.Textbox(
                label="Enter a Hindi or Bengali sentence",
                placeholder="उदाहरण: ग्लोबल वार्मिंग वास्तव में एक गंभीर समस्या है।",
                lines=3,
            )
            single_model = gr.Dropdown(
                choices=MODEL_CHOICES[:-1],
                value=MODEL_CHOICES[0],
                label="Model / Technique",
            )
            single_btn = gr.Button("Predict Stance", variant="primary")
            single_out = gr.Markdown()
            single_probs = gr.Label(label="Class Probabilities")
            single_btn.click(
                fn=predict_single,
                inputs=[single_text, single_model],
                outputs=[single_out, single_probs],
            )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.queue(max_size=20).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        inbrowser=False,
    )

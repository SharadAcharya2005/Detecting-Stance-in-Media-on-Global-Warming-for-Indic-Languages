"""Build the lightweight hf_space/ deployment bundle and optional weights_bundle/ staging folder."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = ROOT / "hf_space"
ASSETS_DIR = SPACE_DIR / "assets"
SRC_OUT = SPACE_DIR / "src"

INFERENCE_SRC_FILES = [
    "data_pipeline.py",
    "transformer_utils.py",
    "layer1_baseline.py",
    "layer3_qlora_llm.py",
    "final_production_ensemble.py",
    "predict_unseen.py",
]

SPACE_README = """---
title: Indic Climate Stance Detection
emoji: 🌍
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.10"
app_file: app.py
pinned: false
license: mit
short_description: Hindi and Bengali stance detection on global warming
---

# Detecting Stance in Media on Global Warming for Indic Languages

Bilingual Hindi (Devanagari) and Bengali climate-change stance classifier (`Against`, `Favour`, `Neutral`).

## Input & Output Format
- **Single Text:** Paste one Hindi or Bengali sentence to get its predicted stance and class probabilities.
- **Batch CSV (`input.csv`):** Upload a CSV containing `Id` and `text` columns to download `output_<group_id>.csv` (`Id`, `label`) preserving exact IDs and row order.

## Verified Performance (`test` Split — 1,278 Samples)

| Layer | Model | Accuracy | Macro-F1 | Non-Syn F1 | Hindi F1 | Bengali F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Layer 1 | `Word2Vec + Linear SVM` | 63.22% | 0.6097 | 0.5756 | 0.5795 | 0.6382 |
| Layer 2 | `IndicBERTv2` | 77.00% | 0.7695 | 0.6938 | 0.7824 | 0.7568 |
| Layer 2 | `XLM-R-Base` | 76.29% | 0.7615 | 0.6758 | 0.7678 | 0.7553 |
| Layer 2 | `Soft Ensemble` (`w=0.60`) | **78.01%** | 0.7795 | 0.7032 | 0.7890 | **0.7703** |
| Layer 2+ | `XLM-R-Large` (Hard Negs) | 75.35% | 0.7542 | 0.6892 | 0.7700 | 0.7391 |
| **Final** | **`XLM-R-Large (0.40) + L2 (0.60)`** | 77.93% | **0.7803** | **0.7088** | **0.7996** | 0.7618 |

## Limitations & Scope
- Test results come from a 1,278-row held-out split; **Non-Synthetic F1 (0.7088)** is lower than overall Macro-F1 (0.7803), so real-world performance on human-written text may be lower than the headline number.
- A large portion of the training data is synthetic (3,600 of 4,600 rows in Source 2); synthetic samples were down-weighted (`0.45`) during training but still influence the model.
- **Domain:** Media text on global warming in **Hindi** and **Bengali** only. Not validated for other languages, topics, or code-mixed text.
- Research prototype only — predictions can be wrong and should not be used for automated moderation or decisions about individuals.
"""

SPACE_REQUIREMENTS = """gradio==6.33.0
torch>=2.2.0
transformers==5.25.0
peft==0.22.0
accelerate==1.16.0
huggingface_hub>=0.24.0
safetensors==0.8.0
sentencepiece==0.2.3
protobuf
numpy==2.3.2
pandas==2.3.2
scikit-learn==1.8.0
joblib==1.5.3
gensim==4.4.0
"""

SPACE_GITATTRIBUTES = """*.png filter=lfs diff=lfs merge=lfs -text
*.npy filter=lfs diff=lfs merge=lfs -text
*.joblib filter=lfs diff=lfs merge=lfs -text
*.model filter=lfs diff=lfs merge=lfs -text
*.safetensors filter=lfs diff=lfs merge=lfs -text
*.bin filter=lfs diff=lfs merge=lfs -text
"""


def main() -> None:
    SPACE_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    SRC_OUT.mkdir(parents=True, exist_ok=True)

    # Copy inference-only src modules
    (SRC_OUT / "__init__.py").write_text("", encoding="utf-8")
    for fname in INFERENCE_SRC_FILES:
        shutil.copy2(ROOT / "src" / fname, SRC_OUT / fname)

    # Copy assets
    diagram_src = ROOT / "model_architecture_diagram.png"
    if diagram_src.exists():
        shutil.copy2(diagram_src, ASSETS_DIR / "model_architecture_diagram.png")

    unseen_src = ROOT / "NewDatasetCombined" / "unseen_data.csv"
    if unseen_src.exists():
        ex_df = pd.read_csv(unseen_src).head(20)
        ex_df.to_csv(ASSETS_DIR / "example_input.csv", index=False, encoding="utf-8-sig")

    # Write Space README, requirements, .gitattributes
    (SPACE_DIR / "README.md").write_text(SPACE_README, encoding="utf-8")
    (SPACE_DIR / "requirements.txt").write_text(SPACE_REQUIREMENTS, encoding="utf-8")
    (SPACE_DIR / ".gitattributes").write_text(SPACE_GITATTRIBUTES, encoding="utf-8")

    print(f"Built Space bundle at: {SPACE_DIR}")
    for p in sorted(SPACE_DIR.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(SPACE_DIR)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

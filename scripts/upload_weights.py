"""Stage inference-only weights into weights_bundle/ and upload to Hugging Face Model Hub."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, create_repo

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_DIR = ROOT / "weights_bundle"

MODEL_CARD = """---
language:
- hi
- bn
license: mit
tags:
- stance-detection
- climate-change
- indic
- hindi
- bengali
---

# Indic Climate Stance Detection — Model Weights

Trained weights and adapters for Hindi & Bengali climate-change stance detection (`Against`, `Favour`, `Neutral`).

## Verified Test Results (1,278 Held-Out Rows)

| Layer | Model | Accuracy | Macro-F1 | Non-Syn F1 | Hindi F1 | Bengali F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Layer 1 | `Word2Vec + Linear SVM` | 63.22% | 0.6097 | 0.5756 | 0.5795 | 0.6382 |
| Layer 2 | `IndicBERTv2` | 77.00% | 0.7695 | 0.6938 | 0.7824 | 0.7568 |
| Layer 2 | `XLM-R-Base` | 76.29% | 0.7615 | 0.6758 | 0.7678 | 0.7553 |
| Layer 2 | `Soft Ensemble` (`w=0.60`) | **78.01%** | 0.7795 | 0.7032 | 0.7890 | **0.7703** |
| Layer 2+ | `XLM-R-Large` (Hard Negs) | 75.35% | 0.7542 | 0.6892 | 0.7700 | 0.7391 |
| **Final** | **`XLM-R-Large (0.40) + L2 (0.60)`** | 77.93% | **0.7803** | **0.7088** | **0.7996** | 0.7618 |

## Limitations
- Non-Synthetic F1 (`0.7088`) is lower than overall Macro-F1 (`0.7803`), reflecting synthetic-template influence (`3,600/4,600` rows in Source 2 down-weighted at `0.45`).
- Validated only on Hindi and Bengali media text about global warming.
"""

PATHS_TO_COPY = [
    "outputs/layer1/word2vec.model",
    "outputs/layer1/w2v_linear_svm.joblib",
    "outputs/layer1/tfidf_idf.joblib",
    "outputs/layer1/metrics.json",
    "outputs/layer2/indicbertv2/best_model",
    "outputs/layer2/xlmr_base/best_model",
    "outputs/layer2/metrics.json",
    "outputs/layer2_plus/xlmr_large/best_model",
    "outputs/layer2_plus/metrics.json",
    "outputs/final_production/metrics.json",
    "outputs/layer3/qwen25_15b_qlora",
]


def stage_weights() -> Path:
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True)
    (BUNDLE_DIR / "README.md").write_text(MODEL_CARD, encoding="utf-8")
    for rel in PATHS_TO_COPY:
        src = ROOT / rel
        dst = BUNDLE_DIR / rel
        if src.is_dir():
            shutil.copytree(src, dst)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    print(f"Staged weights bundle at {BUNDLE_DIR}")
    return BUNDLE_DIR


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required to upload to Hugging Face.")
    repo_id = os.environ.get("WEIGHTS_REPO", "sharad241205/indic-climate-stance-weights")
    stage_weights()
    create_repo(repo_id, repo_type="model", exist_ok=True, token=token)
    api = HfApi(token=token)
    api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(BUNDLE_DIR))
    print(f"Uploaded weights to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()

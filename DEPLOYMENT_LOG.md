# Hugging Face Deployment Log

**Project:** Detecting Stance in Media on Global Warming for Indic Languages  
**Date:** 2026-12-03

---

## Phase A: Inference & Artifact Audit

### 1. Files Audited
- `ARCHITECTURE.md`
- `app.py`
- `requirements.txt`
- `src/final_production_ensemble.py`
- `src/predict_unseen.py`

### 2. Artifact Table

| File Path | Size (MB) | Needed at Inference? | Target Location |
| :--- | :---: | :---: | :--- |
| `outputs/layer1/word2vec.model` | 6.947 | Yes | HF Model Repo |
| `outputs/layer1/w2v_linear_svm.joblib` | 0.026 | Yes | HF Model Repo |
| `outputs/layer1/tfidf_idf.joblib` | 0.162 | Yes | HF Model Repo |
| `outputs/layer1/metrics.json` | 0.002 | No (reference) | HF Model Repo |
| `outputs/layer2/indicbertv2/best_model/*` | 1068.067 | Yes | HF Model Repo (`model.safetensors`: 1060.675 MB) |
| `outputs/layer2/xlmr_base/best_model/*` | 1076.991 | Yes | HF Model Repo (`model.safetensors`: 1060.684 MB) |
| `outputs/layer2/metrics.json` | 0.003 | Yes (`blend_weight_indicbertv2`) | HF Model Repo |
| `outputs/layer2_plus/xlmr_large/best_model/*` | 29.348 | Yes (LoRA adapter + tokenizer) | HF Model Repo + Hub base (`FacebookAI/xlm-roberta-large`) |
| `outputs/layer2_plus/metrics.json` | 0.001 | No (reference) | HF Model Repo |
| `outputs/final_production/metrics.json` | 0.001 | Yes (`weights`, `tau`) | HF Model Repo |
| `outputs/layer3/qwen25_15b_qlora/*` | 81.390 | GPU-only (optional) | HF Model Repo (disabled gracefully on CPU) |
| `outputs/*/*_probs.npy` & `test_predictions.csv` | ~0.770 | **No** (training/eval artifacts) | Excluded |

### 3. Requirements Audit
- Local env: `gradio==6.33.0`, `torch==2.14.1+cu126`, `transformers==5.25.0`, `peft==0.22.0`, `huggingface_hub==2.5.0`, `safetensors==0.8.0`, `sentencepiece==0.2.3`, `numpy==2.3.2`, `pandas==2.3.2`, `scikit-learn==1.8.0`, `joblib==1.5.3`, `gensim==4.4.0`, `accelerate==1.16.0`.
- `bitsandbytes` is excluded from `hf_space/requirements.txt` for CPU Spaces (guarded via `try/except`).
- `torch` in `hf_space/requirements.txt` uses standard `torch` (CPU wheel on Spaces) without CUDA suffix.
- Total inference weights across Layer 1 + Layer 2 + Layer 2+ = **~2.18 GB** (two 1.06 GB Layer 2 models + LoRA adapter + Layer 1).

---

## Deviations & Environment Notes
- Local `app.py` was left intact; all Space-specific adaptations are placed in `hf_space/`.
- **Important:** Earlier in this session, the user's Hugging Face account (`sharad241205`) showed `Gradio` and `Docker` Spaces locked behind **PRO (`Paid`)** on `huggingface.co/new-space`. Phase B (Model Repo) and Phase F (Space Repo) also require `HF_TOKEN` (not yet provided). We will build and locally verify `hf_space/` first, then report what is needed for Phase B & F.

---

## Phase C–E: Space Bundle & Local Verification

### Files Created
- `scripts/build_space_bundle.py` — builds `hf_space/` with only inference-relevant `src/`, `assets/example_input.csv` (20 rows), `assets/model_architecture_diagram.png`, `README.md`, `requirements.txt`, and `.gitattributes`.
- `scripts/upload_weights.py` — stages inference weights into `weights_bundle/` and uploads to Hugging Face Model Hub (`upload_large_folder`).
- `hf_space/app.py` — Space-adapted Gradio app with `snapshot_download` fallback, module-level model caching, CPU-safe `torch.inference_mode()`, `try/except` Layer 3 guard, temp dir outputs, 500-row CSV cap, and a Single Sentence tab.

### Local Verification Results (`hf_space/app.py`)
- **Batch CSV (`assets/example_input.csv`, Final Production):** Passed — `(20, 2)`, columns `['Id', 'label']`, counts `Against=6, Favour=10, Neutral=4`.
- **Single Text (Hindi):** Passed — `Favour` (`Against=0.0410, Favour=0.8920, Neutral=0.0670`).
- **Single Text (Bengali):** Passed — `Favour` (`Against=0.0292, Favour=0.8332, Neutral=0.1376`).
- **All of Above (CPU simulation, `HAS_L3_GPU=False`):** Passed — completed without error and displayed `Layer 3 requires GPU and was skipped.`.

---

## Phase B & F: Blocked / Waiting on User
- **Missing:** `HF_TOKEN` (Write access token from `https://huggingface.co/settings/tokens`).
- **Space SDK Constraint:** Earlier screenshots of `sharad241205` on `huggingface.co/new-space` showed `Gradio` and `Docker` compute Spaces locked behind **PRO (`Paid`)**. Phase B (uploading weights to the Model repo) works on a free HF account, while Phase F (`create_repo(..., repo_type='space', space_sdk='gradio')`) requires an HF account with compute Spaces enabled (PRO or an unlocked account).

---

## Phase B: Model Repo Upload & Verification
- **Repo:** `https://huggingface.co/sharad241205/indic-climate-stance-weights`
- **Verified (`list_repo_files`):** 28 files uploaded cleanly (`.gitattributes`, `README.md`, `layer1/`, `layer2/indicbertv2/best_model/`, `layer2/xlmr_base/best_model/`, `layer2_plus/xlmr_large/best_model/`, `layer3/qwen25_15b_qlora/`, `final_production/metrics.json`).

## Phase F: Space Creation Result
- **Command:** `create_repo('sharad241205/indic-climate-stance', repo_type='space', space_sdk='gradio')`
- **Result:** `402 Payment Required` — *"Static Spaces are free for everyone, but hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription. Subscribe at https://huggingface.co/pro"*
- **Status:** Blocked by Hugging Face PRO paywall for Gradio/Docker compute Spaces. All weights and the `hf_space/` bundle are ready to deploy immediately if PRO is enabled or on any free GPU/CPU host (e.g., Google Colab / Lightning AI) using `WEIGHTS_REPO=sharad241205/indic-climate-stance-weights`.

---

## Static Space Deployment (Complete)
- **Space URL:** `https://huggingface.co/spaces/sharad241205/indic-climate-stance`
- **SDK:** `static` (`hf_static_space/index.html`, `hf_static_space/README.md`, `hf_static_space/model_architecture_diagram.png`)
- **How Live Inference Works:** Because Static Spaces have no Python server, the page displays the project overview, verified metrics table, architecture diagram, and connects via `@gradio/client` to any running Gradio backend URL (e.g. `python app.py --share` or Google Colab) for Single Sentence and Batch CSV (`input.csv` -> `output_<group_id>.csv`) predictions.

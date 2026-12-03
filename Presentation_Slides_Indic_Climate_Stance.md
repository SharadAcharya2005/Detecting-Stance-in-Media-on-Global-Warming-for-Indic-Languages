# Presentation Deck: Detecting Stance in Media on Global Warming for Indic Languages

---

## Slide 1: Title Slide
- **Title:** Detecting Stance in Media on Global Warming for Indic Languages
- **Subtitle:** A Leakage-Free Multi-Layer Bilingual Pipeline (Hindi & Bengali)
- **Team Members:**
  - Sharad Acharya — `S24CSEU0494`
  - Shivankar Sharma — `S24CSEU0509`
  - Saksham Sahore — `S24CSEU0447`
  - Samagra Gulati — `S24CSEU0451`

---

## Slide 2: Problem Statement & Motivation
- **Goal:** Classify Hindi (Devanagari) and Bengali climate-change statements into three stances:
  - **Against** (`0`) | **Favour** (`1`) | **Neutral** (`2`)
- **Why It Matters:**
  - Climate discourse in Indic languages is underrepresented in NLP despite massive regional impact.
- **Core Challenges:**
  - **Data Leakage:** Parallel Hindi–Bengali translations, exact duplicates, and synthetic templates can leak across splits.
  - **Noisy Crowd Labels:** Multiple worker annotations (`worker_0`–`worker_7`) with disagreement and ties.
  - **Generalization:** Avoiding overfitting to synthetic templates while fitting large models in 8 GB VRAM.

---

## Slide 3: Dataset Overview (`9,200` Samples)
- **Source 1 — `output.csv` (2,300 pairs $\rightarrow$ 4,600 rows):**
  - Unpivoted `sentence_hi` & `sentence_bn` (`translated_gwsd`), `guid`, `in_held_out_test` (200 `True`, 2,100 `False`), and 8 worker votes (`worker_0`–`worker_7`).
- **Source 2 — `GWSD_Hindi_Bengali_4600_mixed.csv` (4,600 rows):**
  - 2,300 Hindi + 2,300 Bengali (`3,600` `synthetic` + `1,000` `human_labelled`), zero missing values.
  - Labels: *Against* (1,500), *Favour* (1,560), *Neutral* (1,540).
- **Unified Corpus (`combined_hindi_bengali.csv`):**
  - **9,200 total rows** (4,600 Hindi, 4,600 Bengali) with **0** exact text overlap between sources.

---

## Slide 4: Leakage-Free Splitting & Generalization Controls
- **Union-Find Grouping (`group_id`) + `StratifiedGroupKFold` (`random_state=42`):**
  1. Same `guid` $\rightarrow$ Hindi & Bengali translation pairs stay together.
  2. Same normalized text (`normalize_text`) $\rightarrow$ duplicates stay together.
  3. Same `(language, 3-word suffix template)` for `synthetic` rows $\rightarrow$ no template leakage.
  4. All 200 `in_held_out_test == True` `guid`s (400 rows) locked into `test`.
- **Verified Zero Leakage:**
  - **0** groups spanning splits | **0** normalized sentence overlap | **0** synthetic template overlap.
- **Split Sizes:**
  - `train`: **6,656** (deduplicated inside `train` only to **6,545**) | `val`: **1,266** | `test`: **1,278**
- **Training Controls:**
  - Soft-label cross-entropy over worker votes; `synthetic` rows downweighted (`0.45` vs. `1.0`); checkpoints selected by `val` **non-synthetic Macro-F1**.

---

## Slide 5: 3-Layer System Architecture
1. **Layer 1 (Baseline):** Skip-gram `Word2Vec` (`200d`, IDF-weighted pooling) + Calibrated `Linear SVM` (+ `TF-IDF char_wb` reference).
2. **Layer 2 (Base Transformers):**
   - `ai4bharat/IndicBERTv2-MLM-only` (Indic-pretrained)
   - `FacebookAI/xlm-roberta-base` (multilingual)
   - **Soft Ensemble** ($0.60 \cdot \text{IndicBERTv2} + 0.40 \cdot \text{XLM-R-Base}$)
3. **Layer 2+ (Upgraded Transformer):** `FacebookAI/xlm-roberta-large` with **QKV LoRA** (`r=16`, `0.61%` trainable params) + **Hard-Negative Weighting** (`518` misclassified `1.75x`, `1,042` borderline `1.35x`).
4. **Layer 3 (QLoRA LLM):** `Qwen/Qwen2.5-1.5B-Instruct` with **4-bit NF4 QLoRA** (`1.18%` trainable params, 3-way next-token logits).
5. **Final Production Model:** `XLM-R-Large (0.40) + Layer 2 Soft Ensemble (0.60)` tuned on `val`.

---

## Slide 6: Experimental Results (`test` Split — 1,278 Samples)

| Layer | Model | Accuracy | Macro-F1 | Non-Syn F1 | Hindi F1 | Bengali F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Layer 1 | `Word2Vec + Linear SVM` | 63.22% | 0.6097 | 0.5756 | 0.5795 | 0.6382 |
| Layer 1 (Ref) | `TF-IDF + Linear SVM` | 66.90% | 0.6479 | 0.6588 | — | — |
| Layer 2 | `IndicBERTv2` | 77.00% | 0.7695 | 0.6938 | 0.7824 | 0.7568 |
| Layer 2 | `XLM-R-Base` | 76.29% | 0.7615 | 0.6758 | 0.7678 | 0.7553 |
| Layer 2 | `Soft Ensemble` | **78.01%** | 0.7795 | 0.7032 | 0.7890 | **0.7703** |
| Layer 2+ | `XLM-R-Large` (Hard Negs) | 75.35% | 0.7542 | 0.6892 | 0.7700 | 0.7391 |
| Layer 3 | `Qwen2.5-1.5B QLoRA` | 68.54% | 0.6760 | 0.5915 | 0.6547 | 0.6982 |
| **Production** | **`XLM-R-Large + L2 Ens`** | 77.93% | **0.7803** | **0.7088** | **0.7996** | 0.7618 |

---

## Slide 7: Why Did Transformers Outperform the QLoRA LLM?
- **Bidirectional Attention vs. Causal Decoding:**
  - `IndicBERTv2` & `XLM-R` attend left-and-right simultaneously—ideal for short-text classification.
  - `Qwen2.5-1.5B` is a left-to-right causal decoder designed for generation.
- **Indic Script Representation:**
  - `IndicBERTv2` is pretrained specifically on Indian languages (Devanagari & Bengali); `Qwen2.5-1.5B` is English/Chinese-heavy.
- **Adaptation & Overfitting:**
  - Full fine-tuning of compact encoders (`110M`–`278M`) fits ~6.5k samples cleanly; `Qwen` 4-bit QLoRA (`1.18%` trainable params) peaked at Epoch 1 (`val` Macro-F1 `0.7602`) and slipped by Epoch 2 (`0.7358`).

---

## Slide 8: Unseen Data Generalization (Zero Text Overlap)
- **Unseen Dataset 1 (150 Parallel Rows: 75 Hindi + 75 Bengali, 0/150 overlap):**
  - Measured **HI–BN Cross-Lingual Consistency** (% of translation pairs with identical stance):
    - `Layer 1 (W2V + SVM)`: **56.00%**
    - `Layer 3 (Qwen QLoRA)`: **74.67%**
    - `Layer 2 (XLM-R-Base)`: **81.33%**
    - `Layer 2 (Soft Ensemble)`: **86.67%**
    - `Layer 2+ (XLM-R-Large)`: **88.00%**
    - **`Final Production`**: **92.00%** (69 / 75 pairs match!)
- **Unseen Dataset 2 (200 Policy/Reporting Rows, 0/200 overlap):**
  - `Final Production`: `67` Against, `48` Favour, `85` Neutral (90.5%–92.5% agreement with Transformer layers).

---

## Slide 9: Live Deployment & Evaluation Interface (`app.py`)
- **Gradio Web UI & API:**
  - Title: *Detecting Stance in Media on Global Warming for Indic Languages*
- **Evaluation-Ready Workflow:**
  1. Upload `input.csv` (`Id`, `text`).
  2. Enter **Group ID** and select **Model / Technique** (`Final Production`, `All of Above`, or any individual layer).
  3. Download **`output_<group_id>.csv`** (`Id`, `label`) preserving exact IDs and row order.
- **Hardware:** Runs on NVIDIA RTX 4060 (8 GB VRAM) with graceful CPU fallback.

---

## Slide 10: Conclusion & Future Work
- **Key Takeaways:**
  - Leakage-free grouping + synthetic downweighting (`0.45`) + soft worker labels prevent inflated metrics and boost real-world generalization.
  - **Final Production Ensemble** achieves **0.7803 Macro-F1** on `test` and **92.00% cross-lingual consistency** on unseen data.
- **Future Work:**
  - Scale to larger Indic-pretrained LLMs (7B+), add cross-lingual contrastive loss, and calibrate uncertainty-based abstention for ambiguous crowd labels.

---

## Slide 11: Suggested Speaker Split (4 Team Members)
- **Sharad Acharya (`S24CSEU0494`):** Slides 1–3 (Problem, Motivation & Dataset Unification)
- **Shivankar Sharma (`S24CSEU0509`):** Slides 4–5 (Leakage-Free Splitting & 3-Layer Architecture)
- **Saksham Sahore (`S24CSEU0447`):** Slides 6–7 (Test Results, Ablations & Encoder vs. LLM Analysis)
- **Samagra Gulati (`S24CSEU0451`):** Slides 8–10 (Unseen Generalization, Live UI Demo & Conclusion)

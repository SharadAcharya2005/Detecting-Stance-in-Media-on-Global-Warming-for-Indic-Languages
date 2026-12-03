---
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

---
title: Detecting Stance in Media on Global Warming for Indic Languages
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---

# Detecting Stance in Media on Global Warming for Indic Languages

Bilingual Hindi & Bengali climate-change stance classification (`Against`, `Favour`, `Neutral`) using a 3-layer pipeline:

- **Layer 1:** Word2Vec + Linear SVM
- **Layer 2:** IndicBERTv2 + XLM-R-Base Soft Ensemble
- **Layer 2+:** XLM-RoBERTa-Large (Bilingual + Hard Negatives, LoRA)
- **Layer 3:** Bilingual Qwen2.5-1.5B QLoRA *(GPU)*
- **Final Production Model:** XLM-R-Large + Layer 2 Soft Ensemble

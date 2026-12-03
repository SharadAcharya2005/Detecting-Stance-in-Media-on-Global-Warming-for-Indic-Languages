# Architecture & Complete Folder Structure

**Project:** Detecting Stance in Media on Global Warming for Indic Languages (Hindi & Bengali)  
**GitHub:** https://github.com/SharadAcharya2005/Detecting-Stance-in-Media-on-Global-Warming-for-Indic-Languages

---

## 1. End-to-End Architecture

![Proposed Multi-Layer Bilingual Architecture](model_architecture_diagram.png)

```mermaid
flowchart LR
    IN["Input CSV / Text\n(Hindi & Bengali)"] --> DP["Data Pipeline (src/data_pipeline.py)\nNFC Norm · Union-Find Split\nSoft Worker Labels · Synthetic Weight 0.45"]

    DP --> L1["Layer 1: Baseline\nWord2Vec (200d) + Linear SVM\n(Test F1: 0.6097)"]
    DP --> L2A["Layer 2: IndicBERTv2\n12L Indic Encoder\n(Test F1: 0.7695)"]
    DP --> L2B["Layer 2: XLM-R-Base\n12L Multilingual\n(Test F1: 0.7615)"]
    DP --> L3["Layer 3: Qwen2.5-1.5B\n4-bit NF4 QLoRA\n(Test F1: 0.6760)"]

    L2A --> SE["Layer 2 Soft Ensemble\n0.60 Indic + 0.40 XLM-R\n(Test F1: 0.7795)"]
    L2B --> SE

    SE -- "Hard-Negative Mining\n(518 hard 1.75x, 1,042 borderline 1.35x)" --> L2P["Layer 2+: XLM-R-Large\nQKV LoRA (r=16, 0.61%)\n(Test F1: 0.7542)"]

    SE --> FPE["Final Production Ensemble\n0.60 Layer2 + 0.40 XLM-R-Large\n(Test Macro-F1: 0.7803)"]
    L2P --> FPE
    FPE --> OUT["Gradio Web UI & API (app.py)\ninput.csv -> output_<group_id>.csv"]
```

---

## 2. Complete Project Folder Structure

```text
nlp new/
├── app.py                                      # Gradio Web UI & API (supports --share, Final Production & All of Above)
├── ARCHITECTURE.md                             # This architecture & folder reference
├── README.md                                   # Repository overview & Space metadata
├── requirements.txt                            # Python dependencies
├── LICENSE                                     # Project license
├── .gitignore                                  # Excludes caches, temp UI predictions, and 1.06 GB Layer 2 weights
├── model_architecture_diagram.png              # 300 DPI publication-style architecture block diagram
├── Technical_Report_Indic_Climate_Stance.md    # Full 6-page research paper with citations [1]-[9]
├── Presentation_Slides_Indic_Climate_Stance.md # 11-slide team presentation deck
├── Detecting Stance in Media on Global Warming for Indic Languages.docx
├── Overall_Dataset_Summary.docx
├── How to Deploy an ML.docx
│
├── src/                                        # Modular 3-layer training, inference & diagram code
│   ├── data_pipeline.py                        # Shared loader, NFC normalization, soft worker labels, synthetic weights
│   ├── transformer_utils.py                    # Soft-label weighted trainer, LoRA support, val non-synthetic checkpointing
│   ├── layer1_baseline.py                      # Layer 1: Skip-gram Word2Vec (200d) + Calibrated LinearSVC (+ TF-IDF ref)
│   ├── layer2_transformers.py                  # Layer 2: IndicBERTv2, XLM-R-Base & val-tuned Soft Ensemble
│   ├── layer2_plus_xlmr_large.py               # Layer 2+: Hard-negative mining + XLM-RoBERTa-Large QKV LoRA
│   ├── layer3_qlora_llm.py                     # Layer 3: Bilingual Qwen2.5-1.5B-Instruct 4-bit NF4 QLoRA
│   ├── final_production_ensemble.py            # Val-tuned Final Production Ensemble + tau threshold search
│   ├── predict_unseen.py                       # Batch inference across all 7 models on unseen CSVs
│   └── generate_architecture_diagram.py        # Renders model_architecture_diagram.png
│
├── NewDatasetCombined/                         # Leakage-free unified dataset & unseen test files
│   ├── combined_hindi_bengali.csv              # 9,200 rows (4,600 Hindi + 4,600 Bengali) with group_id & split
│   ├── dataset_audit_report.csv                # Per-row group_id, group_reason, and split audit map
│   ├── dataset_validation_report.txt           # Automated leakage & distribution verification report
│   ├── output.csv                              # Source 1: 2,300 bilingual pairs with worker_0..worker_7
│   ├── GWSD_Hindi_Bengali_4600_mixed.csv       # Source 2: 4,600 mixed rows (3,600 synthetic + 1,000 human_labelled)
│   ├── unseen_data.csv                         # Unseen Set 1: 150 parallel HI/BN rows (0/150 overlap)
│   └── unseen_data_2.csv                       # Unseen Set 2: 200 policy/neutral HI/BN rows (0/200 overlap)
│
├── outputs/                                    # Saved checkpoints, adapters, probabilities, metrics & predictions
│   ├── layer1/
│   │   ├── word2vec.model                      # Trained Skip-gram Word2Vec model
│   │   ├── w2v_linear_svm.joblib               # Calibrated LinearSVC classifier
│   │   ├── tfidf_idf.joblib                    # Precomputed IDF weights for standalone inference
│   │   ├── w2v_val_probs.npy / w2v_test_probs.npy
│   │   └── metrics.json
│   ├── layer2/
│   │   ├── indicbertv2/                        # IndicBERTv2 probs & best_model/ (tokenizer + config; weights gitignored)
│   │   ├── xlmr_base/                          # XLM-R-Base probs & best_model/ (tokenizer + config; weights gitignored)
│   │   ├── ensemble_train_probs.npy / ensemble_val_probs.npy / ensemble_test_probs.npy
│   │   └── metrics.json
│   ├── layer2_plus/
│   │   ├── xlmr_large/best_model/              # QKV LoRA adapter (13.04 MB) + tokenizer + probs
│   │   └── metrics.json
│   ├── layer3/
│   │   ├── qwen25_15b_qlora/                   # 4-bit QLoRA adapter (70.49 MB) + tokenizer + probs
│   │   └── metrics.json
│   ├── final_production/
│   │   ├── val_probs.npy / test_probs.npy
│   │   ├── test_predictions.csv                # Held-out test predictions (1,278 rows)
│   │   └── metrics.json
│   ├── unseen_predictions.csv / unseen_summary.json
│   ├── unseen_predictions_2.csv / unseen_summary_2.json
│   └── ui_predictions/                         # Generated output_<group_id>.csv files from Gradio UI
│
├── Datasets/                                   # Earlier milestone translation & prep notebooks/TSVs
├── Traditional ML/                             # Earlier milestone traditional ML notebooks
├── Transformer ML/                             # Earlier milestone transformer notebooks
└── Results/                                    # Earlier milestone comparison sheets & progress report
```

---

## 3. Verified Model Performance (`test` Split — 1,278 Samples)

| Layer | Model | Accuracy | Macro-F1 | Non-Syn F1 | Hindi F1 | Bengali F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Layer 1 | `Word2Vec + Linear SVM` | 63.22% | 0.6097 | 0.5756 | 0.5795 | 0.6382 |
| Layer 1 (Ref) | `TF-IDF (char_wb) + SVM` | 66.90% | 0.6479 | 0.6588 | — | — |
| Layer 2 | `IndicBERTv2` | 77.00% | 0.7695 | 0.6938 | 0.7824 | 0.7568 |
| Layer 2 | `XLM-R-Base` | 76.29% | 0.7615 | 0.6758 | 0.7678 | 0.7553 |
| Layer 2 | `Soft Ensemble` (`w=0.60`) | **78.01%** | 0.7795 | 0.7032 | 0.7890 | **0.7703** |
| Layer 2+ | `XLM-R-Large` (Hard Negs) | 75.35% | 0.7542 | 0.6892 | 0.7700 | 0.7391 |
| Layer 3 | `Qwen2.5-1.5B QLoRA` | 68.54% | 0.6760 | 0.5915 | 0.6547 | 0.6982 |
| **Final** | **`XLM-R-Large (0.40) + L2 (0.60)`** | 77.93% | **0.7803** | **0.7088** | **0.7996** | 0.7618 |

---

## 4. Quick Commands

```powershell
# 1. Train full 3-layer pipeline (in order)
python -m src.layer1_baseline
python -m src.layer2_transformers
python -m src.layer2_plus_xlmr_large
python -m src.layer3_qlora_llm
python -m src.final_production_ensemble

# 2. Run batch inference on an unseen CSV
python -m src.predict_unseen --input NewDatasetCombined/unseen_data.csv --output-csv outputs/unseen_predictions.csv --output-json outputs/unseen_summary.json

# 3. Launch Web UI (local or public --share link)
python app.py
python app.py --share
```

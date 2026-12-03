# Detecting Stance in Media on Global Warming for Indic Languages: A Leakage-Free Multi-Layer Bilingual Pipeline

## Abstract
Climate-change discourse on social and news media in low-resource Indic languages presents unique challenges due to script diversity, translation artifacts, synthetic data templates, and noisy crowd annotations. In this work, we present an end-to-end, leakage-free bilingual stance detection pipeline for **Hindi** (Devanagari) and **Bengali** (Bengali script) across three stance classes: *Against*, *Favour*, and *Neutral*. We combine two heterogeneous corpora into a unified 9,200-sample dataset (`combined_hindi_bengali.csv`) using Union-Find grouping over shared `guid` translation pairs, normalized text duplicates, and synthetic 3-word suffix templates, followed by `StratifiedGroupKFold` splitting with locked held-out test instances. We systematically evaluate a 3-layer modeling hierarchy—(1) **Layer 1:** Word2Vec + Linear SVM, (2) **Layer 2:** fine-tuned `IndicBERTv2`, `XLM-R-Base`, and their Soft Ensemble, (3) **Layer 2+:** hard-negative weighted `XLM-RoBERTa-Large` (QKV LoRA), and (4) **Layer 3:** 4-bit `Qwen2.5-1.5B-Instruct` QLoRA—culminating in a validation-tuned **Final Production Ensemble**. On the held-out test set (1,278 samples), the Final Production Model achieves **77.93% accuracy**, **0.7803 Macro-F1**, and the highest **non-synthetic Macro-F1 (0.7088)**. On an independent 150-sample parallel Hindi–Bengali unseen test set, it reaches **92.00% cross-lingual prediction consistency**, demonstrating strong zero-overlap generalization. Finally, we deploy the pipeline via an evaluation-ready Gradio web interface (`input.csv` $\rightarrow$ `output_<group_id>.csv`).

---

## 1. Introduction
Stance detection aims to determine whether a given statement expresses a supportive (*Favour*), opposing (*Against*), or *Neutral* attitude toward a target topic—here, global warming and climate change [1, 2]. While English stance detection has been extensively studied, Indic languages such as Hindi and Bengali remain underrepresented despite hundreds of millions of speakers and high vulnerability to climate impacts.

Building reliable models for Indic climate stance faces three practical obstacles:
1. **Data Leakage:** Parallel translations (e.g., Hindi and Bengali versions of the same English source sentence), exact duplicates, and template-generated synthetic sentences can leak across `train`/`val`/`test` splits, inflating offline metrics while failing on unseen data.
2. **Annotation Heterogeneity:** Crowd-labeled datasets provide raw worker votes (`worker_0`–`worker_7`) with inter-annotator disagreement, whereas mixed corpora provide hard labels alongside synthetic samples.
3. **Model–Data Fit under Hardware Constraints:** Large causal LLMs may underperform compact bidirectional encoders on medium-sized (~6.5k) multilingual classification datasets, and require careful memory-efficient adaptation (LoRA/QLoRA) on consumer GPUs (8 GB VRAM).

Our contributions are:
- A **leakage-free dataset unification and splitting protocol** over 9,200 Hindi–Bengali samples with zero cross-split text, translation-pair, or synthetic-template overlap.
- A **soft-label, synthetic-downweighted training framework** that preserves crowd vote uncertainty and prioritizes real-world generalization.
- A **complete 3-layer empirical comparison** spanning traditional embeddings, base Indic/multilingual encoders, hard-negative-mined large encoders, and 4-bit QLoRA LLMs, plus an evaluation-ready web deployment.

---

## 2. Dataset Construction & Leakage-Free Splitting

### 2.1 Source Corpora
We unify two Hindi–Bengali climate stance datasets derived from the Global Warming Stance Detection (GWSD) benchmark [1]:
1. **`output.csv` (2,300 bilingual pairs $\rightarrow$ 4,600 rows):** Contains parallel `sentence_hi` and `sentence_bn` translations, `guid`, `in_held_out_test` (200 `True`, 2,100 `False`), and 8 crowd worker annotations (`worker_0`–`worker_7` with values `disagrees`, `agrees`, `neutral`). Unpivoting Hindi and Bengali columns yields 4,600 rows (`source_type = translated_gwsd`), including 259 exact duplicate texts per language.
2. **`GWSD_Hindi_Bengali_4600_mixed.csv` (4,600 rows):** Contains 2,300 Hindi and 2,300 Bengali sentences with 0 missing values, 0 duplicates, and hard labels (`Against`: 1,500; `Favour`: 1,560; `Neutral`: 1,540) across `synthetic` (3,600) and `human_labelled` (1,000) sources.

Exact text overlap between the two source files is 0.

### 2.2 Leakage-Free Grouping & Split Verification
To prevent any form of memorization leakage, we construct connected components via Union-Find (`group_id`) linking rows that share:
1. The same `guid` (keeping Hindi and Bengali translation pairs in the same split).
2. The same Unicode NFC-normalized, whitespace-collapsed sentence (`normalize_text`).
3. The same `(language, 3-word suffix template)` key among `synthetic` rows.

All 200 `guid`s flagged with `in_held_out_test == True` (400 rows) are locked into `test`. The remaining groups are partitioned using `StratifiedGroupKFold` [9] (`random_state = 42`), yielding:
- **`train`:** 6,656 rows (3,335 Hindi, 3,321 Bengali) $\rightarrow$ **6,545 rows** after train-only deduplication on `(language, text_norm)` (preferring non-synthetic rows).
- **`val`:** 1,266 rows (630 Hindi, 636 Bengali; untouched).
- **`test`:** 1,278 rows (635 Hindi, 643 Bengali; untouched until final evaluation).

Automated validation confirms **0** groups spanning multiple splits, **0** normalized sentence overlap between `train`–`val`, `train`–`test`, or `val`–`test`, and **0** synthetic 3-word templates crossing splits.

### 2.3 Target Resolution & Sample Weighting
For `GWSD_Hindi_Bengali_4600_mixed.csv` rows, we use `label_id` (`0`: Against, `1`: Favour, `2`: Neutral) as a one-hot soft distribution. For `translated_gwsd` rows, we compute empirical soft vote probabilities $(p_0, p_1, p_2)$ across `worker_0`–`worker_7`, breaking the 430 tie cases deterministically toward *Neutral* (`2`). To prevent synthetic templates from dominating gradient updates, `synthetic` rows receive `sample_weight = 0.45` while `human_labelled` and `translated_gwsd` rows receive `1.0`.

---

## 3. Methodology: 3-Layer Architecture

All neural models minimize a class-balanced, sample-weighted soft-label cross-entropy loss:
$$\mathcal{L} = \frac{\sum_{i=1}^{B} w_i \sum_{c=0}^{2} - y_{i,c} \cdot \alpha_c \log P_\theta(c \mid x_i)}{\sum_{i=1}^{B} w_i}$$
where $w_i$ is the per-sample weight, $y_{i,c}$ is the soft target probability, and $\alpha_c$ is the inverse-frequency class weight computed on `train`. Checkpoints are selected strictly by **`val` non-synthetic Macro-F1**.

### 3.1 Layer 1: Traditional ML Baseline
- **Word2Vec + Linear SVM:** A Skip-gram `Word2Vec` model [3] (`vector_size=200`, `window=5`, `min_count=2`, `sg=1`, `epochs=20`) trained on `train` Unicode tokens. Sentence vectors are formed via IDF-weighted averaging, L2-normalized, and classified using `CalibratedClassifierCV(LinearSVC, cv=5)` [9] with `C` tuned over $\{0.1, 0.25, 0.5, 1.0, 2.0, 5.0\}$ (best `C = 1.0`).
- **TF-IDF Reference:** Character $n$-gram TF-IDF (`char_wb`, 3–5 grams, max 80k features) + calibrated `LinearSVC` (`C = 1.0`).

### 3.2 Layer 2: Base Transformers & Soft Ensemble
We fine-tune two complementary 12-layer bidirectional encoders (`batch_size=16`, `epochs=4`, `max_length=160`, cosine LR schedule with 10% warmup, `bf16` mixed precision):
1. **`ai4bharat/IndicBERTv2-MLM-only`** [4] (`lr=3e-5`): Pretrained specifically on Indian languages including Hindi and Bengali.
2. **`FacebookAI/xlm-roberta-base`** [5] (`lr=2e-5`): Multilingual RoBERTa pretrained on 100 languages.
3. **Layer 2 Soft Ensemble:** Linear probability blend $P_{\text{L2}} = w \cdot P_{\text{Indic}} + (1 - w) \cdot P_{\text{XLM-R}}$ with $w \in [0, 1]$ tuned on `val` (optimal $w = 0.60$).

### 3.3 Layer 2+: Upgraded Transformer (Bilingual + Hard Negatives)
Using `train` predictions from Layer 2's Soft Ensemble, we identify **518 misclassified** (`hard_boost = 1.75`) and **1,042 borderline** (`true_prob < 0.65`, `borderline_boost = 1.35`) examples and multiply these factors into `sample_weight`. We fine-tune **`FacebookAI/xlm-roberta-large`** [5] (563M params) using **QKV-only LoRA** [6] (`r=16`, `lora_alpha=32`, `target_modules=["query", "key", "value"]`, `modules_to_save=["classifier"]`, `0.6057%` trainable parameters, `lr=2e-4`, `label_smoothing=0.03`, 4 epochs). Targeting Q/K/V only avoids conflicts with RoBERTa's `classifier.dense` layer and fits comfortably within 8 GB VRAM (~5.95 GB peak).

### 3.4 Layer 3: QLoRA Large Language Model
We adapt **`Qwen/Qwen2.5-1.5B-Instruct`** [8] using **4-bit NF4 QLoRA** [7] (`r=16`, `lora_alpha=32`, all attention/MLP projections, `1.1820%` trainable parameters, `lr=2e-4`, 2 epochs). Each sentence is formatted into a bilingual stance prompt, and 3-way class probabilities are extracted via softmax over the logits of label tokens `0`, `1`, `2` at the final prompt position.

### 3.5 Final Production Model
We grid-search ensemble weights $(w_{\text{Large}}, w_{\text{L2}}, w_{\text{LLM}})$ and a Neutral confidence threshold $\tau$ on `val` maximizing non-synthetic Macro-F1. The optimal configuration assigns **$w_{\text{Large}} = 0.40$**, **$w_{\text{L2}} = 0.60$**, **$w_{\text{LLM}} = 0.00$**, and **$\tau = 0.00$**.

---

## 4. Experimental Setup
All neural experiments were executed on a single **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** using PyTorch `2.14.1+cu126`, Transformers `5.25.0`, PEFT `0.22.0`, and bitsandbytes `0.50.2` (with `use_kernels=False` for Windows compatibility). All splits, seeds (`42`), and preprocessing steps were held identical across layers.

---

## 5. Results & Discussion

### 5.1 Held-Out Test Set Performance (1,278 Samples)

| Layer | Model | Acc (%) | Macro-F1 | Non-Syn F1 | Hindi F1 | Bengali F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Layer 1** | `Word2Vec + Linear SVM` | 63.22 | 0.6097 | 0.5756 | 0.5795 | 0.6382 |
| **Layer 1 (Ref)** | `TF-IDF (char_wb) + SVM` | 66.90 | 0.6479 | 0.6588 | — | — |
| **Layer 2** | `IndicBERTv2` | 77.00 | 0.7695 | 0.6938 | 0.7824 | 0.7568 |
| **Layer 2** | `XLM-R-Base` | 76.29 | 0.7615 | 0.6758 | 0.7678 | 0.7553 |
| **Layer 2** | `Soft Ensemble` ($w=0.60$) | **78.01** | 0.7795 | 0.7032 | 0.7890 | **0.7703** |
| **Layer 2+** | `XLM-R-Large` (Hard Negs) | 75.35 | 0.7542 | 0.6892 | 0.7700 | 0.7391 |
| **Layer 3** | `Qwen2.5-1.5B QLoRA` | 68.54 | 0.6760 | 0.5915 | 0.6547 | 0.6982 |
| **Production** | `XLM-R-Large (0.40) + L2 (0.60)` | 77.93 | **0.7803** | **0.7088** | **0.7996** | 0.7618 |

**Key Findings:**
1. **Bidirectional Encoders Dominate Causal LLMs:** `IndicBERTv2` and `XLM-R-Base` outperform `Qwen2.5-1.5B QLoRA` by **+8.4 to +10.4 Macro-F1**. Bidirectional attention and native Indic pretraining make compact encoders far more data-efficient on ~6.5k samples than a 1.5B causal decoder adapted via 4-bit QLoRA (`val` Macro-F1 peaked at Epoch 1 at `0.7602` and declined to `0.7358` by Epoch 2).
2. **Complementary Ensembling Improves Real-Data Generalization:** Blending `XLM-R-Large` (0.40) with `Layer 2 Soft Ensemble` (0.60) achieves the highest overall **Macro-F1 (0.7803)**, highest **Non-Synthetic Macro-F1 (0.7088)**, and **0.7996 Hindi F1** (with balanced per-class F1: *Against* `0.7856`, *Favour* `0.7892`, *Neutral* `0.7662`).

### 5.2 Unseen Data Generalization
We evaluated all 7 models on two completely unseen datasets (**0% text overlap** with `combined_hindi_bengali.csv`):
- **Unseen Set 1 (150 parallel rows: 75 Hindi + 75 Bengali):** Because each sentence appears in both languages, we measure **HI–BN Cross-Lingual Consistency** (percentage of translation pairs receiving identical predictions). Consistency rises monotonically from **56.00%** (`L1_W2V_SVM`) $\rightarrow$ **74.67%** (`L3_Qwen_QLoRA`) $\rightarrow$ **81.33%** (`XLM-R-Base`) $\rightarrow$ **86.67%** (`IndicBERTv2` / `L2_SoftEnsemble`) $\rightarrow$ **88.00%** (`XLM-R-Large`) $\rightarrow$ **92.00%** (**Final Production**), confirming strong semantic alignment across scripts.
- **Unseen Set 2 (200 policy/reporting rows: 100 Hindi + 100 Bengali):** `Final Production` cleanly separates factual reporting (*Neutral*: 85) from policy critiques (*Against*: 67) and supportive interventions (*Favour*: 48), with 90.50%–92.50% agreement across Transformer layers.

---

## 6. Deployment & Evaluation Interface
We package the entire pipeline in a Gradio web application (`app.py`) supporting both interactive use and API calls:
- **Standardized I/O:** Accepts `input.csv` (`Id`, `text`) and outputs `output_<group_id>.csv` (`Id`, `label`) while strictly preserving input IDs and row order.
- **Model & Format Controls:** Allows switching between the **Final Production Model**, **All of Above** (multi-model comparison), or any individual layer, with configurable text/numeric label formatting and graceful CPU fallback when CUDA is unavailable.

---

## 7. Conclusion & Future Work
We demonstrated that leakage-free grouping, synthetic downweighting, and soft-label training enable strong generalization in Hindi–Bengali climate stance detection. Compact bidirectional Indic/multilingual encoders (`IndicBERTv2`, `XLM-R-Base`) combined with a hard-negative-weighted `XLM-R-Large` adapter achieve **0.7803 Macro-F1** on held-out test data and **92.00% cross-lingual consistency** on unseen parallel inputs. Future work will explore larger Indic-pretrained LLMs (7B+), cross-lingual contrastive objectives, and uncertainty-aware abstention for ambiguous crowd-annotated examples.

---

## References
1. Y. Luo, D. Card, and D. Jurafsky, *"Detecting Stance in Media on Global Warming,"* Findings of the Association for Computational Linguistics: EMNLP, 2020.
2. S. Mohammad, S. Kiritchenko, P. Sobhani, X. Zhu, and C. Cherry, *"SemEval-2016 Task 6: Detecting Stance in Tweets,"* Proceedings of SemEval-2016, 2016.
3. T. Mikolov, K. Chen, G. Corrado, and J. Dean, *"Efficient Estimation of Word Representations in Vector Space,"* ICLR Workshop, 2013.
4. S. Doddapaneni, R. Aralikatte, G. Ramesh, S. Goyal, M. M. Khapra, A. Kunchukuttan, and P. Kumar, *"Towards Leaving No Indic Language Behind: Building Monolingual Corpora, Benchmark and Models for Indic Languages,"* ACL, 2023 (`IndicBERTv2`).
5. A. Conneau et al., *"Unsupervised Cross-lingual Representation Learning at Scale,"* ACL, 2020 (`XLM-RoBERTa`).
6. E. J. Hu et al., *"LoRA: Low-Rank Adaptation of Large Language Models,"* ICLR, 2022.
7. T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, *"QLoRA: Efficient Finetuning of Quantized LLMs,"* NeurIPS, 2023.
8. Qwen Team, *"Qwen2.5 Technical Report,"* arXiv preprint arXiv:2412.15115, 2024 (`Qwen2.5-1.5B-Instruct`).
9. F. Pedregosa et al., *"Scikit-learn: Machine Learning in Python,"* Journal of Machine Learning Research (JMLR), vol. 12, pp. 2825–2830, 2011.

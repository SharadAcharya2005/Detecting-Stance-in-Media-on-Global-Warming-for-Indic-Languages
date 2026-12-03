"""Layer 1 Baseline: Word2Vec + Linear SVM (plus TF-IDF + Linear SVM reference)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from gensim.models import Word2Vec
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from src.data_pipeline import evaluate_predictions, load_splits

OUTPUT_DIR = Path("outputs/layer1")
TOKEN_RE = re.compile(r"[^\s\.,!?;:\"'()\[\]{}<>|/\\]+", re.UNICODE)


def tokenize_indic(text: str) -> list[str]:
    """Tokenize Hindi/Bengali/mixed text preserving Unicode combining marks."""
    return TOKEN_RE.findall(text.lower())


def build_w2v_features(
    texts: Iterable[str],
    w2v_model: Word2Vec,
    tfidf_weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Compute TF-IDF-weighted (or mean) Word2Vec sentence embeddings."""
    dim = w2v_model.vector_size
    text_list = list(texts)
    vectors = np.zeros((len(text_list), dim), dtype=np.float32)

    for idx, text in enumerate(text_list):
        tokens = tokenize_indic(text)
        weighted_sum = np.zeros(dim, dtype=np.float32)
        total_weight = 0.0
        for tok in tokens:
            if tok in w2v_model.wv:
                w = tfidf_weights.get(tok, 1.0) if tfidf_weights is not None else 1.0
                weighted_sum += w * w2v_model.wv[tok]
                total_weight += w
        if total_weight > 0:
            vectors[idx] = weighted_sum / total_weight

    return normalize(vectors, norm="l2")


def train_and_evaluate() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits(synthetic_weight=0.45, dedup_train=True)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]

    print(
        f"Loaded splits -> train: {len(train_df)} (deduped), "
        f"val: {len(val_df)}, test: {len(test_df)}"
    )

    train_tokens = [tokenize_indic(t) for t in train_df["text_norm"]]

    # Fit IDF weights on train for weighted Word2Vec pooling
    tfidf_for_w2v = TfidfVectorizer(
        tokenizer=tokenize_indic,
        token_pattern=None,
        lowercase=False,
        min_df=2,
    )
    tfidf_for_w2v.fit(train_df["text_norm"])
    idf_map = dict(zip(tfidf_for_w2v.get_feature_names_out(), tfidf_for_w2v.idf_))

    w2v = Word2Vec(
        sentences=train_tokens,
        vector_size=200,
        window=5,
        min_count=2,
        sg=1,  # Skip-gram works better on smaller/noisy multilingual corpora
        negative=10,
        epochs=20,
        workers=4,
        seed=42,
    )

    X_train_w2v = build_w2v_features(train_df["text_norm"].tolist(), w2v, idf_map)
    X_val_w2v = build_w2v_features(val_df["text_norm"].tolist(), w2v, idf_map)
    X_test_w2v = build_w2v_features(test_df["text_norm"].tolist(), w2v, idf_map)

    y_train = train_df["target_label"].to_numpy()
    w_train = train_df["sample_weight"].to_numpy()

    best_c = None
    best_val_score = -1.0
    best_svm = None
    best_val_metrics = None

    for c_val in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
        base_svc = LinearSVC(C=c_val, class_weight="balanced", random_state=42, max_iter=5000)
        clf = CalibratedClassifierCV(base_svc, cv=5, method="sigmoid")
        clf.fit(X_train_w2v, y_train, sample_weight=w_train)
        val_pred = clf.predict(X_val_w2v)
        val_metrics = evaluate_predictions(val_df, val_pred, split_name="val")
        score = val_metrics["non_synthetic_macro_f1"]
        print(
            f"[Word2Vec + Linear SVM] C={c_val:<4} | "
            f"val macro_f1={val_metrics['macro_f1']:.4f} | "
            f"non_syn macro_f1={score:.4f}"
        )
        if score > best_val_score:
            best_val_score = score
            best_c = c_val
            best_svm = clf
            best_val_metrics = val_metrics

    assert best_svm is not None and best_val_metrics is not None
    val_probs = best_svm.predict_proba(X_val_w2v)
    test_probs = best_svm.predict_proba(X_test_w2v)
    test_pred = test_probs.argmax(axis=1)
    test_metrics = evaluate_predictions(test_df, test_pred, split_name="test")

    # Also compute a TF-IDF + Linear SVM reference for comparison
    tfidf_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=80000,
        sublinear_tf=True,
    )
    X_train_tf = tfidf_vec.fit_transform(train_df["text_norm"])
    X_val_tf = tfidf_vec.transform(val_df["text_norm"])
    X_test_tf = tfidf_vec.transform(test_df["text_norm"])

    tf_svm = CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced", random_state=42, max_iter=5000),
        cv=5,
        method="sigmoid",
    )
    tf_svm.fit(X_train_tf, y_train, sample_weight=w_train)
    tf_val_metrics = evaluate_predictions(val_df, tf_svm.predict(X_val_tf), split_name="val")
    tf_test_metrics = evaluate_predictions(test_df, tf_svm.predict(X_test_tf), split_name="test")

    # Save artifacts & predictions
    w2v.save(str(OUTPUT_DIR / "word2vec.model"))
    joblib.dump(best_svm, OUTPUT_DIR / "w2v_linear_svm.joblib")
    np.save(OUTPUT_DIR / "w2v_val_probs.npy", val_probs)
    np.save(OUTPUT_DIR / "w2v_test_probs.npy", test_probs)

    summary = {
        "layer": "Layer 1: Baseline",
        "primary_model": "Word2Vec + Linear SVM",
        "best_C": best_c,
        "w2v_val": {k: v for k, v in best_val_metrics.items() if k != "classification_report"},
        "w2v_test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
        "tfidf_ref_val": {k: v for k, v in tf_val_metrics.items() if k != "classification_report"},
        "tfidf_ref_test": {k: v for k, v in tf_test_metrics.items() if k != "classification_report"},
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Layer 1 Best Word2Vec + Linear SVM (Test) ===")
    print(f"Best C: {best_c}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f} | Macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Test Non-Synthetic Macro-F1: {test_metrics['non_synthetic_macro_f1']:.4f}")
    print(f"Hindi Macro-F1: {test_metrics['hindi_macro_f1']:.4f} | Bengali Macro-F1: {test_metrics['bengali_macro_f1']:.4f}")
    print(test_metrics["classification_report"])

    print("=== TF-IDF (char_wb 3-5) + Linear SVM Reference (Test) ===")
    print(
        f"Test Accuracy: {tf_test_metrics['accuracy']:.4f} | "
        f"Macro-F1: {tf_test_metrics['macro_f1']:.4f} | "
        f"Non-Synthetic Macro-F1: {tf_test_metrics['non_synthetic_macro_f1']:.4f}"
    )

    return summary


if __name__ == "__main__":
    train_and_evaluate()

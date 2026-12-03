"""Layer 3 QLoRA LLM: Bilingual Qwen2.5-1.5B-Instruct 4-bit QLoRA Stance Classifier."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from src.data_pipeline import evaluate_predictions, load_splits
from src.transformer_utils import compute_class_weights, set_seed

OUTPUT_DIR = Path("outputs/layer3")
QWEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def format_prompt(language: str, sentence: str) -> str:
    """Format bilingual climate stance prompt ending at the answer token."""
    return (
        f"Classify the climate-change stance of this {language} sentence.\n"
        "Labels: 0 = Against, 1 = Favour, 2 = Neutral.\n"
        f"Sentence: {sentence}\n"
        "Label:"
    )


class QLoRAStanceDataset(Dataset):
    """Prompt-tokenized dataset for 3-way next-token stance classification."""

    def __init__(self, df: pd.DataFrame, tokenizer: Any, max_length: int = 192) -> None:
        prompts = [
            format_prompt(lang, sent)
            for lang, sent in zip(df["language"], df["text_norm"])
        ]
        enc = tokenizer(prompts, truncation=True, max_length=max_length, padding=False)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.soft_labels = df[["prob_against", "prob_favour", "prob_neutral"]].to_numpy(dtype=np.float32)
        self.weights = df["sample_weight"].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.soft_labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "soft_labels": self.soft_labels[idx],
            "sample_weight": self.weights[idx],
        }


def make_right_pad_collate(pad_token_id: int):
    """Pad batch on the right and record the index of the final prompt token."""

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, last_pos = [], [], []
        soft_labels, sample_weights = [], []

        for x in batch:
            seq_len = len(x["input_ids"])
            pad_len = max_len - seq_len
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(x["attention_mask"] + [0] * pad_len)
            last_pos.append(seq_len - 1)
            soft_labels.append(x["soft_labels"])
            sample_weights.append(x["sample_weight"])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "last_pos": torch.tensor(last_pos, dtype=torch.long),
            "soft_labels": torch.tensor(np.array(soft_labels), dtype=torch.float32),
            "sample_weight": torch.tensor(np.array(sample_weights), dtype=torch.float32),
        }

    return collate


@torch.no_grad()
def predict_llm_probs(
    model: torch.nn.Module,
    loader: DataLoader,
    label_token_ids: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Extract 3-class softmax probabilities from the final prompt token logits."""
    model.eval()
    all_probs = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        last_pos = batch["last_pos"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        batch_idx = torch.arange(input_ids.size(0), device=device)
        next_logits = logits[batch_idx, last_pos, :]
        class_logits = next_logits.index_select(dim=-1, index=label_token_ids)
        probs = F.softmax(class_logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
    return np.vstack(all_probs)


def main() -> dict:
    set_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits(synthetic_weight=0.45, dedup_train=True)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    label_token_ids_list = [
        tokenizer.encode(" 0", add_special_tokens=False)[-1],
        tokenizer.encode(" 1", add_special_tokens=False)[-1],
        tokenizer.encode(" 2", add_special_tokens=False)[-1],
    ]
    label_token_ids = torch.tensor(label_token_ids_list, dtype=torch.long, device=device)
    print(f"Qwen label token IDs (0/1/2): {label_token_ids_list}")

    collate_fn = make_right_pad_collate(tokenizer.pad_token_id)
    train_ds = QLoRAStanceDataset(train_df, tokenizer, max_length=192)
    val_ds = QLoRAStanceDataset(val_df, tokenizer, max_length=192)
    test_ds = QLoRAStanceDataset(test_df, tokenizer, max_length=192)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        use_kernels=False,
    )
    base_model = prepare_model_for_kbit_training(base_model)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    class_weights = compute_class_weights(train_df).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)

    epochs = 2
    grad_accum = 2
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.08 * total_steps)),
        num_training_steps=total_steps,
    )

    best_score = -1.0
    best_val_probs = None
    best_val_metrics = None
    adapter_dir = OUTPUT_DIR / "qwen25_15b_qlora"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            last_pos = batch["last_pos"].to(device, non_blocking=True)
            soft_labels = batch["soft_labels"].to(device, non_blocking=True)
            sample_weight = batch["sample_weight"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                batch_idx = torch.arange(input_ids.size(0), device=device)
                next_logits = logits[batch_idx, last_pos, :]
                class_logits = next_logits.index_select(dim=-1, index=label_token_ids)
                log_probs = F.log_softmax(class_logits.float(), dim=-1)
                per_sample_loss = -(soft_labels * class_weights.unsqueeze(0) * log_probs).sum(dim=-1)
                loss = (per_sample_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)
                loss_scaled = loss / grad_accum

            loss_scaled.backward()
            total_loss += float(loss.item())

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_probs = predict_llm_probs(model, val_loader, label_token_ids, device)
        val_metrics = evaluate_predictions(val_df, val_probs.argmax(axis=1), split_name="val")
        score = val_metrics["non_synthetic_macro_f1"]
        print(
            f"[Qwen2.5-1.5B QLoRA] Epoch {epoch}/{epochs} | "
            f"loss={total_loss / len(train_loader):.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
            f"val_non_syn_macro_f1={score:.4f}"
        )

        if score > best_score:
            best_score = score
            best_val_probs = val_probs
            best_val_metrics = val_metrics
            model.save_pretrained(adapter_dir)
            tokenizer.save_pretrained(adapter_dir)

    assert best_val_probs is not None and best_val_metrics is not None
    # Reload best adapter for test evaluation
    test_probs = predict_llm_probs(model, test_loader, label_token_ids, device)
    # Note: if epoch 2 wasn't best, load best adapter
    if best_val_metrics["non_synthetic_macro_f1"] > evaluate_predictions(val_df, predict_llm_probs(model, val_loader, label_token_ids, device).argmax(axis=1), split_name="val")["non_synthetic_macro_f1"]:
        from peft import PeftModel
        del model
        torch.cuda.empty_cache()
        base_reload = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL, quantization_config=bnb_config, device_map="auto", use_kernels=False
        )
        model = PeftModel.from_pretrained(base_reload, adapter_dir)
        test_probs = predict_llm_probs(model, test_loader, label_token_ids, device)

    test_metrics = evaluate_predictions(test_df, test_probs.argmax(axis=1), split_name="test")
    np.save(OUTPUT_DIR / "val_probs.npy", best_val_probs)
    np.save(OUTPUT_DIR / "test_probs.npy", test_probs)

    def strip_report(m: dict) -> dict:
        return {k: v for k, v in m.items() if k != "classification_report"}

    summary = {
        "layer": "Layer 3: QLoRA LLM",
        "model": "Bilingual Qwen2.5-1.5B QLoRA",
        "val": strip_report(best_val_metrics),
        "test": strip_report(test_metrics),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Layer 3 Qwen2.5-1.5B QLoRA (Test Split) ===")
    print(
        f"Acc={test_metrics['accuracy']:.4f} | Macro-F1={test_metrics['macro_f1']:.4f} | "
        f"Non-Syn F1={test_metrics['non_synthetic_macro_f1']:.4f} | "
        f"HI={test_metrics['hindi_macro_f1']:.4f} | BN={test_metrics['bengali_macro_f1']:.4f}"
    )
    print(test_metrics["classification_report"])
    return summary


if __name__ == "__main__":
    main()

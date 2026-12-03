"""Shared PyTorch/Transformers dataset, weighted soft-label trainer, and inference helpers."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.data_pipeline import evaluate_predictions


class StanceDataset(Dataset):
    """Tokenized dataset with soft target probabilities and per-sample weights."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: Any,
        max_length: int = 160,
        extra_weights: np.ndarray | None = None,
    ) -> None:
        texts = df["text_norm"].tolist()
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.soft_labels = df[["prob_against", "prob_favour", "prob_neutral"]].to_numpy(dtype=np.float32)
        weights = df["sample_weight"].to_numpy(dtype=np.float32)
        if extra_weights is not None:
            weights = weights * extra_weights.astype(np.float32)
        self.weights = weights

    def __len__(self) -> int:
        return len(self.soft_labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["soft_labels"] = self.soft_labels[idx]
        item["sample_weight"] = self.weights[idx]
        return item


def make_collate_fn(pad_token_id: int):
    """Dynamic padding collator for StanceDataset."""

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        soft_labels = []
        sample_weights = []

        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(x["attention_mask"] + [0] * pad_len)
            soft_labels.append(x["soft_labels"])
            sample_weights.append(x["sample_weight"])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "soft_labels": torch.tensor(np.array(soft_labels), dtype=torch.float32),
            "sample_weight": torch.tensor(np.array(sample_weights), dtype=torch.float32),
        }

    return collate


@torch.no_grad()
def predict_probs(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool = True,
) -> np.ndarray:
    """Run inference and return (N, 3) softmax probabilities."""
    model.eval()
    all_probs = []
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
    return np.vstack(all_probs)


def compute_class_weights(df: pd.DataFrame) -> torch.Tensor:
    """Compute balanced class weights from hard target_label counts."""
    counts = df["target_label"].value_counts().reindex([0, 1, 2], fill_value=1).to_numpy(dtype=np.float32)
    weights = counts.sum() / (3.0 * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


@dataclass
class TrainConfig:
    model_name: str
    output_dir: Path
    epochs: int = 4
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 2e-5
    weight_decay: float = 0.01
    max_length: int = 160
    seed: int = 42
    gradient_checkpointing: bool = False
    label_smoothing: float = 0.0
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    use_8bit_adam: bool = False


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_sequence_classifier(
    cfg: TrainConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    extra_train_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fine-tune a sequence classifier with soft-label weighted loss and val non-synthetic selection."""
    set_seed(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = make_collate_fn(pad_id)

    train_ds = StanceDataset(train_df, tokenizer, max_length=cfg.max_length, extra_weights=extra_train_weights)
    val_ds = StanceDataset(val_df, tokenizer, max_length=cfg.max_length)
    test_ds = StanceDataset(test_df, tokenizer, max_length=cfg.max_length)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
    eval_bs = max(cfg.batch_size * 2, 32)
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, collate_fn=collate_fn)
    train_eval_loader = DataLoader(train_ds, batch_size=eval_bs, shuffle=False, collate_fn=collate_fn)

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=3,
        ignore_mismatched_sizes=True,
    )
    if cfg.use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0.05,
            target_modules=["query", "key", "value"],
            modules_to_save=["classifier"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
    if cfg.gradient_checkpointing and not cfg.use_lora:
        model.gradient_checkpointing_enable()
    model.to(device)

    class_weights = compute_class_weights(train_df).to(device)
    if cfg.use_8bit_adam:
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )

    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum)
    total_steps = steps_per_epoch * cfg.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_probs: np.ndarray | None = None
    best_val_metrics: dict[str, Any] | None = None

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            soft_labels = batch["soft_labels"].to(device, non_blocking=True)
            sample_weight = batch["sample_weight"].to(device, non_blocking=True)

            if cfg.label_smoothing > 0:
                soft_labels = (1.0 - cfg.label_smoothing) * soft_labels + cfg.label_smoothing / 3.0

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                log_probs = F.log_softmax(logits.float(), dim=-1)
                per_sample_loss = -(soft_labels * class_weights.unsqueeze(0) * log_probs).sum(dim=-1)
                loss = (per_sample_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)
                loss_scaled = loss / cfg.grad_accum

            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            total_loss += float(loss.item())

            if step % cfg.grad_accum == 0 or step == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_probs = predict_probs(model, val_loader, device, use_bf16=use_bf16)
        val_pred = val_probs.argmax(axis=1)
        val_metrics = evaluate_predictions(val_df, val_pred, split_name="val")
        score = val_metrics["non_synthetic_macro_f1"]

        print(
            f"[{cfg.model_name}] Epoch {epoch}/{cfg.epochs} | "
            f"loss={total_loss / len(train_loader):.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
            f"val_non_syn_macro_f1={score:.4f}"
        )

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            best_val_probs = val_probs
            best_val_metrics = val_metrics

    assert best_state is not None and best_val_probs is not None and best_val_metrics is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    test_probs = predict_probs(model, test_loader, device, use_bf16=use_bf16)
    test_pred = test_probs.argmax(axis=1)
    test_metrics = evaluate_predictions(test_df, test_pred, split_name="test")

    train_probs = predict_probs(model, train_eval_loader, device, use_bf16=use_bf16)

    model.save_pretrained(cfg.output_dir / "best_model")
    tokenizer.save_pretrained(cfg.output_dir / "best_model")
    np.save(cfg.output_dir / "train_probs.npy", train_probs)
    np.save(cfg.output_dir / "val_probs.npy", best_val_probs)
    np.save(cfg.output_dir / "test_probs.npy", test_probs)

    # Free VRAM
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_name": cfg.model_name,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "train_probs": train_probs,
        "val_probs": best_val_probs,
        "test_probs": test_probs,
    }

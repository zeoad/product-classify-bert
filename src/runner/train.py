from __future__ import annotations

import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from configuration.config import config
from model.classifier import BertTitleClassifier
from preprocess.dataset import DataType, compute_class_weights, get_dataloader
from preprocess.process import load_id2label


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_amp_context(device: torch.device):
    """Auto-select bf16 on supported GPUs, fp16 otherwise, and no-op on CPU."""
    if device.type != "cuda":
        return nullcontext(), False
    if torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16), False
    return torch.autocast(device_type="cuda", dtype=torch.float16), True


class EarlyStopping:
    """Stop training when validation metric stops improving and save best weights."""

    def __init__(
        self,
        patience: int = 3,
        path: Path | None = None,
        mode: str = "max",
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError(f"mode must be 'min' or 'max', got {mode}")
        self.patience = patience
        self.path = path
        self.mode = mode
        self.counter = 0
        self.best_score: float | None = None
        self.early_stop = False

    def __call__(self, metric_value: float, model: nn.Module) -> bool:
        score = metric_value if self.mode == "max" else -metric_value
        improved = self.best_score is None or score > self.best_score
        if improved:
            self.best_score = score
            self.counter = 0
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), self.path)
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False


def build_optimizer(model: BertTitleClassifier) -> AdamW:
    """AdamW with decoupled weight decay and differential learning rates."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    param_groups = [
        {
            "params": [
                p
                for n, p in model.bert.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "lr": config.LEARNING_RATE,
            "weight_decay": config.WEIGHT_DECAY,
        },
        {
            "params": [
                p
                for n, p in model.bert.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "lr": config.LEARNING_RATE,
            "weight_decay": 0.0,
        },
        {
            "params": [p for p in model.classifier.parameters() if p.requires_grad],
            "lr": config.CLASSIFIER_LR,
            "weight_decay": config.WEIGHT_DECAY,
        },
    ]
    return AdamW([g for g in param_groups if g["params"]])


def run_one_epoch(
    model: nn.Module,
    dataloader,
    device: torch.device,
    loss_fn: nn.Module,
    scaler: torch.amp.GradScaler | None = None,
    use_scaler: bool = False,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    is_train: bool = True,
) -> tuple[float, float]:
    model.train() if is_train else model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    amp_ctx, _ = get_amp_context(device)
    desc = "Train" if is_train else "Valid"

    with torch.set_grad_enabled(is_train):
        for batch in tqdm(dataloader, desc=desc):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            if is_train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            with amp_ctx:
                logits = model(input_ids, attention_mask)
                loss = loss_fn(logits, labels)

            if is_train and optimizer is not None:
                if use_scaler and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config.MAX_GRAD_NORM
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config.MAX_GRAD_NORM
                    )
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(len(dataloader), 1)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, macro_f1


def train(freeze_bert: bool = False, resume: bool = True) -> None:
    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, use_scaler = get_amp_context(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    print(f"[INFO] Device: {device}, AMP GradScaler enabled: {use_scaler}")

    id2label = load_id2label()
    num_classes = len(id2label)

    log_dir = config.LOGS_DIR / time.strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(log_dir=str(log_dir))

    model = BertTitleClassifier(num_classes=num_classes, freeze_bert=freeze_bert).to(
        device
    )
    train_loader = get_dataloader(DataType.TRAIN)
    valid_loader = get_dataloader(DataType.VALID)

    if config.USE_CLASS_WEIGHTS:
        weights = compute_class_weights(num_classes).to(device)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        print("[INFO] Using sqrt-smoothed inverse-frequency class weights.")
    else:
        loss_fn = nn.CrossEntropyLoss()

    optimizer = build_optimizer(model)
    total_steps = len(train_loader) * config.EPOCHS
    warmup_steps = int(total_steps * config.WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    monitor = config.EARLY_STOP_MONITOR.lower()
    mode = "max" if monitor == "f1" else "min"
    best_model_path = config.MODELS_DIR / config.BEST_MODEL_FILE
    checkpoint_path = config.MODELS_DIR / config.CHECKPOINT_FILE
    early_stopping = EarlyStopping(
        patience=config.EARLY_STOP_PATIENCE,
        path=best_model_path,
        mode=mode,
    )

    start_epoch = 1
    if resume and checkpoint_path.exists():
        print(f"[INFO] Resuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if use_scaler and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        early_stopping.best_score = checkpoint.get("early_stopping_best_score")
        early_stopping.counter = checkpoint.get("early_stopping_counter", 0)
        start_epoch = checkpoint["epoch"] + 1
        print(f"[INFO] Continuing from epoch {start_epoch}")

    try:
        for epoch in range(start_epoch, config.EPOCHS + 1):
            print(f"\n========== Epoch {epoch}/{config.EPOCHS} ==========")
            train_loss, train_f1 = run_one_epoch(
                model,
                train_loader,
                device,
                loss_fn,
                scaler=scaler,
                use_scaler=use_scaler,
                optimizer=optimizer,
                scheduler=scheduler,
                is_train=True,
            )
            valid_loss, valid_f1 = run_one_epoch(
                model,
                valid_loader,
                device,
                loss_fn,
                is_train=False,
            )

            print(f"Train - loss: {train_loss:.4f} | macro_f1: {train_f1:.4f}")
            print(f"Valid - loss: {valid_loss:.4f} | macro_f1: {valid_f1:.4f}")

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/valid", valid_loss, epoch)
            writer.add_scalar("MacroF1/train", train_f1, epoch)
            writer.add_scalar("MacroF1/valid", valid_f1, epoch)
            writer.add_scalar("LR/bert", optimizer.param_groups[0]["lr"], epoch)

            monitored_value = valid_f1 if monitor == "f1" else valid_loss
            improved = early_stopping(monitored_value, model)
            if improved:
                print(
                    f"[INFO] New best valid {monitor}={monitored_value:.4f}; "
                    f"saved model to {best_model_path}"
                )

            # Always persist checkpoint before potential early stop exit
            config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "early_stopping_best_score": early_stopping.best_score,
                    "early_stopping_counter": early_stopping.counter,
                },
                checkpoint_path,
            )

            if early_stopping.early_stop:
                print("[INFO] Early stopping triggered.")
                break
    finally:
        writer.close()

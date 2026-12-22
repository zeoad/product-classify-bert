from __future__ import annotations

import json
from enum import StrEnum

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm

from configuration.config import config
from model.classifier import BertTitleClassifier
from preprocess.dataset import DataType, get_dataloader
from preprocess.process import load_id2label


class Metric(StrEnum):
    ACCURACY = "accuracy"
    MACRO_PRECISION = "macro_precision"
    MACRO_RECALL = "macro_recall"
    MACRO_F1 = "macro_f1"
    WEIGHTED_F1 = "weighted_f1"


def evaluate_model(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    id2label: dict[int, str] | None = None,
) -> tuple[dict[str, float], str]:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluate"):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    results = {
        Metric.ACCURACY.value: float(accuracy_score(all_labels, all_preds)),
        Metric.MACRO_PRECISION.value: float(
            precision_score(all_labels, all_preds, average="macro", zero_division=0)
        ),
        Metric.MACRO_RECALL.value: float(
            recall_score(all_labels, all_preds, average="macro", zero_division=0)
        ),
        Metric.MACRO_F1.value: float(
            f1_score(all_labels, all_preds, average="macro", zero_division=0)
        ),
        Metric.WEIGHTED_F1.value: float(
            f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        ),
    }

    target_names = None
    label_ids = None
    if id2label:
        label_ids = sorted(id2label.keys())
        target_names = [id2label[i] for i in label_ids]

    report = classification_report(
        all_labels,
        all_preds,
        labels=label_ids,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )
    return results, report


def run_evaluation(split: str = DataType.TEST.value) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    id2label = load_id2label()
    model_path = config.MODELS_DIR / config.BEST_MODEL_FILE
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python src/main.py train` first."
        )

    model = BertTitleClassifier(num_classes=len(id2label), freeze_bert=False).to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )

    dataloader = get_dataloader(DataType(split))
    results, report = evaluate_model(model, dataloader, device, id2label=id2label)

    print(f"\n======= Evaluation ({split}) =======")
    for name, value in results.items():
        print(f"{name}: {value:.4f}")
    print("\n--- Per-class report ---")
    print(report)

    out_path = config.MODELS_DIR / config.METRICS_FILE
    out_path.write_text(
        json.dumps({"split": split, "metrics": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[INFO] Metrics saved to {out_path}")
    return results

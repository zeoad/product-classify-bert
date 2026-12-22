from __future__ import annotations

from typing import Any

import torch
from transformers import AutoTokenizer

from configuration.config import config
from model.classifier import BertTitleClassifier
from preprocess.process import load_id2label


def predict_batch(
    texts: list[str],
    model: torch.nn.Module,
    tokenizer,
    device: torch.device,
    id2label: dict[int, str],
    top_k: int = config.DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Predict top-k categories and calibrated softmax probabilities for a batch."""
    if not texts:
        return []

    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=config.SEQ_LEN,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    effective_k = max(1, min(top_k, len(id2label)))
    model.eval()
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=-1)
        top_probs, top_indices = torch.topk(probs, k=effective_k, dim=-1)

    results: list[dict[str, Any]] = []
    for text, row_probs, row_indices in zip(
        texts, top_probs.cpu().tolist(), top_indices.cpu().tolist()
    ):
        top_k_items = [
            {
                "pred_id": int(idx),
                "pred_label": id2label[int(idx)],
                "confidence": round(float(prob), 4),
            }
            for prob, idx in zip(row_probs, row_indices)
        ]
        results.append(
            {
                "text": text,
                "pred_id": top_k_items[0]["pred_id"],
                "pred_label": top_k_items[0]["pred_label"],
                "confidence": top_k_items[0]["confidence"],
                "top_k": top_k_items,
            }
        )
    return results


def predict_text(
    text: str,
    model: torch.nn.Module,
    tokenizer,
    device: torch.device,
    id2label: dict[int, str],
    top_k: int = config.DEFAULT_TOP_K,
) -> dict[str, Any]:
    return predict_batch([text], model, tokenizer, device, id2label, top_k=top_k)[0]


def load_inference_bundle(device: torch.device | None = None):
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    id2label = load_id2label()
    model_path = config.MODELS_DIR / config.BEST_MODEL_FILE
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python src/main.py train` first."
        )

    model = BertTitleClassifier(num_classes=len(id2label), freeze_bert=False).to(
        target_device
    )
    model.load_state_dict(
        torch.load(model_path, map_location=target_device, weights_only=True)
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(config.PRETRAINED_DIR))
    return model, tokenizer, target_device, id2label


def run_predict() -> None:
    model, tokenizer, device, id2label = load_inference_bundle()
    print("请输入商品标题（输入 q 或 quit 退出）：")
    while True:
        text = input("> ").strip()
        if text.lower() in {"q", "quit"}:
            break
        if not text:
            continue
        res = predict_text(text, model, tokenizer, device, id2label)
        top_str = ", ".join(
            f"{item['pred_label']}({item['confidence']:.2%})" for item in res["top_k"]
        )
        print(
            f"预测类别: {res['pred_label']} (ID={res['pred_id']}, 置信度={res['confidence']:.2%})"
        )
        print(f"Top-{len(res['top_k'])}: {top_str}")

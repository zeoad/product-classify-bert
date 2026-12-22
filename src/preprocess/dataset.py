from __future__ import annotations

from collections import Counter
from enum import StrEnum

import torch
from torch.utils.data import DataLoader

from configuration.config import config


class DataType(StrEnum):
    TRAIN = "train"
    VALID = "valid"
    TEST = "test"


def get_dataset(data_type: DataType | str):
    from datasets import load_from_disk

    dataset_path = config.PROCESSED_DATA_DIR / str(data_type)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {dataset_path}. Run `python src/main.py process` first."
        )
    dataset = load_from_disk(str(dataset_path))
    keep_cols = [c for c in ("input_ids", "attention_mask", "label") if c in dataset.column_names]
    dataset.set_format(type="torch", columns=keep_cols)
    return dataset


def build_dynamic_padding_collate_fn(pad_token_id: int = 0):
    """Pad each batch only to the longest sequence in that batch."""

    def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids_list = []
        attention_mask_list = []
        labels_list = []

        for item in batch:
            ids = item["input_ids"]
            mask = item["attention_mask"]
            pad_len = max_len - len(ids)
            if pad_len > 0:
                ids = torch.cat(
                    [ids, torch.full((pad_len,), pad_token_id, dtype=ids.dtype)]
                )
                mask = torch.cat([mask, torch.zeros((pad_len,), dtype=mask.dtype)])
            input_ids_list.append(ids)
            attention_mask_list.append(mask)
            labels_list.append(item["label"])

        return {
            "input_ids": torch.stack(input_ids_list),
            "attention_mask": torch.stack(attention_mask_list),
            "label": torch.stack(labels_list).long(),
        }

    return collate_fn


def get_dataloader(
    data_type: DataType | str = DataType.TRAIN,
    batch_size: int | None = None,
    pad_token_id: int = 0,
) -> DataLoader:
    dtype_enum = DataType(data_type)
    dataset = get_dataset(dtype_enum)
    is_train = dtype_enum == DataType.TRAIN
    effective_batch_size = batch_size or (
        config.BATCH_SIZE if is_train else config.EVAL_BATCH_SIZE
    )

    return DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=is_train,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=build_dynamic_padding_collate_fn(pad_token_id=pad_token_id),
    )


def compute_class_weights(num_classes: int) -> torch.Tensor:
    """Inverse-frequency sqrt-smoothed class weights to help long-tail categories."""
    dataset = get_dataset(DataType.TRAIN)
    counts = Counter(int(x) for x in dataset["label"])
    total = sum(counts.values())
    weights = []
    for cls_idx in range(num_classes):
        cnt = max(counts.get(cls_idx, 1), 1)
        weights.append((total / (num_classes * cnt)) ** 0.5)
    tensor = torch.tensor(weights, dtype=torch.float32)
    return tensor / tensor.mean()

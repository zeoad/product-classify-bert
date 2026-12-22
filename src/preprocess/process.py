from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from configuration.config import config


def read_tsv_records(path: Path) -> list[tuple[str, str]]:
    """Read (label, text_a) tuples by header name, handling swapped column order."""
    records: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None or not {"label", "text_a"}.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                f"{path} must contain 'label' and 'text_a' headers, got {reader.fieldnames}"
            )
        for row in reader:
            label = (row.get("label") or "").strip()
            text = (row.get("text_a") or "").strip()
            if label and text:
                records.append((label, text))
    return records


def deduplicate_and_clean(
    records: list[tuple[str, str]],
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Deduplicate exact rows and resolve conflicting labels by majority vote."""
    text_labels: dict[str, Counter[str]] = defaultdict(Counter)
    for label, text in records:
        text_labels[text][label] += 1

    cleaned: list[tuple[str, str]] = []
    conflict_count = 0
    for text, counter in text_labels.items():
        if len(counter) > 1:
            conflict_count += 1
        # Majority vote; deterministic tie-break by label name
        best_label = sorted(counter.items(), key=lambda x: (-x[1], x[0]))[0][0]
        cleaned.append((best_label, text))

    stats = {
        "raw_rows": len(records),
        "unique_texts": len(cleaned),
        "duplicates_removed": len(records) - len(cleaned),
        "conflicting_texts": conflict_count,
    }
    return cleaned, stats


def split_stratified(
    records: list[tuple[str, str]],
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
    seed: int = config.SEED,
) -> dict[str, list[tuple[str, str]]]:
    """Stratified train/valid/test split; falls back gracefully for ultra-rare classes."""
    from sklearn.model_selection import train_test_split

    labels = [r[0] for r in records]
    label_counts = Counter(labels)

    # Classes with < 3 samples cannot be safely stratified into 3 splits.
    rare_records = [r for r in records if label_counts[r[0]] < 3]
    common_records = [r for r in records if label_counts[r[0]] >= 3]

    common_labels = [r[0] for r in common_records]
    holdout_ratio = val_ratio + test_ratio

    train_common, temp_common = train_test_split(
        common_records,
        test_size=holdout_ratio,
        random_state=seed,
        stratify=common_labels,
    )

    temp_labels = [r[0] for r in temp_common]
    temp_counts = Counter(temp_labels)
    can_stratify_temp = all(c >= 2 for c in temp_counts.values())
    relative_test_ratio = test_ratio / holdout_ratio

    valid_common, test_common = train_test_split(
        temp_common,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=temp_labels if can_stratify_temp else None,
    )

    # Keep ultra-rare class samples in train split so all classes are seen during training.
    train_records = train_common + rare_records
    return {
        "train": train_records,
        "valid": valid_common,
        "test": test_common,
    }


def save_label_mapping(labels: list[str], output_dir: Path) -> dict[str, int]:
    """Save lightweight id2label.json so inference never depends on full train dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    id2label = {str(idx): name for idx, name in enumerate(labels)}
    label2id = {name: idx for idx, name in enumerate(labels)}

    (output_dir / config.LABEL_MAP_FILE).write_text(
        json.dumps(id2label, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "label2id.json").write_text(
        json.dumps(label2id, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return label2id


def load_id2label(models_dir: Path | None = None) -> dict[int, str]:
    base_dir = models_dir or config.MODELS_DIR
    map_path = base_dir / config.LABEL_MAP_FILE
    if not map_path.exists():
        fallback = config.PROCESSED_DATA_DIR / config.LABEL_MAP_FILE
        map_path = fallback if fallback.exists() else map_path
    if not map_path.exists():
        raise FileNotFoundError(
            f"Label mapping not found at {map_path}. Run `python src/main.py process` first."
        )
    raw = json.loads(map_path.read_text(encoding="utf-8"))
    return {int(k): v for k, v in raw.items()}


def process(resplit: bool = True) -> None:
    """Load raw TSV splits, detect leakage, tokenize with BERT, and save to disk."""
    from datasets import ClassLabel, Dataset, DatasetDict
    from transformers import AutoTokenizer

    train_path = config.RAW_DATA_DIR / "train.txt"
    valid_path = config.RAW_DATA_DIR / "valid.txt"
    test_path = config.RAW_DATA_DIR / "test.txt"

    train_raw = read_tsv_records(train_path)
    valid_raw = read_tsv_records(valid_path)
    test_raw = read_tsv_records(test_path)

    valid_equals_test = set(valid_raw) == set(test_raw)
    if valid_equals_test:
        print(
            "[WARN] Detected identical valid.txt and test.txt sets! "
            "Enabling clean deduplication + stratified re-split to prevent data leakage."
        )

    if resplit or valid_equals_test:
        merged, stats = deduplicate_and_clean(train_raw + valid_raw + test_raw)
        print(f"[INFO] Clean stats: {stats}")
        splits = split_stratified(merged)
    else:
        train_clean, stats = deduplicate_and_clean(train_raw)
        print(f"[INFO] Train clean stats: {stats}")
        train_texts = {t for _, t in train_clean}
        valid_clean = [(l, t) for l, t in valid_raw if t not in train_texts]
        test_clean = [(l, t) for l, t in test_raw if t not in train_texts]
        splits = {"train": train_clean, "valid": valid_clean, "test": test_clean}

    all_labels = sorted({label for label, _ in splits["train"]})
    print(
        f"[INFO] Split sizes -> train: {len(splits['train'])}, "
        f"valid: {len(splits['valid'])}, test: {len(splits['test'])}, "
        f"classes: {len(all_labels)}"
    )

    # Save lightweight label maps in both models/ and data/processed/
    save_label_mapping(all_labels, config.PROCESSED_DATA_DIR)
    save_label_mapping(all_labels, config.MODELS_DIR)

    dataset_dict = DatasetDict(
        {
            name: Dataset.from_dict(
                {
                    "label": [item[0] for item in rows],
                    "text_a": [item[1] for item in rows],
                }
            )
            for name, rows in splits.items()
        }
    )
    dataset_dict = dataset_dict.cast_column("label", ClassLabel(names=all_labels))

    if not config.PRETRAINED_DIR.exists():
        raise FileNotFoundError(
            f"Pretrained model directory not found: {config.PRETRAINED_DIR}"
        )
    tokenizer = AutoTokenizer.from_pretrained(str(config.PRETRAINED_DIR))

    def tokenize(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        return tokenizer(
            batch["text_a"],
            truncation=True,
            max_length=config.SEQ_LEN,
            padding=False,  # Dynamic padding is applied in DataLoader collate_fn
        )

    tokenized = dataset_dict.map(tokenize, batched=True, remove_columns=["text_a"])

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "valid", "test"):
        out_path = config.PROCESSED_DATA_DIR / split_name
        tokenized[split_name].save_to_disk(str(out_path))
        print(f"[INFO] Saved {split_name} dataset to {out_path}")

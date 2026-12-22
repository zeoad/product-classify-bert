"""Audit raw TSV splits for swapped headers, leakage, duplicates, conflicts, and imbalance."""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from configuration.config import config


def read_with_header(path: Path) -> tuple[list[str], list[tuple[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        headers = list(reader.fieldnames or [])
        rows = [
            ((r.get("label") or "").strip(), (r.get("text_a") or "").strip())
            for r in reader
        ]
    return headers, rows


def main() -> None:
    raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else config.RAW_DATA_DIR
    splits: dict[str, list[tuple[str, str]]] = {}

    for name in ("train", "valid", "test"):
        path = raw_dir / f"{name}.txt"
        if not path.exists():
            print(f"[SKIP] {path} not found")
            continue
        headers, rows = read_with_header(path)
        valid_rows = [(l, t) for l, t in rows if l and t]
        labels = Counter(l for l, _ in valid_rows)
        lengths = sorted(len(t) for _, t in valid_rows)
        splits[name] = valid_rows

        print(f"=== {name}.txt ===")
        print(f"headers: {headers}")
        print(f"rows: {len(valid_rows)} (dropped empty: {len(rows) - len(valid_rows)})")
        print(f"unique labels: {len(labels)}")
        if lengths:
            print(
                f"title length -> min={lengths[0]}, p50={lengths[len(lengths)//2]}, "
                f"p95={lengths[int(len(lengths)*0.95)]}, p99={lengths[int(len(lengths)*0.99)]}, "
                f"max={lengths[-1]}"
            )
        if labels:
            most = labels.most_common(1)[0]
            least = labels.most_common()[-1]
            ratio = most[1] / max(least[1], 1)
            print(f"imbalance -> max={most}, min={least}, ratio={ratio:.1f}x")

    if "train" in splits:
        train = splits["train"]
        label_map = defaultdict(set)
        for l, t in train:
            label_map[t].add(l)
        print("\n=== Integrity Checks ===")
        print(f"train exact duplicates: {len(train) - len(set(train))}")
        print(f"train conflicting texts: {sum(1 for ls in label_map.values() if len(ls) > 1)}")
        train_texts = set(label_map.keys())
        if "test" in splits:
            overlap = sum(1 for _, t in splits["test"] if t in train_texts)
            print(f"test rows overlapping train text: {overlap}")
        if "valid" in splits and "test" in splits:
            print(f"valid == test (exact list): {splits['valid'] == splits['test']}")
            print(f"valid == test (as sets): {set(splits['valid']) == set(splits['test'])}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocess.process import (
    deduplicate_and_clean,
    read_tsv_records,
    save_label_mapping,
    split_stratified,
)


def test_read_tsv_handles_swapped_headers(tmp_path: Path):
    sample = tmp_path / "valid.txt"
    sample.write_text("text_a\tlabel\n纸尿裤\t母婴\n纯牛奶\t乳品\n", encoding="utf-8")
    records = read_tsv_records(sample)
    assert records == [("母婴", "纸尿裤"), ("乳品", "纯牛奶")]


def test_deduplicate_and_majority_vote():
    records = [
        ("家居", "玻璃杯"),
        ("家居", "玻璃杯"),
        ("礼品", "玻璃杯"),
        ("乳品", "牛奶"),
    ]
    cleaned, stats = deduplicate_and_clean(records)
    assert dict((t, l) for l, t in cleaned) == {"玻璃杯": "家居", "牛奶": "乳品"}
    assert stats["duplicates_removed"] == 2
    assert stats["conflicting_texts"] == 1


def test_split_stratified_handles_ultra_rare_class():
    pytest.importorskip("sklearn")
    records = [("家居", f"item_a_{i}") for i in range(20)] + [
        ("乳品", f"item_b_{i}") for i in range(20)
    ] + [("书籍", "rare_book_1")]
    splits = split_stratified(records, val_ratio=0.1, test_ratio=0.1, seed=42)
    assert len(splits["train"]) + len(splits["valid"]) + len(splits["test"]) == 41
    assert any(l == "书籍" for l, _ in splits["train"])


def test_save_and_load_label_mapping(tmp_path: Path):
    from preprocess.process import load_id2label

    save_label_mapping(["乳品", "家居", "母婴"], tmp_path)
    loaded = load_id2label(models_dir=tmp_path)
    assert loaded == {0: "乳品", 1: "家居", 2: "母婴"}


def test_fastapi_routes_and_error_codes():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from web.app import create_app

    app = create_app()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    empty_resp = client.post("/predict", json={"text": "   "})
    assert empty_resp.status_code == 400

    mock_pred = {
        "text": "好奇纸尿裤",
        "pred_id": 0,
        "pred_label": "母婴",
        "confidence": 0.95,
        "top_k": [{"pred_id": 0, "pred_label": "母婴", "confidence": 0.95}],
    }
    with patch("web.routers.classifier_service.predict", return_value=mock_pred):
        ok_resp = client.post("/predict", json={"text": "好奇纸尿裤", "top_k": 1})
        assert ok_resp.status_code == 200
        assert ok_resp.json()["pred_label"] == "母婴"

    with patch("web.routers.classifier_service.predict_batch", return_value=[mock_pred]):
        batch_resp = client.post("/predict/batch", json={"texts": ["好奇纸尿裤"], "top_k": 1})
        assert batch_resp.status_code == 200
        assert len(batch_resp.json()["results"]) == 1

    bad_batch = client.post("/predict/batch", json={"texts": ["牛奶", "  "]})
    assert bad_batch.status_code == 400

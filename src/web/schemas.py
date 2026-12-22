from __future__ import annotations

from pydantic import BaseModel, Field


class TopKPrediction(BaseModel):
    pred_id: int
    pred_label: str
    confidence: float


class PredictRequest(BaseModel):
    text: str = Field(..., description="商品标题文本", examples=["好奇心钻装纸尿裤L40片9-14kg"])
    top_k: int = Field(default=3, ge=1, le=10, description="返回的候选品类数量")


class PredictResponse(BaseModel):
    text: str
    pred_id: int
    pred_label: str
    confidence: float
    top_k: list[TopKPrediction]


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=128, description="商品标题列表")
    top_k: int = Field(default=3, ge=1, le=10, description="返回的候选品类数量")


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str | None = None

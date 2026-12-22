from __future__ import annotations

from fastapi import APIRouter, HTTPException

from web.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from web.service import classifier_service

predict_router = APIRouter(tags=["商品标题分类"])


@predict_router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=classifier_service.is_loaded,
        device=str(classifier_service.device) if classifier_service.device else None,
    )


@predict_router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="输入文本不能为空")
    try:
        result = classifier_service.predict(text, top_k=request.top_k)
        return PredictResponse(**result)
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"预测失败: {exc}") from exc


@predict_router.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    cleaned_texts = [t.strip() for t in request.texts]
    if any(not t for t in cleaned_texts):
        raise HTTPException(status_code=400, detail="批量输入中存在空文本")
    try:
        results = classifier_service.predict_batch(cleaned_texts, top_k=request.top_k)
        return BatchPredictResponse(results=[PredictResponse(**r) for r in results])
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"批量预测失败: {exc}") from exc

from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from configuration.config import config
from web.routers import predict_router
from web.service import classifier_service


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        classifier_service.load()
    except FileNotFoundError as exc:
        # Allow app to start for /health inspection before weights are mounted
        print(f"[WARN] Model not loaded at startup: {exc}")
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="商品标题分类 API",
        description="基于 BERT 的电商商品标题 30 类目自动预测服务",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(predict_router)
    return app


app = create_app()


def run_app() -> None:
    uvicorn.run(
        "web.app:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=False,
    )

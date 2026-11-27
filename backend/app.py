"""Точка входа FastAPI: API этапов 1–2 и статика сайта."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from backend.config import FRONTEND_DIR, get_settings, load_market_config
from backend.database import get_engine, init_db
from backend.routes.listings import router as listings_router
from backend.schemas import HealthResponse

APP_VERSION = "0.2.0"
STAGE = 2


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="FlatHunt API",
    version=APP_VERSION,
    description=(
        "FlatHunt — Your True Cost of Renting. "
        "Этап 1: каркас, SQLite и защита входных данных (R3.1). "
        "Этап 2: Qwen 3.8 27B, строгая JSON Schema и Evidence Validator (R3.2)."
    ),
    lifespan=lifespan,
)

_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_settings.cors_origins),
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(listings_router)


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
def health():
    """Проверка живости API, БД и выбранного рынка."""
    settings = get_settings()

    database_status = "ok"
    database_error: str | None = None
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - health обязан не падать
        database_status = "error"
        database_error = str(exc)

    market_status = "ok"
    market_error: str | None = None
    try:
        load_market_config(settings.default_market)
    except ValueError as exc:
        market_status = "error"
        market_error = str(exc)

    status = "ok" if database_status == "ok" and market_status == "ok" else "degraded"
    payload = {
        "status": status,
        "stage": STAGE,
        "version": APP_VERSION,
        "default_market": settings.default_market,
        "database": database_status,
        "market": market_status,
        "market_error": market_error,
        "database_error": database_error,
    }
    if status != "ok":
        return JSONResponse(status_code=503, content=payload)
    return payload


@app.get("/api/markets/{market_id}", tags=["markets"])
def get_market_config(market_id: str):
    """Публичный просмотр конфига рынка (демонстрация T1.1)."""
    try:
        return load_market_config(market_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# Статика монтируется последней, чтобы не перехватывать /api/*.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

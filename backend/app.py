"""FastAPI entry point: FlatHunt API (Stages 1-8) and the comparison website."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from backend.config import FRONTEND_DIR, get_settings, load_market_config
from backend.database import get_engine, init_db
from backend.routes.compare import router as compare_router
from backend.routes.cost import router as cost_router
from backend.routes.listings import project_router as project_listings_router
from backend.routes.listings import router as listings_router
from backend.routes.projects import router as projects_router
from backend.routes.rag import router as rag_router
from backend.schemas import HealthResponse
from backend.services.project_service import ProjectError

APP_VERSION = "0.8.0"
STAGE = 8


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="FlatHunt API",
    version=APP_VERSION,
    description=(
        "FlatHunt - Your True Cost of Renting. "
        "Stage 1: SQLite skeleton and input protection (R3.1). "
        "Stage 2: Qwen 3.8 27B, strict JSON Schema, and the independent "
        "Evidence Validator (R3.2). "
        "Stage 3: grounded RAG over local rental-market nuances (T3.1-T3.3). "
        "Stage 4: commute metrics and the deterministic True Cost Engine (T4.1-T4.2). "
        "Stage 5: Red Flag Radar, Data Confidence and Deal Score ranking (T5.1-T5.2). "
        "Stage 6: saved comparison projects and the full REST API. "
        "Stage 7: the comparison website (chart, sliders, table, risk drawer). "
        "Stage 8: evaluation suite (benchmark, 100-listing accuracy, R2/R3 tests)."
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
app.include_router(rag_router)
app.include_router(cost_router)
app.include_router(compare_router)
app.include_router(projects_router)
app.include_router(project_listings_router)


@app.exception_handler(ProjectError)
async def _project_error(_request: Request, exc: ProjectError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"detail": exc.to_dict()})


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
def health():
    """Check the API, database, and selected market without raising."""
    settings = get_settings()

    database_status = "ok"
    database_error: str | None = None
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - health must never crash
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
    """Public market config view (T1.1 demo)."""
    try:
        return load_market_config(market_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# Static files are mounted last so they never shadow /api/* routes.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

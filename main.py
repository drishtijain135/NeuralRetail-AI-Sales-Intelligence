"""
main.py
────────
NeuralRetail FastAPI application entrypoint.

Registers all routers, middleware, startup/shutdown events,
and the /health endpoint.
"""

import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from app.api.routers import demand, customers, churn, inventory, revenue
from app.core.config import settings
from app.core.logging import logger
from app.ml.forecasting.ensemble import load_forecast_registry
from app.ml.churn.lgbm_classifier import get_churn_model
from app.ml.segmentation.kmeans import CustomerKMeans


# ── Startup / Shutdown ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load ML models on startup."""
    logger.info("═══════════════════════════════════════")
    logger.info(f"  {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"  Environment: {settings.APP_ENV}")
    logger.info("═══════════════════════════════════════")

    # ── Load ML Models ────────────────────────────────────────────────────────
    model_dir = settings.model_path

    # Forecast registry (one model per product)
    try:
        registry = load_forecast_registry(model_dir)
        logger.info(f"Forecast models loaded: {len(registry)}")
    except Exception as exc:
        logger.warning(f"Forecast registry not loaded: {exc}")

    # Churn model
    try:
        churn_model = get_churn_model(model_dir)
        if churn_model:
            logger.info("Churn model loaded.")
        else:
            logger.warning("Churn model not found – run train.py first.")
    except Exception as exc:
        logger.warning(f"Churn model load error: {exc}")

    # KMeans (loaded on demand in router, no eager load needed)

    logger.info("API startup complete. Ready to serve requests.")
    yield

    # Shutdown
    logger.info("API shutting down.")


# ── Application ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="NeuralRetail – AI Sales Intelligence API",
    description="""
## NeuralRetail AI Sales Intelligence Platform

Predictive analytics REST API providing:

- **Demand Forecasting** – Prophet + XGBoost ensemble per-product forecasts
- **Customer Segmentation** – RFM analysis + KMeans clustering
- **Churn Prediction** – LightGBM binary classifier with risk scoring
- **Inventory Optimization** – EOQ, Safety Stock, Reorder Point calculations
- **Revenue Analytics** – KPIs, trends, and cohort breakdowns

### Getting Started
1. Run `python generate_data.py` to create synthetic retail data
2. Run `python train.py` to train all ML models
3. Start the API with `uvicorn main:app --reload`

### Authentication
Currently open (add OAuth2/API key for production).
    """,
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)


# ── Middleware ────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Add X-Process-Time header to every response."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{elapsed:.4f}s"
    return response


# ── Global Exception Handler ──────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error. Check logs for details."},
    )


# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(demand.router, prefix="/api/v1")
app.include_router(customers.router, prefix="/api/v1")
app.include_router(churn.router, prefix="/api/v1")
app.include_router(inventory.router, prefix="/api/v1")
app.include_router(revenue.router, prefix="/api/v1")


# ── Health Check ──────────────────────────────────────────────────────────────

@app.get(
    "/health",
    tags=["Health"],
    summary="API health check",
    response_description="Service status and dependency checks",
)
async def health_check():
    """
    Returns health status of the API and its dependencies.
    Used by Docker, load balancers, and monitoring systems.
    """
    from pathlib import Path
    import redis as redis_lib
    from app.ml.forecasting.ensemble import _FORECAST_REGISTRY

    checks = {
        "api": "ok",
        "version": settings.APP_VERSION,
        "environment": settings.APP_ENV,
    }

    # Check data files
    data_files = {
        "products": Path("data/raw/products.parquet").exists(),
        "transactions": Path("data/raw/transactions.parquet").exists(),
        "daily_demand": Path("data/processed/daily_demand.parquet").exists(),
        "churn_features": Path("data/processed/churn_features.parquet").exists(),
    }
    checks["data_files"] = data_files

    # Check ML models
    model_dir = settings.model_path
    checks["models"] = {
        "forecast_models_loaded": len(_FORECAST_REGISTRY),
        "churn_model": (model_dir / "churn_lgbm.pkl").exists(),
        "kmeans_model": (model_dir / "kmeans_segmentation.pkl").exists(),
    }

    # Check Redis
    try:
        r = redis_lib.from_url(settings.REDIS_URL, socket_connect_timeout=1)
        r.ping()
        checks["redis"] = "ok"
    except Exception:
        checks["redis"] = "unavailable"

    # Check database
    try:
        from app.db.database import check_db_connection
        check_db_connection()
        checks["database"] = "ok"
    except Exception:
        checks["database"] = "unavailable"

    # Overall status
    all_ok = checks["redis"] != "error" and checks.get("database") != "error"
    http_status = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE

    return JSONResponse(
        status_code=http_status,
        content={"status": "healthy" if all_ok else "degraded", **checks},
    )


@app.get("/", tags=["Root"], include_in_schema=False)
async def root():
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
    }

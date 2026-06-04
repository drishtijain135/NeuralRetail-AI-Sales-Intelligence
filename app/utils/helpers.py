"""
app/utils/helpers.py
────────────────────
Shared utility functions used across the application.
"""

import hashlib
import json
import time
from datetime import datetime
from functools import wraps
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import redis

from app.core.config import settings
from app.core.logging import logger


# ── Redis Cache ──────────────────────────────────────────────────────────────

_redis_client: Optional[redis.Redis] = None


def get_redis() -> Optional[redis.Redis]:
    """Return a Redis client, or None if unavailable."""
    global _redis_client
    if _redis_client is None:
        try:
            _redis_client = redis.from_url(
                settings.REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            _redis_client.ping()
            logger.info("Redis connection established.")
        except Exception as exc:
            logger.warning(f"Redis unavailable – caching disabled. ({exc})")
            _redis_client = None
    return _redis_client


def cache_key(*args: Any) -> str:
    """Generate a deterministic cache key from arguments."""
    raw = json.dumps(args, sort_keys=True, default=str)
    return hashlib.md5(raw.encode()).hexdigest()


def cached(ttl: int = None, prefix: str = "nr"):
    """
    Decorator: cache the return value of a function in Redis.
    Falls back to direct call if Redis is unavailable.
    """
    ttl = ttl or settings.CACHE_TTL_SECONDS

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            r = get_redis()
            key = f"{prefix}:{func.__name__}:{cache_key(args, kwargs)}"

            if r:
                try:
                    cached_val = r.get(key)
                    if cached_val:
                        return json.loads(cached_val)
                except Exception:
                    pass

            result = func(*args, **kwargs)

            if r:
                try:
                    r.setex(key, ttl, json.dumps(result, default=str))
                except Exception:
                    pass

            return result

        return wrapper

    return decorator


# ── DataFrame Utilities ──────────────────────────────────────────────────────

def safe_divide(numerator: pd.Series, denominator: pd.Series, fill: float = 0.0) -> pd.Series:
    """Element-wise division handling zeros."""
    return numerator.div(denominator.replace(0, np.nan)).fillna(fill)


def winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """Clip series to percentile bounds."""
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lo, hi)


def df_to_records(df: pd.DataFrame) -> List[Dict]:
    """Convert DataFrame to list of dicts with JSON-safe types."""
    return json.loads(df.to_json(orient="records", date_format="iso"))


# ── Metrics ──────────────────────────────────────────────────────────────────

def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-9) -> float:
    """Mean Absolute Percentage Error."""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = y_true > epsilon
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-9) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2 + epsilon
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


# ── Timer ────────────────────────────────────────────────────────────────────

class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, label: str = ""):
        self.label = label
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start
        logger.debug(f"[Timer] {self.label}: {self.elapsed:.3f}s")


# ── Date Utilities ───────────────────────────────────────────────────────────

def parse_date(value: Any) -> datetime:
    """Parse various date representations to datetime."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y"):
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
    raise ValueError(f"Cannot parse date: {value!r}")


def date_range_str(start: str, end: str, freq: str = "D") -> List[str]:
    """Return list of date strings between start and end."""
    return [
        d.strftime("%Y-%m-%d")
        for d in pd.date_range(start=start, end=end, freq=freq)
    ]


# ── Formatting ───────────────────────────────────────────────────────────────

def fmt_currency(value: float, symbol: str = "$") -> str:
    if value >= 1_000_000:
        return f"{symbol}{value/1_000_000:.2f}M"
    if value >= 1_000:
        return f"{symbol}{value/1_000:.1f}K"
    return f"{symbol}{value:.2f}"


def fmt_pct(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f}%"

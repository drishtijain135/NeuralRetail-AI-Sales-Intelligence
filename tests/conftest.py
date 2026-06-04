"""
tests/conftest.py
──────────────────
Shared pytest fixtures and configuration.
"""

import sys
from pathlib import Path
import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def data_dir(project_root) -> Path:
    return project_root / "data"


@pytest.fixture(autouse=True)
def suppress_mlflow(monkeypatch):
    """Disable MLflow tracking during tests to avoid network calls."""
    import mlflow
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda *a, **kw: None)
    monkeypatch.setattr(mlflow, "set_experiment", lambda *a, **kw: None)
    monkeypatch.setattr(mlflow, "start_run", lambda *a, **kw: _NullContextManager())
    monkeypatch.setattr(mlflow, "log_params", lambda *a, **kw: None)
    monkeypatch.setattr(mlflow, "log_metrics", lambda *a, **kw: None)
    monkeypatch.setattr(mlflow, "log_metric", lambda *a, **kw: None)


class _NullContextManager:
    """Context manager that does nothing."""
    def __enter__(self):
        return MagicMock()
    def __exit__(self, *args):
        pass


from unittest.mock import MagicMock


# pytest.ini settings embedded as markers
def pytest_configure(config):
    config.addinivalue_line("markers", "slow: marks tests as slow (skip with -m 'not slow')")
    config.addinivalue_line("markers", "integration: marks integration tests")
    config.addinivalue_line("markers", "unit: marks unit tests")

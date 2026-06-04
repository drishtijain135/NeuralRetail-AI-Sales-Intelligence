# 🧠 NeuralRetail – AI Sales Intelligence & Predictive Analytics Platform

[![CI/CD](https://github.com/yourusername/neuralretail/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/yourusername/neuralretail/actions)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Production-ready AI platform for retail demand forecasting, customer segmentation, churn prediction, and inventory optimization — powered by Prophet, XGBoost, LightGBM, and a modern MLOps stack.

---

## 📋 Table of Contents

- [Features](#-features)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Quick Start](#-quick-start)
- [Docker Setup](#-docker-setup)
- [ML Models](#-ml-models)
- [API Reference](#-api-reference)
- [Dashboard](#-dashboard)
- [Project Structure](#-project-structure)
- [Development](#-development)
- [Testing](#-testing)
- [MLflow Tracking](#-mlflow-tracking)
- [Configuration](#-configuration)

---

## ✨ Features

| Feature | Description | Model |
|---------|-------------|-------|
| **Demand Forecasting** | Per-product daily demand prediction with confidence intervals | Prophet + XGBoost Ensemble |
| **Customer Segmentation** | Behavioral clustering using RFM analysis | RFM Rules + KMeans |
| **Churn Prediction** | Customer attrition risk scoring | LightGBM Classifier |
| **Inventory Optimization** | EOQ, Safety Stock, Reorder Point calculations | Formula-based + ML |
| **Revenue Analytics** | KPIs, trends, cohorts, category breakdowns | Aggregation Engine |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     NeuralRetail Platform                    │
├──────────────┬──────────────────────┬───────────────────────┤
│  Streamlit   │    FastAPI REST API  │    MLflow Tracking    │
│  Dashboard   │    (port 8000)       │    (port 5001)        │
│  (port 8501) │                      │                       │
├──────────────┴──────────────────────┴───────────────────────┤
│                    ML Model Layer                            │
│  ┌──────────────┐  ┌───────────┐  ┌───────┐  ┌──────────┐ │
│  │  Forecasting │  │ Segments  │  │ Churn │  │Inventory │ │
│  │Prophet+XGBst │  │RFM+KMeans │  │ LGBM  │  │EOQ/SS/ROP│ │
│  └──────────────┘  └───────────┘  └───────┘  └──────────┘ │
├─────────────────────────────────────────────────────────────┤
│              Data Layer (PostgreSQL + Redis)                 │
│         50k Customers | 500k Transactions | 2k Products     │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔧 Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.12 |
| API | FastAPI + Uvicorn |
| Dashboard | Streamlit + Plotly |
| Forecasting | Prophet + XGBoost |
| Segmentation | Scikit-learn KMeans |
| Churn | LightGBM |
| Data | Pandas + NumPy + PyArrow |
| Database | PostgreSQL 16 |
| Cache | Redis 7 |
| MLOps | MLflow 2.13 |
| Containers | Docker + Docker Compose |
| CI/CD | GitHub Actions |
| Testing | Pytest + pytest-cov |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- Docker & Docker Compose (for full stack)
- Git

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/neuralretail.git
cd neuralretail

# Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your settings (defaults work for local dev)
```

### 3. Generate Synthetic Data

```bash
# Full dataset (50k customers, 500k transactions, 2k products)
python generate_data.py

# Smaller dataset for development
python generate_data.py --customers 5000 --products 200 --transactions 50000
```

Expected output:
```
✓ Products: 2,000
✓ Customers: 50,000
✓ Transactions: 487,341   ← actual varies due to churn simulation
✓ Daily demand: 2,922,000 rows
✓ RFM features: 49,123 customers
✓ Churn features: 49,123 customers
✓ All data generated in 142.3s
```

### 4. Train ML Models

```bash
# Train all models (forecasters for top 50 products + segmentation + churn)
python train.py

# Train with custom settings
python train.py --forecast-products 100 --n-clusters 6

# Skip specific models
python train.py --skip-forecast          # Only train segmentation + churn
python train.py --skip-churn             # Only train forecast + segmentation
```

### 5. Start the API

```bash
uvicorn main:app --reload --port 8000
# API docs: http://localhost:8000/docs
```

### 6. Start the Dashboard

```bash
streamlit run dashboard/app.py
# Dashboard: http://localhost:8501
```

---

## 🐳 Docker Setup

### Full Stack (Recommended)

```bash
# Copy environment file
cp .env.example .env

# Start all services
docker compose up -d

# Watch logs
docker compose logs -f api

# Run data generation + training (one-time)
docker compose --profile train up trainer

# Access services
# API:       http://localhost:8000/docs
# Dashboard: http://localhost:8501
# MLflow:    http://localhost:5001
```

### Individual Services

```bash
# Start only infrastructure
docker compose up -d postgres redis mlflow

# Start API
docker compose up -d api

# Start dashboard
docker compose up -d dashboard

# Stop everything
docker compose down

# Stop + remove volumes (WARNING: deletes all data)
docker compose down -v
```

---

## 🤖 ML Models

### 1. Demand Forecasting – Prophet + XGBoost Ensemble

```
Features:
  lag_7d_sales, lag_30d_sales     ← Autoregressive signals
  rolling_mean_14d, rolling_std_7d ← Trend signals
  day_of_week, month, quarter      ← Temporal features
  promo_flag                       ← External regressor

Architecture:
  Prophet  ──┐
              ├── Weighted Blend (α=0.4) ──► Final Forecast
  XGBoost  ──┘

Metrics (typical):
  MAE:   ~8-15 units/day
  MAPE:  ~12-25%
  SMAPE: ~10-20%
```

### 2. Customer Segmentation – RFM + KMeans

```
RFM Segments (11 named tiers):
  Champions, Loyal Customers, Potential Loyalists,
  New Customers, Promising, Need Attention,
  About to Sleep, At Risk, Cannot Lose Them,
  Hibernating, Lost

KMeans Clusters (k=5 default):
  High-Value Active, Mid-Tier Regular,
  Low-Spend Occasional, Dormant High-Value, New Explorers

Features: recency_days, purchase_frequency, avg_order_value, total_spend
```

### 3. Churn Prediction – LightGBM

```
Features:
  days_since_last_order   ← Primary signal
  order_freq_trend        ← Order volume change
  basket_size_delta       ← Basket size change
  refund_rate             ← Return behaviour
  order_count_early/late  ← Activity trend

Target:  is_churned (binary)
Metrics (typical):
  AUC:       0.82–0.91
  F1:        0.65–0.78
  Precision: 0.70–0.85
  Recall:    0.60–0.75
```

### 4. Inventory Optimization

```
Economic Order Quantity (Wilson formula):
  EOQ = √(2DS/H)
  D = annual demand, S = ordering cost, H = holding cost/unit/year

Safety Stock (service-level method):
  SS = Z(α) × √LT × σ_demand
  Z(95%) = 1.645, Z(99%) = 2.326

Reorder Point:
  ROP = (avg_daily_demand × lead_time) + safety_stock
```

---

## 📡 API Reference

Base URL: `http://localhost:8000/api/v1`

Interactive docs: `http://localhost:8000/docs`

### Demand Forecasting

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/demand/forecast` | Generate demand forecast |
| `GET` | `/demand/history/{product_id}` | Historical demand data |

**Example – Forecast request:**
```bash
curl -X POST http://localhost:8000/api/v1/demand/forecast \
  -H "Content-Type: application/json" \
  -d '{"product_id": "P00001", "horizon_days": 30}'
```

### Customer Segmentation

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/customers/segment` | Segment customers |
| `GET` | `/customers/{id}/profile` | Customer profile |

### Churn Prediction

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/churn/predict` | Score churn risk |
| `GET` | `/churn/at-risk` | Paginated at-risk list |

### Inventory

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/inventory/reorder-check` | Reorder recommendations |
| `GET` | `/inventory/status` | Overall health status |

### Revenue

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/revenue/summary` | KPIs and breakdowns |

### Health

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health check |

---

## 📊 Dashboard

The Streamlit dashboard provides 6 pages:

| Page | URL | Description |
|------|-----|-------------|
| Executive Overview | `/` | High-level KPIs and trends |
| Demand Forecast | `/Demand_Forecast` | Product-level forecasts |
| Customer Segments | `/Customer_Segments` | RFM + KMeans analysis |
| Churn Risk | `/Churn_Risk` | At-risk customers |
| Inventory | `/Inventory` | Stock health + reorders |
| Revenue Analytics | `/Revenue_Analytics` | Deep revenue intelligence |

---

## 📁 Project Structure

```
neuralretail/
├── app/
│   ├── api/routers/        # FastAPI route handlers
│   ├── api/schemas/        # Pydantic request/response models
│   ├── ml/
│   │   ├── forecasting/    # Prophet + XGBoost ensemble
│   │   ├── segmentation/   # RFM + KMeans
│   │   ├── churn/          # LightGBM classifier
│   │   └── inventory/      # EOQ / Safety Stock / ROP
│   ├── core/               # Config + logging
│   ├── db/                 # SQLAlchemy models + session
│   └── utils/              # Data generator + helpers
├── dashboard/
│   ├── app.py              # Streamlit entrypoint
│   ├── components/         # Reusable charts + metrics
│   └── pages/              # 5 dashboard pages
├── tests/
│   ├── unit/               # ML model unit tests
│   └── integration/        # API integration tests
├── docker/                 # Dockerfiles
├── .github/workflows/      # CI/CD pipeline
├── main.py                 # FastAPI app entrypoint
├── train.py                # ML training pipeline
├── generate_data.py        # Synthetic data generator
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 🛠️ Development

### Running Tests

```bash
# All tests
pytest

# Unit tests only (fast)
pytest tests/unit/ -v

# Integration tests
pytest tests/integration/ -v

# With coverage report
pytest --cov=app --cov-report=html
open reports/coverage/index.html

# Skip slow tests
pytest -m "not slow"
```

### Code Quality

```bash
# Lint
ruff check .

# Format
black .

# Type check
mypy app/core/ app/ml/ --ignore-missing-imports
```

### Adding a New ML Model

1. Create model class in `app/ml/<domain>/`
2. Add Pydantic schemas in `app/api/schemas/`
3. Add FastAPI router in `app/api/routers/`
4. Register router in `main.py`
5. Add unit tests in `tests/unit/`
6. Add to `train.py` pipeline

---

## 📈 MLflow Tracking

All model training runs are tracked in MLflow.

```bash
# Start MLflow UI (if not using Docker)
mlflow ui --port 5001 --backend-store-uri ./mlflow

# Access: http://localhost:5001
```

Tracked per run:
- **Parameters**: model hyperparameters, feature lists, thresholds
- **Metrics**: MAE, RMSE, MAPE, AUC, F1, Silhouette Score
- **Artifacts**: serialized model files, feature importance charts

---

## ⚙️ Configuration

All settings are in `.env` (copy from `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `NUM_CUSTOMERS` | `50000` | Synthetic customers |
| `NUM_PRODUCTS` | `2000` | Synthetic products |
| `NUM_TRANSACTIONS` | `500000` | Synthetic transactions |
| `FORECAST_HORIZON_DAYS` | `30` | Default forecast window |
| `CHURN_THRESHOLD` | `0.5` | Default churn probability cutoff |
| `MLFLOW_TRACKING_URI` | `http://localhost:5001` | MLflow server |
| `REDIS_URL` | `redis://localhost:6379/0` | Cache backend |
| `DATABASE_URL` | `postgresql://...` | PostgreSQL |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push: `git push origin feature/amazing-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License – see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Facebook Prophet](https://facebook.github.io/prophet/) – Time series forecasting
- [XGBoost](https://xgboost.readthedocs.io/) – Gradient boosting
- [LightGBM](https://lightgbm.readthedocs.io/) – Fast gradient boosting
- [FastAPI](https://fastapi.tiangolo.com/) – Modern Python API framework
- [Streamlit](https://streamlit.io/) – Data app framework
- [MLflow](https://mlflow.org/) – ML experiment tracking

---

*Built with ❤️ for the retail ML community*

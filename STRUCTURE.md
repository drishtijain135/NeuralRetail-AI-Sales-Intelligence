# NeuralRetail – Project Structure

```
neuralretail/
├── app/
│   ├── api/
│   │   ├── routers/
│   │   │   ├── demand.py          # Demand forecasting endpoints
│   │   │   ├── customers.py       # Customer segmentation endpoints
│   │   │   ├── churn.py           # Churn prediction endpoints
│   │   │   ├── inventory.py       # Inventory optimization endpoints
│   │   │   └── revenue.py         # Revenue analytics endpoints
│   │   ├── models/
│   │   │   └── __init__.py
│   │   └── schemas/
│   │       ├── demand.py          # Pydantic schemas for demand
│   │       ├── customers.py       # Pydantic schemas for customers
│   │       ├── churn.py           # Pydantic schemas for churn
│   │       ├── inventory.py       # Pydantic schemas for inventory
│   │       └── revenue.py         # Pydantic schemas for revenue
│   ├── ml/
│   │   ├── forecasting/
│   │   │   ├── prophet_model.py   # Prophet forecasting model
│   │   │   ├── xgboost_model.py   # XGBoost forecasting model
│   │   │   └── ensemble.py        # Ensemble (Prophet + XGBoost)
│   │   ├── segmentation/
│   │   │   ├── rfm.py             # RFM Analysis
│   │   │   └── kmeans.py          # KMeans clustering
│   │   ├── churn/
│   │   │   └── lgbm_classifier.py # LightGBM churn classifier
│   │   └── inventory/
│   │       └── optimizer.py       # EOQ / Safety Stock / ROP
│   ├── core/
│   │   ├── config.py              # App configuration & env vars
│   │   └── logging.py             # Structured logging setup
│   ├── db/
│   │   ├── database.py            # SQLAlchemy engine & session
│   │   └── models.py              # ORM models
│   └── utils/
│       ├── data_generator.py      # Synthetic retail data generator
│       └── helpers.py             # Shared utility functions
├── dashboard/
│   ├── app.py                     # Streamlit entrypoint
│   ├── components/
│   │   ├── charts.py              # Reusable chart components
│   │   └── metrics.py             # Metric card components
│   └── pages/
│       ├── 1_Executive_Overview.py
│       ├── 2_Demand_Forecast.py
│       ├── 3_Customer_Segments.py
│       ├── 4_Churn_Risk.py
│       ├── 5_Inventory.py
│       └── 6_Revenue_Analytics.py
├── data/
│   ├── raw/                       # Raw synthetic data (CSV)
│   ├── processed/                 # Feature-engineered data
│   └── models/                    # Serialized ML models
├── tests/
│   ├── unit/
│   │   ├── test_forecasting.py
│   │   ├── test_segmentation.py
│   │   ├── test_churn.py
│   │   └── test_inventory.py
│   └── integration/
│       └── test_api.py
├── mlflow/                        # MLflow artifact store
├── docker/
│   ├── Dockerfile.api
│   ├── Dockerfile.dashboard
│   └── Dockerfile.mlflow
├── .github/
│   └── workflows/
│       └── ci-cd.yml              # GitHub Actions CI/CD
├── main.py                        # FastAPI application entrypoint
├── train.py                       # ML training pipeline
├── generate_data.py               # Data generation script
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

"""
app/db/models.py
────────────────
SQLAlchemy ORM models representing core retail entities.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


class Customer(Base):
    """Retail customer entity."""

    __tablename__ = "customers"
    __table_args__ = (
        Index("ix_customers_email", "email"),
        Index("ix_customers_segment", "segment"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, index=True)
    customer_id: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    email: Mapped[str] = mapped_column(String(255), nullable=True)
    age: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    gender: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    region: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    signup_date: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    segment: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    churn_probability: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_churned: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    transactions: Mapped[list["Transaction"]] = relationship(
        back_populates="customer", lazy="dynamic"
    )


class Product(Base):
    """Retail product entity."""

    __tablename__ = "products"
    __table_args__ = (
        Index("ix_products_category", "category"),
        Index("ix_products_sku", "sku"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, index=True)
    product_id: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    sku: Mapped[str] = mapped_column(String(100), unique=True)
    name: Mapped[str] = mapped_column(String(255))
    category: Mapped[str] = mapped_column(String(100))
    subcategory: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    unit_price: Mapped[float] = mapped_column(Float)
    cost_price: Mapped[float] = mapped_column(Float)
    current_stock: Mapped[int] = mapped_column(Integer, default=0)
    reorder_point: Mapped[int] = mapped_column(Integer, default=0)
    safety_stock: Mapped[int] = mapped_column(Integer, default=0)
    eoq: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    lead_time_days: Mapped[int] = mapped_column(Integer, default=7)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    transactions: Mapped[list["Transaction"]] = relationship(
        back_populates="product", lazy="dynamic"
    )


class Transaction(Base):
    """Individual retail transaction / order line."""

    __tablename__ = "transactions"
    __table_args__ = (
        Index("ix_transactions_date", "transaction_date"),
        Index("ix_transactions_customer", "customer_id"),
        Index("ix_transactions_product", "product_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, index=True)
    transaction_id: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    customer_id: Mapped[str] = mapped_column(
        String(50), ForeignKey("customers.customer_id"), index=True
    )
    product_id: Mapped[str] = mapped_column(
        String(50), ForeignKey("products.product_id"), index=True
    )
    transaction_date: Mapped[datetime] = mapped_column(DateTime, index=True)
    quantity: Mapped[int] = mapped_column(Integer)
    unit_price: Mapped[float] = mapped_column(Float)
    total_amount: Mapped[float] = mapped_column(Float)
    discount: Mapped[float] = mapped_column(Float, default=0.0)
    promo_flag: Mapped[bool] = mapped_column(Boolean, default=False)
    channel: Mapped[str] = mapped_column(String(50), default="online")
    is_returned: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    customer: Mapped["Customer"] = relationship(back_populates="transactions")
    product: Mapped["Product"] = relationship(back_populates="transactions")


class Prediction(Base):
    """Stored ML predictions for audit trail and dashboards."""

    __tablename__ = "predictions"
    __table_args__ = (
        Index("ix_predictions_type", "prediction_type"),
        Index("ix_predictions_entity", "entity_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, index=True)
    prediction_type: Mapped[str] = mapped_column(
        String(50), index=True
    )  # demand | churn | segment
    entity_id: Mapped[str] = mapped_column(
        String(50), index=True
    )  # product_id | customer_id
    prediction_date: Mapped[datetime] = mapped_column(DateTime, index=True)
    predicted_value: Mapped[float] = mapped_column(Float)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    model_version: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

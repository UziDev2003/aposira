"""Pydantic request and response schemas for the forecasting service."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from datetime import date

from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    """Generate a demand forecast."""

    sku: str = Field(min_length=1)
    store_id: str = Field(min_length=1)
    horizon: Literal[7, 14, 30] = 7
    model_type: Literal["auto", "seasonal_naive", "moving_average", "tsb", "histgb", "histgb_weather", "lightgbm", "prophet", "ensemble"] = "auto"
    interval_level: float = Field(default=0.9, ge=0.8, le=0.99)
    use_external: bool = False


class ExternalRefreshRequest(BaseModel):
    store_id: str = Field(min_length=1,max_length=128)
    latitude: float = Field(ge=23.0,le=38.0,allow_inf_nan=False)
    longitude: float = Field(ge=60.0,le=78.0,allow_inf_nan=False)
    start_date: date
    end_date: date
    include_prices: bool = True


class InventoryRecommendationRequest(BaseModel):
    """Build an inventory plan for a SKU."""

    sku: str
    store_id: str
    current_stock: float = Field(ge=0)
    service_level: float = Field(default=0.95, gt=0, lt=1)


class SimulationRequest(BaseModel):
    """Compare inventory policies over the recorded history."""

    sku: str
    store_id: str
    initial_stock: float = Field(default=1000, ge=0)


class SyncRequest(BaseModel):
    """Pull POS sales from the commerce service."""

    organization_id: str = Field(min_length=1)
    branch_id: str = Field(min_length=1)


class DataList(BaseModel):
    """A generic list response."""

    data: List[Dict[str, Any]] = []
    count: int


class ForecastResponse(BaseModel):
    """The result of a forecast run."""

    message: str
    forecast: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    details: Dict[str, Any] = {}


class SyncResponse(BaseModel):
    """The result of a commerce sync."""

    rows: int
    inserted: int
    source: str = "commerce-api"
    warnings: List[str] = []


class InventoryRecommendation(BaseModel):
    """An inventory plan."""

    sku: str
    store_id: str
    service_level: float
    current_stock: float
    avg_daily_demand: float
    eoq: float
    safety_stock: float
    reorder_point: float
    days_of_supply: Optional[float] = None
    reorder_needed: bool
    recommended_quantity: float
    status: str

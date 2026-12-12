"""HTTP routers for the forecasting service."""
from __future__ import annotations

from app.api import data, forecast, inventory, reports

__all__ = ["data", "forecast", "inventory", "reports"]

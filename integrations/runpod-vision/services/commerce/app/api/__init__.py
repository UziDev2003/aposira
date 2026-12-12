"""HTTP routers for the commerce service."""
from __future__ import annotations

from app.api import customers, orders, products, sales, stock

__all__ = ["products", "stock", "orders", "customers", "sales"]

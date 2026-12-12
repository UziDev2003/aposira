"""Client for the APOSIRA commerce service.

This is how the forecasting service obtains POS sales history: the commerce
service owns the transactions, the forecasting service owns the models. The
two talk over HTTP so they can be deployed on different machines.

Configuration comes from the environment:

* `COMMERCE_API_URL` - base URL of the commerce service
  (default `http://commerce-api:8000`).
* `COMMERCE_API_TIMEOUT` - request timeout in seconds (default 30).
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger("aposira.forecasting.commerce")

DEFAULT_BASE_URL = "http://commerce-api:8000"
DEFAULT_TIMEOUT = 30.0


class CommerceServiceError(RuntimeError):
    """Raised when the commerce service cannot be reached or answers badly."""


class CommerceClient:
    """Minimal HTTP client for the commerce sales feed."""

    def __init__(self, base_url: Optional[str] = None, timeout: Optional[float] = None):
        self.base_url = (base_url or os.getenv("COMMERCE_API_URL") or DEFAULT_BASE_URL).rstrip("/")
        if timeout is None:
            try:
                timeout = float(os.getenv("COMMERCE_API_TIMEOUT", DEFAULT_TIMEOUT))
            except (TypeError, ValueError):
                timeout = DEFAULT_TIMEOUT
        self.timeout = timeout

    def fetch_sales(self, organization_id: str, branch_id: str) -> pd.DataFrame:
        """Fetch completed POS sales for a branch.

        Returns a DataFrame with the columns the forecasting models expect:
        date, sku, store_id, sales_qty, unit_price, promotion_flag.
        """
        payload = self._get(
            "/api/v1/sales",
            params={"organization_id": organization_id, "branch_id": branch_id},
        )
        records = payload.get("data") if isinstance(payload, dict) else None
        if records is None:
            raise CommerceServiceError(
                "The commerce service returned an unexpected sales payload"
            )
        return self.to_frame(records)

    @staticmethod
    def to_frame(records: List[Dict[str, Any]]) -> pd.DataFrame:
        """Convert commerce sales records into the forecasting sales frame."""
        columns = [
            "date",
            "sku",
            "store_id",
            "sales_qty",
            "unit_price",
            "promotion_flag",
        ]
        if not records:
            return pd.DataFrame(columns=columns)
        frame = pd.DataFrame(records)
        for column in columns:
            if column not in frame.columns:
                frame[column] = None
        return frame[columns]

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - httpx is a hard dependency
            raise CommerceServiceError(
                "httpx is required to call the commerce service"
            ) from exc

        url = f"{self.base_url}{path}"
        try:
            response = httpx.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            logger.warning("Commerce service call failed: %s", exc)
            raise CommerceServiceError(
                f"Could not reach the commerce service at {url}: {exc}"
            ) from exc

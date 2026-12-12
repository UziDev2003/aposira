"""Completed sales feed.

This endpoint is the integration point between the commerce service and the
forecasting service: `POST /forecasting/api/v1/data/sync` calls it to pull
POS history.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from apocore.tenancy import Scope, resolve_scope

from app.api.deps import get_db
from app.schemas import SaleRecord, SalesList
from app.service import CommerceService

router = APIRouter(prefix="/sales", tags=["sales"])


@router.get("", response_model=SalesList, summary="Completed POS sales")
def list_sales(
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> SalesList:
    """Completed sales for the branch, ready to feed the forecasting service.

    Field names match the forecasting sales schema exactly:
    `date`, `sku`, `store_id`, `sales_qty`, `unit_price`, `promotion_flag`.
    `store_id` is the branch identifier and `unit_price` is in rupees.
    """
    records = CommerceService(db).sales_records(scope.organization_id, scope.branch_id)
    return SalesList(data=[SaleRecord(**record) for record in records], count=len(records))

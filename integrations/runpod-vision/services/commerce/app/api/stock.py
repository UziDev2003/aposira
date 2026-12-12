"""Stock balance and movement endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from apocore.tenancy import Scope, resolve_scope, resolve_scope_optional

from app.api.deps import get_db, pick_branch, pick_organization
from app.schemas import (
    StockList,
    StockMovementCreate,
    StockMovementList,
    StockMovementOut,
    StockOut,
)
from app.service import CommerceService

router = APIRouter(prefix="/stock", tags=["stock"])


@router.get("", response_model=StockList, summary="Stock balances for the branch")
def list_stock(
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> StockList:
    """On-hand, reserved and available stock for every product in scope.

    Requires a branch. `reserved` counts quantities held by orders that are
    neither completed nor cancelled.
    """
    rows = CommerceService(db).stock_rows(scope.organization_id, scope.branch_id)
    return StockList(data=[StockOut(**row) for row in rows], count=len(rows))


@router.post(
    "/movements",
    response_model=StockMovementOut,
    status_code=200,
    summary="Record a stock movement",
)
def record_movement(
    payload: StockMovementCreate,
    scope: Optional[Scope] = Depends(resolve_scope_optional),
    db: Session = Depends(get_db),
) -> StockMovementOut:
    """Append to the stock ledger.

    The ledger is append-only. The call is idempotent on
    (organization, branch, sku, reference): replaying it with the same
    quantity and reason succeeds without writing a second row, while reusing
    the reference with different values is a conflict.
    """
    organization_id = pick_organization(scope, payload.organization_id)
    branch_id = pick_branch(scope, payload.branch_id)
    result = CommerceService(db).record_movement(
        organization_id=organization_id,
        branch_id=branch_id,
        sku=payload.sku,
        quantity=payload.quantity,
        reason=payload.reason,
        reference=payload.reference,
    )
    db.commit()
    return StockMovementOut(**result)


@router.get(
    "/movements", response_model=StockMovementList, summary="List stock movements"
)
def list_movements(
    scope: Scope = Depends(resolve_scope),
    limit: int = Query(default=200, ge=1, le=5000),
    db: Session = Depends(get_db),
) -> StockMovementList:
    """The append-only ledger for the branch, newest first."""
    movements = CommerceService(db).list_movements(
        scope.organization_id, scope.branch_id, limit
    )
    return StockMovementList(
        data=[StockMovementOut.model_validate(m, from_attributes=True) for m in movements],
        count=len(movements),
    )


@router.get("/{sku}", response_model=StockOut, summary="Stock balance for one SKU")
def get_stock(
    sku: str,
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> StockOut:
    return StockOut(**CommerceService(db).stock(scope.organization_id, scope.branch_id, sku))

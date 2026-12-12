"""Order, checkout and fulfilment endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from apocore.tenancy import Scope, resolve_scope, resolve_scope_optional

from app.api.deps import get_db, pick_branch, pick_organization
from app.schemas import (
    CheckoutRequest,
    OrderList,
    OrderOut,
    ReceiptOut,
    TransitionRequest,
)
from app.service import CommerceService

router = APIRouter(prefix="/orders", tags=["orders"])


@router.get("", response_model=OrderList, summary="List orders")
def list_orders(
    scope: Scope = Depends(resolve_scope),
    status: str = Query(default=None, description="Filter by order status"),
    limit: int = Query(default=200, ge=1, le=5000),
    db: Session = Depends(get_db),
) -> OrderList:
    """Orders placed in the branch in scope, newest first."""
    orders = CommerceService(db).list_orders(
        scope.organization_id, scope.branch_id, status, limit
    )
    return OrderList(
        data=[OrderOut(**CommerceService._order_payload(o)) for o in orders],
        count=len(orders),
    )


@router.post("", response_model=OrderOut, status_code=200, summary="Check out a sale")
def checkout(
    payload: CheckoutRequest,
    scope: Optional[Scope] = Depends(resolve_scope_optional),
    db: Session = Depends(get_db),
) -> OrderOut:
    """Record a POS, online or telephone order.

    A `pos` order completes immediately: it writes the sale movements, earns
    loyalty points and appears in the audit trail. An `online` or `telephone`
    order starts at `received` and reserves stock until it is completed.
    """
    organization_id = pick_organization(scope, payload.organization_id)
    branch_id = pick_branch(scope, payload.branch_id)
    result = CommerceService(db).checkout(
        organization_id=organization_id,
        branch_id=branch_id,
        cart=payload.cart,
        source=payload.source,
        customer_id=payload.customer_id,
        payment=payload.payment,
        reference=payload.reference,
    )
    db.commit()
    return OrderOut(**result)


@router.get("/{order_id}", response_model=OrderOut, summary="Get one order")
def get_order(
    order_id: str,
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> OrderOut:
    order = CommerceService(db).get_order(scope.organization_id, scope.branch_id, order_id)
    return OrderOut(**CommerceService._order_payload(order))


@router.post(
    "/{order_id}/transition", response_model=OrderOut, summary="Move an order forward"
)
def transition_order(
    order_id: str,
    payload: TransitionRequest,
    scope: Optional[Scope] = Depends(resolve_scope_optional),
    db: Session = Depends(get_db),
) -> OrderOut:
    """Apply a fulfilment transition.

    Dispatching requires a rider. Completing requires delivery proof when the
    order was dispatched, and requires confirmed cash collection for a COD
    order. Completing writes the sale movements and loyalty points.
    """
    organization_id = pick_organization(scope, payload.organization_id)
    branch_id = pick_branch(scope, payload.branch_id)
    result = CommerceService(db).transition(
        organization_id=organization_id,
        branch_id=branch_id,
        order_id=order_id,
        status=payload.status,
        rider=payload.rider,
        proof=payload.proof,
        cod_collected=payload.cod_collected,
    )
    db.commit()
    return OrderOut(**result)


@router.get("/{order_id}/receipt", response_model=ReceiptOut, summary="Order receipt")
def receipt(
    order_id: str,
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> ReceiptOut:
    """A printable receipt document for one order."""
    return ReceiptOut(
        **CommerceService(db).receipt(scope.organization_id, scope.branch_id, order_id)
    )

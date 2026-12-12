"""Customer, loyalty and audit endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from apocore.tenancy import Scope, resolve_scope, resolve_scope_optional

from app.api.deps import get_db, pick_organization
from app.schemas import (
    AuditList,
    AuditOut,
    CustomerCreate,
    CustomerList,
    CustomerOut,
    LoyaltyList,
    LoyaltyOut,
)
from app.service import CommerceService

customers_router = APIRouter(prefix="/customers", tags=["customers"])
loyalty_router = APIRouter(prefix="/loyalty", tags=["customers"])
audit_router = APIRouter(prefix="/audit", tags=["audit"])


@customers_router.get("", response_model=CustomerList, summary="List customers")
def list_customers(
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> CustomerList:
    customers = CommerceService(db).list_customers(scope.organization_id)
    return CustomerList(
        data=[CustomerOut.model_validate(c) for c in customers], count=len(customers)
    )


@customers_router.post(
    "", response_model=CustomerOut, status_code=200, summary="Register a customer"
)
def register_customer(
    payload: CustomerCreate,
    scope: Optional[Scope] = Depends(resolve_scope_optional),
    db: Session = Depends(get_db),
) -> CustomerOut:
    """Register a customer, or update their name if the id already exists."""
    organization_id = pick_organization(scope, payload.organization_id)
    customer = CommerceService(db).register_customer(
        organization_id, payload.customer_id, payload.name
    )
    db.commit()
    return CustomerOut.model_validate(customer)


@loyalty_router.get("", response_model=LoyaltyList, summary="Loyalty points")
def list_loyalty(
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> LoyaltyList:
    """Every loyalty entry for the organization, newest first."""
    entries = CommerceService(db).list_loyalty(scope.organization_id)
    return LoyaltyList(
        data=[LoyaltyOut.model_validate(e) for e in entries], count=len(entries)
    )


@audit_router.get("", response_model=AuditList, summary="Audit trail")
def list_audit(
    scope: Scope = Depends(resolve_scope),
    limit: int = Query(default=200, ge=1, le=5000),
    db: Session = Depends(get_db),
) -> AuditList:
    """The immutable audit trail for the branch, newest first."""
    entries = CommerceService(db).list_audit(scope.organization_id, scope.branch_id, limit)
    return AuditList(
        data=[AuditOut.model_validate(e) for e in entries], count=len(entries)
    )

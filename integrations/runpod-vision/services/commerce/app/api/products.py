"""Product catalog endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from apocore.tenancy import Scope, resolve_scope, resolve_scope_optional

from app.api.deps import get_db, pick_organization
from app.schemas import ProductCreate, ProductList, ProductOut
from app.service import CommerceService

router = APIRouter(prefix="/products", tags=["products"])


@router.get("", response_model=ProductList, summary="List products")
def list_products(
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> ProductList:
    """Every product registered for the organization in scope."""
    products = CommerceService(db).list_products(scope.organization_id)
    return ProductList(data=[ProductOut.model_validate(p) for p in products], count=len(products))


@router.post("", response_model=ProductOut, status_code=200, summary="Create or update a product")
def upsert_product(
    payload: ProductCreate,
    scope: Optional[Scope] = Depends(resolve_scope_optional),
    db: Session = Depends(get_db),
) -> ProductOut:
    """Create a product or update its name, price and cost.

    Upsert semantics match the original ledger: the same SKU is updated in
    place rather than rejected.
    """
    organization_id = pick_organization(scope, payload.organization_id)
    product = CommerceService(db).upsert_product(
        organization_id=organization_id,
        sku=payload.sku,
        name=payload.name,
        price_paisa=payload.price_paisa,
        cost_paisa=payload.cost_paisa,
    )
    db.commit()
    return ProductOut.model_validate(product)


@router.get("/{sku}", response_model=ProductOut, summary="Get one product")
def get_product(
    sku: str,
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> ProductOut:
    product = CommerceService(db).get_product(scope.organization_id, sku)
    return ProductOut.model_validate(product)

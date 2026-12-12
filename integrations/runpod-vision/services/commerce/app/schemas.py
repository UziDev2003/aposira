"""Pydantic request and response schemas for the commerce service."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class ProductCreate(BaseModel):
    """Upsert a product. Amounts are integer paisa."""

    organization_id: Optional[str] = Field(default=None, description="Organization (tenant) identifier. May also come from the query string or the X-Organization-Id header.")
    sku: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=255)
    price_paisa: int = Field(ge=0, description="Selling price in paisa (100 paisa = 1 PKR)")
    cost_paisa: int = Field(ge=0, description="Unit cost in paisa")


class ProductOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    organization_id: str
    sku: str
    name: str
    price_paisa: int
    cost_paisa: int
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class ProductList(BaseModel):
    data: List[ProductOut]
    count: int


class CustomerCreate(BaseModel):
    organization_id: Optional[str] = Field(default=None, description="Organization (tenant) identifier. May also come from the query string or the X-Organization-Id header.")
    customer_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=255)


class CustomerOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    organization_id: str
    customer_id: str
    name: str
    created_at: Optional[datetime] = None


class CustomerList(BaseModel):
    data: List[CustomerOut]
    count: int


class LoyaltyOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    organization_id: str
    customer_id: str
    points: int
    reference: str
    created_at: Optional[datetime] = None


class LoyaltyList(BaseModel):
    data: List[LoyaltyOut]
    count: int


class StockMovementCreate(BaseModel):
    organization_id: Optional[str] = Field(default=None, description="Organization (tenant) identifier. May also come from the query string or the X-Organization-Id header.")
    branch_id: Optional[str] = Field(default=None, description="Branch identifier. May also come from the query string or the X-Branch-Id header.")
    sku: str = Field(min_length=1, max_length=128)
    quantity: int = Field(description="Signed quantity. Negative removes stock.")
    reason: str = Field(min_length=1, max_length=128)
    reference: str = Field(
        min_length=1,
        max_length=255,
        description="Unique movement reference. Makes the call idempotent.",
    )


class StockMovementOut(BaseModel):
    id: int
    organization_id: str
    branch_id: str
    sku: str
    quantity: int
    reason: str
    reference: str
    created_at: Optional[datetime] = None
    idempotent_replay: bool = False


class StockMovementList(BaseModel):
    data: List[StockMovementOut]
    count: int


class StockOut(BaseModel):
    sku: str
    branch_id: str
    on_hand: int
    reserved: int
    available: int


class StockList(BaseModel):
    data: List[StockOut]
    count: int


class CheckoutRequest(BaseModel):
    organization_id: Optional[str] = Field(default=None, description="Organization (tenant) identifier. May also come from the query string or the X-Organization-Id header.")
    branch_id: Optional[str] = Field(default=None, description="Branch identifier. May also come from the query string or the X-Branch-Id header.")
    cart: Dict[str, int] = Field(description="SKU to quantity. Quantities must be positive.")
    source: str = Field(default="pos", description="pos, online or telephone")
    payment: str = Field(default="cash", description="cash, external_paid or cod")
    customer_id: str = Field(default="")
    reference: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Idempotency key. Replaying it with the same payload returns the same order.",
    )


class OrderItemOut(BaseModel):
    sku: str
    name: str
    quantity: int
    unit_price_paisa: int
    line_total_paisa: int


class OrderOut(BaseModel):
    id: str
    organization_id: str
    branch_id: str
    source: str
    customer_id: str
    payment: str
    status: str
    rider: str
    proof: str
    total_paisa: int
    currency: str = "PKR"
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    items: List[OrderItemOut] = []
    idempotent_replay: bool = False


class OrderList(BaseModel):
    data: List[OrderOut]
    count: int


class TransitionRequest(BaseModel):
    """Apply a fulfilment transition to an order."""

    status: str = Field(description="Target status for the order")
    organization_id: Optional[str] = Field(default=None, description="Organization (tenant) identifier. May also come from the query string or the X-Organization-Id header.")
    branch_id: Optional[str] = Field(default=None, description="Branch identifier. May also come from the query string or the X-Branch-Id header.")
    rider: str = Field(default="")
    proof: str = Field(default="")
    cod_collected: bool = Field(default=False)


class ReceiptOut(BaseModel):
    order_id: str
    organization_id: str
    branch_id: str
    source: str
    payment: str
    status: str
    customer_id: str
    rider: str
    proof: str
    created_at: Optional[str] = None
    completed_at: Optional[str] = None
    total_paisa: int
    currency: str = "PKR"
    items: List[OrderItemOut] = []


class AuditOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    organization_id: str
    branch_id: str
    action: str
    reference: str
    detail: str
    created_at: Optional[datetime] = None


class AuditList(BaseModel):
    data: List[AuditOut]
    count: int


class SaleRecord(BaseModel):
    """One completed sale, in the shape the forecasting service consumes."""

    date: str
    sku: str
    store_id: str
    sales_qty: int
    unit_price: float
    promotion_flag: int = 0


class SalesList(BaseModel):
    data: List[SaleRecord]
    count: int

"""Commerce business logic, ported from `aposira/commerce.py`.

The original implementation used raw SQLite with `BEGIN IMMEDIATE`. This
version uses SQLAlchemy sessions on PostgreSQL and takes row locks with
`SELECT ... FOR UPDATE` where the original took the write lock, so concurrent
checkouts cannot oversell the same stock.

The rules are unchanged:
* The stock ledger is append-only.
* Checkout is idempotent on its reference.
* A movement is idempotent on (organization, branch, sku, reference).
* The order status machine and its guards are identical.
* Loyalty points are one point per 100 PKR of a completed sale.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from apocore.errors import ConflictError, NotFoundError, ValidationError

from app.models import (
    AuditEntry,
    Customer,
    LoyaltyEntry,
    Order,
    OrderItem,
    Product,
    StockMovement,
)

#: Valid order sources and payment methods.
ORDER_SOURCES = ("pos", "online", "telephone")
PAYMENT_METHODS = ("cash", "external_paid", "cod")

#: Allowed order status transitions.
TRANSITIONS: Dict[str, List[str]] = {
    "received": ["accepted", "cancelled"],
    "accepted": ["picking", "cancelled"],
    "picking": ["packed", "cancelled"],
    "packed": ["ready", "cancelled"],
    "ready": ["dispatched", "completed", "cancelled"],
    "dispatched": ["completed", "failed"],
    "failed": ["dispatched", "cancelled"],
    "completed": [],
    "cancelled": [],
}

#: Statuses that no longer reserve stock.
NON_RESERVING_STATUSES = ("completed", "cancelled")

#: One loyalty point per this many paisa of a completed sale.
PAISA_PER_LOYALTY_POINT = 10000


def _require_text(value: Optional[str], field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} is required")
    return value.strip()


def _require_non_negative_int(value, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValidationError(f"{field} must be a non-negative integer number of paisa")
    return value


class CommerceService:
    """Business operations for one organization/branch scope."""

    def __init__(self, session: Session):
        self.session = session

    # ── Catalog ─────────────────────────────────────────────────────────────

    def upsert_product(
        self,
        organization_id: str,
        sku: str,
        name: str,
        price_paisa: int,
        cost_paisa: int,
    ) -> Product:
        """Create or update a product."""
        organization_id = _require_text(organization_id, "organization_id")
        sku = _require_text(sku, "sku")
        name = _require_text(name, "name")
        price_paisa = _require_non_negative_int(price_paisa, "price_paisa")
        cost_paisa = _require_non_negative_int(cost_paisa, "cost_paisa")

        product = self.session.get(Product, (organization_id, sku))
        if product is None:
            product = Product(
                organization_id=organization_id,
                sku=sku,
                name=name,
                price_paisa=price_paisa,
                cost_paisa=cost_paisa,
            )
            self.session.add(product)
        else:
            product.name = name
            product.price_paisa = price_paisa
            product.cost_paisa = cost_paisa
        self.session.flush()
        return product

    def list_products(self, organization_id: str) -> List[Product]:
        organization_id = _require_text(organization_id, "organization_id")
        stmt = (
            select(Product)
            .where(Product.organization_id == organization_id)
            .order_by(Product.sku)
        )
        return list(self.session.execute(stmt).scalars())

    def get_product(self, organization_id: str, sku: str) -> Product:
        organization_id = _require_text(organization_id, "organization_id")
        sku = _require_text(sku, "sku")
        product = self.session.get(Product, (organization_id, sku))
        if product is None:
            raise NotFoundError(
                f"Product {sku} was not found in organization {organization_id}",
                {"sku": sku, "organization_id": organization_id},
            )
        return product

    # ── Customers and loyalty ───────────────────────────────────────────────

    def register_customer(self, organization_id: str, customer_id: str, name: str) -> Customer:
        organization_id = _require_text(organization_id, "organization_id")
        customer_id = _require_text(customer_id, "customer_id")
        name = _require_text(name, "name")
        customer = self.session.get(Customer, (organization_id, customer_id))
        if customer is None:
            customer = Customer(
                organization_id=organization_id, customer_id=customer_id, name=name
            )
            self.session.add(customer)
        else:
            customer.name = name
        self.session.flush()
        return customer

    def list_customers(self, organization_id: str) -> List[Customer]:
        organization_id = _require_text(organization_id, "organization_id")
        stmt = (
            select(Customer)
            .where(Customer.organization_id == organization_id)
            .order_by(Customer.customer_id)
        )
        return list(self.session.execute(stmt).scalars())

    def list_loyalty(self, organization_id: str) -> List[LoyaltyEntry]:
        organization_id = _require_text(organization_id, "organization_id")
        stmt = (
            select(LoyaltyEntry)
            .where(LoyaltyEntry.organization_id == organization_id)
            .order_by(LoyaltyEntry.created_at.desc(), LoyaltyEntry.id.desc())
        )
        return list(self.session.execute(stmt).scalars())

    # ── Stock ───────────────────────────────────────────────────────────────

    def _on_hand(self, organization_id: str, branch_id: str, sku: str) -> int:
        stmt = select(func.coalesce(func.sum(StockMovement.quantity), 0)).where(
            StockMovement.organization_id == organization_id,
            StockMovement.branch_id == branch_id,
            StockMovement.sku == sku,
        )
        return int(self.session.execute(stmt).scalar_one())

    def _reserved_map(self, organization_id: str, branch_id: str) -> Dict[str, int]:
        """Quantities reserved by orders that are not completed or cancelled."""
        stmt = (
            select(OrderItem.sku, func.coalesce(func.sum(OrderItem.quantity), 0))
            .join(Order, Order.id == OrderItem.order_id)
            .where(
                Order.organization_id == organization_id,
                Order.branch_id == branch_id,
                Order.status.not_in(NON_RESERVING_STATUSES),
            )
            .group_by(OrderItem.sku)
        )
        return {sku: int(total) for sku, total in self.session.execute(stmt)}

    def stock(self, organization_id: str, branch_id: str, sku: str) -> Dict[str, int]:
        """On-hand, reserved and available stock for one SKU."""
        organization_id = _require_text(organization_id, "organization_id")
        branch_id = _require_text(branch_id, "branch_id")
        sku = _require_text(sku, "sku")
        on_hand = self._on_hand(organization_id, branch_id, sku)
        reserved = self._reserved_map(organization_id, branch_id).get(sku, 0)
        return {
            "sku": sku,
            "branch_id": branch_id,
            "on_hand": on_hand,
            "reserved": reserved,
            "available": on_hand - reserved,
        }

    def stock_rows(self, organization_id: str, branch_id: str) -> List[Dict[str, int]]:
        """Stock for every product in the organization, within one branch."""
        organization_id = _require_text(organization_id, "organization_id")
        branch_id = _require_text(branch_id, "branch_id")
        reserved = self._reserved_map(organization_id, branch_id)
        stmt = (
            select(Product.sku)
            .where(Product.organization_id == organization_id)
            .order_by(Product.sku)
        )
        rows = []
        for sku in self.session.execute(stmt).scalars():
            on_hand = self._on_hand(organization_id, branch_id, sku)
            reserved_qty = reserved.get(sku, 0)
            rows.append(
                {
                    "sku": sku,
                    "branch_id": branch_id,
                    "on_hand": on_hand,
                    "reserved": reserved_qty,
                    "available": on_hand - reserved_qty,
                }
            )
        return rows

    def record_movement(
        self,
        organization_id: str,
        branch_id: str,
        sku: str,
        quantity: int,
        reason: str,
        reference: str,
    ) -> Dict[str, object]:
        """Append a stock movement.

        Idempotent on (organization, branch, sku, reference): replaying the
        same movement is a no-op, replaying it with a different quantity or
        reason is a conflict.
        """
        organization_id = _require_text(organization_id, "organization_id")
        branch_id = _require_text(branch_id, "branch_id")
        sku = _require_text(sku, "sku")
        reason = _require_text(reason, "reason")
        reference = _require_text(reference, "reference")
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity == 0:
            raise ValidationError("quantity must be a non-zero integer")

        product = self.session.get(Product, (organization_id, sku))
        if product is None:
            raise NotFoundError(
                f"Product {sku} was not found in organization {organization_id}",
                {"sku": sku, "organization_id": organization_id},
            )

        existing = self.session.execute(
            select(StockMovement).where(
                StockMovement.organization_id == organization_id,
                StockMovement.branch_id == branch_id,
                StockMovement.sku == sku,
                StockMovement.reference == reference,
            )
        ).scalar_one_or_none()
        if existing is not None:
            if existing.quantity != quantity or existing.reason != reason:
                raise ConflictError(
                    "Reference already used for a different movement",
                    {"reference": reference},
                )
            return {
                "id": existing.id,
                "organization_id": existing.organization_id,
                "branch_id": existing.branch_id,
                "sku": existing.sku,
                "quantity": existing.quantity,
                "reason": existing.reason,
                "reference": existing.reference,
                "created_at": existing.created_at,
                "idempotent_replay": True,
            }

        on_hand = self._on_hand(organization_id, branch_id, sku)
        reserved = self._reserved_map(organization_id, branch_id).get(sku, 0)
        if on_hand + quantity < reserved:
            raise ConflictError(
                "Insufficient unreserved stock",
                {
                    "sku": sku,
                    "on_hand": on_hand,
                    "reserved": reserved,
                    "quantity": quantity,
                },
            )

        movement = StockMovement(
            organization_id=organization_id,
            branch_id=branch_id,
            sku=sku,
            quantity=quantity,
            reason=reason,
            reference=reference,
        )
        self.session.add(movement)
        self.session.flush()
        return {
            "id": movement.id,
            "organization_id": movement.organization_id,
            "branch_id": movement.branch_id,
            "sku": movement.sku,
            "quantity": movement.quantity,
            "reason": movement.reason,
            "reference": movement.reference,
            "created_at": movement.created_at,
            "idempotent_replay": False,
        }

    def list_movements(
        self, organization_id: str, branch_id: str, limit: int = 200
    ) -> List[StockMovement]:
        organization_id = _require_text(organization_id, "organization_id")
        branch_id = _require_text(branch_id, "branch_id")
        stmt = (
            select(StockMovement)
            .where(
                StockMovement.organization_id == organization_id,
                StockMovement.branch_id == branch_id,
            )
            .order_by(StockMovement.id.desc())
            .limit(max(1, min(int(limit), 5000)))
        )
        return list(self.session.execute(stmt).scalars())

    # ── Orders ──────────────────────────────────────────────────────────────

    def checkout(
        self,
        organization_id: str,
        branch_id: str,
        cart: Dict[str, int],
        source: str = "pos",
        customer_id: str = "",
        payment: str = "cash",
        reference: Optional[str] = None,
    ) -> Dict[str, object]:
        """Record a sale. Idempotent on `reference` when one is supplied."""
        organization_id = _require_text(organization_id, "organization_id")
        branch_id = _require_text(branch_id, "branch_id")
        if source not in ORDER_SOURCES:
            raise ValidationError(
                "source must be one of " + ", ".join(ORDER_SOURCES)
            )
        if payment not in PAYMENT_METHODS:
            raise ValidationError(
                "payment must be one of " + ", ".join(PAYMENT_METHODS)
            )
        if source == "pos" and payment == "cod":
            raise ValidationError("POS checkout requires payment confirmation")
        if not cart:
            raise ValidationError("cart requires positive integer quantities")
        for sku, quantity in cart.items():
            if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
                raise ValidationError("cart requires positive integer quantities")

        customer_id = customer_id or ""
        order_id = reference or str(uuid4())

        existing = self.session.get(Order, order_id)
        if existing is not None:
            self._assert_same_checkout(
                existing, organization_id, branch_id, source, customer_id, payment, cart
            )
            return self._order_payload(existing, idempotent_replay=True)

        if customer_id:
            customer = self.session.get(Customer, (organization_id, customer_id))
            if customer is None:
                raise ValidationError("Register the customer first")

        reserved = self._reserved_map(organization_id, branch_id)
        items: List[Dict[str, object]] = []
        for position, (sku, quantity) in enumerate(cart.items()):
            # Lock the product row so two concurrent checkouts cannot both pass
            # the availability check for the same SKU.
            product = self.session.execute(
                select(Product)
                .where(Product.organization_id == organization_id, Product.sku == sku)
                .with_for_update()
            ).scalar_one_or_none()
            if product is None:
                raise NotFoundError(
                    f"Product {sku} was not found in organization {organization_id}",
                    {"sku": sku},
                )
            available = self._on_hand(organization_id, branch_id, sku) - reserved.get(sku, 0)
            if available < quantity:
                raise ConflictError(
                    f"Insufficient available stock for {sku}",
                    {"sku": sku, "available": available, "requested": quantity},
                )
            items.append(
                {
                    "sku": product.sku,
                    "name": product.name,
                    "quantity": quantity,
                    "unit_price_paisa": product.price_paisa,
                }
            )

        total = sum(int(item["unit_price_paisa"]) * int(item["quantity"]) for item in items)
        status = "completed" if source == "pos" else "received"

        order = Order(
            id=order_id,
            organization_id=organization_id,
            branch_id=branch_id,
            source=source,
            customer_id=customer_id,
            total_paisa=total,
            payment=payment,
            status=status,
        )
        self.session.add(order)
        self.session.flush()

        for position, item in enumerate(items):
            self.session.add(
                OrderItem(
                    order_id=order.id,
                    position=position,
                    sku=item["sku"],
                    name=item["name"],
                    quantity=item["quantity"],
                    unit_price_paisa=item["unit_price_paisa"],
                )
            )
        self.session.flush()

        if status == "completed":
            self._fulfill(order, items, customer_id, total)

        self._audit(organization_id, branch_id, "order_created", order_id, status)
        self.session.flush()
        return self._order_payload(order, idempotent_replay=False)

    def _assert_same_checkout(
        self,
        order: Order,
        organization_id: str,
        branch_id: str,
        source: str,
        customer_id: str,
        payment: str,
        cart: Dict[str, int],
    ) -> None:
        stored_cart = {item.sku: item.quantity for item in order.items}
        if (
            order.organization_id,
            order.branch_id,
            order.source,
            order.customer_id,
            order.payment,
            stored_cart,
        ) != (organization_id, branch_id, source, customer_id, payment, cart):
            raise ConflictError("Checkout reference already used", {"reference": order.id})

    def _fulfill(
        self,
        order: Order,
        items: Sequence[Dict[str, object]],
        customer_id: str,
        total: int,
    ) -> None:
        """Write the sale movements and loyalty points for a completed order."""
        for item in items:
            self.session.add(
                StockMovement(
                    organization_id=order.organization_id,
                    branch_id=order.branch_id,
                    sku=item["sku"],
                    quantity=-int(item["quantity"]),
                    reason="sale",
                    reference=order.id,
                )
            )
        if customer_id:
            points = int(total) // PAISA_PER_LOYALTY_POINT
            self.session.add(
                LoyaltyEntry(
                    organization_id=order.organization_id,
                    customer_id=customer_id,
                    points=points,
                    reference=order.id,
                )
            )

    def transition(
        self,
        organization_id: str,
        branch_id: str,
        order_id: str,
        status: str,
        rider: str = "",
        proof: str = "",
        cod_collected: bool = False,
    ) -> Dict[str, object]:
        """Move an order through the fulfilment state machine."""
        organization_id = _require_text(organization_id, "organization_id")
        branch_id = _require_text(branch_id, "branch_id")
        order_id = _require_text(order_id, "order_id")

        order = self.session.get(Order, order_id)
        if order is None or order.organization_id != organization_id or order.branch_id != branch_id:
            raise NotFoundError(f"Order {order_id} was not found", {"order_id": order_id})
        if status not in TRANSITIONS.get(order.status, []):
            raise ValidationError(
                "Invalid order transition",
                {"from": order.status, "to": status, "allowed": TRANSITIONS.get(order.status, [])},
            )
        if status == "dispatched" and not (rider or order.rider).strip():
            raise ValidationError("Assign a rider before dispatch")
        if status == "completed":
            if order.status == "dispatched" and not (proof or order.proof).strip():
                raise ValidationError("Delivery proof is required")
            if order.payment == "cod" and not cod_collected:
                raise ValidationError(
                    "Confirm cash collection before completing this order"
                )
            self._fulfill(
                order,
                [
                    {
                        "sku": item.sku,
                        "name": item.name,
                        "quantity": item.quantity,
                        "unit_price_paisa": item.unit_price_paisa,
                    }
                    for item in order.items
                ],
                order.customer_id,
                order.total_paisa,
            )
            order.completed_at = datetime.now(timezone.utc)

        order.status = status
        if rider:
            order.rider = rider
        if proof:
            order.proof = proof
        self._audit(organization_id, branch_id, "order_status", order_id, status)
        self.session.flush()
        return self._order_payload(order, idempotent_replay=False)

    def list_orders(
        self,
        organization_id: str,
        branch_id: str,
        status: Optional[str] = None,
        limit: int = 200,
    ) -> List[Order]:
        organization_id = _require_text(organization_id, "organization_id")
        branch_id = _require_text(branch_id, "branch_id")
        stmt = (
            select(Order)
            .where(Order.organization_id == organization_id, Order.branch_id == branch_id)
            .order_by(Order.created_at.desc(), Order.id.desc())
            .limit(max(1, min(int(limit), 5000)))
        )
        if status:
            stmt = stmt.where(Order.status == status)
        return list(self.session.execute(stmt).scalars())

    def get_order(self, organization_id: str, branch_id: str, order_id: str) -> Order:
        organization_id = _require_text(organization_id, "organization_id")
        branch_id = _require_text(branch_id, "branch_id")
        order = self.session.get(Order, order_id)
        if (
            order is None
            or order.organization_id != organization_id
            or order.branch_id != branch_id
        ):
            raise NotFoundError(f"Order {order_id} was not found", {"order_id": order_id})
        return order

    def receipt(self, organization_id: str, branch_id: str, order_id: str) -> Dict[str, object]:
        """A printable receipt document for one order."""
        order = self.get_order(organization_id, branch_id, order_id)
        return {
            "order_id": order.id,
            "organization_id": order.organization_id,
            "branch_id": order.branch_id,
            "source": order.source,
            "payment": order.payment,
            "status": order.status,
            "customer_id": order.customer_id,
            "rider": order.rider,
            "proof": order.proof,
            "created_at": order.created_at.isoformat() if order.created_at else None,
            "completed_at": order.completed_at.isoformat() if order.completed_at else None,
            "total_paisa": order.total_paisa,
            "currency": "PKR",
            "items": [
                {
                    "sku": item.sku,
                    "name": item.name,
                    "quantity": item.quantity,
                    "unit_price_paisa": item.unit_price_paisa,
                    "line_total_paisa": item.unit_price_paisa * item.quantity,
                }
                for item in order.items
            ],
        }

    # ── Audit ───────────────────────────────────────────────────────────────

    def _audit(
        self,
        organization_id: str,
        branch_id: str,
        action: str,
        reference: str,
        detail: str,
    ) -> None:
        self.session.add(
            AuditEntry(
                organization_id=organization_id,
                branch_id=branch_id,
                action=action,
                reference=reference,
                detail=detail,
            )
        )

    def list_audit(
        self, organization_id: str, branch_id: str, limit: int = 200
    ) -> List[AuditEntry]:
        organization_id = _require_text(organization_id, "organization_id")
        branch_id = _require_text(branch_id, "branch_id")
        stmt = (
            select(AuditEntry)
            .where(
                AuditEntry.organization_id == organization_id,
                AuditEntry.branch_id == branch_id,
            )
            .order_by(AuditEntry.id.desc())
            .limit(max(1, min(int(limit), 5000)))
        )
        return list(self.session.execute(stmt).scalars())

    # ── Sales feed for the forecasting service ──────────────────────────────

    def sales_records(self, organization_id: str, branch_id: str) -> List[Dict[str, object]]:
        """Completed POS sales in the shape the forecasting service expects.

        Fields: date, sku, store_id, sales_qty, unit_price, promotion_flag.
        `unit_price` is in rupees because the forecasting sample dataset and
        the original `Commerce.sales` helper both use rupees.
        """
        organization_id = _require_text(organization_id, "organization_id")
        branch_id = _require_text(branch_id, "branch_id")
        stmt = (
            select(Order, OrderItem)
            .join(OrderItem, OrderItem.order_id == Order.id)
            .where(
                Order.organization_id == organization_id,
                Order.branch_id == branch_id,
                Order.status == "completed",
            )
            .order_by(Order.created_at, OrderItem.position)
        )
        records: List[Dict[str, object]] = []
        for order, item in self.session.execute(stmt).all():
            created = order.completed_at or order.created_at
            records.append(
                {
                    "date": (created.date().isoformat() if created else ""),
                    "sku": item.sku,
                    "store_id": branch_id,
                    "sales_qty": item.quantity,
                    "unit_price": item.unit_price_paisa / 100,
                    "promotion_flag": 0,
                }
            )
        return records

    # ── Serialisation ───────────────────────────────────────────────────────

    @staticmethod
    def _order_payload(order: Order, idempotent_replay: bool = False) -> Dict[str, object]:
        return {
            "id": order.id,
            "organization_id": order.organization_id,
            "branch_id": order.branch_id,
            "source": order.source,
            "customer_id": order.customer_id,
            "payment": order.payment,
            "status": order.status,
            "rider": order.rider,
            "proof": order.proof,
            "total_paisa": order.total_paisa,
            "currency": "PKR",
            "created_at": order.created_at.isoformat() if order.created_at else None,
            "completed_at": order.completed_at.isoformat() if order.completed_at else None,
            "items": [
                {
                    "sku": item.sku,
                    "name": item.name,
                    "quantity": item.quantity,
                    "unit_price_paisa": item.unit_price_paisa,
                    "line_total_paisa": item.unit_price_paisa * item.quantity,
                }
                for item in order.items
            ],
            "idempotent_replay": idempotent_replay,
        }

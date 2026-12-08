"""Money helpers.

Commerce amounts are stored as integer paisa (1 PKR = 100 paisa) so no
floating point rounding can enter the ledger. The REST layer accepts and
returns paisa integers for the same reason, and exposes explicit conversion
helpers for presentation.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

PAISA_PER_RUPEE = 100


def rupees_to_paisa(amount) -> int:
    """Convert a rupee amount (int, float, str or Decimal) to integer paisa."""
    if amount is None:
        raise ValueError("Amount is required")
    value = Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return int(value * PAISA_PER_RUPEE)


def paisa_to_rupees(amount: int) -> float:
    """Convert integer paisa to a rupee float for display only."""
    return round(int(amount) / PAISA_PER_RUPEE, 2)


def format_paisa(amount: int) -> str:
    """Format integer paisa as a rupee string, e.g. `1234` -> `PKR 12.34`."""
    return f"PKR {paisa_to_rupees(amount):.2f}"

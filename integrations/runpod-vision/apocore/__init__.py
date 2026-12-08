"""apocore - shared runtime library for the APOSIRA backend services.

Every APOSIRA service (commerce, forecasting, vision) imports this package for
configuration, database session handling, tenant scoping, error mapping and
health reporting. It deliberately contains no business logic so that a service
image can stay small and the modules remain independently deployable.
"""

from apocore.errors import (
    ConflictError,
    NotFoundError,
    ServiceError,
    ValidationError,
)
from apocore.settings import Settings, get_settings

__all__ = [
    "Settings",
    "get_settings",
    "ServiceError",
    "NotFoundError",
    "ConflictError",
    "ValidationError",
]

__version__ = "1.0.0"

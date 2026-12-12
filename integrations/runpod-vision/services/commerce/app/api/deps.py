"""Shared dependencies for the commerce routers."""
from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from apocore.database import get_db
from apocore.errors import ValidationError
from apocore.tenancy import Scope, resolve_scope, resolve_scope_optional


def pick_organization(scope: Optional[Scope], body_value: Optional[str]) -> str:
    """Resolve the organization for a write.

    The value may come from the request body or from the request scope. When
    both are present they must agree.
    """
    body_value = body_value.strip() if isinstance(body_value, str) else None
    scope_value = scope.organization_id if scope else None
    if body_value and scope_value and body_value != scope_value:
        raise ValidationError(
            "organization_id in the body does not match the request scope",
            {"body": body_value, "scope": scope_value},
        )
    resolved = body_value or scope_value
    if not resolved:
        raise ValidationError(
            "organization_id is required (in the body, as a query parameter, or as the X-Organization-Id header)"
        )
    return resolved


def pick_branch(scope: Optional[Scope], body_value: Optional[str]) -> str:
    """Resolve the branch for a write, using the same rules as the organization."""
    body_value = body_value.strip() if isinstance(body_value, str) else None
    scope_value = scope.branch_id if scope else None
    if body_value and scope_value and body_value != scope_value:
        raise ValidationError(
            "branch_id in the body does not match the request scope",
            {"body": body_value, "scope": scope_value},
        )
    resolved = body_value or scope_value
    if not resolved:
        raise ValidationError(
            "branch_id is required (in the body, as a query parameter, or as the X-Branch-Id header)"
        )
    return resolved


__all__ = [
    "get_db",
    "resolve_scope",
    "resolve_scope_optional",
    "pick_organization",
    "pick_branch",
    "Session",
]

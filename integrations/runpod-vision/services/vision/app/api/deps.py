"""Shared dependencies for the vision routers."""
from __future__ import annotations

from typing import Optional

from fastapi import Depends
from apocore.errors import ValidationError, AuthorizationError
from apocore.security import Principal, current_principal
from apocore.tenancy import Scope, resolve_scope, resolve_scope_optional


def vision_access(principal: Principal = Depends(current_principal),
                  scope: Optional[Scope] = Depends(resolve_scope_optional)) -> None:
    if not principal.is_anonymous and (scope is None or principal.organization_id != scope.organization_id):
        raise AuthorizationError("Supply the organization assigned to this Vision API key")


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
    "resolve_scope",
    "resolve_scope_optional",
    "pick_organization",
    "pick_branch",
]

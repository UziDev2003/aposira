"""Organization / branch scoping.

Every APOSIRA record is scoped by an organization and, where the concept
exists, a branch. The scope is supplied by the caller on each request using
either query parameters or the `X-Organization-Id` / `X-Branch-Id` headers.
Headers win when both are present, which lets a frontend pin the scope once
per session.

Scoping is a query filter, not an access control. The services are
unauthenticated by design in this release; see `apocore.security`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from fastapi import Header, Query

from apocore.errors import ValidationError


@dataclass(frozen=True)
class Scope:
    """The organization and branch a request operates on."""

    organization_id: str
    branch_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.organization_id or not self.organization_id.strip():
            raise ValidationError("organization_id is required")
        if self.branch_id is not None and not self.branch_id.strip():
            raise ValidationError("branch_id must not be blank when supplied")

    @property
    def requires_branch(self) -> bool:
        return self.branch_id is not None

    def with_branch(self, branch_id: str) -> "Scope":
        return Scope(organization_id=self.organization_id, branch_id=branch_id)


def resolve_scope(
    organization_id: Optional[str] = Query(
        default=None,
        description="Organization identifier (tenant).",
    ),
    branch_id: Optional[str] = Query(
        default=None,
        description="Branch identifier. Required by branch-scoped endpoints.",
    ),
    x_organization_id: Optional[str] = Header(default=None, alias="X-Organization-Id"),
    x_branch_id: Optional[str] = Header(default=None, alias="X-Branch-Id"),
) -> Scope:
    """FastAPI dependency that resolves the request scope.

    Resolution order: headers, then query parameters. Raises `ValidationError`
    when no organization is supplied.
    """
    org = (x_organization_id or organization_id or "").strip()
    if not org:
        raise ValidationError(
            "organization_id is required (query parameter or X-Organization-Id header)"
        )
    branch = (x_branch_id if x_branch_id is not None else branch_id)
    branch = branch.strip() if isinstance(branch, str) else None
    return Scope(organization_id=org, branch_id=branch or None)


def resolve_scope_optional(
    organization_id: Optional[str] = Query(default=None),
    branch_id: Optional[str] = Query(default=None),
    x_organization_id: Optional[str] = Header(default=None, alias="X-Organization-Id"),
    x_branch_id: Optional[str] = Header(default=None, alias="X-Branch-Id"),
) -> Optional[Scope]:
    """Like `resolve_scope` but returns None instead of raising.

    Use this on write endpoints that also carry the organization in the
    request body, so the caller can supply it in either place.
    """
    org = (x_organization_id or organization_id or "").strip()
    if not org:
        return None
    branch = (x_branch_id if x_branch_id is not None else branch_id)
    branch = branch.strip() if isinstance(branch, str) else None
    return Scope(organization_id=org, branch_id=branch or None)


def require_branch(scope: Scope) -> Scope:
    """Raise when the resolved scope has no branch.

    Use with `Depends(resolve_scope)` on endpoints that are inherently
    branch-scoped, for example stock movements and order fulfilment.
    """
    if not scope.branch_id:
        raise ValidationError(
            "branch_id is required for this endpoint (query parameter or X-Branch-Id header)"
        )
    return scope

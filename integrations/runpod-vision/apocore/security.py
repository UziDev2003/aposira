"""Authentication seam.

The services in this release are intentionally unauthenticated so the API can
be exercised end to end without provisioning credentials. That is a
deployment-time decision, not an architectural one: every request path that
needs an identity resolves it through `current_principal`, so switching
authentication on is a configuration change plus one implementation.

Set `AUTH_ENABLED=true` to enable the API-key check below. With it disabled
(default) the service behaves as an open API.

WARNING: an unauthenticated service must not be exposed on a public
interface. See docs/DEPLOYMENT.md before exposing any port.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
from dataclasses import dataclass
from typing import Optional

from fastapi import Depends, Header

from apocore.errors import AuthenticationError
from apocore.settings import Settings, get_settings

logger = logging.getLogger("apocore.security")


@dataclass(frozen=True)
class Principal:
    """The identity attached to a request."""

    api_key_id: str
    organization_id: Optional[str] = None
    scopes: tuple = ()

    @property
    def is_anonymous(self) -> bool:
        return self.api_key_id == "anonymous"


def _configured_api_keys() -> dict:
    """Parse `API_KEYS` as `key:organization_id[:scope,scope]` pairs.

    Keys are stored hashed; only the SHA-256 of the presented key is compared.
    """
    raw = os.getenv("API_KEYS", "").strip()
    keys = {}
    if not raw:
        return keys
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        if len(parts) < 2:
            continue
        key_id = parts[0].strip()
        organization_id = parts[1].strip() or None
        scopes = tuple(
            scope.strip() for scope in parts[2].split("|") if scope.strip()
        ) if len(parts) > 2 else ()
        digest = hashlib.sha256(key_id.encode("utf-8")).hexdigest()
        keys[digest] = Principal(
            api_key_id=key_id, organization_id=organization_id, scopes=scopes
        )
    return keys


def _authenticate(presented_key: Optional[str]) -> Principal:
    settings: Settings = get_settings()
    if not settings.auth_enabled:
        return Principal(api_key_id="anonymous")

    configured = _configured_api_keys()
    if not configured:
        raise AuthenticationError("Authentication is enabled but no API keys are configured")

    if not presented_key:
        raise AuthenticationError("Missing API key")

    digest = hashlib.sha256(presented_key.encode("utf-8")).hexdigest()
    for known_digest, principal in configured.items():
        if hmac.compare_digest(known_digest, digest):
            return principal
    raise AuthenticationError("Invalid API key")


def current_principal(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> Principal:
    """FastAPI dependency resolving the calling principal.

    With `AUTH_ENABLED=false` this always returns the anonymous principal.
    """
    return _authenticate(x_api_key)


def require_principal(principal: Principal = Depends(current_principal)) -> Principal:
    """Dependency alias used by endpoints that must not be anonymous."""
    if principal.is_anonymous:
        raise AuthenticationError("This endpoint requires authentication")
    return principal

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, status

from .config import Settings


def authorize(settings: Settings, authorization: str | None) -> None:
    """Validate a Bearer token when NEXUS_API_KEY is configured."""
    if not settings.api_key:
        return

    prefix = "Bearer "
    if not authorization or not authorization.startswith(prefix):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer API key.",
        )

    candidate = authorization[len(prefix) :].strip()
    if not hmac.compare_digest(candidate, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )


def authorization_header(authorization: str | None = Header(default=None)) -> str | None:
    return authorization

"""Backend runtime configuration helpers."""

from __future__ import annotations

import os


def cors_allow_origins_from_env() -> list[str]:
    """Return CORS allowlist from CORS_ALLOW_ORIGINS, or wildcard when unset.

    CORS_ALLOW_ORIGINS accepts a comma-separated list of exact origins such as:
    "https://app.vercel.app,https://site.netlify.app,https://user.github.io".
    """
    raw = os.getenv("CORS_ALLOW_ORIGINS", "")
    if not raw.strip():
        return ["*"]
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]

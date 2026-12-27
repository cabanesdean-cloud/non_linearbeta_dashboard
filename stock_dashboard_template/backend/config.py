import os


def cors_allow_origins_from_env() -> list[str]:
    """
    Parse CORS_ALLOW_ORIGINS as a comma-separated list.

    Falls back to wildcard for template usability when unset/blank.
    """
    raw = os.getenv("CORS_ALLOW_ORIGINS", "")
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]

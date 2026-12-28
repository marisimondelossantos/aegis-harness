"""Secret and token redaction applied before SQLite persistence and traceval exports."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

SecretResolver = Callable[[str], str]

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
    re.compile(r"\bghp_[A-Za-z0-9]{16,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{16,}"),
)


def redact_secrets(text: str) -> str:
    """Replace common API key / Bearer token patterns with [REDACTED:SECRET]."""
    if not text:
        return text
    cleaned = text
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED:SECRET]", cleaned)
    return cleaned


def redact_obj(value: Any) -> Any:
    """Recursively redact secret strings inside dicts, lists, and tuples."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {k: redact_obj(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_obj(v) for v in value]
    if isinstance(value, tuple):
        return [redact_obj(v) for v in value]
    return value


def resolve_secret_refs(value: Any, resolver: SecretResolver | None) -> Any:
    """Resolve {'$secret_ref': 'name'} placeholders at execution time only."""
    if isinstance(value, dict):
        if (
            len(value) == 1
            and "$secret_ref" in value
            and isinstance(value["$secret_ref"], str)
            and value["$secret_ref"].strip()
        ):
            name = value["$secret_ref"].strip()
            if resolver is None:
                raise KeyError(f"No secret_resolver configured for secret ref {name!r}.")
            return resolver(name)
        return {k: resolve_secret_refs(v, resolver) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_secret_refs(v, resolver) for v in value]
    if isinstance(value, tuple):
        return tuple(resolve_secret_refs(v, resolver) for v in value)
    return value

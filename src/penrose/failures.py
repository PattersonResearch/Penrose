"""Typed, safe failure vocabulary for Penrose boundaries.

Error handling has exactly two sanctioned modes (see docs/adr/0002-error-handling-two-modes.md):
Mode 1 = these typed failures at boundaries that affect a result; Mode 2 = annotated, budgeted
fail-soft `except Exception` for additive observability/cleanup that must never change control flow.

This module defines failure *types* and their routing metadata only.  W4.1 does
not migrate any callers.  In particular, graceful-failure handlers must catch
``Exception`` (or a named ``PenroseFailure``), never ``BaseException``:
``KeyboardInterrupt``, ``SystemExit``, ``GeneratorExit``, and cancellation are
control flow and must be allowed to propagate.

``audit_detail`` is intentionally private in meaning, not in Python
visibility: it may contain a provider exception or correlation identifier for
logs, but it must never be sent to an operator, browser, or chat surface.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import traceback
from collections.abc import Mapping, Sequence
from concurrent.futures import CancelledError as FutureCancelledError
from typing import Any, Dict, Optional, Tuple, Type, Union


_URL_RE = re.compile(r"(?i)\b(?:https?|ftp|file)://[^\s<>\"']+")
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)(\b(?:api[-_ ]?key|access[-_ ]?key|access[-_ ]?token|auth(?:orization)?|"
    r"bearer|basic|cookie|credential|password|passwd|private[-_ ]?key|secret|"
    r"session[-_ ]?id|token|x[-_ ]?api[-_ ]?key)\b\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}]+)"
)
_AUTH_SCHEME_RE = re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+")
_KNOWN_TOKEN_RE = re.compile(
    r"(?i)(?:\bsk-[A-Za-z0-9_-]{8,}|\bgh[pousr]_[A-Za-z0-9_]{12,}|"
    r"\bgithub_pat_[A-Za-z0-9_]{12,}|\bAKIA[0-9A-Z]{12,}|\beyJ[A-Za-z0-9_-]{12,})"
)
_LABELED_PATH_RE = re.compile(
    r"(?i)(\b(?:path|file|filename|directory|dir)\b\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|/[^\s,;}]+|[A-Za-z]:[\\/][^\s,;}]+)"
)
_ABSOLUTE_PATH_RE = re.compile(
    r"(?<![\w])(?:[A-Za-z]:[\\/]|/(?:Users|home|private|tmp|var|opt|etc|"
    r"Volumes|mnt|root)(?:[\\/]|$))[^\s<>\"']*"
)

_SENSITIVE_KEYS = frozenset(
    {
        "access_key",
        "access_token",
        "api_key",
        "authorization",
        "bearer",
        "body",
        "cookie",
        "credential",
        "credentials",
        "headers",
        "password",
        "passwd",
        "private_key",
        "prompt",
        "response",
        "secret",
        "source_text",
        "token",
        "tokens",
    }
)


def _is_sensitive_key(key: object) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_")
    return normalized in _SENSITIVE_KEYS or normalized.endswith("_token") or normalized.endswith("_key")


def _render_detail(value: object, *, depth: int = 0) -> str:
    """Render structured detail while redacting values under sensitive keys."""
    if depth > 8:
        return "<redacted nested detail>"
    if isinstance(value, Mapping):
        parts = []
        for key, item in value.items():
            rendered = "<redacted>" if _is_sensitive_key(key) else _render_detail(item, depth=depth + 1)
            parts.append(f"{key!s}: {rendered}")
        return "{" + ", ".join(parts) + "}"
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return "[" + ", ".join(_render_detail(item, depth=depth + 1) for item in value) + "]"
    if isinstance(value, BaseException):
        return str(value)
    if value is None:
        return ""
    return str(value)


def redact_operator_detail(value: object) -> str:
    """Return bounded operator-safe text from arbitrary failure detail.

    The helper removes URLs (including URL userinfo), credential-like
    assignments, common bearer/key/token formats, and absolute filesystem
    paths.  Structured mappings are traversed first so nested provider payloads
    and headers receive the same treatment.  It is deliberately conservative:
    the returned text is for diagnosis and routing, not for reconstructing a
    provider request or reproducing source material.
    """
    text = _render_detail(value)
    text = _URL_RE.sub("<redacted-url>", text)
    text = _SECRET_ASSIGNMENT_RE.sub(r"\1<redacted>", text)
    text = _AUTH_SCHEME_RE.sub("<redacted-credential>", text)
    text = _KNOWN_TOKEN_RE.sub("<redacted-token>", text)
    text = _LABELED_PATH_RE.sub(r"\1<redacted-path>", text)
    text = _ABSOLUTE_PATH_RE.sub("<redacted-path>", text)
    text = " ".join(text.split())
    if len(text) > 512:
        text = text[:509] + "..."
    return text or "No additional detail provided."


class PenroseFailure(Exception):
    """Base class for failures that may be presented as an operator stop."""

    default_operator_message = "Penrose could not complete this operation."

    def __init__(
        self,
        message: object = None,
        *,
        detail: object = None,
        audit_detail: object = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        if message is not None and detail is not None:
            raw_operator_detail: object = {"message": message, "detail": detail}
        elif message is not None:
            raw_operator_detail = message
        else:
            raw_operator_detail = detail

        if raw_operator_detail is None:
            safe_message = self.default_operator_message
        else:
            safe_message = redact_operator_detail(raw_operator_detail)

        self._operator_message = safe_message
        self._audit_detail = audit_detail if audit_detail is not None else (cause or raw_operator_detail)
        self.cause = cause
        super().__init__(safe_message)

    @property
    def operator_message(self) -> str:
        """Redacted text safe for operator, browser, and chat surfaces."""
        return self._operator_message

    @property
    def audit_detail(self) -> object:
        """Private diagnostic detail; never surface this value to a UI."""
        return self._audit_detail

    @property
    def detail(self) -> str:
        """Compatibility alias for the safe operator-facing detail."""
        return self.operator_message


class DataUnavailable(PenroseFailure):
    """Required data, series, or catalog content is unavailable."""

    default_operator_message = "Required data is unavailable."


class SpecInvalid(PenroseFailure):
    """An authored or generated specification cannot be admitted."""

    default_operator_message = "The submitted specification is invalid and cannot be replicated."


class FidelityUncertain(PenroseFailure):
    """Reconstruction fidelity could not be established."""

    default_operator_message = "Reconstruction fidelity could not be established; review is required."


class TransientProviderFailure(PenroseFailure):
    """A demonstrably temporary provider/network failure eligible for retry."""

    default_operator_message = "The provider failed temporarily; retry is eligible."


class ArtifactWriteFailure(PenroseFailure):
    """A required persistence or artifact write failed."""

    default_operator_message = "A required artifact could not be written."


class EngineInvariantError(PenroseFailure):
    """An internal invariant or programmer error, not a scientific result."""

    default_operator_message = "An internal engine invariant failed; operator intervention is required."


TYPED_FAILURES: Tuple[Type[PenroseFailure], ...] = (
    DataUnavailable,
    SpecInvalid,
    FidelityUncertain,
    TransientProviderFailure,
    ArtifactWriteFailure,
    EngineInvariantError,
)

ROUTING_STATES = frozenset(
    {
        "needs_data", "needs_review", "needs_kind_review", "needs_implementer",
        "proxy_provisional",
        "pending_module", "engine_error",
        "cannot_replicate",
        "rejected_unfalsifiable", "rejected_infeasible",
    }
)

# The single source of truth for how each typed failure is routed and described.
FAILURE_ROUTES: Dict[Type[PenroseFailure], Dict[str, str]] = {
    DataUnavailable: {
        "routing_state": "needs_data",
        "operator_response": "Required data is unavailable; provide the declared data and rerun.",
    },
    SpecInvalid: {
        "routing_state": "cannot_replicate",
        "operator_response": "The specification is invalid; it cannot be replicated.",
    },
    FidelityUncertain: {
        "routing_state": "needs_review",
        "operator_response": "Reconstruction fidelity is uncertain; human review is required.",
    },
    TransientProviderFailure: {
        "routing_state": "engine_error",
        "operator_response": "The provider failed transiently; this engine error is eligible for retry.",
    },
    ArtifactWriteFailure: {
        "routing_state": "engine_error",
        "operator_response": "An artifact could not be written; inspect storage and retry after repair.",
    },
    EngineInvariantError: {
        "routing_state": "engine_error",
        "operator_response": "An internal invariant failed; stop and investigate the engine error.",
    },
}


def route_for_failure(failure: Union[PenroseFailure, Type[PenroseFailure]]) -> Dict[str, str]:
    """Return the routing record for a typed failure or its class.

    The exact typed classes are the W4 vocabulary.  A subclass inherits the
    nearest typed parent route, while unknown exceptions are rejected rather
    than silently assigned a scientific routing state.
    """
    failure_type: Type[PenroseFailure]
    if isinstance(failure, type):
        failure_type = failure
    else:
        failure_type = type(failure)
    if failure_type in FAILURE_ROUTES:
        return FAILURE_ROUTES[failure_type]
    for parent in failure_type.__mro__[1:]:
        if parent in FAILURE_ROUTES:
            return FAILURE_ROUTES[parent]
    raise TypeError(f"no typed failure route for {failure_type.__name__}")


_CONTROL_FLOW_EXCEPTIONS = (
    KeyboardInterrupt,
    SystemExit,
    GeneratorExit,
    asyncio.CancelledError,
    FutureCancelledError,
)


def is_graceful_failure(exc: BaseException) -> bool:
    """Whether ``exc`` is a typed failure safe for graceful handling.

    Control-flow exceptions, including cancellation, always return ``False``.
    Never use ``except BaseException`` to invoke graceful-failure handling.
    """
    if isinstance(exc, _CONTROL_FLOW_EXCEPTIONS) or not isinstance(exc, Exception):
        return False
    return isinstance(exc, PenroseFailure)


def stable_correlation_id(exc: BaseException, *, boundary: str) -> str:
    """Return a deterministic, operator-safe identifier for an engine failure.

    The digest uses exception type plus normalized traceback locations.  Absolute
    paths and exception text are deliberately excluded from the public identifier;
    the complete traceback belongs only in ``audit_detail`` or private logs.
    """
    frames = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ else []
    locations = [f"{frame.name}:{frame.lineno}" for frame in frames]
    seed = "\0".join([str(boundary), type(exc).__name__, *locations])
    return "eng-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


def engine_invariant_failure(exc: BaseException, *, boundary: str) -> EngineInvariantError:
    """Wrap an unknown defect with a safe correlation ID and private traceback."""
    correlation_id = stable_correlation_id(exc, boundary=boundary)
    private_traceback = "".join(
        traceback.TracebackException.from_exception(exc).format()
    )
    return EngineInvariantError(
        f"Internal engine error; correlation ID {correlation_id}.",
        audit_detail={
            "correlation_id": correlation_id,
            "boundary": boundary,
            "traceback": private_traceback,
        },
        cause=exc,
    )


__all__ = [
    "ArtifactWriteFailure",
    "DataUnavailable",
    "EngineInvariantError",
    "FAILURE_ROUTES",
    "FidelityUncertain",
    "PenroseFailure",
    "ROUTING_STATES",
    "SpecInvalid",
    "TransientProviderFailure",
    "TYPED_FAILURES",
    "is_graceful_failure",
    "engine_invariant_failure",
    "redact_operator_detail",
    "route_for_failure",
    "stable_correlation_id",
]

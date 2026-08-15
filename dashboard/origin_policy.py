"""Pure origin and Host policy for the loopback dashboard HTTP server.

The dashboard is intentionally an HTTP loopback application.  Only exact
``http://`` origins for a loopback hostname and the server's actual port are
accepted.  ``file://`` compatibility is deliberately unsupported; if it is
ever added, it must be a separate, explicitly default-off option because an
opaque browser ``null`` origin cannot be safely distinguished from an
untrusted site here.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit


LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_FETCH_SITES = frozenset({"cross-site", "same-origin", "same-site", "none"})

SAME_ORIGIN_LOOPBACK = "same-origin-loopback"
NO_ORIGIN_NON_BROWSER = "no-Origin-non-browser"
CROSS_HOSTILE = "cross/hostile"


@dataclass(frozen=True)
class OriginDecision:
    """The complete result of one request's origin/Host classification."""

    classification: str
    allowed: bool
    reason: str
    # Set only when a validated loopback alias is cross-origin to the Host
    # authority and the browser needs an explicit CORS grant.
    cors_origin: str | None = None


@dataclass(frozen=True)
class _Authority:
    host: str
    port: int


def _invalid(reason: str) -> OriginDecision:
    return OriginDecision(CROSS_HOSTILE, False, reason)


def _parse_authority(value: str | None) -> _Authority | None:
    """Parse a bare Host authority, requiring an explicit numeric port."""
    if not isinstance(value, str) or not value or value != value.strip():
        return None
    if any(char in value for char in "\r\n\t /?#,@"):
        return None
    try:
        parsed = urlsplit("//" + value)
        host = parsed.hostname
        port = parsed.port
    except (TypeError, ValueError, UnicodeError):
        return None
    if (
        not host
        or port is None
        or parsed.path
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
        or parsed.password is not None
        or not 1 <= port <= 65535
    ):
        return None
    return _Authority(host.lower(), port)


def _parse_origin(value: str | None) -> _Authority | None:
    """Parse an HTTP Origin, rejecting paths, credentials, and opaque origins."""
    if not isinstance(value, str) or not value or value != value.strip():
        return None
    try:
        parsed = urlsplit(value)
    except (TypeError, ValueError, UnicodeError):
        return None
    if parsed.scheme.lower() != "http" or not parsed.netloc:
        return None
    if parsed.path or parsed.query or parsed.fragment or parsed.username is not None:
        return None
    return _parse_authority(parsed.netloc)


def _bound_host_is_loopback(bound_host: str | None) -> bool:
    if not isinstance(bound_host, str):
        return False
    return bound_host.lower() in LOOPBACK_HOSTS


def _valid_bound_port(bound_port: int | str | None) -> int | None:
    try:
        port = int(bound_port)
    except (TypeError, ValueError):
        return None
    return port if 1 <= port <= 65535 else None


def classify_request(
    origin: str | None,
    host: str | None,
    bound_host: str | None,
    bound_port: int | str | None,
    sec_fetch_site: str | None = None,
) -> OriginDecision:
    """Classify one request without performing I/O or consulting process state.

    ``origin`` is ``None`` only when the header is absent.  A present-but-empty
    or malformed Origin is hostile.  A missing Origin remains useful for local
    CLI clients and same-origin navigations, but ``Sec-Fetch-Site: cross-site``
    is denied so browser metadata cannot turn an explicitly cross-site request
    into the local-CLI path.
    """
    actual_port = _valid_bound_port(bound_port)
    if not _bound_host_is_loopback(bound_host) or actual_port is None:
        return _invalid("server is not bound to a valid loopback endpoint")

    if sec_fetch_site is not None:
        if not isinstance(sec_fetch_site, str):
            return _invalid("malformed Sec-Fetch-Site")
        fetch_site = sec_fetch_site.strip().lower()
        if fetch_site not in _FETCH_SITES:
            return _invalid("malformed Sec-Fetch-Site")
        if fetch_site == "cross-site":
            return _invalid("cross-site fetch")

    host_authority = _parse_authority(host)
    if host_authority is None:
        return _invalid("malformed or missing Host")
    if host_authority.host not in LOOPBACK_HOSTS:
        return _invalid("Host is not loopback")
    if host_authority.port != actual_port:
        return _invalid("Host port does not match the bound port")

    if origin is None:
        return OriginDecision(
            NO_ORIGIN_NON_BROWSER,
            True,
            "no browser Origin; valid local Host",
        )

    origin_authority = _parse_origin(origin)
    if origin_authority is None:
        return _invalid("malformed, opaque, or non-HTTP Origin")
    if origin_authority.host not in LOOPBACK_HOSTS:
        return _invalid("Origin is not loopback")
    if origin_authority.port != actual_port:
        return _invalid("Origin port does not match the bound port")

    # localhost and 127.0.0.1 (or ::1) are valid aliases, but are different
    # browser origins.  Grant only the exact validated Origin when that alias
    # requires CORS; ordinary same-origin requests get no ACAO at all.
    cors_origin = origin if origin_authority.host != host_authority.host else None
    return OriginDecision(
        SAME_ORIGIN_LOOPBACK,
        True,
        "exact loopback Origin and Host",
        cors_origin=cors_origin,
    )

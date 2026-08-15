"""Small, fail-open helpers for venue-aware series binding checks."""
from __future__ import annotations

import re
from collections.abc import Mapping


_FUNDING_RE = re.compile(r"funding", re.IGNORECASE)
_PRICE_RE = re.compile(r"(?:perp|spot|close|price|return|returns|ret)", re.IGNORECASE)


def venue_of(series_or_provenance) -> str | None:
    """Return the exchange prefix carried by a series or provenance token.

    Catalog provenance is intentionally treated as an opaque token with one small
    convention: the segment before the first ``-`` is the exchange.  Missing or
    malformed provenance returns ``None`` so callers can fail open.
    """
    try:
        if isinstance(series_or_provenance, Mapping):
            provenance = series_or_provenance.get("provenance")
        elif isinstance(series_or_provenance, str):
            provenance = series_or_provenance
        else:
            provenance = getattr(series_or_provenance, "provenance", None)
        if not isinstance(provenance, str):
            return None
        token = provenance.strip().lower()
        if not token:
            return None
        if token.endswith("-derived"):
            token = token[:-len("-derived")].rstrip("-")
        exchange = token.split("-", 1)[0].strip()
        return exchange or None
    except Exception:  # noqa: BLE001 — metadata inspection must never gate a run
        return None


def _binding_name(name, value) -> str:
    try:
        series_name = getattr(value, "name", None)
    except Exception:  # noqa: BLE001
        series_name = None
    return " ".join(
        str(part).strip()
        for part in (name, series_name, value if isinstance(value, str) else None)
        if str(part or "").strip()
    ).lower()


def _is_funding(name, value) -> bool:
    try:
        provenance = str(getattr(value, "provenance", "") or "")
        return bool(_FUNDING_RE.search(_binding_name(name, value)) or
                    _FUNDING_RE.search(provenance))
    except Exception:  # noqa: BLE001 — detector is fail-open
        return False


def _is_price_or_return(name, value) -> bool:
    try:
        return bool(_PRICE_RE.search(_binding_name(name, value)))
    except Exception:  # noqa: BLE001 — detector is fail-open
        return False


def _bound_items(bound_inputs):
    """Normalize the detector's small test/integration input surface."""
    if isinstance(bound_inputs, Mapping):
        return [(key, value) for key, value in bound_inputs.items()]
    if bound_inputs is None:
        return []
    out = []
    try:
        for item in bound_inputs:
            if isinstance(item, Mapping):
                name = (item.get("name") or item.get("key") or item.get("series") or "")
                value = item.get("value", item.get("series_object", item.get("object")))
                if value is None and "series" in item and not isinstance(item.get("series"), str):
                    value = item.get("series")
                out.append((name, value))
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                out.append((item[0], item[1]))
        return out
    except Exception:  # noqa: BLE001 — detector is fail-open
        return []


def cross_venue_funding_price_details(bound_inputs) -> dict | None:
    """Return the first cross-venue funding/price pair, or ``None``.

    Every bound input must carry an exchange prefix before this helper can block.
    That makes missing metadata a deliberate fail-open path, including for test
    bundles and fresh clones whose catalog is not present.
    """
    try:
        items = _bound_items(bound_inputs)
        if not items:
            return None
        normalized = []
        for name, value in items:
            exchange = venue_of(value)
            if exchange is None:
                return None
            normalized.append({
                "name": str(getattr(value, "name", None) or name or "").strip(),
                "venue": exchange,
                "value": value,
                "requested_name": str(name or "").strip(),
            })
        fundings = [item for item in normalized if _is_funding(item["requested_name"], item["value"])]
        prices = [item for item in normalized if _is_price_or_return(item["requested_name"], item["value"])]
        for funding in fundings:
            for price in prices:
                if funding["venue"] != price["venue"]:
                    return {"funding": funding, "price": price}
        return None
    except Exception:  # noqa: BLE001 — detector is fail-open
        return None


def cross_venue_funding_price_binding(bound_inputs) -> bool:
    """Whether bound funding and price/return series are from different venues."""
    return cross_venue_funding_price_details(bound_inputs) is not None


__all__ = [
    "cross_venue_funding_price_binding",
    "cross_venue_funding_price_details",
    "venue_of",
]

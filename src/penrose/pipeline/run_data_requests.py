"""Missing-series parsing and conservative data-request auto-fetch helpers."""
from __future__ import annotations

import copy
import functools
import re
import sys

from .. import config
from ..failures import DataUnavailable
from . import fidelity


def _open_data_requests() -> list[dict]:
    """Read the canonical active data-request backlog."""
    try:
        from .. import views
        return views.active_data_requests()
    except Exception:  # noqa: BLE001
        return []


# Non-data tokens the missing-series extractor must never log as a dataset: English
# prose fragments and status markers an auto-impl emits in its reason string. Without
# this guard the backlog fills with phantom requests like 'the' / 'cannot_operationalize'
# (observed live), polluting the data shopping list the whole flywheel depends on.
_MISSING_SERIES_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by", "from",
    "as", "at", "is", "are", "be", "this", "that", "these", "those", "it", "its",
    "long", "short", "leg", "legs", "side", "only", "both", "net", "gross",
    "llm", "saw", "unit", "global",
    "cannot_operationalize", "capacity_limit_per_market",
    "unspecified", "none", "nan", "null", "tbd", "unknown", "the_",
})

_MISSING_SERIES_IDENTIFIER_RE = re.compile(r"^[a-z0-9]+(?:[_.][a-z0-9]+)+$")

# These are configuration objects, not observations that a data adapter can source.
# Keep this lexical and narrow: standalone components avoid rejecting genuine series
# that merely contain a substring such as "configuration" inside a longer word.
_NON_DATA_IDENTIFIER_COMPONENTS = frozenset({
    "params", "parameters", "config", "configuration",
})
_NON_DATA_IDENTIFIERS = frozenset({
    "composite_robust_index_series",
})


class MissingSeriesParse(list):
    """List-compatible parse result with a warning for refused legacy prose."""

    parse_warning: str | None

    def __init__(self, values=(), parse_warning: str | None = None):
        super().__init__(values)
        self.parse_warning = parse_warning


@functools.lru_cache(maxsize=1)
def _catalog_series_names() -> frozenset:
    """Known catalog series names (fail-open to empty), to whitelist real requests."""
    try:
        dd = str(config.DATA_DIR)
        if dd not in sys.path:
            sys.path.insert(0, dd)
        import loader as catalog  # type: ignore
        return frozenset(catalog.available()) if hasattr(catalog, "available") else frozenset()
    except Exception:  # noqa: BLE001 — never break parsing on a catalog hiccup
        return frozenset()


def _valid_missing_series_identifier(tok: str, catalog: frozenset | None = None) -> bool:
    """Strict grammar for legacy prose extraction.

    Valid inferred series are exact catalog names or lower-case multi-part identifiers
    separated by `_` / `.`. Bare English words and status markers are refused even when
    they contain underscores.
    """
    tok = str(tok or "").strip()
    low = tok.lower()
    if not tok or low in _MISSING_SERIES_STOPWORDS:
        return False
    if low in _NON_DATA_IDENTIFIERS:
        return False
    if _NON_DATA_IDENTIFIER_COMPONENTS.intersection(re.split(r"[_.]", low)):
        return False
    catalog = _catalog_series_names() if catalog is None else catalog
    if tok in catalog or low in catalog:
        return True
    return bool(_MISSING_SERIES_IDENTIFIER_RE.fullmatch(tok))


def _parse_missing_series(reason: str) -> list[str]:
    """Pull the series names out of a module's 'data_unavailable: a, b, c' reason.

    This is a legacy fallback only. It refuses free-form rationale unless the reason
    carries the explicit `data_unavailable:` prefix, and it accepts only strict series
    identifiers or exact known catalog names. Unparseable prose returns [] with
    `parse_warning` on the returned list, never a phantom placeholder.
    """
    r = str(reason or "")
    if "data_unavailable:" not in r:
        return MissingSeriesParse([], "missing legacy data_unavailable: prefix")
    tail = r.split("data_unavailable:", 1)[1]
    catalog = _catalog_series_names()
    out, seen, rejected = [], set(), []
    for p in re.split(r"[,;]", tail):
        raw = p.strip()
        if not raw:
            continue
        tok = raw.strip(" \t\r\n`'\"()[]{}<>")
        tok = tok.rstrip(".:!")
        if not tok:
            continue
        if re.search(r"\s|=", tok):
            rejected.append(raw)
            continue
        low = tok.lower()
        if _valid_missing_series_identifier(tok, catalog) and low not in seen:
            seen.add(low)
            out.append(tok)
        else:
            rejected.append(tok)
    warning = None
    if rejected:
        preview = ", ".join(rejected[:4])
        if len(rejected) > 4:
            preview += ", ..."
        warning = f"ignored non-series legacy token(s): {preview}"
    if not out and warning is None:
        warning = "legacy data_unavailable reason contained no valid series identifiers"
    return MissingSeriesParse(out, warning)


def _series_ref_name(value) -> str:
    try:
        return fidelity._series_ref_name(value)
    except Exception:  # noqa: BLE001
        if isinstance(value, dict):
            return str(value.get("series") or value.get("base_series") or "").strip()
        return str(value or "").strip()


def _structured_request_new_requirements(spec: dict) -> list[dict]:
    """Return frozen request_new requirements from a new-schema LLM spec.

    This is deliberately independent of DataBundle and its alias resolver.  A
    request_new is an explicit assertion that no catalog binding was established;
    loading an alias for its placeholder would turn that assertion into an
    undocumented proxy.
    """
    resolution = spec.get("data_binding_resolution") if isinstance(spec, dict) else None
    if not isinstance(resolution, dict):
        return []
    out = []
    for binding in resolution.get("bindings") or []:
        if not isinstance(binding, dict) or binding.get("outcome") != "request_new":
            continue
        requirement = binding.get("requirement")
        request_key = str(binding.get("request_key") or "").strip()
        if isinstance(requirement, dict) and request_key:
            out.append({"request_key": request_key, "requirement": dict(requirement)})
    return out


def _structured_proxy_requirements(spec: dict) -> list[dict]:
    """Project frozen proxy requirements into the canonical request_new shape."""
    from .spec_gen import _canonical_request_key

    resolution = spec.get("data_binding_resolution") if isinstance(spec, dict) else None
    if not isinstance(resolution, dict):
        return []
    out = []
    for binding in resolution.get("bindings") or []:
        if not isinstance(binding, dict) or binding.get("outcome") != "proxy_candidate":
            continue
        requirement = binding.get("requirement")
        if isinstance(requirement, dict):
            frozen = copy.deepcopy(requirement)
            out.append({
                "request_key": _canonical_request_key(frozen),
                "requirement": frozen,
            })
    return out


def _missing_spec_inputs_from_bundle(spec: dict, bundle) -> list[str] | None:
    """Return declared spec inputs that the actual run bundle cannot provide.

    This deliberately asks DataBundle.get(), not the catalog, because module execution
    sees the bundle: catalog series plus bundle-native live/synthetic/vendor series and
    the contract's alias rules. Any uncertainty fails open to None so the existing module
    data_unavailable path remains the backstop.
    """
    # request_new has precedence over aliases, auto-source, and bundle lookup.
    # This also makes replay deterministic when a future catalog adds a tempting
    # similarly named series: fulfillment requires a new spec version.
    requested = _structured_request_new_requirements(spec)
    if requested:
        return [item["request_key"] for item in requested]

    had_accessed = False
    prior_accessed = set()
    try:
        if isinstance(spec, dict) and spec.get("claim_type") == "event_market_strategy":
            return []
        if isinstance(spec, dict) and spec.get("claim_type") == "cross_sectional_sort":
            return []
        if isinstance(spec, dict) and spec.get("claim_type") == "cross_sectional_alpha":
            return []
        if isinstance(spec, dict) and spec.get("claim_type") == "event_study":
            inputs = []
            return_name = spec.get("return_series") or ""
            if return_name:
                inputs.append(return_name)
            if str(spec.get("baseline") or "").strip().lower() == "market_model":
                market_name = spec.get("market_series") or ""
                if market_name:
                    inputs.append(market_name)
            spec = {**spec, "inputs": inputs}
        if isinstance(spec, dict) and spec.get("claim_type") == "forecast_skill":
            inputs = []
            model_name = spec.get("model_forecast") or ""
            target_name = spec.get("target") or ""
            if model_name:
                inputs.append(model_name)
            if target_name:
                inputs.append(target_name)
            benchmark = (
                spec.get("benchmark")
                or spec.get("benchmark_forecast")
                or spec.get("benchmark_series")
                or ""
            )
            benchmark_name = _series_ref_name(benchmark)
            if benchmark_name:
                inputs.append(benchmark_name)
            spec = {**spec, "inputs": inputs}
        if isinstance(spec, dict) and spec.get("claim_type") == "formulaic_signal":
            required = fidelity._formulaic_signal_names(spec)
            if required is not None:
                spec = {**spec, "inputs": sorted(required)}
        inputs = spec.get("inputs", []) if isinstance(spec, dict) else []
        if inputs is None:
            return []
        if not isinstance(inputs, list):
            return None
        resolver = getattr(bundle, "get", None)
        if not callable(resolver):
            return None
        had_accessed = hasattr(bundle, "_accessed")
        if had_accessed:
            prior_accessed = set(getattr(bundle, "_accessed") or set())
        missing: list[str] = []
        seen: set[str] = set()
        for raw in inputs:
            if isinstance(raw, dict) and raw.get("kind") == "derived_series":
                name = str(raw.get("base_series") or "").strip()
            elif isinstance(raw, dict):
                name = str(
                    raw.get("series")
                    or raw.get("id")
                    or raw.get("name")
                    or raw.get("key")
                    or ""
                ).strip()
            else:
                name = str(raw or "").strip()
            if not name or name in seen:
                continue
            seen.add(name)
            series = resolver(name)
            if series is None or getattr(series, "available", True) is False:
                missing.append(name)
        return missing
    except Exception:  # noqa: BLE001 — verdict logic fails open on availability uncertainty
        return None
    finally:
        if had_accessed:
            object.__setattr__(bundle, "_accessed", prior_accessed)
        elif hasattr(bundle, "_accessed"):
            object.__setattr__(bundle, "_accessed", set())


def _is_data_unavailable_reason(reason) -> bool:
    return str(reason or "").startswith("data_unavailable:")


def _run_module_once(*args, **kwargs):
    """Resolve the shared execution helper lazily to avoid an import-time cycle."""
    from .run import _run_module_once as implementation
    return implementation(*args, **kwargs)


def _auto_fetch_and_retry_missing_series(
        module, bundle, claim, cost_frac, is_auto: bool, mres: dict,
        attempted_series: set[str] | None = None) -> dict:
    """Try one conservative vendor fetch pass for missing series, then rerun once.

    Any miss, disabled vendor, bad spec, failed fetch, or malformed result returns
    a non-retried status so the caller keeps today's needs_data behavior.
    """
    attempted: list[str] = []
    added: list[str] = []
    attempted_series = attempted_series if attempted_series is not None else set()
    try:
        from ..data.contract import Series
        from ..data import vendors
    except Exception:  # noqa: BLE001
        return {"retried": False, "attempted": attempted, "added": added, "status": "unavailable"}

    for missing in _parse_missing_series(mres.get("reason")):
        if not missing or missing in getattr(bundle, "series", {}):
            continue
        resolved = vendors.resolve_vendor_spec(missing)
        if resolved is None:
            # No DEFAULT_SERIES spec. If auto-source is enabled (opt-in), try to resolve +
            # ARCHIVE the requested series from a real source (fred/tiingo/coingecko) so it
            # is never re-queried. Fail-open + gated OFF by default -> no change otherwise.
            if missing not in attempted_series:
                try:
                    from ..data import client as _dataclient
                    if _dataclient.resolve_missing_series(bundle, missing) is not None:
                        attempted_series.add(missing)
                        attempted.append(missing)
                        added.append(missing)
                        continue
                except Exception:  # noqa: BLE001 — auto-source is fail-open
                    pass
            continue
        key, spec = resolved
        if key in attempted_series:
            continue
        attempted_series.add(key)
        attempted.append(key)
        if key in getattr(bundle, "series", {}):
            continue
        try:
            mod = vendors.enabled_adapters().get(spec.get("vendor"))
            if mod is None:
                continue
            fetched = vendors.fetch_required(mod, spec, series_name=key)
            s, prov = fetched
            if s is None or len(s) == 0:
                continue
            if getattr(s.index, "tz", None) is None:
                s.index = s.index.tz_localize("UTC")
            else:
                s.index = s.index.tz_convert("UTC")
            grade = getattr(mod, "PROVENANCE_GRADE", "as_displayed")
            s.name = key
            value = Series(
                key, s, f"{prov} [{grade}]", spec.get("unit", ""),
                note=f"vendor:auto_fetch:{mod.NAME}:{key}")
            from ..data import client as _dataclient
            _dataclient._insert_authorized(bundle, key, value)
            _dataclient._reseal_bundle(bundle)
            added.append(key)
        except (DataUnavailable, KeyError, TypeError, ValueError):
            continue

    if not added:
        return {"retried": False, "attempted": attempted, "added": added, "status": "miss"}

    try:
        # The retry must consume the same immutable admission representation as
        # the first attempt; vendor objects are never executed directly.
        from pathlib import Path
        if Path(getattr(module, "__file__", "") or "").is_file():
            from .reproducibility import admit_bundle_series
            admit_bundle_series(bundle)
        bundle.reset_access()
        retry_res = _run_module_once(module, bundle, claim, cost_frac, is_auto)
    except Exception as e:  # noqa: BLE001
        retry_res = {"ok": False, "reason": f"data_unavailable: auto-fetch retry raised {type(e).__name__}: {e}"}
    if not isinstance(retry_res, dict):
        retry_res = {"ok": False, "reason": "module returned non-dict after auto-fetch retry"}
    return {"retried": True, "attempted": attempted, "added": added,
            "status": "retried", "mres": retry_res,
            "reason": retry_res.get("reason", mres.get("reason"))}

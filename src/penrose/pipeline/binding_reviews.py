"""Per-claim-type specification binding reviews."""
from __future__ import annotations

import re

from .. import config
from ..data.venue import cross_venue_funding_price_details
from . import fidelity
from .human_review import human_review_explanation


_IDENTITY_RESOLVER_METHODS = frozenset({
    "deterministic_identity_v1",
    "deterministic_identity_named_key_v2",
    "deterministic_identity_named_key_v3",
    "deterministic_identity_named_key_v4",
    "deterministic_identity_named_key_v5",
    "deterministic_identity_named_key_v6",
})


def _identity_resolution_binding_review(claim, spec: dict | None) -> dict | None:
    """Route deterministic identity ambiguity to human review before data access."""
    del claim
    if not isinstance(spec, dict):
        return None
    resolution = spec.get("data_binding_resolution")
    if not isinstance(resolution, dict) or (
            resolution.get("resolver_method") not in _IDENTITY_RESOLVER_METHODS):
        return None
    ambiguous = [
        binding for binding in (resolution.get("bindings") or [])
        if isinstance(binding, dict) and binding.get("outcome") == "needs_review"
    ]
    if not ambiguous:
        return None
    detail = {
        "bindings": [
            {
                "role": binding.get("role"),
                "reason": binding.get("resolution_reason"),
                "candidates": list(binding.get("candidates") or []),
                "distinguishing_dims": list(binding.get("distinguishing_dims") or []),
                "requirement": dict(binding.get("requirement") or {}),
                "conflict_dimension": binding.get("conflict_dimension"),
                "conflict_derived": binding.get("conflict_derived"),
                "conflict_key_value": binding.get("conflict_key_value"),
                "conflict_quote": binding.get("conflict_quote"),
            }
            for binding in ambiguous
        ],
    }
    reason = "deterministic catalog identity resolution requires review"
    return {
        "kind": "deterministic_identity_ambiguous",
        "reason": reason,
        "detail": detail,
        "explanation": human_review_explanation(
            "catalog_binding_identity", {"reason": reason, **detail}
        ),
    }


def _series_ref_name(value) -> str:
    from .run import _series_ref_name as series_ref_name

    return series_ref_name(value)


def _spec_binding_input_names(spec: dict | None) -> list[str] | None:
    """Return the concrete Series names declared by a spec, or ``None`` if uncertain."""
    try:
        if not isinstance(spec, dict):
            return None
        claim_type = spec.get("claim_type")
        # event_market_strategy binds non-Series event contracts (Kalshi/Polymarket) with no
        # funding/price venue to compare, so there is no sound venue-introspection surface for it.
        if claim_type in {"event_market_strategy"}:
            return []
        # cross_sectional_sort / cross_sectional_alpha assemble a PANEL. When the spec exposes its
        # members as a flat `inputs` list they are ordinary catalog Series (resolvable via
        # DataBundle.get with real .provenance), so the venue guard introspects them below — a
        # best-effort EARLY catch for the funding-sort family (Binance funding vs OKX perp returns).
        # It is deliberately BEST-EFFORT, not guaranteed: some panel specs carry their members only
        # as panel_inputs table paths, not a flat `inputs` list, in which case this resolves to no
        # names and the guard fails open (never a false block). Those specs are still caught by the
        # P6 fidelity gate as cannot_replicate, which is the guaranteed cross-venue backstop.
        if claim_type == "event_study":
            raw_inputs = [spec.get("return_series") or ""]
            if str(spec.get("baseline") or "").strip().lower() == "market_model":
                raw_inputs.append(spec.get("market_series") or "")
        elif claim_type == "forecast_skill":
            raw_inputs = [spec.get("model_forecast") or "", spec.get("target") or ""]
            benchmark = (
                spec.get("benchmark")
                or spec.get("benchmark_forecast")
                or spec.get("benchmark_series")
                or ""
            )
            if benchmark:
                raw_inputs.append(benchmark)
        elif claim_type == "formulaic_signal":
            required = fidelity._formulaic_signal_names(spec)
            if required is None:
                return None
            raw_inputs = sorted(required)
        else:
            raw_inputs = spec.get("inputs", [])
            if raw_inputs is None:
                return []
            if not isinstance(raw_inputs, list):
                return None

        names: list[str] = []
        seen: set[str] = set()
        for raw in raw_inputs:
            if isinstance(raw, dict) and raw.get("kind") == "derived_series":
                name = str(raw.get("base_series") or "").strip()
            else:
                name = _series_ref_name(raw)
            if name and name not in seen:
                seen.add(name)
                names.append(name)
        return names
    except Exception:  # noqa: BLE001 — binding introspection must fail open
        return None


def _resolved_spec_series(spec: dict | None, bundle) -> list[tuple[str, object]] | None:
    """Resolve spec inputs through the same bundle alias surface the module will use."""
    names = _spec_binding_input_names(spec)
    if names is None:
        return None
    if not names:
        return []
    resolver = getattr(bundle, "get", None)
    if not callable(resolver):
        return None
    had_accessed = False
    prior_accessed = set()
    try:
        had_accessed = hasattr(bundle, "_accessed")
        if had_accessed:
            prior_accessed = set(getattr(bundle, "_accessed") or set())
        bound: list[tuple[str, object]] = []
        for name in names:
            series = resolver(name)
            if series is None or getattr(series, "available", True) is False:
                return None
            bound.append((name, series))
        return bound
    except Exception:  # noqa: BLE001 — a guard must never turn introspection into a failure
        return None
    finally:
        if had_accessed:
            object.__setattr__(bundle, "_accessed", prior_accessed)
        elif hasattr(bundle, "_accessed"):
            object.__setattr__(bundle, "_accessed", set())


def _explicitly_studies_venue_basis(claim, details: dict) -> bool:
    """Conservatively recognize claims whose subject is a cross-venue relationship."""
    try:
        text = " ".join(
            str(getattr(claim, field, "") or "")
            for field in ("statement", "mechanism")
        ).lower()
        explicit_terms = (
            r"\bcross[- ]venue\b",
            r"\bcross[- ]exchange\b",
            r"\binter[- ]exchange\b",
            r"\bbetween exchanges\b",
            r"\bvenue spread\b",
            r"\bfunding basis\b",
            r"\bexchange basis\b",
        )
        if any(re.search(term, text) for term in explicit_terms):
            return True
        if re.search(r"\bbasis\b", text) and re.search(r"\b(?:exchange|venue|between|cross)\b", text):
            return True

        venues = {
            str(side.get("venue") or "").strip().lower()
            for side in (details.get("funding") or {}, details.get("price") or {})
            if str(side.get("venue") or "").strip()
        }
        named = [venue for venue in venues if re.search(rf"\b{re.escape(venue)}\b", text)]
        if len(named) >= 2 and re.search(
            r"\b(?:between|versus|vs\.?|against|across|compare|comparison|spread|basis|"
            r"difference|arbitrage|relative|relationship)\b",
            text,
        ):
            return True
        return False
    except Exception:  # noqa: BLE001 — exemption detection must fail closed to the review route
        return False


def _venue_binding_review(claim, spec: dict | None, bundle) -> dict | None:
    """Return a needs_review payload for an unsound funding/price venue binding."""
    try:
        bound = _resolved_spec_series(spec, bundle)
        if bound is None:
            return None
        details = cross_venue_funding_price_details(bound)
        if details is None or _explicitly_studies_venue_basis(claim, details):
            return None
        funding = details["funding"]
        price = details["price"]
        funding_name = funding.get("name") or funding.get("requested_name") or "<unknown>"
        price_name = price.get("name") or price.get("requested_name") or "<unknown>"
        funding_venue = funding["venue"]
        price_venue = price["venue"]
        reason = (
            f"cross-venue binding: funding series {funding_name} is '{funding_venue}' but "
            f"price series {price_name} is '{price_venue}'; a funding-carry/cross-sectional "
            "strategy requires SAME-VENUE funding and price. Routed to needs_review "
            "(not backtested) — supply same-venue inputs or, if the claim explicitly studies "
            "the cross-venue BASIS, mark it as such."
        )
        detail = {
            "funding_series": funding_name,
            "funding_venue": funding_venue,
            "price_series": price_name,
            "price_venue": price_venue,
            "same_venue_required": True,
        }
        return {
            "kind": "cross_venue_funding_price_binding",
            "reason": reason,
            "detail": detail,
            "explanation": {
                "what": "Funding and price/return inputs resolve to different exchanges.",
                "why": reason,
                "action": (
                    "Supply same-venue funding and price/return inputs, or explicitly mark the "
                    "claim as a cross-venue basis/spread study before re-running."
                ),
            },
        }
    except Exception:  # noqa: BLE001 — venue metadata is advisory unless a clear mismatch is proven
        return None


def _predictive_regression_binding_review(claim, spec: dict | None) -> dict | None:
    """Return a needs_review payload when a deterministic regression binding is uncertain."""
    if not isinstance(spec, dict) or spec.get("claim_type") != "predictive_regression":
        return None
    try:
        inputs = spec.get("inputs") or []
        predictor = spec.get("predictor") or (inputs[0] if inputs else "")
        target = spec.get("target") or (inputs[1] if len(inputs) > 1 else "")
        provenance = spec.get("binding_provenance") or {}
        predictor_prov = provenance.get("predictor") if isinstance(provenance, dict) else {}
        target_prov = provenance.get("target") if isinstance(provenance, dict) else {}
        predictor_prov = predictor_prov if isinstance(predictor_prov, dict) else {}
        target_prov = target_prov if isinstance(target_prov, dict) else {}
        unknowns = " ".join(str(u or "").lower() for u in (spec.get("unknowns") or []))
        unresolved = (
            not _series_ref_name(predictor)
            or not _series_ref_name(target)
            or str(predictor_prov.get("kind") or "").lower() == "unresolved"
            or str(target_prov.get("kind") or "").lower() == "unresolved"
            or "unresolved binding" in unknowns
            or "not both resolved" in unknowns
        )
        detail = {
            "reason": "unresolved binding" if unresolved else "unconfirmed binding",
            "predictor": predictor,
            "target": target,
            "binding_provenance": provenance,
            "confirmed": {"predictor": False, "target": False},
        }
        if unresolved:
            try:
                detail["confirmed"] = {
                    "predictor": bool(
                        predictor_prov
                        and str(predictor_prov.get("kind") or "").lower() != "unresolved"
                        and fidelity._binding_matches_spec_value(predictor_prov, predictor)
                        and fidelity._binding_score_ok(predictor_prov)
                    ),
                    "target": bool(
                        target_prov
                        and str(target_prov.get("kind") or "").lower() != "unresolved"
                        and fidelity._binding_matches_spec_value(target_prov, target)
                        and fidelity._binding_score_ok(target_prov)
                    ),
                }
            except Exception:  # noqa: BLE001
                pass
            return {
                "kind": "predictive_regression_binding_uncertain",
                "reason": "predictive_regression_binding_unresolved",
                "detail": detail,
                "explanation": human_review_explanation(
                    "predictive_regression_binding_uncertain", detail),
            }
        if provenance:
            text = fidelity._regression_claim_text(claim, spec)
            predictor_confirmed = bool(
                predictor_prov
                and fidelity._binding_matches_spec_value(predictor_prov, predictor)
                and fidelity._binding_score_ok(predictor_prov)
            )
            target_confirmed = bool(
                target_prov
                and fidelity._binding_matches_spec_value(target_prov, target)
                and fidelity._binding_score_ok(target_prov)
            )
            detail["confirmed"] = {
                "predictor": predictor_confirmed,
                "target": target_confirmed,
            }
            if not (
                predictor_confirmed
                and target_confirmed
                and fidelity._ordered_binding_provenance_verified(text, predictor_prov, target_prov)
            ):
                return {
                    "kind": "predictive_regression_binding_uncertain",
                    "reason": "predictive_regression_binding_unconfirmed",
                    "detail": detail,
                    "explanation": human_review_explanation(
                        "predictive_regression_binding_uncertain", detail),
                }
    except Exception as exc:  # noqa: BLE001
        detail = {"reason": f"binding confirmation failed: {type(exc).__name__}"}
        return {
            "kind": "predictive_regression_binding_uncertain",
            "reason": "predictive_regression_binding_check_error",
            "detail": detail,
            "explanation": human_review_explanation(
                "predictive_regression_binding_uncertain", detail),
        }
    return None


def _factor_spanning_binding_review(claim, spec: dict | None) -> dict | None:
    """Return a needs_review payload when a deterministic spanning binding is uncertain."""
    if not isinstance(spec, dict) or spec.get("claim_type") != "factor_spanning":
        return None
    try:
        inputs = spec.get("inputs") or []
        candidate = spec.get("candidate_factor") or (inputs[0] if inputs else "")
        benchmarks = spec.get("benchmark_factors") or inputs[1:]
        if isinstance(benchmarks, str):
            benchmarks = [benchmarks]
        provenance = spec.get("binding_provenance") or {}
        candidate_prov = provenance.get("candidate_factor") if isinstance(provenance, dict) else {}
        candidate_prov = candidate_prov if isinstance(candidate_prov, dict) else {}
        benchmark_set_prov = provenance.get("benchmark_set") if isinstance(provenance, dict) else {}
        benchmark_set_prov = benchmark_set_prov if isinstance(benchmark_set_prov, dict) else {}
        unknowns = " ".join(str(u or "").lower() for u in (spec.get("unknowns") or []))
        candidate_confirmed = bool(
            candidate_prov
            and str(candidate_prov.get("kind") or "").lower() != "unresolved"
            and fidelity._binding_matches_spec_value(candidate_prov, candidate)
            and fidelity._binding_score_ok(candidate_prov)
        )
        benchmark_confirmed = bool(
            str(spec.get("benchmark_set") or "").lower() in {"capm", "ff3", "ff5", "carhart"}
            and benchmarks
            and all(_series_ref_name(b) for b in benchmarks)
            and (
                not benchmark_set_prov
                or bool(benchmark_set_prov.get("confirmed", True))
            )
        )
        unresolved = (
            not _series_ref_name(candidate)
            or not benchmarks
            or str(candidate_prov.get("kind") or "").lower() == "unresolved"
            or "candidate factor series was not resolved" in unknowns
            or "unresolved binding" in unknowns
        )
        detail = {
            "reason": "unresolved binding" if unresolved else "unconfirmed binding",
            "candidate_factor": candidate,
            "benchmark_set": spec.get("benchmark_set"),
            "benchmark_factors": benchmarks,
            "binding_provenance": provenance,
            "confirmed": {
                "candidate_factor": candidate_confirmed,
                "benchmark_set": benchmark_confirmed,
            },
        }
        if unresolved or not (candidate_confirmed and benchmark_confirmed):
            return {
                "kind": "factor_spanning_binding_uncertain",
                "reason": (
                    "factor_spanning_binding_unresolved"
                    if unresolved else
                    "factor_spanning_binding_unconfirmed"
                ),
                "detail": detail,
                "explanation": human_review_explanation(
                    "factor_spanning_binding_uncertain", detail),
            }
    except Exception as exc:  # noqa: BLE001
        detail = {"reason": f"binding confirmation failed: {type(exc).__name__}"}
        return {
            "kind": "factor_spanning_binding_uncertain",
            "reason": "factor_spanning_binding_check_error",
            "detail": detail,
            "explanation": human_review_explanation(
                "factor_spanning_binding_uncertain", detail),
        }
    return None


def _relative_sharpe_binding_review(claim, spec: dict | None) -> dict | None:
    """Return a needs_review payload when either declared comparison leg is uncertain."""
    if not isinstance(spec, dict) or spec.get("claim_type") != "relative_sharpe":
        return None
    try:
        inputs = spec.get("inputs") or []
        candidate = spec.get("candidate") or (inputs[0] if inputs else "")
        benchmark = spec.get("benchmark") or (inputs[1] if len(inputs) > 1 else "")
        provenance = spec.get("binding_provenance") or {}
        confirmed: dict[str, bool] = {}
        unresolved = len(inputs) != 2
        for role, value in (("candidate", candidate), ("benchmark", benchmark)):
            role_prov = provenance.get(role) if isinstance(provenance, dict) else {}
            role_prov = role_prov if isinstance(role_prov, dict) else {}
            role_confirmed = bool(
                role_prov
                and str(role_prov.get("kind") or "").lower() != "unresolved"
                and fidelity._binding_matches_spec_value(role_prov, value)
                and fidelity._binding_score_ok(role_prov)
            )
            confirmed[role] = role_confirmed
            unresolved = (
                unresolved
                or not _series_ref_name(value)
                or str(role_prov.get("kind") or "").lower() == "unresolved"
            )
        unresolved = unresolved or _series_ref_name(candidate) == _series_ref_name(benchmark)
        detail = {
            "reason": "unresolved binding" if unresolved else "unconfirmed binding",
            "candidate": candidate,
            "benchmark": benchmark,
            "binding_provenance": provenance,
            "confirmed": confirmed,
        }
        if unresolved or not all(confirmed.values()):
            reason = (
                "relative_sharpe_binding_unresolved"
                if unresolved else "relative_sharpe_binding_unconfirmed"
            )
            return {
                "kind": "relative_sharpe_binding_uncertain",
                "reason": reason,
                "detail": detail,
                "explanation": human_review_explanation(
                    "relative_sharpe_binding_uncertain", detail,
                ),
            }
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        detail = {"reason": f"binding confirmation failed: {type(exc).__name__}"}
        return {
            "kind": "relative_sharpe_binding_uncertain",
            "reason": "relative_sharpe_binding_check_error",
            "detail": detail,
            "explanation": human_review_explanation(
                "relative_sharpe_binding_uncertain", detail,
            ),
        }
    return None


def _panel_declared(value) -> bool:
    if isinstance(value, dict):
        raw = value.get("path") or value.get("table") or value.get("table_path") or value.get("panel_path")
    else:
        raw = value
    text = str(raw or "").strip()
    return bool(text and text not in {"returns_panel", "characteristic_panel"})


def _cross_sectional_sort_binding_review(claim, spec: dict | None) -> dict | None:
    """Return a needs_review payload when a deterministic sort binding is uncertain."""
    if not isinstance(spec, dict) or spec.get("claim_type") != "cross_sectional_sort":
        return None
    try:
        panel_inputs = spec.get("panel_inputs") or {}
        provenance = spec.get("binding_provenance") or {}
        characteristic = str(spec.get("characteristic") or "").strip()
        unknowns = " ".join(str(x).lower() for x in (spec.get("unknowns") or []))
        char_prov = provenance.get("characteristic") if isinstance(provenance, dict) else {}
        char_prov = char_prov if isinstance(char_prov, dict) else {}
        characteristic_confirmed = (
            bool(characteristic)
            and str(char_prov.get("kind") or "").lower() != "unresolved"
            and bool(char_prov.get("confirmed", True))
            and "characteristic was not resolved" not in unknowns
        )
        returns_declared = _panel_declared(panel_inputs.get("returns"))
        characteristic_declared = _panel_declared(panel_inputs.get("characteristic"))
        if characteristic_confirmed and returns_declared and characteristic_declared:
            return None
        detail = {
            "reason": "unresolved binding" if not characteristic_confirmed else "unconfirmed panel binding",
            "characteristic": characteristic,
            "panel_inputs": panel_inputs,
            "binding_provenance": provenance,
            "confirmed": {
                "characteristic": characteristic_confirmed,
                "returns_panel": returns_declared,
                "characteristic_panel": characteristic_declared,
            },
        }
        reason = (
            "cross_sectional_sort_binding_unresolved"
            if not characteristic_confirmed else
            "cross_sectional_sort_binding_unconfirmed"
        )
        return {
            "kind": "cross_sectional_sort_binding_uncertain",
            "reason": reason,
            "detail": detail,
            "explanation": human_review_explanation(
                "cross_sectional_sort_binding_uncertain", detail),
        }
    except Exception as exc:  # noqa: BLE001
        detail = {"reason": f"binding confirmation failed: {type(exc).__name__}"}
        return {
            "kind": "cross_sectional_sort_binding_uncertain",
            "reason": "cross_sectional_sort_binding_check_error",
            "detail": detail,
            "explanation": human_review_explanation(
                "cross_sectional_sort_binding_uncertain", detail),
        }


def _event_study_binding_review(claim, spec: dict | None) -> dict | None:
    """Return a needs_review payload when deterministic event-study bindings are uncertain."""
    if not isinstance(spec, dict) or spec.get("claim_type") != "event_study":
        return None
    try:
        inputs = spec.get("inputs") or []
        return_series = spec.get("return_series") or (inputs[0] if inputs else "")
        baseline = str(spec.get("baseline") or "mean_adjusted").strip().lower()
        market_series = spec.get("market_series") or ""
        provenance = spec.get("binding_provenance") or {}
        ret_prov = provenance.get("return_series") if isinstance(provenance, dict) else {}
        ret_prov = ret_prov if isinstance(ret_prov, dict) else {}
        unknowns = " ".join(str(x).lower() for x in (spec.get("unknowns") or []))
        window = spec.get("window")
        try:
            window_ok = (
                isinstance(window, (list, tuple))
                and len(window) >= 2
                and int(window[0]) <= int(window[1])
            )
        except (TypeError, ValueError):
            window_ok = False
        return_confirmed = bool(
            _series_ref_name(return_series)
            and str(ret_prov.get("kind") or "").lower() != "unresolved"
            and "return series was not resolved" not in unknowns
        )
        baseline_ok = baseline in {"mean_adjusted", "market_model"}
        market_ok = baseline != "market_model" or bool(_series_ref_name(market_series))
        if return_confirmed and window_ok and baseline_ok and market_ok:
            return None
        detail = {
            "reason": "unresolved binding",
            "return_series": return_series,
            "event_calendar": spec.get("event_calendar"),
            "window": window,
            "baseline": baseline,
            "market_series": market_series,
            "binding_provenance": provenance,
            "confirmed": {
                "return_series": return_confirmed,
                "window": window_ok,
                "baseline": baseline_ok,
                "market_series": market_ok,
            },
        }
        return {
            "kind": "event_study_binding_uncertain",
            "reason": "event_study_binding_unresolved",
            "detail": detail,
            "explanation": human_review_explanation("event_study_binding_uncertain", detail),
        }
    except Exception as exc:  # noqa: BLE001
        detail = {"reason": f"binding confirmation failed: {type(exc).__name__}"}
        return {
            "kind": "event_study_binding_uncertain",
            "reason": "event_study_binding_check_error",
            "detail": detail,
            "explanation": human_review_explanation("event_study_binding_uncertain", detail),
        }


def _forecast_benchmark_method(value) -> str:
    if isinstance(value, dict):
        value = value.get("method") or value.get("family") or value.get("benchmark") or value.get("kind")
    text = str(value or "").strip().lower().replace("-", "_")
    if text in {"random_walk", "rw", "naive", "persistence", "last_value"}:
        return "random_walk"
    if text in {"historical_mean", "expanding_mean", "mean", "expanding_historical_mean"}:
        return "historical_mean"
    return ""


def _forecast_skill_binding_review(claim, spec: dict | None) -> dict | None:
    """Return a needs_review payload when deterministic forecast-skill bindings are uncertain."""
    if not isinstance(spec, dict) or spec.get("claim_type") != "forecast_skill":
        return None
    try:
        inputs = spec.get("inputs") or []
        model = spec.get("model_forecast") or (inputs[0] if inputs else "")
        target = spec.get("target") or (inputs[1] if len(inputs) > 1 else "")
        benchmark = spec.get("benchmark") or spec.get("benchmark_forecast") or spec.get("benchmark_series") or ""
        benchmark_series = _series_ref_name(benchmark)
        benchmark_method = _forecast_benchmark_method(benchmark)
        provenance = spec.get("binding_provenance") or {}
        model_prov = provenance.get("model_forecast") if isinstance(provenance, dict) else {}
        target_prov = provenance.get("target") if isinstance(provenance, dict) else {}
        benchmark_prov = provenance.get("benchmark") if isinstance(provenance, dict) else {}
        model_prov = model_prov if isinstance(model_prov, dict) else {}
        target_prov = target_prov if isinstance(target_prov, dict) else {}
        benchmark_prov = benchmark_prov if isinstance(benchmark_prov, dict) else {}
        unknowns = " ".join(str(x).lower() for x in (spec.get("unknowns") or []))
        model_confirmed = bool(
            _series_ref_name(model)
            and str(model_prov.get("kind") or "").lower() != "unresolved"
            and (
                not model_prov
                or (
                    fidelity._binding_matches_spec_value(model_prov, model)
                    and fidelity._binding_score_ok(model_prov)
                )
            )
        )
        target_confirmed = bool(
            _series_ref_name(target)
            and str(target_prov.get("kind") or "").lower() != "unresolved"
            and (
                not target_prov
                or (
                    fidelity._binding_matches_spec_value(target_prov, target)
                    and fidelity._binding_score_ok(target_prov)
                )
            )
        )
        benchmark_confirmed = False
        if benchmark_series:
            benchmark_confirmed = bool(
                benchmark_series not in {_series_ref_name(model), _series_ref_name(target)}
                and (
                    not benchmark_prov
                    or (
                        str(benchmark_prov.get("kind") or "").lower() != "unresolved"
                        and fidelity._binding_matches_spec_value(benchmark_prov, benchmark_series)
                        and fidelity._binding_score_ok(benchmark_prov)
                    )
                )
            )
        elif benchmark_method:
            benchmark_confirmed = benchmark_method in {"random_walk", "historical_mean"}
        unresolved = (
            not model_confirmed
            or not target_confirmed
            or not benchmark_confirmed
            or "benchmark forecast was not resolved" in unknowns
            or "model forecast and target series were not both resolved" in unknowns
        )
        if not unresolved:
            return None
        detail = {
            "reason": "unresolved binding",
            "model_forecast": model,
            "target": target,
            "benchmark": benchmark,
            "binding_provenance": provenance,
            "confirmed": {
                "model_forecast": model_confirmed,
                "target": target_confirmed,
                "benchmark": benchmark_confirmed,
            },
        }
        return {
            "kind": "forecast_skill_binding_uncertain",
            "reason": "forecast_skill_binding_unresolved",
            "detail": detail,
            "explanation": human_review_explanation("forecast_skill_binding_uncertain", detail),
        }
    except Exception as exc:  # noqa: BLE001
        detail = {"reason": f"binding confirmation failed: {type(exc).__name__}"}
        return {
            "kind": "forecast_skill_binding_uncertain",
            "reason": "forecast_skill_binding_check_error",
            "detail": detail,
            "explanation": human_review_explanation("forecast_skill_binding_uncertain", detail),
        }


def _formulaic_signal_binding_review(claim, spec: dict | None) -> dict | None:
    """Return a needs_review payload when formulaic-signal bindings are structurally invalid."""
    del claim
    if not isinstance(spec, dict) or spec.get("claim_type") != "formulaic_signal":
        return None
    try:
        required = fidelity._formulaic_signal_names(spec)
        inputs = spec.get("inputs") or []
        declared = {str(x or "").strip() for x in inputs if str(x or "").strip()}
        signal = str(spec.get("signal") or "").strip()
        trade_series = str(spec.get("trade_series") or "").strip()
        position_map = str(spec.get("position_map") or "sign").strip().lower()
        confirmed = {
            "signal_parses": required is not None,
            "trade_series": bool(trade_series),
            "position_map": position_map in {"sign", "zscore_clip"},
            "inputs_exact": bool(required is not None and declared == required),
        }
        if all(confirmed.values()):
            return None
        detail = {
            "reason": "invalid formula or unresolved binding",
            "signal": signal,
            "trade_series": trade_series,
            "funding_pnl_series": spec.get("funding_pnl_series"),
            "position_map": position_map,
            "declared_inputs": sorted(declared),
            "required_inputs": sorted(required or []),
            "confirmed": confirmed,
        }
        return {
            "kind": "formulaic_signal_binding_uncertain",
            "reason": "formulaic_signal_binding_unresolved",
            "detail": detail,
            "explanation": human_review_explanation("formulaic_signal_binding_uncertain", detail),
        }
    except Exception as exc:  # noqa: BLE001
        detail = {"reason": f"binding confirmation failed: {type(exc).__name__}"}
        return {
            "kind": "formulaic_signal_binding_uncertain",
            "reason": "formulaic_signal_binding_check_error",
            "detail": detail,
            "explanation": human_review_explanation("formulaic_signal_binding_uncertain", detail),
        }


def _frozen_portfolio_binding_review(claim, spec: dict | None) -> dict | None:
    """Gate 0: require an exact, hash-bound frozen portfolio declaration.

    This is intentionally declaration-only.  It does not resolve catalog
    availability; missing declared inputs still take the ordinary needs_data
    route after this gate has established that the declaration is unambiguous.
    """
    if not isinstance(spec, dict) or spec.get("claim_type") != "frozen_portfolio":
        return None

    fields = (
        "schema_version", "claim_type", "strategy_class", "strategy_family",
        "legs", "combination", "missing_instrument", "rebalance",
        "risk_scaling", "data_convention", "costs", "calendar", "data_cutoff",
        "benchmark_metric", "risk_free_leg", "selection_lineage", "search",
        "frozen_spec_hash",
    )
    confirmed = {field: False for field in fields}
    try:
        from .frozen_portfolio import FrozenPortfolioError, canonical_spec, frozen_spec_hash

        # canonical_spec is deliberately the sole schema/closed-registry
        # authority shared with the executor.  It rejects aliases, ranges,
        # unknown keys, non-finite numerics, and every unstated required field.
        canonical = canonical_spec(spec)
        actual_hash = frozen_spec_hash(spec)
        confirmed = {field: True for field in fields}
        confirmed["frozen_spec_hash"] = spec.get("frozen_spec_hash") == actual_hash
        if not confirmed["frozen_spec_hash"]:
            reason = "spec_hash_mismatch"
            error = "frozen_spec_hash does not match the canonical declaration"
        else:
            provenance = getattr(claim, "data_provenance", {}) or {}
            execution = provenance.get("execution") if isinstance(provenance, dict) else None
            if not isinstance(execution, dict):
                reason = "execution_contract_absent"
                error = "claim data_provenance.execution is required"
            elif execution != canonical["costs"]["execution"]:
                reason = "execution_contract_mismatch"
                error = "claim execution contract does not match costs.execution"
            else:
                benchmark = canonical.get("benchmark_metric")
                if (benchmark is not None and
                        benchmark["tolerance"] > config.FROZEN_PORTFOLIO_BENCHMARK_TOLERANCE_CAP):
                    reason = "benchmark_tolerance_out_of_range"
                    error = "benchmark_metric.tolerance exceeds the reviewed cap"
                else:
                    return None
    except FrozenPortfolioError as exc:
        # Preserve a useful, conservative per-field map even when a malformed
        # nested object prevents full canonical validation.
        for field in fields:
            if field in {"benchmark_metric", "risk_free_leg"}:
                confirmed[field] = field not in spec or spec.get(field) is not None
            else:
                confirmed[field] = field in spec and spec.get(field) is not None
        reason = (
            "benchmark_tolerance_out_of_range"
            if str(exc).startswith("benchmark_metric.tolerance")
            else "frozen_portfolio_semantic_completeness_needs_review"
        )
        error = str(exc)
    except Exception as exc:  # noqa: BLE001 - Gate 0 must never surface a traceback
        reason = "frozen_portfolio_semantic_completeness_needs_review"
        error = f"semantic completeness check failed: {type(exc).__name__}"

    detail = {
        "reason": reason,
        "error": error,
        "confirmed": confirmed,
        "frozen_spec_hash": spec.get("frozen_spec_hash"),
    }
    return {
        "kind": "frozen_portfolio_semantic_incomplete",
        "reason": reason,
        "detail": detail,
        "explanation": human_review_explanation(
            "frozen_portfolio_semantic_incomplete", detail,
        ),
    }


def _cross_sectional_alpha_binding_review(claim, spec: dict | None) -> dict | None:
    """Return needs_review when a cross-sectional alpha spec is structurally invalid."""
    del claim
    if not isinstance(spec, dict) or spec.get("claim_type") != "cross_sectional_alpha":
        return None
    try:
        fields = fidelity._cross_sectional_alpha_fields(spec)
        formula = str(spec.get("formula") or spec.get("alpha") or "").strip()
        universe = [str(x).lower() for x in (spec.get("universe") or [])]
        if not universe:
            universe = ["btc", "eth", "sol", "bnb", "xrp", "doge"]
        confirmed = {
            "formula_parses": fields is not None,
            "universe": universe == ["btc", "eth", "sol", "bnb", "xrp", "doge"],
        }
        if all(confirmed.values()):
            return None
        detail = {
            "reason": "invalid formula or unresolved universe",
            "formula": formula,
            "fields": sorted(fields or []),
            "universe": universe,
            "confirmed": confirmed,
        }
        return {
            "kind": "cross_sectional_alpha_binding_uncertain",
            "reason": "cross_sectional_alpha_binding_unresolved",
            "detail": detail,
            "explanation": human_review_explanation("cross_sectional_alpha_binding_uncertain", detail),
        }
    except Exception as exc:  # noqa: BLE001
        detail = {"reason": f"binding confirmation failed: {type(exc).__name__}"}
        return {
            "kind": "cross_sectional_alpha_binding_uncertain",
            "reason": "cross_sectional_alpha_binding_check_error",
            "detail": detail,
            "explanation": human_review_explanation("cross_sectional_alpha_binding_uncertain", detail),
        }

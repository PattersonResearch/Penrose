"""Pipeline wiring for the relationship signal-only lane (slice 2).

Slice 1 (``relationship_harness.py`` + ``relationship_probe.py``) is a trusted,
already-hardened core: the harness owns every forward-looking operation and the
probe is a fork-isolated causality gate. Neither file is modified here.

This module is the glue that lets a *generated* (LLM-authored, untrusted)
predictor reach that trusted core safely:

- ``restrict_bundle_to_predictors`` implements the RESTRICTED INPUT SURFACE: the
  generated module is only ever handed the claim's declared ``predictor_inputs``
  bundle keys. It never receives ``outcome_input`` (or any other series) at all,
  so it cannot look ahead by reading the target -- the design doc's "you didn't
  open a door; you removed the reason to knock."
- Every execution of the generated code -- both the one-shot acceptance run and
  every causality-probe perturbation -- goes through ``sandbox.run_in_container``
  (D-001/D-002: untrusted code never execs in this process). The probe's own
  fork-based transport (``relationship_probe._run_signal``) is reused unmodified;
  the ``signal_fn`` handed to it is a thin closure that shells out to Docker.
- The trusted output projection (``RelationshipSignalModule``) re-runs the
  vetted generated module ONCE per backtest call and applies
  ``relationship_harness.adjudicate_relationship`` (host-side, trusted) to
  produce the ordinary net/positions/bars_per_year contract the rest of P7/P8
  already knows how to adjudicate.

KNOWN, FLAGGED TRADEOFF -- exhaustive vs. sampled cutpoints: slice 1's own audit
found that sparse/sampled cutpoints missed real look-ahead leaks and hardened
``probe_signal_causality`` to REQUIRE exhaustive coverage of every "usable"
decision (see ``test_every_usable_decision_is_tested_not_just_sparse_legacy_
cutpoints``). Re-introducing sampling as the ACCEPTING gate would silently
re-open that closed hole, so this module does not do that -- it always asks for
the full ``cutpoints=None`` (exhaustive) probe. Because every cutpoint costs one
real Docker container per perturbation mode, exhaustive coverage on a long
daily series is expensive. Rather than trade safety for throughput, this module
FAILS CLOSED when the exhaustive probe would need more container invocations
than ``config.RELATIONSHIP_SIGNAL_MAX_PROBE_CUTPOINTS`` -- "cap reruns" (the
design doc's own residual-risk note) is implemented as a refusal above a
ceiling, never as a partial-coverage accept.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from .. import config
from ..data.contract import DataBundle, Series
from .predictive_regression import _observations_per_year
from .provided_series import _finite_datetime_series, _series_data
from .relationship_harness import (
    RelationshipContractError,
    adjudicate_relationship,
    normalize_signal_result,
)
from .relationship_probe import _usable_decisions, probe_signal_causality

# v1 is a single fixed decision-clock convention: "the signal at t may use only
# data timestamped <= the daily close of t". Anything else fails closed.
DECISION_CLOCKS = frozenset({"daily_close_at_t"})

DEFAULT_MAX_PROBE_CUTPOINTS = 60


def _max_probe_cutpoints() -> int:
    try:
        value = int(getattr(config, "RELATIONSHIP_SIGNAL_MAX_PROBE_CUTPOINTS", DEFAULT_MAX_PROBE_CUTPOINTS))
    except (TypeError, ValueError):
        return DEFAULT_MAX_PROBE_CUTPOINTS
    return value if value > 0 else DEFAULT_MAX_PROBE_CUTPOINTS


def declared_predictor_keys(spec: dict) -> list[str]:
    """Return the claim's declared predictor-side bundle keys, deduplicated."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in (spec or {}).get("predictor_inputs") or []:
        key = str(raw or "").strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _outcome_key(spec: dict) -> str:
    return str((spec or {}).get("outcome_input") or "").strip()


def restrict_bundle_to_predictors(bundle: Any, spec: dict) -> DataBundle:
    """The enforcement boundary: a fresh bundle exposing ONLY predictor_inputs.

    ``outcome_input`` (the target/outcome series) and every other bundle key are
    deliberately absent -- not merely hidden by a prompt instruction. The
    generated module cannot read what was never handed to it.
    """
    keys = declared_predictor_keys(spec)
    series: dict[str, Any] = {}
    for key in keys:
        item = bundle.get(key) if hasattr(bundle, "get") else None
        if item is not None:
            series[key] = item
    return DataBundle(series=dict(series))


def _raw_series_dict(bundle: Any, keys: list[str]) -> dict[str, pd.Series]:
    """Extract plain, finite, datetime-indexed pandas Series for ``keys`` only."""
    out: dict[str, pd.Series] = {}
    for key in keys:
        data = _series_data(bundle, key)
        clean = _finite_datetime_series(data) if data is not None else None
        if clean is not None:
            out[key] = clean
    return out


def full_probe_bundle(bundle: Any, spec: dict) -> dict[str, pd.Series]:
    """Raw series dict for the probe: declared predictors PLUS the outcome series.

    The outcome series is included here (so the probe can derive its calendar and
    -- per the design doc -- perturb it too as defense-in-depth) even though the
    generated module itself never sees it; see ``_docker_signal_fn`` below.
    """
    keys = list(dict.fromkeys([*declared_predictor_keys(spec), _outcome_key(spec)]))
    return _raw_series_dict(bundle, keys)


def _docker_signal_fn(
    impl_path: str, claim: Any, cost_frac: float, predictor_keys: list[str],
) -> Callable[[Mapping[str, pd.Series]], dict]:
    """Build the probe's ``signal_fn``: every call re-executes the module in Docker.

    The generated (untrusted) code never runs in this process (D-001/D-002).
    ``relationship_probe`` forks the current process only to isolate cross-call
    state of THIS closure; the closure's own body does nothing but shell out to
    ``sandbox.run_in_container``, so no untrusted code ever executes outside the
    container. The closure also re-applies the restricted input surface: even
    when the probe hands it a perturbed bundle that still carries the outcome
    series (see ``full_probe_bundle``), only the declared predictor keys are
    forwarded to the sandboxed module.
    """
    from . import sandbox  # local import: keep the Docker dependency out of import time

    predictor_key_set = set(predictor_keys)

    def signal_fn(raw_bundle: Mapping[str, pd.Series]) -> dict:
        restricted = {k: v for k, v in raw_bundle.items() if k in predictor_key_set}
        wrapped = DataBundle(series={
            k: Series(name=k, data=v, provenance="relationship_signal_probe", unit="", available=True)
            for k, v in restricted.items()
        })
        result = sandbox.run_in_container(str(impl_path), wrapped, claim, cost_frac)
        return _sandbox_result_to_signal(result)

    return signal_fn


def _sandbox_result_to_signal(result: dict) -> dict:
    """Translate the sandbox's net/positions wire into the harness's signal shape.

    The generated module is prompted (see ``impl_gen``) to repurpose the existing,
    already-hardened net/positions/bars_per_year sandbox contract: ``net`` carries
    the predictor value at each decision time, ``positions`` carries the
    eligibility mask (1.0/0.0). No sandbox/Docker-image change is required.
    """
    if not isinstance(result, dict):
        raise RelationshipContractError("relationship contract invalid: sandbox result was not a dict")
    if result.get("ok") is not True:
        # Propagate a clean data_unavailable (or any other not-ok) reason as-is;
        # normalize_signal_result will reject it (ok is not True) uniformly.
        return {"ok": False, "reason": result.get("reason", "sandbox result not ok")}
    net = result.get("net")
    positions = result.get("positions")
    if not isinstance(net, pd.Series) or not isinstance(positions, pd.Series):
        raise RelationshipContractError(
            "relationship contract invalid: generated module did not return predictor/eligible series"
        )
    eligible = positions.astype("float64")
    if not eligible.isin([0.0, 1.0]).all():
        raise RelationshipContractError(
            "relationship contract invalid: eligibility mask must be exactly 0.0/1.0"
        )
    return {
        "ok": True,
        "decision_index": pd.DatetimeIndex(net.index),
        "predictor": net.astype("float64"),
        "eligible": eligible.astype(bool),
        # lookback is engine-derived (not module self-reported) below, once the
        # outcome calendar is known; see `_with_lookback`.
        "metadata": {},
    }


def _with_lookback(signal: dict, calendar: pd.DatetimeIndex) -> dict:
    """Engine-derive `metadata.lookback` from where the module's own first
    reported decision falls on the outcome calendar, rather than trusting a
    module self-report. The sandbox wire cannot carry NaN (host-side
    `_parse_finite` rejects it), so a module's warm-up burn-in rows are
    necessarily absent from what it returns -- there is no NaN-smuggling
    vector here for a module to mis-declare its way around."""
    if signal.get("ok") is not True:
        return signal  # pass a clean not-ok result through unchanged
    decisions = signal.get("decision_index")
    if decisions is None or len(decisions) == 0:
        raise RelationshipContractError("relationship contract invalid: empty decision_index")
    position = calendar.get_indexer([decisions.min()])[0]
    if position < 0:
        raise RelationshipContractError(
            "relationship contract invalid: decision_index is off the outcome calendar"
        )
    out = dict(signal)
    out["metadata"] = {"lookback": int(position)}
    return out


def _probe_cutpoint_estimate(
    normalized: dict, calendar: pd.DatetimeIndex, price: pd.Series, horizon: int,
) -> int:
    lookback = int(normalized["metadata"]["lookback"])
    usable = _usable_decisions(normalized, calendar, price, lookback, horizon)
    return int(len(usable))


def validate_generated_signal_module(
    impl_path: Any,
    mid: str,
    spec: dict,
    claim: Any,
    cost_frac: float,
    bundle: Any,
    *,
    prerun_result: dict,
    validation_meta: dict | None = None,
) -> tuple[bool, Any]:
    """Validate one auto-implemented relationship-signal module.

    Called from ``impl_gen.try_implement`` in place of the generic
    ``_validate_module`` ok-branch. Returns ``(True, RelationshipSignalModule)``
    on acceptance, or ``(False, reason)`` -- exactly ``_validate_module``'s
    return contract, so the caller's retry/self-repair loop is unchanged.
    """
    try:
        res = prerun_result
        module = RelationshipSignalModule(
            spec=dict(spec or {}),
            claim_id=str(getattr(claim, "claim_id", "") or "unknown"),
            strategy_class=str(spec.get("strategy_class") or "relationship_signal"),
            impl_path=str(impl_path),
        )
        if not isinstance(res, dict):
            return False, f"run() returned {type(res).__name__}, expected dict"
        if res.get("ok") is not True:
            reason = str(res.get("reason", ""))
            if "data_unavailable" not in reason.lower():
                return False, f"run() not ok and not a clean data blocker: {reason}"
            # An honest data_unavailable blocker validates the module itself; the
            # claim proceeds and the wrapper will re-report the same blocker (or
            # succeed) the next time it is actually run.
            return True, module

        outcome_key = _outcome_key(spec)
        price = _series_data(bundle, outcome_key)
        clean_price = _finite_datetime_series(price) if price is not None else None
        if clean_price is None:
            return False, f"data_unavailable: {outcome_key or '<missing outcome_input>'}"
        calendar = clean_price.index

        signal = _sandbox_result_to_signal(res)
        signal = _with_lookback(signal, calendar)
        try:
            normalized = normalize_signal_result(signal)
        except RelationshipContractError as exc:
            return False, str(exc)
        if len(normalized["decision_index"]) < 5:
            return False, "run() ok but decision_index has fewer than 5 usable decisions"

        horizon = int(spec.get("horizon"))
        try:
            n_cutpoints = _probe_cutpoint_estimate(normalized, calendar, clean_price, horizon)
        except RelationshipContractError as exc:
            return False, str(exc)
        ceiling = _max_probe_cutpoints()
        if n_cutpoints > ceiling:
            return False, (
                "relationship_signal_probe_would_exceed_max_cutpoints: exhaustive causality "
                f"verification needs {n_cutpoints} cutpoints, above the configured ceiling of "
                f"{ceiling} (config.RELATIONSHIP_SIGNAL_MAX_PROBE_CUTPOINTS); this is a fail-closed "
                "refusal, not a partial-coverage accept -- narrow the claim's lookback/horizon or "
                "raise the ceiling if you accept the added Docker cost"
            )
        if n_cutpoints < 1:
            return False, "relationship_signal_probe_inconclusive: no usable decisions to verify"

        predictor_keys = declared_predictor_keys(spec)
        probe_bundle = full_probe_bundle(bundle, spec)
        if outcome_key not in probe_bundle:
            return False, f"data_unavailable: {outcome_key}"
        signal_fn = _docker_signal_fn(impl_path, claim, cost_frac, predictor_keys)
        probe_spec = {"outcome_input": outcome_key, "horizon": horizon}

        def wrapped_signal_fn(raw_bundle: Mapping[str, pd.Series]) -> dict:
            return _with_lookback(signal_fn(raw_bundle), calendar)

        probe = probe_signal_causality(wrapped_signal_fn, probe_bundle, probe_spec, cutpoints=None)
        if not probe.get("ok"):
            return False, (
                f"relationship_signal causality probe rejected the module: "
                f"{probe.get('reason')} ({probe.get('detail') or probe.get('mode') or ''})".strip()
            )

        if isinstance(validation_meta, dict):
            validation_meta["relationship_signal_probe"] = {
                "cutpoints_verified": n_cutpoints,
                "ceiling": ceiling,
            }
        return True, module
    except RelationshipContractError as exc:
        return False, str(exc)
    except Exception as exc:  # noqa: BLE001 - a validator bug must reject, never crash the pipeline
        return False, f"{type(exc).__name__}: {exc}"


@dataclass
class RelationshipSignalModule:
    """Trusted wrapper: re-runs the vetted generated predictor, then adjudicates.

    ``__auto_generated__`` is deliberately ``False``: this OBJECT contains zero
    LLM-authored logic, so ``_run_module_once`` calls it in-process like any
    other trusted executor. It safely re-delegates the untrusted part to Docker
    on every call. The (expensive, capped) causality probe already ran once
    during P6 validation and is NOT re-run here.
    """

    spec: dict
    claim_id: str
    strategy_class: str
    impl_path: str

    __auto_generated__ = False

    def __post_init__(self) -> None:
        self.__module_id__ = str(self.spec.get("module_id") or f"relationship_signal_{self.claim_id}")
        self.__strategy_class__ = self.strategy_class or "relationship_signal"
        self.__strategy_class_aliases__ = [self.__strategy_class__]
        self.__description__ = "Generated causal signal, adjudicated by the trusted relationship harness."
        self.__file__ = self.impl_path

    def run(self, bundle, claim, cost_frac):
        from . import sandbox

        spec = self.spec
        outcome_key = _outcome_key(spec)
        price = _series_data(bundle, outcome_key)
        clean_price = _finite_datetime_series(price) if price is not None else None
        if clean_price is None:
            return {"ok": False, "reason": f"data_unavailable: {outcome_key or '<missing outcome_input>'}"}

        predictor_keys = declared_predictor_keys(spec)
        restricted = restrict_bundle_to_predictors(bundle, spec)
        try:
            res = sandbox.run_in_container(self.impl_path, restricted, claim, cost_frac)
        except Exception as exc:  # noqa: BLE001 - a sandbox crash is a clean blocker, not a hard failure
            return {"ok": False, "reason": f"engine_error: relationship_signal sandbox crash: {exc}"}
        if not isinstance(res, dict) or res.get("ok") is not True:
            reason = res.get("reason") if isinstance(res, dict) else type(res).__name__
            if "data_unavailable" in str(reason).lower():
                return {"ok": False, "reason": reason}
            return {"ok": False, "reason": f"engine_error: relationship_signal module raised: {reason}"}

        try:
            signal = _sandbox_result_to_signal(res)
            signal = _with_lookback(signal, clean_price.index)
            raw_bundle = full_probe_bundle(bundle, spec)
            adjudicated = adjudicate_relationship(signal, spec, raw_bundle)
        except RelationshipContractError as exc:
            return {"ok": False, "reason": f"relationship_signal_adjudication_rejected: {exc}"}

        carrier = adjudicated["carrier"]
        net = pd.Series(
            carrier["observation_value"].to_numpy(dtype="float64"),
            index=pd.DatetimeIndex(carrier["decision_time"]),
            name="relationship_signal_net",
        )
        positions = pd.Series(1.0, index=net.index, name="relationship_signal_position")
        bars_per_year = max(1.0, _observations_per_year(net.index, len(net)))
        return {
            "ok": True,
            "net": net,
            "positions": positions,
            "bars_per_year": float(bars_per_year),
            "n_trades": int(len(net)),
            "relationship_signal": adjudicated["would_be_verdict_inputs"],
        }


def build_module(spec: dict, claim: Any) -> RelationshipSignalModule:
    """Reconstruct the trusted wrapper for replay, from the frozen spec alone.

    Mirrors ``predictive_regression.build_module`` etc.: relationship-kind
    claims never consult the cross-claim strategy_class registry, so a fresh,
    cheap wrapper is rebuilt from ``spec`` every time. The underlying generated
    file must already exist on disk under ``config.AUTO_MODULES`` (written once
    by ``impl_gen.try_implement``).
    """
    from . import impl_gen  # local import: impl_gen imports this module at top level

    claim_id = str(getattr(claim, "claim_id", "") or "unknown")
    # Match impl_gen.try_implement's exact on-disk slug so replay finds the same
    # file regardless of whether the persisted spec's module_id was later
    # overwritten by that slug.
    mid = spec.get("_module_dir") or impl_gen._slug(f"{spec.get('module_id') or 'auto'}-{claim_id}")
    impl_path = spec.get("_impl_path") or str(config.AUTO_MODULES / mid / "impl.py")
    strategy_class = (
        str(spec.get("strategy_class") or "")
        or str(getattr(claim, "applicable_strategy_class", "") or "")
        or "relationship_signal"
    )
    return RelationshipSignalModule(
        spec=dict(spec or {}),
        claim_id=str(getattr(claim, "claim_id", "") or "unknown"),
        strategy_class=strategy_class,
        impl_path=str(impl_path),
    )

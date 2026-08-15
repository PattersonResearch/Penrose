"""Schemas, bounded-query compiler, and simulator for a reusable holdout.

This module is deliberately isolated from ``confirm_run`` and every reserve/spend
path.  It implements the slice-1 one-sided Thresholdout mechanism, the slice-2
discovery-only compiler, the slice-3 durable budget ledger, the slice-4 trusted
HMAC noise service, and a synthetic reconstruction attack used to falsify the
mechanism.

The query mechanism receives reserve state explicitly; only its query/reveal
metadata and released receipts may enter the durable ledger. A caller may pass
a zero-argument evaluator as ``q_H`` so margin, budget, and retry decisions
happen before the reserve statistic is evaluated. Receipts never contain the
raw reserve statistic. The compiler has no reserve argument: its scale,
reference, blocking, gap, tolerance, and margin are frozen from discovery data
and declared epoch metadata before a reserve can be read.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import random
import re
import stat
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, Union

import numpy as np
import pandas as pd

from .. import config, storage
from ..corpus import validate_reserve_epoch_id
from ..failures import ArtifactWriteFailure, EngineInvariantError


WINNERS_CURSE_HAIRCUT = 0.75
DEFAULT_RETURN_CLIP = 4.0
DEFAULT_IC_CLIP = 1.0
DEFAULT_RETURN_TOLERANCE = 0.50
DEFAULT_IC_TOLERANCE = 0.02
DEFAULT_RETURN_MARGIN = 0.05
DEFAULT_IC_MARGIN = 0.002
MIN_RETAINED_BLOCKS = 20
MIN_DISCOVERY_OBSERVATIONS = 3
DEFAULT_ADAPTIVE_MAX_QUERIES = 1_000
DEFAULT_ADAPTIVE_MAX_DISAGREEMENTS = 10
MAX_ADAPTIVE_QUERIES = 10_000
MAX_ADAPTIVE_DISAGREEMENTS = 20
ADAPTIVE_VALIDITY_BUDGET = 0.01
ADAPTIVE_DELTA_BUDGET = 0.000001
_BUDGET_LEDGER_SCHEMA_VERSION = 1
_MAX_BUDGET_LEDGER_EVENTS = 50_000
_MAX_BUDGET_LEDGER_BYTES = 32 * 1024 * 1024
_VINTAGE_SECRET_BYTES = 32
_HMAC_NOISE_DOMAIN = b"penrose/adaptive-holdout/hmac-laplace/v1"
_HMAC_SHA256_BYTES = 32
_THRESHOLD_NOISE_PURPOSE = "threshold_hat"
_QUERY_NOISE_PURPOSE = "query_eta"
_REVEAL_NOISE_PURPOSE = "reveal_diagnostic"
_SHA256 = re.compile(r"[0-9a-f]{64}")

StatisticKind = Literal["return_sharpe_equiv", "ic"]
IndependenceClass = Literal["synthetic_iid", "independent_clusters"]
ReceiptStatus = Literal[
    "consistent_with_reserve",
    "material_disagreement",
    "underpowered",
    "budget_exhausted",
]
ReserveStatistic = Union[float, Callable[[], float]]

_STATISTIC_KINDS = frozenset({"return_sharpe_equiv", "ic"})
_VERDICT_BEARING_INDEPENDENCE_CLASSES = frozenset(
    {"synthetic_iid", "independent_clusters"}
)
_DEFENSIBLE_CLUSTER_UNITS = frozenset(
    {
        "distinct_entity",
        "entity_id",
        "event_cluster",
        "event_id",
        "panel_entity",
        "panel_entity_id",
    }
)
_SYNTHETIC_IID_UNITS = frozenset(
    {"iid_draw", "simulation_draw", "synthetic_draw"}
)
_RECEIPT_STATUSES = frozenset(
    {
        "consistent_with_reserve",
        "material_disagreement",
        "underpowered",
        "budget_exhausted",
    }
)
_RETURN_DISCOVERY_FIELDS = (
    "holdout_sharpe",
    "oos_sharpe",
    "full_sharpe",
    "discovery_sharpe",
)
_IC_DISCOVERY_FIELDS = (
    "holdout_ic",
    "oos_ic",
    "full_ic",
    "information_coefficient",
    "ic",
)


class AdaptiveHoldoutRefusal(ValueError):
    """Typed, user-facing refusal for malformed or unsafe slice-1 inputs."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class IndependenceContract:
    """Validated, opt-in privacy unit for Slice-6 verdict bearing.

    ``independent_unit_count`` is the number of retained iid draws or distinct
    clusters. It is never a raw-bar count for ``independent_clusters``.
    """

    independence_class: IndependenceClass
    independent_unit: str
    independent_unit_count: int
    validation_basis: str

    def __post_init__(self) -> None:
        if self.independence_class not in _VERDICT_BEARING_INDEPENDENCE_CLASSES:
            raise AdaptiveHoldoutRefusal(
                "ineligible_independence_class",
                "only synthetic_iid and independent_clusters are verdict-bearing",
            )
        if not isinstance(self.independent_unit, str):
            raise AdaptiveHoldoutRefusal(
                "invalid_independence_contract",
                "independence contract must declare a string privacy unit",
            )
        normalized_unit = self.independent_unit.strip().lower()
        allowed_units = (
            _SYNTHETIC_IID_UNITS
            if self.independence_class == "synthetic_iid"
            else _DEFENSIBLE_CLUSTER_UNITS
        )
        if normalized_unit not in allowed_units:
            raise AdaptiveHoldoutRefusal(
                "indefensible_independent_unit",
                "independence contract does not declare a defensible iid/cluster unit",
            )
        object.__setattr__(self, "independent_unit", normalized_unit)
        _integer(
            self.independent_unit_count,
            "independent_unit_count",
            minimum=MIN_RETAINED_BLOCKS,
        )
        if (
            not isinstance(self.validation_basis, str)
            or not self.validation_basis.strip()
        ):
            raise AdaptiveHoldoutRefusal(
                "unvalidated_independence_contract",
                "independence contract requires a non-empty validation_basis",
            )
        object.__setattr__(
            self, "validation_basis", self.validation_basis.strip()[:512]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "class": self.independence_class,
            "independent_unit": self.independent_unit,
            "independent_unit_count": self.independent_unit_count,
            "validated": True,
            "validation_basis": self.validation_basis,
        }


@dataclass(frozen=True)
class VerdictBearingEligibility:
    """Fail-closed eligibility decision made entirely before reserve access."""

    verdict_bearing: bool
    reason: str
    contract: IndependenceContract | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "verdict_bearing": self.verdict_bearing,
            "reason": self.reason,
        }
        if self.contract is not None:
            payload["independence_contract"] = self.contract.to_dict()
        return payload


def _finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise AdaptiveHoldoutRefusal(
            "invalid_parameter", f"{field_name} must be a finite number"
        )
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AdaptiveHoldoutRefusal(
            "invalid_parameter", f"{field_name} must be a finite number"
        ) from exc
    if not math.isfinite(converted):
        raise AdaptiveHoldoutRefusal(
            "invalid_parameter", f"{field_name} must be a finite number"
        )
    return converted


def _integer(value: Any, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise AdaptiveHoldoutRefusal(
            "invalid_parameter", f"{field_name} must be an integer >= {minimum}"
        )
    return value


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


@dataclass(frozen=True)
class QueryContract:
    """Discovery-frozen scalar query and bounded reserve-block map."""

    test_id: str
    statistic_kind: StatisticKind
    q_ref: float
    direction: int
    theta_star: float
    T: float
    margin: float
    s_ref: float
    block_length: int
    gap: int
    clip: float = DEFAULT_RETURN_CLIP
    independence_class: IndependenceClass | None = None
    independent_unit: str | None = None
    independent_unit_count: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.test_id, str) or not self.test_id.strip():
            raise AdaptiveHoldoutRefusal(
                "invalid_test_id", "test_id must be a non-empty string"
            )
        if self.statistic_kind not in _STATISTIC_KINDS:
            raise AdaptiveHoldoutRefusal(
                "invalid_statistic_kind",
                "statistic_kind must be 'return_sharpe_equiv' or 'ic'",
            )
        if isinstance(self.direction, bool) or self.direction not in {-1, 1}:
            raise AdaptiveHoldoutRefusal(
                "invalid_direction", "direction must be +1 or -1"
            )

        for name in ("q_ref", "theta_star", "T", "margin", "s_ref", "clip"):
            object.__setattr__(self, name, _finite_number(getattr(self, name), name))
        if self.T < 0:
            raise AdaptiveHoldoutRefusal(
                "invalid_tolerance", "T must be non-negative"
            )
        if self.margin < 0:
            raise AdaptiveHoldoutRefusal(
                "invalid_margin", "margin must be non-negative"
            )
        if self.s_ref <= 0:
            raise AdaptiveHoldoutRefusal(
                "invalid_reference_scale", "s_ref must be > 0"
            )
        if self.clip <= 0:
            raise AdaptiveHoldoutRefusal(
                "invalid_clip", "clip must be > 0"
            )
        _integer(self.block_length, "block_length", minimum=1)
        _integer(self.gap, "gap", minimum=0)
        independence_fields = (
            self.independence_class,
            self.independent_unit,
            self.independent_unit_count,
        )
        if any(value is not None for value in independence_fields):
            if any(value is None for value in independence_fields):
                raise AdaptiveHoldoutRefusal(
                    "invalid_independence_contract",
                    "eligible query contracts require class, unit, and independent N",
                )
            IndependenceContract(
                independence_class=self.independence_class,
                independent_unit=self.independent_unit,
                independent_unit_count=self.independent_unit_count,
                validation_basis="bound into validated query contract",
            )

    @property
    def haircut_q_ref(self) -> float:
        """Frozen discovery reference after the 25% winner's-curse haircut."""

        return WINNERS_CURSE_HAIRCUT * self.q_ref

    @property
    def has_confirmation_margin(self) -> bool:
        return self.haircut_q_ref >= self.theta_star + self.T + self.margin

    def bounded_block(self, values: Sequence[float]) -> tuple[float, float]:
        """Return ``(x_j, phi_j)`` for one discovery-declared reserve block."""

        try:
            block_size = len(values)
        except TypeError as exc:
            raise AdaptiveHoldoutRefusal(
                "invalid_block", "block values must be a finite sequence"
            ) from exc
        if block_size != self.block_length:
            raise AdaptiveHoldoutRefusal(
                "invalid_block",
                f"block must contain exactly {self.block_length} observations",
            )
        finite_values = [
            _finite_number(value, f"block[{position}]")
            for position, value in enumerate(values)
        ]
        mean_value = math.fsum(finite_values) / self.block_length
        if self.statistic_kind == "ic":
            x_j = min(1.0, max(-1.0, self.direction * mean_value))
            return x_j, (x_j + 1.0) / 2.0
        x_j = min(
            self.clip,
            max(-self.clip, self.direction * mean_value / self.s_ref),
        )
        return x_j, (x_j + self.clip) / (2.0 * self.clip)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "T": self.T,
            "block_length": self.block_length,
            "clip": self.clip,
            "direction": self.direction,
            "gap": self.gap,
            "margin": self.margin,
            "q_ref": self.q_ref,
            "s_ref": self.s_ref,
            "statistic_kind": self.statistic_kind,
            "test_id": self.test_id,
            "theta_star": self.theta_star,
        }
        if self.independence_class is not None:
            payload.update(
                {
                    "independence_class": self.independence_class,
                    "independent_unit": self.independent_unit,
                    "independent_unit_count": self.independent_unit_count,
                }
            )
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.to_dict())


@dataclass(frozen=True)
class BlockPlan:
    """Deterministic retained-block positions over an input index."""

    block_length: int
    gap: int
    retained_blocks: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        _integer(self.block_length, "block_length", minimum=1)
        _integer(self.gap, "gap", minimum=0)
        try:
            blocks = tuple(tuple(block) for block in self.retained_blocks)
        except TypeError as exc:
            raise AdaptiveHoldoutRefusal(
                "invalid_block_plan", "retained_blocks must be a sequence of blocks"
            ) from exc
        object.__setattr__(self, "retained_blocks", blocks)

        previous_end: int | None = None
        for block_number, block in enumerate(blocks):
            if len(block) != self.block_length:
                raise AdaptiveHoldoutRefusal(
                    "invalid_block_plan",
                    "every retained block must contain exactly block_length positions",
                )
            for position in block:
                _integer(position, "retained position", minimum=0)
            if tuple(sorted(block)) != block or len(set(block)) != len(block):
                raise AdaptiveHoldoutRefusal(
                    "invalid_block_plan",
                    "positions inside a retained block must be strictly increasing",
                )
            if any(
                right != left + 1 for left, right in zip(block, block[1:])
            ):
                raise AdaptiveHoldoutRefusal(
                    "invalid_block_plan",
                    "positions inside a retained block must be contiguous",
                )
            if previous_end is not None and block[0] - previous_end - 1 < self.gap:
                raise AdaptiveHoldoutRefusal(
                    "invalid_block_plan",
                    f"retained block {block_number} is separated by fewer than gap positions",
                )
            previous_end = block[-1]

    @classmethod
    def over_index(
        cls,
        index: Sequence[Any],
        *,
        block_length: int,
        gap: int,
    ) -> "BlockPlan":
        """Build full, non-overlapping blocks and discard an incomplete tail."""

        block_length = _integer(block_length, "block_length", minimum=1)
        gap = _integer(gap, "gap", minimum=0)
        try:
            index_size = len(index)
        except TypeError as exc:
            raise AdaptiveHoldoutRefusal(
                "invalid_index", "index must be a finite sequence"
            ) from exc
        retained: list[tuple[int, ...]] = []
        start = 0
        while start + block_length <= index_size:
            retained.append(tuple(range(start, start + block_length)))
            start += block_length + gap
        return cls(
            block_length=block_length,
            gap=gap,
            retained_blocks=tuple(retained),
        )

    @property
    def N(self) -> int:
        """Number of retained blocks, never the number of raw observations."""

        return len(self.retained_blocks)

    def select(self, index: Sequence[Any]) -> tuple[tuple[Any, ...], ...]:
        try:
            return tuple(
                tuple(index[position] for position in block)
                for block in self.retained_blocks
            )
        except (IndexError, KeyError, TypeError) as exc:
            raise AdaptiveHoldoutRefusal(
                "invalid_index", "index does not cover every retained position"
            ) from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "N": self.N,
            "block_length": self.block_length,
            "gap": self.gap,
            "retained_blocks": [list(block) for block in self.retained_blocks],
        }

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.to_dict())


def _required_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AdaptiveHoldoutRefusal(
            "invalid_parameter", f"{field_name} must be a mapping"
        )
    return value


def _first_present(
    mapping: Mapping[str, Any],
    names: Sequence[str],
) -> tuple[str, Any] | None:
    for name in names:
        if name in mapping:
            return name, mapping[name]
    return None


def _positive_number(value: Any, field_name: str) -> float:
    converted = _finite_number(value, field_name)
    if converted <= 0:
        raise AdaptiveHoldoutRefusal(
            "invalid_parameter", f"{field_name} must be > 0"
        )
    return converted


def _discovery_returns(values: Any) -> np.ndarray:
    if isinstance(values, (str, bytes, Mapping)):
        raise AdaptiveHoldoutRefusal(
            "invalid_discovery_returns",
            "discovery_net_returns must be a finite one-dimensional series",
        )
    try:
        raw_values = list(values)
    except TypeError as exc:
        raise AdaptiveHoldoutRefusal(
            "invalid_discovery_returns",
            "discovery_net_returns must be a finite one-dimensional series",
        ) from exc

    finite_values: list[float] = []
    for position, value in enumerate(raw_values):
        if value is None:
            continue
        if isinstance(value, bool):
            raise AdaptiveHoldoutRefusal(
                "invalid_discovery_returns",
                f"discovery_net_returns[{position}] must be numeric",
            )
        try:
            converted = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AdaptiveHoldoutRefusal(
                "invalid_discovery_returns",
                f"discovery_net_returns[{position}] must be numeric",
            ) from exc
        if math.isfinite(converted):
            finite_values.append(converted)

    if len(finite_values) < MIN_DISCOVERY_OBSERVATIONS:
        raise AdaptiveHoldoutRefusal(
            "inderivable_reference_scale",
            "at least three finite discovery net returns are required to derive s_ref",
        )
    return np.asarray(finite_values, dtype=np.float64)


def _robust_standard_deviation(values: np.ndarray) -> float:
    """Return a deterministic robust discovery-window volatility estimate."""

    median = float(np.median(values))
    absolute_deviations = np.abs(values - median)
    candidates = [
        1.4826 * float(np.median(absolute_deviations)),
        float(np.percentile(values, 75) - np.percentile(values, 25)) / 1.349,
    ]
    lower, upper = np.percentile(values, [5, 95])
    winsorized = np.clip(values, lower, upper)
    candidates.append(float(np.std(winsorized, ddof=1)))
    candidates.append(float(np.std(values, ddof=1)))
    for candidate in candidates:
        if math.isfinite(candidate) and candidate > 0:
            return candidate
    raise AdaptiveHoldoutRefusal(
        "inderivable_reference_scale",
        "discovery net returns do not establish a positive finite reference scale",
    )


def _estimate_dependence_envelope(
    values: np.ndarray,
    *,
    declared_horizon_bars: int,
) -> tuple[int, float]:
    """Estimate a conservative finite-lag/geometric envelope on discovery only."""

    centered = values - float(np.mean(values))
    denominator = float(np.dot(centered, centered))
    if not math.isfinite(denominator) or denominator <= 0:
        raise AdaptiveHoldoutRefusal(
            "inderivable_reference_scale",
            "discovery net returns do not establish finite dependence evidence",
        )
    maximum_lag = min(
        len(values) - 2,
        63,
        max(declared_horizon_bars, int(math.ceil(math.sqrt(len(values))))),
    )
    if maximum_lag < 1:
        return 0, 0.0

    correlations: list[tuple[int, float]] = []
    for lag in range(1, maximum_lag + 1):
        correlation = float(
            np.dot(centered[lag:], centered[:-lag]) / denominator
        )
        if math.isfinite(correlation):
            correlations.append((lag, min(0.99, abs(correlation))))
    if not correlations:
        return 0, 0.0

    noise_floor = min(0.99, 2.0 / math.sqrt(len(values)))
    significant_lags = [
        lag for lag, correlation in correlations if correlation > noise_floor
    ]
    dependence_lag = max(significant_lags, default=0)
    mixing_rate = max(
        (correlation for _, correlation in correlations),
        default=0.0,
    )
    if dependence_lag == 0:
        # Sampling noise below the discovery-window resolution is not promoted
        # into a long gap contract.
        mixing_rate = 0.0
    return dependence_lag, mixing_rate


def _declared_dependence_envelope(
    epoch_policy: Mapping[str, Any],
) -> tuple[int, float] | None:
    raw_envelope = epoch_policy.get("dependence_envelope")
    if raw_envelope is not None:
        envelope = _required_mapping(
            raw_envelope, "epoch_policy.dependence_envelope"
        )
    else:
        envelope = epoch_policy

    lag_entry = _first_present(
        envelope,
        ("max_lag_bars", "dependence_lag_bars", "lag_bars"),
    )
    rate_entry = _first_present(
        envelope,
        ("geometric_rate", "mixing_rate", "beta_mixing_rate", "rho"),
    )
    if lag_entry is None and rate_entry is None:
        return None
    if lag_entry is None or rate_entry is None:
        raise AdaptiveHoldoutRefusal(
            "invalid_dependence_envelope",
            "a declared dependence envelope requires both lag bars and mixing rate",
        )

    lag = _integer(lag_entry[1], lag_entry[0], minimum=0)
    rate = _finite_number(rate_entry[1], rate_entry[0])
    if not 0 <= rate < 1:
        raise AdaptiveHoldoutRefusal(
            "invalid_dependence_envelope",
            "the declared mixing rate must satisfy 0 <= rate < 1",
        )
    return lag, rate


def _vintage_beta(epoch_policy: Mapping[str, Any]) -> float:
    if "beta_v" in epoch_policy:
        beta_v = _finite_number(epoch_policy["beta_v"], "epoch_policy.beta_v")
    else:
        vintage = epoch_policy.get("vintage", epoch_policy.get("vintage_number", 0))
        vintage = _integer(vintage, "epoch_policy.vintage", minimum=0)
        beta_v = 0.01 / (2 ** (vintage + 1))
    if not 0 < beta_v < 1:
        raise AdaptiveHoldoutRefusal(
            "invalid_privacy_parameter",
            "epoch_policy.beta_v must satisfy 0 < beta_v < 1",
        )
    return beta_v


def _gap_for_coupling(
    *,
    dependence_lag: int,
    mixing_rate: float,
    beta_v: float,
) -> int:
    """Choose G with rho ** (G + 1) <= beta_v / 2."""

    if mixing_rate == 0:
        geometric_gap = 0
    else:
        target = beta_v / 2.0
        geometric_gap = max(
            0,
            int(math.ceil(math.log(target) / math.log(mixing_rate))) - 1,
        )
    return max(dependence_lag, geometric_gap)


def _retained_block_count(raw_observations: int, L: int, G: int) -> int:
    if raw_observations < L:
        return 0
    return 1 + (raw_observations - L) // (L + G)


def _reserve_observation_contract(epoch_policy: Mapping[str, Any]) -> int:
    entry = _first_present(
        epoch_policy,
        (
            "reserve_observations",
            "reserve_bars",
            "raw_observations",
            "min_effective_obs",
        ),
    )
    if entry is None:
        raise AdaptiveHoldoutRefusal(
            "missing_epoch_capacity",
            "epoch_policy must declare reserve_observations before compilation",
        )
    return _integer(entry[1], f"epoch_policy.{entry[0]}", minimum=1)


def _minimum_retained_blocks(epoch_policy: Mapping[str, Any]) -> int:
    value = epoch_policy.get("min_retained_blocks", MIN_RETAINED_BLOCKS)
    return _integer(
        value,
        "epoch_policy.min_retained_blocks",
        minimum=MIN_RETAINED_BLOCKS,
    )


def _extract_discovery_statistic(
    discovery_decision: Mapping[str, Any],
    statistic_kind: StatisticKind,
) -> float:
    fields = (
        _RETURN_DISCOVERY_FIELDS
        if statistic_kind == "return_sharpe_equiv"
        else _IC_DISCOVERY_FIELDS
    )
    locations: list[Mapping[str, Any]] = [discovery_decision]
    metrics = discovery_decision.get("metrics")
    if isinstance(metrics, Mapping):
        locations.append(metrics)
    for location in locations:
        entry = _first_present(location, fields)
        if entry is not None:
            try:
                return _finite_number(
                    entry[1], f"discovery_decision.{entry[0]}"
                )
            except AdaptiveHoldoutRefusal as exc:
                raise AdaptiveHoldoutRefusal(
                    "missing_discovery_statistic",
                    f"discovery statistic {entry[0]!r} is not finite",
                ) from exc
    raise AdaptiveHoldoutRefusal(
        "missing_discovery_statistic",
        f"discovery_decision has no frozen {statistic_kind} statistic",
    )


def _reference_scale(
    discovery_returns: np.ndarray,
    *,
    bars_per_year: float,
    mixing_rate: float,
) -> float:
    robust_volatility = _robust_standard_deviation(discovery_returns)
    long_run_multiplier = math.sqrt(
        (1.0 + mixing_rate) / (1.0 - mixing_rate)
    )
    s_ref = robust_volatility * long_run_multiplier / math.sqrt(bars_per_year)
    if not math.isfinite(s_ref) or s_ref <= 0:
        raise AdaptiveHoldoutRefusal(
            "inderivable_reference_scale",
            "discovery net returns do not establish a positive finite s_ref",
        )
    return s_ref


def _discovery_block_values(
    values: np.ndarray,
    *,
    statistic_kind: StatisticKind,
    direction: int,
    s_ref: float,
    clip: float,
    L: int,
    G: int,
) -> np.ndarray:
    block_values: list[float] = []
    start = 0
    while start + L <= len(values):
        mean_value = float(np.mean(values[start : start + L]))
        if statistic_kind == "ic":
            bounded = min(1.0, max(-1.0, direction * mean_value))
        else:
            bounded = min(clip, max(-clip, direction * mean_value / s_ref))
        block_values.append(bounded)
        start += L + G
    return np.asarray(block_values, dtype=np.float64)


def _compile_tolerance(
    *,
    statistic_kind: StatisticKind,
    discovery_returns: np.ndarray,
    direction: int,
    s_ref: float,
    clip: float,
    L: int,
    G: int,
    reserve_N: int,
    epoch_policy: Mapping[str, Any],
) -> float:
    explicit = _first_present(epoch_policy, ("T", "tolerance"))
    if explicit is not None:
        tolerance = _finite_number(explicit[1], f"epoch_policy.{explicit[0]}")
        if tolerance < 0:
            raise AdaptiveHoldoutRefusal(
                "invalid_tolerance", "the frozen tolerance must be non-negative"
            )
        return tolerance

    practical_default = (
        DEFAULT_RETURN_TOLERANCE
        if statistic_kind == "return_sharpe_equiv"
        else DEFAULT_IC_TOLERANCE
    )
    if statistic_kind == "ic":
        standard_error = 1.0 / math.sqrt(reserve_N)
    else:
        discovery_blocks = _discovery_block_values(
            discovery_returns,
            statistic_kind=statistic_kind,
            direction=direction,
            s_ref=s_ref,
            clip=clip,
            L=L,
            G=G,
        )
        if len(discovery_blocks) >= 2:
            if float(np.ptp(discovery_blocks)) > 0:
                block_scale = _robust_standard_deviation(discovery_blocks)
            else:
                block_scale = 0.0
        else:
            block_scale = clip
        standard_error = block_scale / math.sqrt(reserve_N)
    # Section 5: tau ~= 2*SE(theta), T ~= 3*tau/4 = 1.5*SE.
    return max(practical_default, 1.5 * standard_error)


def _compile_margin(
    statistic_kind: StatisticKind,
    epoch_policy: Mapping[str, Any],
) -> float:
    explicit = _first_present(
        epoch_policy, ("margin", "slack", "confirmation_slack")
    )
    if explicit is not None:
        margin = _finite_number(explicit[1], f"epoch_policy.{explicit[0]}")
        if margin < 0:
            raise AdaptiveHoldoutRefusal(
                "invalid_margin", "the frozen margin must be non-negative"
            )
        return margin
    return (
        DEFAULT_RETURN_MARGIN
        if statistic_kind == "return_sharpe_equiv"
        else DEFAULT_IC_MARGIN
    )


def _contract_test_id(
    *,
    discovery_decision: Mapping[str, Any],
    epoch_policy: Mapping[str, Any],
    fields: Mapping[str, Any],
) -> str:
    identity = {
        "claim_id": discovery_decision.get("claim_id"),
        "decision_id": discovery_decision.get("decision_id"),
        "epoch_id": epoch_policy.get("epoch_id"),
        "policy_version": epoch_policy.get("policy_version"),
    }
    payload = {"contract": dict(fields), "identity": identity}
    digest = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    return f"adaptive-query-{digest}"


def compile_query_contract(
    *,
    statistic_kind: StatisticKind,
    discovery_decision: Mapping[str, Any],
    discovery_net_returns: Sequence[float],
    declared_horizon_bars: int,
    direction: int,
    theta_star: float,
    epoch_policy: Mapping[str, Any],
) -> QueryContract:
    """Freeze a bounded adaptive-holdout query from discovery inputs only.

    ``epoch_policy`` is pre-reserve metadata.  It must declare the epoch's raw
    observation capacity (``reserve_observations``; the existing conservative
    ``min_effective_obs`` name is also accepted).  It may declare an external
    dependence envelope as ``{max_lag_bars, geometric_rate}``; absent that, the
    envelope is estimated only from ``discovery_net_returns``.

    A failed confirmation margin remains a valid, canonical contract with
    ``has_confirmation_margin == False``.  Slice 1's ``thresholdout_query`` then
    returns ``underpowered`` before evaluating q_H or claiming a ledger slot.
    """

    if statistic_kind not in _STATISTIC_KINDS:
        raise AdaptiveHoldoutRefusal(
            "invalid_statistic_kind",
            "statistic_kind must be 'return_sharpe_equiv' or 'ic'",
        )
    decision = _required_mapping(discovery_decision, "discovery_decision")
    policy = _required_mapping(epoch_policy, "epoch_policy")
    horizon = _integer(
        declared_horizon_bars, "declared_horizon_bars", minimum=1
    )
    if isinstance(direction, bool) or direction not in {-1, 1}:
        raise AdaptiveHoldoutRefusal(
            "invalid_direction", "direction must be +1 or -1"
        )
    threshold = _finite_number(theta_star, "theta_star")
    returns = _discovery_returns(discovery_net_returns)

    bars_per_year_entry = _first_present(
        policy, ("bars_per_year", "periods_per_year")
    )
    if statistic_kind == "return_sharpe_equiv":
        if bars_per_year_entry is None:
            raise AdaptiveHoldoutRefusal(
                "missing_epoch_policy",
                "return Sharpe-equivalent compilation requires bars_per_year",
            )
        bars_per_year = _positive_number(
            bars_per_year_entry[1],
            f"epoch_policy.{bars_per_year_entry[0]}",
        )
    else:
        bars_per_year = 1.0

    declared_envelope = _declared_dependence_envelope(policy)
    if declared_envelope is None:
        dependence_lag, mixing_rate = _estimate_dependence_envelope(
            returns, declared_horizon_bars=horizon
        )
    else:
        dependence_lag, mixing_rate = declared_envelope
    beta_v = _vintage_beta(policy)
    L = max(horizon, dependence_lag)
    G = _gap_for_coupling(
        dependence_lag=dependence_lag,
        mixing_rate=mixing_rate,
        beta_v=beta_v,
    )

    reserve_observations = _reserve_observation_contract(policy)
    reserve_N = _retained_block_count(reserve_observations, L, G)
    minimum_N = _minimum_retained_blocks(policy)
    if reserve_N < minimum_N:
        raise AdaptiveHoldoutRefusal(
            "insufficient_retained_blocks",
            f"declared epoch capacity yields {reserve_N} retained blocks; "
            f"at least {minimum_N} are required",
        )

    s_ref = _reference_scale(
        returns,
        bars_per_year=bars_per_year,
        mixing_rate=mixing_rate,
    )
    raw_statistic = _extract_discovery_statistic(decision, statistic_kind)
    q_ref = direction * raw_statistic
    clip = (
        DEFAULT_RETURN_CLIP
        if statistic_kind == "return_sharpe_equiv"
        else DEFAULT_IC_CLIP
    )
    tolerance = _compile_tolerance(
        statistic_kind=statistic_kind,
        discovery_returns=returns,
        direction=direction,
        s_ref=s_ref,
        clip=clip,
        L=L,
        G=G,
        reserve_N=reserve_N,
        epoch_policy=policy,
    )
    margin = _compile_margin(statistic_kind, policy)
    fields = {
        "T": tolerance,
        "block_length": L,
        "clip": clip,
        "direction": direction,
        "gap": G,
        "margin": margin,
        "q_ref": q_ref,
        "s_ref": s_ref,
        "statistic_kind": statistic_kind,
        "theta_star": threshold,
    }
    test_id = _contract_test_id(
        discovery_decision=decision,
        epoch_policy=policy,
        fields=fields,
    )
    return QueryContract(test_id=test_id, **fields)


def verdict_bearing_eligibility(
    frozen_spec: Mapping[str, Any],
    epoch_policy: Mapping[str, Any],
    *,
    minimum_independent_N: int = MIN_RETAINED_BLOCKS,
) -> VerdictBearingEligibility:
    """Validate Slice-6 opt-in using frozen metadata only.

    The epoch must explicitly enable verdict bearing and the candidate must
    explicitly carry a validated independence contract. Every malformed,
    ambiguous, daily-time-series, or under-capacity declaration returns a
    shadow-only decision; this function never guesses an eligible class.
    """

    try:
        spec = _required_mapping(frozen_spec, "frozen_spec")
        epoch = _required_mapping(epoch_policy, "epoch_policy")
        enabled = epoch.get("adaptive_holdout_verdict_bearing")
        if isinstance(enabled, Mapping):
            enabled = enabled.get("enabled")
        if enabled is not True:
            return VerdictBearingEligibility(
                False, "epoch_not_opted_in_for_verdict_bearing"
            )
        adaptive = spec.get("adaptive_holdout")
        if not isinstance(adaptive, Mapping):
            return VerdictBearingEligibility(
                False, "candidate_has_no_adaptive_holdout_contract"
            )
        raw = adaptive.get("independence_contract")
        if not isinstance(raw, Mapping):
            return VerdictBearingEligibility(
                False, "candidate_has_no_independence_contract"
            )
        if raw.get("validated") is not True:
            return VerdictBearingEligibility(
                False, "independence_contract_not_explicitly_validated"
            )
        independence_class = raw.get("class")
        if independence_class == "daily_time_series":
            return VerdictBearingEligibility(
                False, "daily_time_series_is_shadow_only"
            )
        if independence_class not in _VERDICT_BEARING_INDEPENDENCE_CLASSES:
            return VerdictBearingEligibility(
                False, "independence_class_is_not_verdict_bearing"
            )
        unit = raw.get("independent_unit")
        if unit is None:
            unit = (
                raw.get("unit")
                if independence_class == "synthetic_iid"
                else raw.get("cluster_unit")
            )
        count = raw.get("independent_unit_count")
        if count is None:
            count = raw.get(
                "iid_count"
                if independence_class == "synthetic_iid"
                else "independent_cluster_count"
            )
        contract = IndependenceContract(
            independence_class=independence_class,
            independent_unit=unit,
            independent_unit_count=count,
            validation_basis=raw.get("validation_basis"),
        )
        required = _integer(
            minimum_independent_N,
            "minimum_independent_N",
            minimum=MIN_RETAINED_BLOCKS,
        )
        if contract.independent_unit_count < required:
            return VerdictBearingEligibility(
                False,
                (
                    "independent_unit_count_is_underpowered:"
                    f"{contract.independent_unit_count}<{required}"
                ),
            )
        return VerdictBearingEligibility(
            True, "validated_iid_or_cluster_contract", contract
        )
    except (AdaptiveHoldoutRefusal, TypeError, ValueError, OverflowError) as exc:
        code = getattr(exc, "code", None)
        return VerdictBearingEligibility(
            False,
            str(code or "malformed_independence_contract")[:160],
        )


def compile_independent_query_contract(
    *,
    statistic_kind: StatisticKind,
    discovery_decision: Mapping[str, Any],
    discovery_net_returns: Sequence[float],
    direction: int,
    theta_star: float,
    epoch_policy: Mapping[str, Any],
    independence_contract: IndependenceContract,
) -> QueryContract:
    """Compile an eligible query with sensitivity counted per independent unit.

    iid draws and already-aggregated distinct clusters are one privacy unit
    apiece, so the compiler deliberately uses L=1, G=0 and N equal to the
    validated independent-unit count. Raw bars never enter this N contract.
    """

    if not isinstance(independence_contract, IndependenceContract):
        raise AdaptiveHoldoutRefusal(
            "invalid_independence_contract",
            "verdict-bearing compilation requires a validated independence contract",
        )
    policy = dict(_required_mapping(epoch_policy, "epoch_policy"))
    policy.update(
        {
            "reserve_observations": independence_contract.independent_unit_count,
            "dependence_envelope": {
                "max_lag_bars": 0,
                "geometric_rate": 0.0,
            },
        }
    )
    base = compile_query_contract(
        statistic_kind=statistic_kind,
        discovery_decision=discovery_decision,
        discovery_net_returns=discovery_net_returns,
        declared_horizon_bars=1,
        direction=direction,
        theta_star=theta_star,
        epoch_policy=policy,
    )
    bound_identity = hashlib.sha256(
        _canonical_bytes(
            {
                "base_contract_sha256": hashlib.sha256(
                    base.canonical_bytes()
                ).hexdigest(),
                "independence_contract": independence_contract.to_dict(),
            }
        )
    ).hexdigest()
    return replace(
        base,
        test_id=f"adaptive-query-{bound_identity}",
        independence_class=independence_contract.independence_class,
        independent_unit=independence_contract.independent_unit,
        independent_unit_count=independence_contract.independent_unit_count,
    )


def build_block_plan(index: pd.DatetimeIndex, L: int, G: int) -> BlockPlan:
    """Lay out full, gap-separated reserve blocks and count blocks as N."""

    if not isinstance(index, pd.DatetimeIndex):
        raise AdaptiveHoldoutRefusal(
            "invalid_index", "index must be a pandas DatetimeIndex"
        )
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise AdaptiveHoldoutRefusal(
            "invalid_index",
            "reserve DatetimeIndex must be finite, unique, and increasing",
        )
    plan = BlockPlan.over_index(index, block_length=L, gap=G)
    if plan.N < MIN_RETAINED_BLOCKS:
        raise AdaptiveHoldoutRefusal(
            "insufficient_retained_blocks",
            f"reserve index yields {plan.N} retained blocks; "
            f"at least {MIN_RETAINED_BLOCKS} are required",
        )
    return plan


@dataclass(frozen=True)
class Receipt:
    """Only the released Thresholdout transcript for one test identity."""

    test_id: str
    status: ReceiptStatus
    q_ref: float | None = None
    T: float | None = None
    noisy_q_h_diagnostic: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.test_id, str) or not self.test_id:
            raise AdaptiveHoldoutRefusal(
                "invalid_receipt", "receipt test_id must be a non-empty string"
            )
        if self.status not in _RECEIPT_STATUSES:
            raise AdaptiveHoldoutRefusal(
                "invalid_receipt", f"invalid receipt status {self.status!r}"
            )
        for field_name in ("q_ref", "T", "noisy_q_h_diagnostic"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(
                    self, field_name, _finite_number(value, field_name)
                )

        if self.status == "consistent_with_reserve":
            if self.q_ref is None or self.T is None:
                raise AdaptiveHoldoutRefusal(
                    "invalid_receipt",
                    "a consistent receipt releases q_ref and T",
                )
            if self.noisy_q_h_diagnostic is not None:
                raise AdaptiveHoldoutRefusal(
                    "invalid_receipt",
                    "a consistent receipt cannot release a reserve diagnostic",
                )
        elif self.status == "material_disagreement":
            if self.noisy_q_h_diagnostic is None:
                raise AdaptiveHoldoutRefusal(
                    "invalid_receipt",
                    "a disagreement receipt requires a noised coarse diagnostic",
                )
            if self.q_ref is not None or self.T is not None:
                raise AdaptiveHoldoutRefusal(
                    "invalid_receipt",
                    "a disagreement receipt releases only its noised diagnostic",
                )
        elif any(
            value is not None
            for value in (self.q_ref, self.T, self.noisy_q_h_diagnostic)
        ):
            raise AdaptiveHoldoutRefusal(
                "invalid_receipt",
                f"{self.status} receipts cannot release query values",
            )

    def to_dict(self) -> dict[str, Any]:
        released: dict[str, Any] = {
            "status": self.status,
            "test_id": self.test_id,
        }
        if self.status == "consistent_with_reserve":
            released["q_ref"] = self.q_ref
            released["T"] = self.T
        elif self.status == "material_disagreement":
            released["noisy_q_h_diagnostic"] = self.noisy_q_h_diagnostic
        return released

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.to_dict())


@dataclass(frozen=True)
class _CachedResponse:
    contract_sha256: str
    receipt: Receipt


@dataclass(frozen=True)
class _FoldedBudgetState:
    query_count: int
    reveal_count: int
    response_cache: dict[str, _CachedResponse]


def _budget_ledger_path(epoch_id: str) -> Path:
    try:
        safe_epoch_id = validate_reserve_epoch_id(epoch_id)
    except ValueError as exc:
        raise AdaptiveHoldoutRefusal(
            "invalid_epoch_id", "adaptive holdout epoch_id is unsafe"
        ) from exc
    return (
        Path(config.ADAPTIVE_HOLDOUT_LEDGERS)
        / safe_epoch_id
        / "budget_ledger.jsonl"
    )


def _validated_epoch_id(epoch_id: str) -> str:
    try:
        return validate_reserve_epoch_id(epoch_id)
    except ValueError as exc:
        raise AdaptiveHoldoutRefusal(
            "invalid_epoch_id", "adaptive holdout epoch_id is unsafe"
        ) from exc


def _paths_overlap(left: Path, right: Path) -> bool:
    try:
        left = left.resolve(strict=False)
        right = right.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise AdaptiveHoldoutRefusal(
            "secret_store_unavailable",
            "adaptive holdout secret-store separation could not be verified",
        ) from exc
    return (
        left == right
        or left in right.parents
        or right in left.parents
    )


def _vintage_secret_path(epoch_id: str) -> Path:
    safe_epoch_id = _validated_epoch_id(epoch_id)
    try:
        root = Path(config.ADAPTIVE_HOLDOUT_SECRETS)
        holdout_root = Path(config.HOLDOUT_DIR)
        ledger_root = Path(config.ADAPTIVE_HOLDOUT_LEDGERS)
    except (AttributeError, TypeError) as exc:
        raise AdaptiveHoldoutRefusal(
            "secret_store_unavailable",
            "adaptive holdout secret-store configuration is invalid",
        ) from exc
    if _paths_overlap(root, holdout_root) or _paths_overlap(root, ledger_root):
        raise AdaptiveHoldoutRefusal(
            "secret_store_not_separate",
            "adaptive holdout secrets must be stored separately from reserve data "
            "and budget ledgers",
        )
    return root / safe_epoch_id / "hmac_laplace.key"


def _verify_secret_directory(path: Path, *, create: bool) -> None:
    try:
        if create:
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise AdaptiveHoldoutRefusal(
            "missing_vintage_secret",
            "adaptive holdout vintage secret is missing",
        ) from exc
    except OSError as exc:
        raise AdaptiveHoldoutRefusal(
            "secret_store_unavailable",
            "adaptive holdout secret store is unavailable",
        ) from exc
    if (
        stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISDIR(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) != 0o700
    ):
        raise AdaptiveHoldoutRefusal(
            "unsafe_secret_store",
            "adaptive holdout secret store must be a private 0700 directory",
        )


def _read_vintage_secret_file(path: Path) -> bytes:
    flags = os.O_RDONLY
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
        try:
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or stat.S_IMODE(metadata.st_mode) != 0o600
                or metadata.st_size != _VINTAGE_SECRET_BYTES
            ):
                raise AdaptiveHoldoutRefusal(
                    "malformed_vintage_secret",
                    "adaptive holdout vintage secret must be one 32-byte 0600 file",
                )
            secret = b""
            while len(secret) < _VINTAGE_SECRET_BYTES:
                chunk = os.read(
                    descriptor, _VINTAGE_SECRET_BYTES - len(secret)
                )
                if not chunk:
                    break
                secret += chunk
            if len(secret) != _VINTAGE_SECRET_BYTES or os.read(descriptor, 1):
                raise AdaptiveHoldoutRefusal(
                    "malformed_vintage_secret",
                    "adaptive holdout vintage secret must be exactly 32 bytes",
                )
            return secret
        finally:
            os.close(descriptor)
    except AdaptiveHoldoutRefusal:
        raise
    except FileNotFoundError as exc:
        raise AdaptiveHoldoutRefusal(
            "missing_vintage_secret",
            "adaptive holdout vintage secret is missing",
        ) from exc
    except OSError as exc:
        raise AdaptiveHoldoutRefusal(
            "secret_store_unavailable",
            "adaptive holdout vintage secret could not be read safely",
        ) from exc


def load_vintage_secret(epoch_id: str) -> bytes:
    """Load one existing live key; absence or corruption always fails closed.

    Key compromise is a vintage-rotation trigger: retire this ``epoch_id`` and
    bootstrap a new vintage rather than replacing a key in place.
    """

    path = _vintage_secret_path(epoch_id)
    _verify_secret_directory(path.parents[1], create=False)
    _verify_secret_directory(path.parent, create=False)
    return _read_vintage_secret_file(path)


def load_or_mint_vintage_secret(epoch_id: str) -> bytes:
    """Load or securely bootstrap one immutable 256-bit per-vintage key.

    ``os.urandom`` is called only while holding the per-vintage operation lock
    and only after confirming that no key exists.  Every subsequent noise draw
    is deterministic HMAC output; this is the service's sole entropy boundary.
    """

    path = _vintage_secret_path(epoch_id)
    _verify_secret_directory(path.parents[1], create=True)
    _verify_secret_directory(path.parent, create=True)
    try:
        # One immutable secret file is the whole transaction. Use its artifact
        # lock so Slice 5 can mint beneath confirmation's already-held outer
        # operation lock without nesting two operation domains.
        with storage.artifact_lock(path):
            try:
                return _read_vintage_secret_file(path)
            except AdaptiveHoldoutRefusal as exc:
                if exc.code != "missing_vintage_secret":
                    raise

            secret = os.urandom(_VINTAGE_SECRET_BYTES)
            if not isinstance(secret, bytes) or len(secret) != _VINTAGE_SECRET_BYTES:
                raise AdaptiveHoldoutRefusal(
                    "secret_entropy_failure",
                    "adaptive holdout could not mint a 256-bit vintage secret",
                )
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            flags |= getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(path, flags, 0o600)
            try:
                os.fchmod(descriptor, 0o600)
                offset = 0
                while offset < len(secret):
                    written = os.write(descriptor, secret[offset:])
                    if written <= 0:
                        raise OSError("short adaptive holdout secret write")
                    offset += written
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

            directory_descriptor = os.open(
                path.parent,
                os.O_RDONLY
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NOFOLLOW", 0),
            )
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
            return _read_vintage_secret_file(path)
    except AdaptiveHoldoutRefusal:
        raise
    except (ArtifactWriteFailure, EngineInvariantError, OSError) as exc:
        raise AdaptiveHoldoutRefusal(
            "secret_store_unavailable",
            "adaptive holdout vintage secret could not be loaded or minted safely",
        ) from exc


def _declared_budget_policy(epoch_id: str) -> tuple[int, int, float, float]:
    reserve = config.CONFIRMATION_RESERVE
    epochs = reserve.get("epochs") if isinstance(reserve, dict) else None
    if not isinstance(epochs, list):
        raise AdaptiveHoldoutRefusal(
            "missing_vintage_config",
            "adaptive holdout requires a configured reserve vintage",
        )

    declared: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for raw_epoch in epochs:
        if not isinstance(raw_epoch, dict):
            raise AdaptiveHoldoutRefusal(
                "missing_vintage_config",
                "adaptive holdout reserve vintage configuration is malformed",
            )
        try:
            declared_id = validate_reserve_epoch_id(raw_epoch.get("epoch_id"))
        except ValueError as exc:
            raise AdaptiveHoldoutRefusal(
                "missing_vintage_config",
                "adaptive holdout reserve vintage configuration is malformed",
            ) from exc
        folded_id = declared_id.casefold()
        if folded_id in seen:
            raise AdaptiveHoldoutRefusal(
                "missing_vintage_config",
                "adaptive holdout reserve vintage identifiers must be unique",
            )
        seen.add(folded_id)
        declared.append((declared_id, raw_epoch))

    match = next(
        (
            (position, epoch)
            for position, (declared_id, epoch) in enumerate(declared)
            if declared_id == epoch_id
        ),
        None,
    )
    if match is None:
        raise AdaptiveHoldoutRefusal(
            "missing_vintage_config",
            f"adaptive holdout vintage {epoch_id!r} is not configured",
        )
    position, epoch = match
    M = epoch.get("adaptive_max_queries", DEFAULT_ADAPTIVE_MAX_QUERIES)
    B = epoch.get(
        "adaptive_max_disagreements", DEFAULT_ADAPTIVE_MAX_DISAGREEMENTS
    )
    _integer(M, "adaptive_max_queries", minimum=1)
    _integer(B, "adaptive_max_disagreements", minimum=1)
    if M > MAX_ADAPTIVE_QUERIES:
        raise AdaptiveHoldoutRefusal(
            "invalid_budget_config",
            f"adaptive_max_queries cannot exceed {MAX_ADAPTIVE_QUERIES}",
        )
    if B > MAX_ADAPTIVE_DISAGREEMENTS or B > M:
        raise AdaptiveHoldoutRefusal(
            "invalid_budget_config",
            "adaptive_max_disagreements exceeds its declared cap or M",
        )

    allocation = 2 ** (position + 1)
    beta_v = _finite_number(
        epoch.get("beta_v", ADAPTIVE_VALIDITY_BUDGET / allocation),
        "beta_v",
    )
    delta_v = _finite_number(
        epoch.get("delta_v", ADAPTIVE_DELTA_BUDGET / allocation),
        "delta_v",
    )
    if not 0 < beta_v < 1 or not 0 < delta_v < 1:
        raise AdaptiveHoldoutRefusal(
            "invalid_privacy_parameter",
            "declared beta_v and delta_v must satisfy 0 < value < 1",
        )
    return M, B, beta_v, delta_v


def _strict_json_object(raw: bytes, *, row_number: int) -> dict[str, Any]:
    def reject_constant(token: str) -> None:
        raise ValueError(f"non-standard JSON constant {token}")

    def reject_duplicates(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON object key {key!r}")
            value[key] = item
        return value

    try:
        value = json.loads(
            raw.decode("utf-8", errors="strict"),
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicates,
        )
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        RecursionError,
    ) as exc:
        raise AdaptiveHoldoutRefusal(
            "malformed_budget_ledger",
            f"adaptive holdout budget ledger row {row_number} is invalid",
        ) from exc
    if not isinstance(value, dict):
        raise AdaptiveHoldoutRefusal(
            "malformed_budget_ledger",
            f"adaptive holdout budget ledger row {row_number} must be an object",
        )
    stack = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > 32:
            raise AdaptiveHoldoutRefusal(
                "malformed_budget_ledger",
                f"adaptive holdout budget ledger row {row_number} is too deep",
            )
        if isinstance(node, dict):
            stack.extend((child, depth + 1) for child in node.values())
        elif isinstance(node, list):
            stack.extend((child, depth + 1) for child in node)
    return value


def _read_budget_events(path: Path) -> list[dict[str, Any]]:
    try:
        if not path.exists():
            return []
        raw = path.read_bytes()
    except OSError as exc:
        raise AdaptiveHoldoutRefusal(
            "budget_ledger_unreadable",
            "adaptive holdout budget ledger is unreadable",
        ) from exc
    if len(raw) > _MAX_BUDGET_LEDGER_BYTES:
        raise AdaptiveHoldoutRefusal(
            "malformed_budget_ledger",
            "adaptive holdout budget ledger exceeds its size limit",
        )
    if raw and not raw.endswith(b"\n"):
        raise AdaptiveHoldoutRefusal(
            "malformed_budget_ledger",
            "adaptive holdout budget ledger has a torn final row",
        )
    physical_rows = raw.splitlines()
    if len(physical_rows) > _MAX_BUDGET_LEDGER_EVENTS:
        raise AdaptiveHoldoutRefusal(
            "malformed_budget_ledger",
            "adaptive holdout budget ledger exceeds its event limit",
        )
    events: list[dict[str, Any]] = []
    for row_number, row in enumerate(physical_rows, 1):
        if not row.strip():
            raise AdaptiveHoldoutRefusal(
                "malformed_budget_ledger",
                f"adaptive holdout budget ledger row {row_number} is empty",
            )
        events.append(_strict_json_object(row, row_number=row_number))
    return events


def _receipt_from_record(value: Any, test_id: str) -> Receipt:
    if not isinstance(value, dict):
        raise AdaptiveHoldoutRefusal(
            "malformed_budget_ledger",
            "cached adaptive holdout receipt must be an object",
        )
    try:
        receipt = Receipt(
            test_id=value.get("test_id"),
            status=value.get("status"),
            q_ref=value.get("q_ref"),
            T=value.get("T"),
            noisy_q_h_diagnostic=value.get("noisy_q_h_diagnostic"),
        )
    except AdaptiveHoldoutRefusal as exc:
        raise AdaptiveHoldoutRefusal(
            "malformed_budget_ledger",
            "cached adaptive holdout receipt is invalid",
        ) from exc
    if receipt.test_id != test_id or receipt.to_dict() != value:
        raise AdaptiveHoldoutRefusal(
            "malformed_budget_ledger",
            "cached adaptive holdout receipt has the wrong identity or fields",
        )
    return receipt


def _fold_budget_events(
    events: Sequence[dict[str, Any]],
    *,
    epoch_id: str,
    M: int,
    B: int,
    beta_v: float,
    delta_v: float,
) -> _FoldedBudgetState:
    query_contracts: dict[str, str] = {}
    reveals: set[str] = set()
    cache: dict[str, _CachedResponse] = {}
    initialized = False

    for expected_seq, event in enumerate(events, 1):
        sequence = event.get("seq")
        if (
            isinstance(sequence, bool)
            or not isinstance(sequence, int)
            or sequence != expected_seq
            or event.get("epoch_id") != epoch_id
        ):
            raise AdaptiveHoldoutRefusal(
                "malformed_budget_ledger",
                "adaptive holdout budget ledger has a sequence or vintage mismatch",
            )
        event_type = event.get("event")
        if event_type == "initialize":
            expected = {
                "B",
                "M",
                "beta_v",
                "delta_v",
                "epoch_id",
                "event",
                "schema_version",
                "seq",
            }
            if (
                initialized
                or expected_seq != 1
                or set(event) != expected
                or event.get("schema_version") != _BUDGET_LEDGER_SCHEMA_VERSION
                or isinstance(event.get("schema_version"), bool)
                or not isinstance(event.get("schema_version"), int)
                or event.get("M") != M
                or isinstance(event.get("M"), bool)
                or not isinstance(event.get("M"), int)
                or event.get("B") != B
                or isinstance(event.get("B"), bool)
                or not isinstance(event.get("B"), int)
                or event.get("beta_v") != beta_v
                or isinstance(event.get("beta_v"), bool)
                or not isinstance(event.get("beta_v"), (int, float))
                or event.get("delta_v") != delta_v
                or isinstance(event.get("delta_v"), bool)
                or not isinstance(event.get("delta_v"), (int, float))
            ):
                raise AdaptiveHoldoutRefusal(
                    "malformed_budget_ledger",
                    "adaptive holdout budget ledger policy does not match the vintage",
                )
            initialized = True
            continue
        if not initialized:
            raise AdaptiveHoldoutRefusal(
                "malformed_budget_ledger",
                "adaptive holdout budget ledger is missing its initialization",
            )
        if event_type not in {"record_query", "record_reveal", "cache_response"}:
            raise AdaptiveHoldoutRefusal(
                "malformed_budget_ledger",
                "adaptive holdout budget ledger has an unknown event",
            )
        expected = {
            "contract_sha256",
            "epoch_id",
            "event",
            "seq",
            "test_id",
        }
        if event_type == "cache_response":
            expected.add("receipt")
        test_id = event.get("test_id")
        contract_sha256 = event.get("contract_sha256")
        if (
            set(event) != expected
            or not isinstance(test_id, str)
            or not test_id
            or not isinstance(contract_sha256, str)
            or _SHA256.fullmatch(contract_sha256) is None
        ):
            raise AdaptiveHoldoutRefusal(
                "malformed_budget_ledger",
                "adaptive holdout budget ledger event fields are invalid",
            )
        if event_type == "record_query":
            if (
                test_id in query_contracts
                or test_id in cache
                or len(query_contracts) >= M
            ):
                raise AdaptiveHoldoutRefusal(
                    "malformed_budget_ledger",
                    "adaptive holdout query history is duplicated or over budget",
                )
            query_contracts[test_id] = contract_sha256
        elif event_type == "record_reveal":
            if (
                query_contracts.get(test_id) != contract_sha256
                or test_id in reveals
                or len(reveals) >= B
            ):
                raise AdaptiveHoldoutRefusal(
                    "malformed_budget_ledger",
                    "adaptive holdout reveal history is invalid or over budget",
                )
            reveals.add(test_id)
        else:
            if test_id in cache:
                raise AdaptiveHoldoutRefusal(
                    "malformed_budget_ledger",
                    "adaptive holdout response cache contains a duplicate test_id",
                )
            receipt = _receipt_from_record(event.get("receipt"), test_id)
            queried = query_contracts.get(test_id) == contract_sha256
            if receipt.status in {
                "consistent_with_reserve",
                "material_disagreement",
            } and not queried:
                raise AdaptiveHoldoutRefusal(
                    "malformed_budget_ledger",
                    "released adaptive holdout response has no charged query",
                )
            if receipt.status == "material_disagreement" and test_id not in reveals:
                raise AdaptiveHoldoutRefusal(
                    "malformed_budget_ledger",
                    "released disagreement has no charged reveal",
                )
            if receipt.status == "consistent_with_reserve" and test_id in reveals:
                raise AdaptiveHoldoutRefusal(
                    "malformed_budget_ledger",
                    "consistent response cannot charge reveal capacity",
                )
            cache[test_id] = _CachedResponse(contract_sha256, receipt)

    if events and not initialized:
        raise AdaptiveHoldoutRefusal(
            "malformed_budget_ledger",
            "adaptive holdout budget ledger is missing its initialization",
        )
    if set(query_contracts) - set(cache) or reveals - set(cache):
        raise AdaptiveHoldoutRefusal(
            "malformed_budget_ledger",
            "adaptive holdout budget ledger has an incomplete response transaction",
        )
    return _FoldedBudgetState(
        query_count=len(query_contracts),
        reveal_count=len(reveals),
        response_cache=cache,
    )


@dataclass(frozen=True)
class BudgetLedger:
    """Budget policy plus a folded view of an optional durable event ledger."""

    M: int
    B: int
    beta_v: float
    delta_v: float
    query_count: int = 0
    reveal_count: int = 0
    _response_cache: dict[str, _CachedResponse] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _threshold_noise: float | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _epoch_id: str | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _store_path: Path | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        _integer(self.M, "M", minimum=0)
        _integer(self.B, "B", minimum=0)
        _integer(self.query_count, "query_count", minimum=0)
        _integer(self.reveal_count, "reveal_count", minimum=0)
        object.__setattr__(self, "beta_v", _finite_number(self.beta_v, "beta_v"))
        object.__setattr__(
            self, "delta_v", _finite_number(self.delta_v, "delta_v")
        )
        if not 0 <= self.beta_v < 1:
            raise AdaptiveHoldoutRefusal(
                "invalid_privacy_parameter", "beta_v must satisfy 0 <= beta_v < 1"
            )
        if not 0 <= self.delta_v < 1:
            raise AdaptiveHoldoutRefusal(
                "invalid_privacy_parameter", "delta_v must satisfy 0 <= delta_v < 1"
            )
        if self.query_count > self.M or self.reveal_count > self.B:
            raise AdaptiveHoldoutRefusal(
                "invalid_budget_state", "initial counters cannot exceed M or B"
            )
        if self.reveal_count > self.query_count:
            raise AdaptiveHoldoutRefusal(
                "invalid_budget_state", "reveal_count cannot exceed query_count"
            )

    @property
    def remaining_queries(self) -> int:
        return max(0, self.M - self.query_count)

    @property
    def remaining_reveals(self) -> int:
        return max(0, self.B - self.reveal_count)

    @property
    def response_cache(self) -> Mapping[str, Receipt]:
        return MappingProxyType(
            {
                test_id: cached.receipt
                for test_id, cached in sorted(self._response_cache.items())
            }
        )

    @property
    def epoch_id(self) -> str | None:
        return self._epoch_id

    @property
    def store_path(self) -> Path | None:
        return self._store_path

    @property
    def is_durable(self) -> bool:
        return self._store_path is not None

    def is_exhausted(self) -> bool:
        return self.query_count >= self.M or self.reveal_count >= self.B

    def cached_response(
        self, contract: QueryContract
    ) -> Receipt | None:
        if self.is_durable:
            self._refresh_durable_state()
        cached = self._response_cache.get(contract.test_id)
        if cached is None:
            return None
        contract_sha256 = hashlib.sha256(contract.canonical_bytes()).hexdigest()
        if cached.contract_sha256 != contract_sha256:
            raise AdaptiveHoldoutRefusal(
                "test_id_collision",
                "test_id was already used for a different frozen query contract",
            )
        return cached.receipt

    def _refresh_durable_state(self) -> None:
        path = self._store_path
        epoch_id = self._epoch_id
        if path is None or epoch_id is None:
            raise AdaptiveHoldoutRefusal(
                "invalid_ledger", "durable ledger identity is missing"
            )
        try:
            with storage.artifact_lock(path):
                state = _fold_budget_events(
                    _read_budget_events(path),
                    epoch_id=epoch_id,
                    M=self.M,
                    B=self.B,
                    beta_v=self.beta_v,
                    delta_v=self.delta_v,
                )
            self._install_folded_state(state)
        except AdaptiveHoldoutRefusal:
            raise
        except (ArtifactWriteFailure, EngineInvariantError, OSError) as exc:
            raise AdaptiveHoldoutRefusal(
                "budget_ledger_unreadable",
                "adaptive holdout budget ledger could not be refreshed",
            ) from exc

    def cache_response(self, contract: QueryContract, receipt: Receipt) -> None:
        existing = self.cached_response(contract)
        if existing is not None:
            if existing.canonical_bytes() != receipt.canonical_bytes():
                raise AdaptiveHoldoutRefusal(
                    "non_idempotent_response",
                    "cached test_id cannot be replaced with a different receipt",
                )
            return
        contract_sha256 = hashlib.sha256(contract.canonical_bytes()).hexdigest()
        if self.is_durable:
            self._append_response_events(
                contract,
                receipt,
                revealed=False,
                charge_query=False,
            )
            return
        self._response_cache[contract.test_id] = _CachedResponse(
            contract_sha256=contract_sha256,
            receipt=receipt,
        )

    def record_query(
        self,
        contract: QueryContract,
        receipt: Receipt,
        *,
        revealed: bool,
    ) -> None:
        existing = self.cached_response(contract)
        if existing is not None:
            if existing.canonical_bytes() != receipt.canonical_bytes():
                raise AdaptiveHoldoutRefusal(
                    "non_idempotent_response",
                    "cached test_id cannot be replaced with a different receipt",
                )
            return
        if self.is_exhausted():
            raise AdaptiveHoldoutRefusal(
                "budget_exhausted", "adaptive holdout budget is exhausted"
            )
        if revealed and self.reveal_count >= self.B:
            raise AdaptiveHoldoutRefusal(
                "budget_exhausted", "material-disagreement budget is exhausted"
            )
        if self.is_durable:
            self._append_response_events(
                contract,
                receipt,
                revealed=revealed,
                charge_query=True,
            )
            return
        object.__setattr__(self, "query_count", self.query_count + 1)
        if revealed:
            object.__setattr__(self, "reveal_count", self.reveal_count + 1)
            object.__setattr__(self, "_threshold_noise", None)
        self.cache_response(contract, receipt)

    def _append_response_events(
        self,
        contract: QueryContract,
        receipt: Receipt,
        *,
        revealed: bool,
        charge_query: bool,
    ) -> None:
        path = self._store_path
        epoch_id = self._epoch_id
        if path is None or epoch_id is None:
            raise AdaptiveHoldoutRefusal(
                "invalid_ledger", "durable ledger identity is missing"
            )
        contract_sha256 = hashlib.sha256(contract.canonical_bytes()).hexdigest()
        try:
            with storage.artifact_lock(path):
                events = _read_budget_events(path)
                state = _fold_budget_events(
                    events,
                    epoch_id=epoch_id,
                    M=self.M,
                    B=self.B,
                    beta_v=self.beta_v,
                    delta_v=self.delta_v,
                )
                cached = state.response_cache.get(contract.test_id)
                if cached is not None:
                    if cached.contract_sha256 != contract_sha256:
                        raise AdaptiveHoldoutRefusal(
                            "test_id_collision",
                            "test_id was already used for a different frozen query contract",
                        )
                    if (
                        cached.receipt.canonical_bytes()
                        != receipt.canonical_bytes()
                    ):
                        raise AdaptiveHoldoutRefusal(
                            "non_idempotent_response",
                            "cached test_id cannot be replaced with a different receipt",
                        )
                    self._install_folded_state(state)
                    return
                if charge_query and state.query_count >= self.M:
                    raise AdaptiveHoldoutRefusal(
                        "budget_exhausted",
                        "adaptive holdout query budget is exhausted",
                    )
                if revealed and state.reveal_count >= self.B:
                    raise AdaptiveHoldoutRefusal(
                        "budget_exhausted",
                        "adaptive holdout material-disagreement budget is exhausted",
                    )

                appended: list[dict[str, Any]] = []
                next_seq = len(events) + 1
                if not events:
                    appended.append(
                        {
                            "B": self.B,
                            "M": self.M,
                            "beta_v": self.beta_v,
                            "delta_v": self.delta_v,
                            "epoch_id": epoch_id,
                            "event": "initialize",
                            "schema_version": _BUDGET_LEDGER_SCHEMA_VERSION,
                            "seq": next_seq,
                        }
                    )
                    next_seq += 1
                base = {
                    "contract_sha256": contract_sha256,
                    "epoch_id": epoch_id,
                    "test_id": contract.test_id,
                }
                if charge_query:
                    appended.append(
                        {**base, "event": "record_query", "seq": next_seq}
                    )
                    next_seq += 1
                if revealed:
                    appended.append(
                        {**base, "event": "record_reveal", "seq": next_seq}
                    )
                    next_seq += 1
                appended.append(
                    {
                        **base,
                        "event": "cache_response",
                        "receipt": receipt.to_dict(),
                        "seq": next_seq,
                    }
                )
                prospective = _fold_budget_events(
                    [*events, *appended],
                    epoch_id=epoch_id,
                    M=self.M,
                    B=self.B,
                    beta_v=self.beta_v,
                    delta_v=self.delta_v,
                )
                storage.locked_append(
                    path,
                    rows=appended,
                    require_clean_jsonl_tail=True,
                )
                self._install_folded_state(prospective)
                if revealed:
                    object.__setattr__(self, "_threshold_noise", None)
        except AdaptiveHoldoutRefusal:
            raise
        except (ArtifactWriteFailure, EngineInvariantError, OSError) as exc:
            raise AdaptiveHoldoutRefusal(
                "budget_ledger_unreadable",
                "adaptive holdout budget ledger could not be read or appended",
            ) from exc

    def _install_folded_state(self, state: _FoldedBudgetState) -> None:
        # The durable source of truth is always the folded append log. These
        # assignments only refresh this process-local projection after append.
        if (
            state.query_count < self.query_count
            or state.reveal_count < self.reveal_count
        ):
            raise AdaptiveHoldoutRefusal(
                "non_monotone_budget_ledger",
                "adaptive holdout budget counters cannot decrease",
            )
        object.__setattr__(self, "query_count", state.query_count)
        object.__setattr__(self, "reveal_count", state.reveal_count)
        object.__setattr__(self, "_response_cache", dict(state.response_cache))

    def current_threshold_noise(self, noise: "NoiseSource") -> float:
        if self._threshold_noise is None:
            object.__setattr__(
                self,
                "_threshold_noise",
                noise.laplace(
                    2.0 * noise.sigma,
                    test_id="__threshold__",
                    purpose=(
                        f"{_THRESHOLD_NOISE_PURPOSE}:"
                        f"{self.reveal_count}"
                    ),
                ),
            )
        return self._threshold_noise

    def to_dict(self) -> dict[str, Any]:
        value = {
            "B": self.B,
            "M": self.M,
            "beta_v": self.beta_v,
            "delta_v": self.delta_v,
            "query_count": self.query_count,
            "remaining_queries": self.remaining_queries,
            "remaining_reveals": self.remaining_reveals,
            "response_cache": {
                test_id: cached.receipt.to_dict()
                for test_id, cached in sorted(self._response_cache.items())
            },
            "reveal_count": self.reveal_count,
        }
        if self._epoch_id is not None:
            value["epoch_id"] = self._epoch_id
        return value

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.to_dict())


def load_budget_ledger(epoch_id: str) -> BudgetLedger:
    """Load and strictly fold one vintage's append-only budget event log."""

    path = _budget_ledger_path(epoch_id)
    M, B, beta_v, delta_v = _declared_budget_policy(epoch_id)
    try:
        with storage.artifact_lock(path):
            events = _read_budget_events(path)
            state = _fold_budget_events(
                events,
                epoch_id=epoch_id,
                M=M,
                B=B,
                beta_v=beta_v,
                delta_v=delta_v,
            )
    except AdaptiveHoldoutRefusal:
        raise
    except (ArtifactWriteFailure, EngineInvariantError, OSError) as exc:
        raise AdaptiveHoldoutRefusal(
            "budget_ledger_unreadable",
            "adaptive holdout budget ledger could not be loaded",
        ) from exc
    ledger = BudgetLedger(
        M=M,
        B=B,
        beta_v=beta_v,
        delta_v=delta_v,
        query_count=state.query_count,
        reveal_count=state.reveal_count,
    )
    object.__setattr__(ledger, "_epoch_id", epoch_id)
    object.__setattr__(ledger, "_store_path", path)
    object.__setattr__(ledger, "_response_cache", dict(state.response_cache))
    return ledger


class NoiseSource(Protocol):
    """Minimal seam shared by simulation and trusted noise sources."""

    sigma: float

    def laplace(
        self,
        scale: float,
        *,
        test_id: str,
        purpose: str,
        draw_index: int = 0,
    ) -> float:
        """Draw zero-centered Laplace noise at the requested absolute scale."""


@dataclass(frozen=True)
class SeededLaplaceNoise:
    """Reproducible simulator-only Laplace source with an explicit base sigma."""

    seed: int | str | bytes
    sigma: float
    draw_count: int = field(default=0, init=False)
    _rng: random.Random = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        sigma = _finite_number(self.sigma, "sigma")
        if sigma <= 0:
            raise AdaptiveHoldoutRefusal(
                "invalid_noise", "sigma must be > 0"
            )
        object.__setattr__(self, "sigma", sigma)
        if not isinstance(self.seed, (int, str, bytes)) or isinstance(
            self.seed, bool
        ):
            raise AdaptiveHoldoutRefusal(
                "invalid_noise", "seed must be an int, str, or bytes"
            )
        seed_bytes = (
            self.seed
            if isinstance(self.seed, bytes)
            else str(self.seed).encode("utf-8")
        )
        deterministic_seed = int.from_bytes(
            hashlib.sha256(seed_bytes).digest(), "big"
        )
        object.__setattr__(self, "_rng", random.Random(deterministic_seed))

    def laplace(
        self,
        scale: float,
        *,
        test_id: str,
        purpose: str,
        draw_index: int = 0,
    ) -> float:
        scale = _finite_number(scale, "noise scale")
        if scale <= 0:
            raise AdaptiveHoldoutRefusal(
                "invalid_noise", "noise scale must be > 0"
            )
        if not isinstance(test_id, str) or not isinstance(purpose, str):
            raise AdaptiveHoldoutRefusal(
                "invalid_noise", "noise domain labels must be strings"
            )
        _integer(draw_index, "draw_index", minimum=0)
        uniform = self._rng.random() - 0.5
        sign = 1.0 if uniform >= 0 else -1.0
        draw = -scale * sign * math.log1p(-2.0 * abs(uniform))
        object.__setattr__(self, "draw_count", self.draw_count + 1)
        return draw


def _length_prefixed(value: bytes) -> bytes:
    if len(value) > 0xFFFFFFFF:
        raise AdaptiveHoldoutRefusal(
            "invalid_noise", "noise domain label is too long"
        )
    return len(value).to_bytes(4, "big") + value


def _hmac_expand(secret: bytes, context: bytes, length: int) -> bytes:
    """Domain-fixed HMAC expansion, including deterministic multi-block output."""

    if (
        not isinstance(length, int)
        or isinstance(length, bool)
        or length <= 0
        or length > 0xFFFFFFFF
    ):
        raise AdaptiveHoldoutRefusal(
            "invalid_noise", "HMAC expansion length is invalid"
        )
    blocks = []
    block_count = (
        length + _HMAC_SHA256_BYTES - 1
    ) // _HMAC_SHA256_BYTES
    for block_index in range(block_count):
        blocks.append(
            hmac.new(
                secret,
                _HMAC_NOISE_DOMAIN
                + b"\x00expand\x00"
                + block_index.to_bytes(4, "big")
                + context,
                hashlib.sha256,
            ).digest()
        )
    return b"".join(blocks)[:length]


@dataclass(frozen=True)
class HmacLaplaceNoise:
    """Trusted deterministic-but-secret per-vintage Laplace noise source.

    The key is deliberately absent from ``repr`` and comparisons.  Distinct
    length-prefixed purpose, test, draw, and vintage fields form independent
    HMAC domains.  A disclosed or suspected key retires the vintage; it must
    never be replaced under the same ``epoch_id``.
    """

    secret: bytes = field(repr=False, compare=False)
    epoch_id: str
    sigma: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.secret, bytes)
            or len(self.secret) != _VINTAGE_SECRET_BYTES
        ):
            raise AdaptiveHoldoutRefusal(
                "malformed_vintage_secret",
                "HMAC Laplace noise requires one 32-byte vintage secret",
            )
        object.__setattr__(self, "epoch_id", _validated_epoch_id(self.epoch_id))
        sigma = _finite_number(self.sigma, "sigma")
        if sigma <= 0:
            raise AdaptiveHoldoutRefusal(
                "invalid_noise", "sigma must be > 0"
            )
        object.__setattr__(self, "sigma", sigma)

    @classmethod
    def from_vintage(cls, epoch_id: str, *, sigma: float) -> "HmacLaplaceNoise":
        """Load an already-bootstrapped vintage key without minting fallback."""

        return cls(
            secret=load_vintage_secret(epoch_id),
            epoch_id=epoch_id,
            sigma=sigma,
        )

    @classmethod
    def bootstrap_vintage(
        cls, epoch_id: str, *, sigma: float
    ) -> "HmacLaplaceNoise":
        """Load or mint the key before the vintage's first query."""

        return cls(
            secret=load_or_mint_vintage_secret(epoch_id),
            epoch_id=epoch_id,
            sigma=sigma,
        )

    def laplace(
        self,
        scale: float,
        *,
        test_id: str,
        purpose: str,
        draw_index: int = 0,
    ) -> float:
        scale = _finite_number(scale, "noise scale")
        if scale <= 0:
            raise AdaptiveHoldoutRefusal(
                "invalid_noise", "noise scale must be > 0"
            )
        if (
            not isinstance(test_id, str)
            or not test_id
            or not isinstance(purpose, str)
            or not purpose
        ):
            raise AdaptiveHoldoutRefusal(
                "invalid_noise",
                "noise test_id and purpose must be non-empty strings",
            )
        draw_index = _integer(draw_index, "draw_index", minimum=0)
        context = b"".join(
            (
                b"\x00vintage\x00",
                _length_prefixed(self.epoch_id.encode("ascii")),
                b"\x00purpose\x00",
                _length_prefixed(purpose.encode("utf-8")),
                b"\x00test\x00",
                _length_prefixed(test_id.encode("utf-8")),
                b"\x00draw\x00",
                draw_index.to_bytes(8, "big"),
            )
        )
        # A binary64 uniform needs 53 random bits.  Centering each possible
        # 53-bit word inside its bin guarantees a value strictly in (0, 1).
        word = int.from_bytes(_hmac_expand(self.secret, context, 8), "big")
        mantissa = word >> 11
        uniform = (mantissa + 0.5) / (1 << 53)
        if uniform < 0.5:
            return scale * math.log(2.0 * uniform)
        return -scale * math.log(2.0 * (1.0 - uniform))


def _noise_sigma(noise: NoiseSource) -> float:
    try:
        sigma = noise.sigma
    except AttributeError as exc:
        raise AdaptiveHoldoutRefusal(
            "invalid_noise", "noise source must declare a positive sigma"
        ) from exc
    sigma = _finite_number(sigma, "noise.sigma")
    if sigma <= 0 or not callable(getattr(noise, "laplace", None)):
        raise AdaptiveHoldoutRefusal(
            "invalid_noise",
            "noise source must declare sigma > 0 and a laplace method",
        )
    return sigma


def _read_q_h(q_H: ReserveStatistic) -> float:
    try:
        value = q_H() if callable(q_H) else q_H
    except AdaptiveHoldoutRefusal:
        raise
    except Exception as exc:
        raise AdaptiveHoldoutRefusal(
            "reserve_evaluation_failed",
            f"reserve statistic evaluator refused: {type(exc).__name__}: {exc}",
        ) from exc
    return _finite_number(value, "q_H")


# A revealed diagnostic must never carry the raw reserve statistic at full precision.
# The reveal noise + coarsening protect it, but a degenerate frozen declaration (tolerance
# ~0 AND a vanishing noise scale) would collapse the coarsening step to ~0, leaving the
# released value equal to the raw q_H. So the coarsening step (max(T, 4*sigma)) must clear a
# positive floor (fail closed, §2/§5) -- a floor only a physically-absurd reserve size could
# legitimately fall below -- and the released value is additionally capped to a few
# significant figures as defense in depth.
_MIN_COARSE_STEP = 1e-6
_DIAGNOSTIC_SIG_FIGS = 4


def _coarse_round(value: float, step: float) -> float:
    magnitude = math.floor(abs(value) / step + 0.5) * step
    rounded = math.copysign(magnitude, value)
    if rounded == 0:
        return 0.0
    # Cap released precision structurally: even if the step were tiny, the diagnostic can
    # never expose the raw q_H beyond a few significant figures.
    return float(f"{rounded:.{_DIAGNOSTIC_SIG_FIGS}g}")


def independent_unit_values(
    reserve_values: Sequence[float],
    independence_contract: IndependenceContract,
    *,
    cluster_ids: Sequence[Any] | None = None,
) -> tuple[float, ...]:
    """Validate and reduce reserve observations to exactly N privacy units."""

    if not isinstance(independence_contract, IndependenceContract):
        raise AdaptiveHoldoutRefusal(
            "invalid_independence_contract",
            "reserve reduction requires a validated independence contract",
        )
    values = tuple(
        _finite_number(value, f"reserve_values[{position}]")
        for position, value in enumerate(reserve_values)
    )
    expected_N = independence_contract.independent_unit_count
    if independence_contract.independence_class == "synthetic_iid":
        if cluster_ids is not None:
            raise AdaptiveHoldoutRefusal(
                "ambiguous_privacy_units",
                "synthetic_iid cannot also declare reserve cluster identifiers",
            )
        if len(values) != expected_N:
            raise AdaptiveHoldoutRefusal(
                "independent_unit_count_mismatch",
                "synthetic reserve observations do not match declared iid N",
            )
        return values

    if cluster_ids is None:
        raise AdaptiveHoldoutRefusal(
            "missing_cluster_ids",
            "independent_clusters requires one reserve cluster id per observation",
        )
    try:
        identifiers = tuple(cluster_ids)
    except TypeError as exc:
        raise AdaptiveHoldoutRefusal(
            "invalid_cluster_ids",
            "reserve cluster identifiers must be a finite sequence",
        ) from exc
    if len(identifiers) != len(values):
        raise AdaptiveHoldoutRefusal(
            "cluster_alignment_mismatch",
            "reserve cluster identifiers do not align with finite observations",
        )
    grouped: dict[str, list[float]] = {}
    for position, (identifier, value) in enumerate(zip(identifiers, values)):
        if isinstance(identifier, bool) or not isinstance(identifier, (str, int)):
            raise AdaptiveHoldoutRefusal(
                "invalid_cluster_ids",
                f"reserve cluster id {position} must be a non-empty string or integer",
            )
        normalized = str(identifier).strip()
        if not normalized or len(normalized) > 256:
            raise AdaptiveHoldoutRefusal(
                "invalid_cluster_ids",
                f"reserve cluster id {position} is empty or too long",
            )
        grouped.setdefault(normalized, []).append(value)
    if len(grouped) != expected_N:
        raise AdaptiveHoldoutRefusal(
            "independent_unit_count_mismatch",
            "distinct reserve clusters do not match declared independent-cluster N",
        )
    return tuple(
        math.fsum(cluster_values) / len(cluster_values)
        for cluster_values in grouped.values()
    )


def postprocess_released_transcript(
    one_shot_evaluation: Mapping[str, Any],
    contract: QueryContract,
    receipt: Receipt,
    *,
    noise_sigma: float,
    beta_v: float,
) -> dict[str, Any]:
    """Layer Thresholdout on shipped gates using only its released transcript.

    The one-shot status is consulted only as the aggregate result of the
    existing DSR/PSR, denominator, and direction gates. Thresholdout can retain
    a failure or add a stricter bar; it can never turn a non-confirmed one-shot
    result into ``confirmed``.
    """

    if not isinstance(one_shot_evaluation, Mapping):
        raise AdaptiveHoldoutRefusal(
            "invalid_one_shot_result",
            "verdict post-processing requires the existing gate result",
        )
    if not isinstance(contract, QueryContract) or not isinstance(receipt, Receipt):
        raise AdaptiveHoldoutRefusal(
            "invalid_released_transcript",
            "verdict post-processing requires a validated contract and receipt",
        )
    sigma = _finite_number(noise_sigma, "noise_sigma")
    beta = _finite_number(beta_v, "beta_v")
    if sigma <= 0 or not 0 < beta < 1:
        raise AdaptiveHoldoutRefusal(
            "invalid_privacy_parameter",
            "verdict post-processing requires sigma > 0 and 0 < beta_v < 1",
        )

    result = dict(one_shot_evaluation)
    existing_status = str(result.get("status", "cannot_confirm"))
    released = receipt.to_dict()
    adjudication: dict[str, Any] = {
        "mode": "verdict_bearing",
        "existing_gate_status": existing_status,
        "released_receipt": released,
        "independence_class": contract.independence_class,
        "independent_unit": contract.independent_unit,
        "independent_N": contract.independent_unit_count,
    }
    # Existing gates are a necessary condition. Do not even inspect the
    # transcript numerically when one of them has already failed.
    if existing_status != "confirmed":
        adjudication["status"] = existing_status
        adjudication["reason"] = "existing_confirmation_gate_not_cleared"
        result["adaptive_holdout"] = adjudication
        return result

    if receipt.status == "underpowered":
        result["status"] = "underpowered"
        adjudication.update(
            status="underpowered", reason="frozen_thresholdout_margin_underpowered"
        )
        result["adaptive_holdout"] = adjudication
        return result
    if receipt.status == "budget_exhausted":
        result["status"] = "refused"
        adjudication.update(
            status="refused", reason="adaptive_holdout_budget_exhausted"
        )
        result["adaptive_holdout"] = adjudication
        return result

    decision_threshold = max(0.0, contract.theta_star)
    if receipt.status == "consistent_with_reserve":
        # With probability at least 1-beta_v, the two Laplace comparison terms
        # are bounded by this public envelope. q_ref/T are discovery-side
        # releases; no reserve-derived number is introduced on agreement.
        comparison_noise_bound = 6.0 * sigma * math.log(4.0 / beta)
        center = WINNERS_CURSE_HAIRCUT * float(receipt.q_ref)
        lower = center - float(receipt.T) - comparison_noise_bound
        upper = center
        interval_source = "released_reference_and_public_noise_policy"
    else:
        # A reveal publishes only a noised, coarse diagnostic. Its interval
        # covers both Laplace release noise and at most half a rounding step.
        coarse_step = max(contract.T, 4.0 * sigma)
        release_noise_bound = sigma * math.log(2.0 / beta)
        center = float(receipt.noisy_q_h_diagnostic)
        radius = coarse_step / 2.0 + release_noise_bound
        lower = center - radius
        upper = center + radius
        interval_source = "released_noisy_coarse_diagnostic"

    lower = float(lower)
    upper = float(upper)
    adjudication.update(
        {
            "released_interval": {
                "lower": lower,
                "upper": upper,
                "source": interval_source,
            },
            "decision_threshold": decision_threshold,
        }
    )
    if lower > decision_threshold:
        status = "confirmed"
        reason = "released_lower_endpoint_clears_frozen_threshold"
    elif upper < 0:
        status = "refuted_on_reserve"
        reason = "released_upper_endpoint_has_wrong_sign"
    elif lower <= decision_threshold <= upper:
        status = "inconclusive"
        reason = "released_interval_overlaps_frozen_threshold"
    else:
        status = "failed_on_reserve"
        reason = "released_interval_does_not_clear_frozen_threshold"
    result["status"] = status
    adjudication.update(status=status, reason=reason)
    result["adaptive_holdout"] = adjudication
    return result


def thresholdout_query(
    contract: QueryContract,
    q_H: ReserveStatistic,
    ledger: BudgetLedger,
    *,
    noise: NoiseSource,
) -> Receipt:
    """Run one simulated one-sided confirm-or-reveal query.

    Ordering is security-relevant: retries, the discovery-only margin check, and
    the public budget check all precede evaluation of ``q_H`` and noise access.
    """

    if not isinstance(contract, QueryContract):
        raise AdaptiveHoldoutRefusal(
            "invalid_contract", "contract must be a validated QueryContract"
        )
    if not isinstance(ledger, BudgetLedger):
        raise AdaptiveHoldoutRefusal(
            "invalid_ledger", "ledger must be a validated BudgetLedger"
        )

    cached = ledger.cached_response(contract)
    if cached is not None:
        return cached

    if not contract.has_confirmation_margin:
        receipt = Receipt(test_id=contract.test_id, status="underpowered")
        ledger.cache_response(contract, receipt)
        return receipt

    if ledger.is_exhausted():
        receipt = Receipt(test_id=contract.test_id, status="budget_exhausted")
        ledger.cache_response(contract, receipt)
        return receipt

    # Fail CLOSED on a degenerate privacy declaration, BEFORE any reserve read: if the reveal
    # coarsening step (max(T, 4*sigma)) is ~0, the released diagnostic would equal the raw
    # reserve statistic. These are dev-frozen declarations, so a degenerate one is a config
    # error, not a runtime condition -> refuse before reading q_H.
    sigma = _noise_sigma(noise)
    if max(contract.T, 4.0 * sigma) < _MIN_COARSE_STEP:
        raise AdaptiveHoldoutRefusal(
            "degenerate_privacy_contract",
            "the reveal coarsening step (max tolerance, 4*noise scale) is below the "
            f"{_MIN_COARSE_STEP:g} floor; such a vanishing tolerance/noise cannot hide "
            "the raw reserve statistic",
        )

    q_h = _read_q_h(q_H)
    threshold_noise = ledger.current_threshold_noise(noise)
    eta = noise.laplace(
        4.0 * sigma,
        test_id=contract.test_id,
        purpose=_QUERY_NOISE_PURPOSE,
    )
    material_disagreement = (
        contract.haircut_q_ref - q_h > contract.T + threshold_noise + eta
    )

    if material_disagreement:
        diagnostic_noise = noise.laplace(
            sigma,
            test_id=contract.test_id,
            purpose=_REVEAL_NOISE_PURPOSE,
        )
        coarse_step = max(contract.T, 4.0 * sigma)
        diagnostic = _coarse_round(q_h + diagnostic_noise, coarse_step)
        receipt = Receipt(
            test_id=contract.test_id,
            status="material_disagreement",
            noisy_q_h_diagnostic=diagnostic,
        )
        ledger.record_query(contract, receipt, revealed=True)
        return receipt

    receipt = Receipt(
        test_id=contract.test_id,
        status="consistent_with_reserve",
        q_ref=contract.q_ref,
        T=contract.T,
    )
    ledger.record_query(contract, receipt, revealed=False)
    return receipt


@dataclass(frozen=True)
class ReconstructionSimulation:
    """Measured leakage from the same synthetic linear attack in two regimes."""

    n: int
    m: int
    B: int
    naive_reconstruction_rmse: float
    thresholdout_reconstruction_rmse: float
    naive_numeric_releases: int
    thresholdout_numeric_releases: int
    thresholdout_queries_processed: int
    thresholdout_reveals: int
    thresholdout_budget_exhausted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "B": self.B,
            "m": self.m,
            "n": self.n,
            "naive_numeric_releases": self.naive_numeric_releases,
            "naive_reconstruction_rmse": self.naive_reconstruction_rmse,
            "thresholdout_budget_exhausted": self.thresholdout_budget_exhausted,
            "thresholdout_numeric_releases": self.thresholdout_numeric_releases,
            "thresholdout_queries_processed": self.thresholdout_queries_processed,
            "thresholdout_reconstruction_rmse": (
                self.thresholdout_reconstruction_rmse
            ),
            "thresholdout_reveals": self.thresholdout_reveals,
        }


def _sylvester_hadamard(order: int) -> np.ndarray:
    if isinstance(order, bool) or order < 1 or order & (order - 1):
        raise AdaptiveHoldoutRefusal(
            "invalid_simulation",
            "simulation n must be a positive power of two",
        )
    matrix = np.array([[1.0]])
    while matrix.shape[0] < order:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix


def simulate_reconstruction_attack(
    *,
    n: int = 64,
    m: int | None = None,
    B: int = 6,
    seed: int = 20260728,
    sigma: float = 0.01,
    tolerance: float = 0.04,
) -> ReconstructionSimulation:
    """Attack a naive exact-release holdout and this Thresholdout side by side.

    The analyst submits orthogonal, maximally correlated linear probes.  Exact
    answers expose all Hadamard coefficients and reconstruct the synthetic
    holdout in ``n`` queries.  Thresholdout substitutes discovery coefficients
    on agreements, releases only noisy/coarse coefficients on disagreements,
    and locks after ``B`` reveals.
    """

    n = _integer(n, "n", minimum=1)
    B = _integer(B, "B", minimum=1)
    m = n if m is None else _integer(m, "m", minimum=1)
    if m > n:
        raise AdaptiveHoldoutRefusal(
            "invalid_simulation", "m cannot exceed n orthogonal probes"
        )
    hadamard = _sylvester_hadamard(n)
    rng = np.random.default_rng(seed)
    reserve = rng.choice(np.array([-1.0, 1.0]), size=n)
    discovery = rng.choice(np.array([-1.0, 1.0]), size=n)

    reserve_coefficients = hadamard[:m] @ reserve / n
    discovery_coefficients = hadamard[:m] @ discovery / n

    naive_estimates = np.zeros(n)
    naive_estimates[:m] = reserve_coefficients
    naive_reconstruction = hadamard.T @ naive_estimates

    ledger = BudgetLedger(M=m, B=B, beta_v=0.005, delta_v=0.000001)
    noise = SeededLaplaceNoise(seed=f"attack-{seed}", sigma=sigma)
    thresholdout_estimates = np.zeros(n)
    thresholdout_estimates[:m] = discovery_coefficients
    numeric_releases = 0
    exhausted = False

    for probe_number in range(m):
        contract = QueryContract(
            test_id=f"probe-{probe_number:05d}",
            statistic_kind="return_sharpe_equiv",
            q_ref=float(discovery_coefficients[probe_number]),
            direction=1,
            theta_star=-2.0,
            T=tolerance,
            margin=0.0,
            s_ref=1.0,
            block_length=1,
            gap=0,
        )
        receipt = thresholdout_query(
            contract,
            lambda position=probe_number: float(
                reserve_coefficients[position]
            ),
            ledger,
            noise=noise,
        )
        if receipt.status == "material_disagreement":
            thresholdout_estimates[probe_number] = float(
                receipt.noisy_q_h_diagnostic
            )
            numeric_releases += 1
        elif receipt.status == "budget_exhausted":
            exhausted = True

    thresholdout_reconstruction = hadamard.T @ thresholdout_estimates
    naive_rmse = float(np.sqrt(np.mean((naive_reconstruction - reserve) ** 2)))
    thresholdout_rmse = float(
        np.sqrt(np.mean((thresholdout_reconstruction - reserve) ** 2))
    )
    return ReconstructionSimulation(
        n=n,
        m=m,
        B=B,
        naive_reconstruction_rmse=naive_rmse,
        thresholdout_reconstruction_rmse=thresholdout_rmse,
        naive_numeric_releases=m,
        thresholdout_numeric_releases=numeric_releases,
        thresholdout_queries_processed=ledger.query_count,
        thresholdout_reveals=ledger.reveal_count,
        thresholdout_budget_exhausted=exhausted or ledger.is_exhausted(),
    )

"""Diagnostic trace snapshots and equality tooling for the typed P8 engine."""
from __future__ import annotations

import math
from collections.abc import (
    Mapping,
    MutableSequence as MutableSequenceABC,
    Set as SetABC,
)
from dataclasses import dataclass
from typing import Any, Literal, MutableSequence, Optional, Tuple

import numpy as np

from ..brain import Decision


RuleStatus = Literal[
    "applied",
    "not_applicable",
    "phase_ineligible",
    "blocked_by_precedence",
]


def freeze_trace_value(value: Any) -> Any:
    """Recursively copy mutable containers into immutable trace snapshots.

    Mapping iteration order is retained because some P8 output structures are
    intentionally ordered for human-readable reports.  The trace is diagnostic
    only and is never included in a scientific decision artifact.
    """
    if isinstance(value, np.ndarray):
        return (
            "__ndarray__",
            value.dtype.str,
            tuple(int(n) for n in value.shape),
            tuple(freeze_trace_value(v) for v in value.reshape(-1).tolist()),
        )
    if isinstance(value, np.generic):
        return ("__numpy_scalar__", value.dtype.str, freeze_trace_value(value.item()))
    if isinstance(value, Mapping):
        return tuple((freeze_trace_value(k), freeze_trace_value(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(freeze_trace_value(v) for v in value)
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, SetABC):
        return tuple(sorted((freeze_trace_value(v) for v in value), key=repr))
    if isinstance(value, MutableSequenceABC):
        return tuple(freeze_trace_value(v) for v in value)
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return value
    # Trace details are deliberately limited to data values.  Retaining an arbitrary
    # object reference would let later mutation rewrite a supposedly frozen event.
    raise TypeError(
        f"unsupported mutable or non-data P8 trace value: {type(value).__name__}"
    )


@dataclass(frozen=True)
class VerdictState:
    """Immutable subset of legacy state that can affect the final Decision."""

    verdict: Optional[str]
    kill_reason: Optional[str]
    reasons: Tuple[str, ...]
    ambiguous_three_fold: bool = False
    reached_research_supported: bool = False
    resolution: Any = None
    post_sample_missing: bool = False
    rationale_suffixes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class RuleResult:
    """One ordered, append-only observation of a legacy decision block."""

    rule_id: str
    phase: str
    status: RuleStatus
    before: VerdictState
    after: VerdictState
    details: Any = ()


RuleTrace = MutableSequence[RuleResult]


def append_rule_result(
    trace: Optional[RuleTrace],
    *,
    rule_id: str,
    phase: str,
    status: RuleStatus,
    before: VerdictState,
    after: VerdictState,
    details: Any = (),
) -> None:
    """Append one event without clearing, replacing, or otherwise mutating a sink."""
    if trace is not None:
        trace.append(RuleResult(
            rule_id, phase, status, before, after, freeze_trace_value(details),
        ))


def append_first_match_phase(
    trace: Optional[RuleTrace],
    *,
    phase: str,
    ordered_rule_ids: Tuple[str, ...],
    matched_rule_id: Optional[str],
    eligible: bool,
    before: VerdictState,
    after: VerdictState,
) -> None:
    """Record all rules in a first-match ladder, including rules not evaluated."""
    blocked = False
    for rule_id in ordered_rule_ids:
        if not eligible:
            status: RuleStatus = "phase_ineligible"
            event_before = before
            event_after = before
        elif blocked:
            status = "blocked_by_precedence"
            event_before = after
            event_after = after
        elif rule_id == matched_rule_id:
            status = "applied"
            event_before = before
            event_after = after
            blocked = True
        else:
            status = "not_applicable"
            event_before = before
            event_after = before
        append_rule_result(
            trace,
            rule_id=rule_id,
            phase=phase,
            status=status,
            before=event_before,
            after=event_after,
        )


class RuleTraceMismatch(AssertionError):
    """Raised by the test-only parity helper at the first reordered event."""


def _canonical_equal_value(value: Any) -> Any:
    """Build a type-exact equality form safe for NaN and signed zero."""
    if value is None:
        return ("none",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        if math.isnan(value):
            return ("float", "nan")
        if math.isinf(value):
            return ("float", "+inf" if value > 0 else "-inf")
        return ("float", value.hex())
    if isinstance(value, complex):
        return (
            "complex",
            _canonical_equal_value(float(value.real)),
            _canonical_equal_value(float(value.imag)),
        )
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, bytes):
        return ("bytes", value.hex())
    if isinstance(value, bytearray):
        return ("bytearray", bytes(value).hex())
    if isinstance(value, memoryview):
        try:
            return (
                "memoryview",
                value.format,
                value.itemsize,
                value.ndim,
                tuple(value.shape),
                tuple(value.strides),
                value.readonly,
                bytes(value).hex(),
            )
        except ValueError:
            return ("memoryview", "released")
    if isinstance(value, np.ndarray):
        return (
            "ndarray", value.dtype.str, tuple(value.shape),
            tuple(_canonical_equal_value(item) for item in value.reshape(-1).tolist()),
        )
    if isinstance(value, np.generic):
        return ("numpy_scalar", value.dtype.str, _canonical_equal_value(value.item()))
    if isinstance(value, Mapping):
        return (
            type(value).__name__,
            tuple(
                (_canonical_equal_value(key), _canonical_equal_value(item))
                for key, item in value.items()
            ),
        )
    if isinstance(value, list):
        return ("list", tuple(_canonical_equal_value(item) for item in value))
    if isinstance(value, (set, frozenset)):
        items = sorted(
            (_canonical_equal_value(item) for item in value), key=repr,
        )
        return (type(value).__name__, tuple(items))
    if isinstance(value, tuple):
        return ("tuple", tuple(_canonical_equal_value(v) for v in value))
    if isinstance(value, VerdictState):
        return (
            "VerdictState",
            _canonical_equal_value(value.verdict),
            _canonical_equal_value(value.kill_reason),
            _canonical_equal_value(value.reasons),
            _canonical_equal_value(value.ambiguous_three_fold),
            _canonical_equal_value(value.reached_research_supported),
            _canonical_equal_value(value.resolution),
            _canonical_equal_value(value.post_sample_missing),
            _canonical_equal_value(value.rationale_suffixes),
        )
    if isinstance(value, RuleResult):
        return (
            "RuleResult",
            _canonical_equal_value(value.rule_id),
            _canonical_equal_value(value.phase),
            _canonical_equal_value(value.status),
            _canonical_equal_value(value.before),
            _canonical_equal_value(value.after),
            _canonical_equal_value(value.details),
        )
    if isinstance(value, Decision):
        return (
            "Decision",
            _canonical_equal_value(value.decision_id),
            _canonical_equal_value(value.claim_id),
            _canonical_equal_value(value.verdict),
            _canonical_equal_value(value.kill_reason),
            _canonical_equal_value(value.rationale),
            _canonical_equal_value(value.metrics),
            _canonical_equal_value(value.revisit_at),
            _canonical_equal_value(value.verified_by_human),
        )
    # Unknown values are intentionally retained by identity throughout the
    # typed shadow. The full-result oracle can compare such a value only when
    # both engines observed the same source object; dedicated alias tests cover
    # the separate per-engine source/local contracts.
    return (
        "opaque_identity",
        type(value).__module__,
        type(value).__qualname__,
        id(value),
    )


def _first_difference(left: Any, right: Any, path: str) -> str:
    if type(left) is not type(right):
        return f"{path}: {type(left).__name__} != {type(right).__name__}"
    if isinstance(left, tuple):
        if len(left) != len(right):
            return f"{path}.length: {len(left)} != {len(right)}"
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            if left_item != right_item:
                return _first_difference(left_item, right_item, f"{path}[{index}]")
        return path
    return f"{path}: {left!r} != {right!r}"


def assert_rule_trace_equal(expected, actual) -> None:
    """Require canonical event equality and report the first differing path."""
    expected_tuple = tuple(expected)
    actual_tuple = tuple(actual)
    for index, (left, right) in enumerate(zip(expected_tuple, actual_tuple)):
        left_canonical = _canonical_equal_value(left)
        right_canonical = _canonical_equal_value(right)
        if left_canonical != right_canonical:
            detail = _first_difference(
                left_canonical, right_canonical, f"event[{index}]",
            )
            raise RuleTraceMismatch(
                f"P8 trace mismatch at event {index}: "
                f"expected {left.rule_id!r}, got {right.rule_id!r}; {detail}"
            )
    if len(expected_tuple) != len(actual_tuple):
        raise RuleTraceMismatch(
            f"P8 trace length mismatch: expected {len(expected_tuple)}, "
            f"got {len(actual_tuple)}"
        )


def assert_typed_full_matches_legacy(
    typed_decision: Decision,
    typed_trace: Tuple[RuleResult, ...],
    legacy_decision: Decision,
    legacy_trace: Any,
) -> None:
    """Test-only full-result and full-trace equality oracle."""
    assert_rule_trace_equal(tuple(legacy_trace), typed_trace)
    if _canonical_equal_value(typed_decision) != _canonical_equal_value(legacy_decision):
        raise RuleTraceMismatch(
            f"typed Decision differs from legacy:\nlegacy={legacy_decision!r}"
            f"\ntyped={typed_decision!r}"
        )

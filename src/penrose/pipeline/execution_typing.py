"""Versioned contracts and pure engine derivation for typed execution reports."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from .execution_cost import ResolvedCost


StrategyShape = Literal["bar_close_vector", "bar_close_matrix", "fill_ledger"]
TimingConvention = Literal["payoff_end_indexed", "decision_indexed"]
PayoffTransform = Literal["arith_return", "log_return", "diff", "level_passthrough"]
AdjustmentOperation = Literal["subtract"]

_STRATEGY_SHAPES = frozenset({"bar_close_vector", "bar_close_matrix", "fill_ledger"})
_TIMING_CONVENTIONS = frozenset({"payoff_end_indexed", "decision_indexed"})
_PAYOFF_TRANSFORMS = frozenset(
    {"arith_return", "log_return", "diff", "level_passthrough"}
)
_ADJUSTMENT_OPERATIONS = frozenset({"subtract"})
_REPORT_FIELDS = frozenset(
    {
        "schema_version",
        "strategy_shape",
        "timing_convention",
        "decision_lag_bars",
        "payoff_binding",
        "asset_columns",
        "mark_binding",
    }
)
_PAYOFF_BINDING_FIELDS = frozenset(
    {"series", "transform", "horizon_bars", "adjustments"}
)
_ADJUSTMENT_FIELDS = frozenset({"series", "op"})
_FILL_LEDGER_REQUIRED_COLUMNS = frozenset(
    {
        "trade_id",
        "info_cutoff_time",
        "order_time",
        "fill_time",
        "fill_qty",
        "fill_price",
        "exit_time",
        "exit_price",
        "notional_base",
    }
)
_FILL_LEDGER_ALLOWED_COLUMNS = _FILL_LEDGER_REQUIRED_COLUMNS | {
    "mark_binding",
    "charges_frac",
}


@dataclass(frozen=True)
class PayoffAdjustment:
    """One declared-series adjustment applied to the bound payoff."""

    series: str
    op: AdjustmentOperation


@dataclass(frozen=True)
class PayoffBinding:
    """A binding to declared input data, never module-supplied payoff values."""

    series: str
    transform: PayoffTransform
    horizon_bars: int
    adjustments: tuple[PayoffAdjustment, ...]


@dataclass(frozen=True)
class ParsedExecutionReport:
    """Validated schema-version-1 execution report."""

    schema_version: Literal[1]
    strategy_shape: StrategyShape
    timing_convention: TimingConvention
    decision_lag_bars: int | None
    payoff_binding: PayoffBinding | None
    asset_columns: tuple[str, ...] | None
    mark_binding: str | None = None


@dataclass(frozen=True)
class ExecutionTypingError:
    """Deterministic, operator-safe parse failure."""

    code: str
    message: str


@dataclass(frozen=True)
class ExecutionCarriers:
    """Optional module carriers after the sandbox boundary has validated them."""

    target_position: pd.Series | pd.DataFrame | None = None
    executed_position: pd.Series | pd.DataFrame | None = None
    fill_ledger: pd.DataFrame | None = None


@dataclass(frozen=True)
class TypedDerivation:
    """One deterministic engine reconstruction or a typed, non-scoring failure."""

    engine_net: pd.Series | None
    engine_positions: pd.Series | pd.DataFrame | None
    payoff: pd.Series | pd.DataFrame | None
    executed_restricted: pd.Series | pd.DataFrame | None
    audit: dict[str, Any]
    failure: ExecutionTypingError | None = None
    t001_violation: bool = False
    unsupported_shape: bool = False

    @property
    def engine_net_available(self) -> bool:
        return self.engine_net is not None and self.failure is None


@dataclass(frozen=True)
class TypedAuthorityResolution:
    """Audit result plus the only derivation eligible to become scoring authority."""

    opted_in: bool
    audit: dict[str, Any] | None
    derivation: TypedDerivation | None = None
    failure: ExecutionTypingError | None = None


class _DuplicateJSONField(ValueError):
    pass


def _error(code: str, message: str) -> ExecutionTypingError:
    return ExecutionTypingError(code=code, message=message)


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for key, value in pairs:
        if key in parsed:
            raise _DuplicateJSONField(key)
        parsed[key] = value
    return parsed


def _raw_object(raw: Any) -> dict[str, Any] | ExecutionTypingError:
    if isinstance(raw, (str, bytes, bytearray)):
        try:
            decoded = (
                bytes(raw).decode("utf-8")
                if isinstance(raw, (bytes, bytearray))
                else raw
            )
            raw = json.loads(decoded, object_pairs_hook=_json_object)
        except _DuplicateJSONField as exc:
            return _error(
                "duplicate_field",
                f"execution_report contains duplicate field {str(exc)!r}.",
            )
        except (UnicodeError, json.JSONDecodeError, TypeError, ValueError):
            return _error("invalid_json", "execution_report is not valid JSON.")

    if not isinstance(raw, Mapping):
        return _error(
            "invalid_report",
            "execution_report must be a JSON object.",
        )
    try:
        if any(not isinstance(key, str) for key in raw):
            return _error(
                "invalid_report",
                "execution_report field names must be strings.",
            )
        return dict(raw)
    except Exception:
        return _error(
            "invalid_report",
            "execution_report could not be read as a JSON object.",
        )


def _unknown_fields(
    value: Mapping[str, Any],
    allowed: frozenset[str],
    *,
    location: str,
) -> ExecutionTypingError | None:
    unknown = sorted(set(value) - allowed)
    if not unknown:
        return None
    return _error(
        "unknown_field",
        f"{location} contains unknown field {unknown[0]!r}.",
    )


def _required_string(
    value: Mapping[str, Any],
    field: str,
    *,
    location: str,
    missing_code: str,
    invalid_code: str,
) -> str | ExecutionTypingError:
    if field not in value:
        return _error(missing_code, f"{location}.{field} is required.")
    item = value[field]
    if not isinstance(item, str) or not item.strip():
        return _error(
            invalid_code,
            f"{location}.{field} must be a non-empty string.",
        )
    return item


def _parse_adjustments(raw: Any) -> tuple[PayoffAdjustment, ...] | ExecutionTypingError:
    if not isinstance(raw, list):
        return _error(
            "invalid_adjustments",
            "execution_report.payoff_binding.adjustments must be a list.",
        )
    parsed: list[PayoffAdjustment] = []
    for index, item in enumerate(raw):
        location = f"execution_report.payoff_binding.adjustments[{index}]"
        if not isinstance(item, Mapping):
            return _error(
                "invalid_adjustment",
                f"{location} must be a JSON object.",
            )
        if any(not isinstance(key, str) for key in item):
            return _error(
                "invalid_adjustment",
                f"{location} field names must be strings.",
            )
        unknown = _unknown_fields(item, _ADJUSTMENT_FIELDS, location=location)
        if unknown is not None:
            return unknown
        series = _required_string(
            item,
            "series",
            location=location,
            missing_code="adjustment_series_required",
            invalid_code="invalid_adjustment_series",
        )
        if isinstance(series, ExecutionTypingError):
            return series
        if "op" not in item:
            return _error(
                "adjustment_op_required",
                f"{location}.op is required.",
            )
        op = item["op"]
        if not isinstance(op, str) or op not in _ADJUSTMENT_OPERATIONS:
            return _error(
                "invalid_adjustment_op",
                f"{location}.op must be 'subtract'.",
            )
        parsed.append(PayoffAdjustment(series=series, op=op))
    return tuple(parsed)


def _parse_payoff_binding(raw: Any) -> PayoffBinding | ExecutionTypingError:
    location = "execution_report.payoff_binding"
    if not isinstance(raw, Mapping):
        return _error(
            "invalid_payoff_binding",
            f"{location} must be a JSON object.",
        )
    if any(not isinstance(key, str) for key in raw):
        return _error(
            "invalid_payoff_binding",
            f"{location} field names must be strings.",
        )
    unknown = _unknown_fields(raw, _PAYOFF_BINDING_FIELDS, location=location)
    if unknown is not None:
        return unknown

    series = _required_string(
        raw,
        "series",
        location=location,
        missing_code="payoff_series_required",
        invalid_code="invalid_payoff_series",
    )
    if isinstance(series, ExecutionTypingError):
        return series

    if "transform" not in raw:
        return _error(
            "payoff_transform_required",
            f"{location}.transform is required.",
        )
    transform = raw["transform"]
    if not isinstance(transform, str) or transform not in _PAYOFF_TRANSFORMS:
        return _error(
            "invalid_payoff_transform",
            f"{location}.transform is not supported.",
        )

    if "horizon_bars" not in raw:
        return _error(
            "payoff_horizon_required",
            f"{location}.horizon_bars is required.",
        )
    horizon_bars = raw["horizon_bars"]
    if (
        isinstance(horizon_bars, bool)
        or not isinstance(horizon_bars, int)
        or horizon_bars < 1
    ):
        return _error(
            "invalid_payoff_horizon",
            f"{location}.horizon_bars must be an integer greater than or equal to 1.",
        )

    if "adjustments" not in raw:
        return _error(
            "adjustments_required",
            f"{location}.adjustments is required.",
        )
    adjustments = _parse_adjustments(raw["adjustments"])
    if isinstance(adjustments, ExecutionTypingError):
        return adjustments

    return PayoffBinding(
        series=series,
        transform=transform,
        horizon_bars=horizon_bars,
        adjustments=adjustments,
    )


def _parse_asset_columns(
    raw: Any,
) -> tuple[str, ...] | ExecutionTypingError:
    location = "execution_report.asset_columns"
    if not isinstance(raw, list) or not raw:
        return _error(
            "invalid_asset_columns",
            f"{location} must be a non-empty list of strings.",
        )
    if any(not isinstance(item, str) or not item.strip() for item in raw):
        return _error(
            "invalid_asset_columns",
            f"{location} must contain only non-empty strings.",
        )
    if len(set(raw)) != len(raw):
        return _error(
            "duplicate_asset_columns",
            f"{location} must not contain duplicates.",
        )
    return tuple(raw)


def parse_execution_report(
    raw: Any,
) -> ParsedExecutionReport | ExecutionTypingError:
    """Parse an execution report without touching carriers, bundles, or scores."""

    report = _raw_object(raw)
    if isinstance(report, ExecutionTypingError):
        return report
    unknown = _unknown_fields(report, _REPORT_FIELDS, location="execution_report")
    if unknown is not None:
        return unknown

    if "schema_version" not in report:
        return _error(
            "schema_version_required",
            "execution_report.schema_version is required.",
        )
    schema_version = report["schema_version"]
    if isinstance(schema_version, bool) or schema_version != 1:
        return _error(
            "unsupported_schema_version",
            "execution_report.schema_version must be the supported version 1.",
        )

    if "strategy_shape" not in report:
        return _error(
            "strategy_shape_required",
            "execution_report.strategy_shape is required.",
        )
    strategy_shape = report["strategy_shape"]
    if not isinstance(strategy_shape, str) or strategy_shape not in _STRATEGY_SHAPES:
        return _error(
            "invalid_strategy_shape",
            "execution_report.strategy_shape is not supported.",
        )

    if "timing_convention" not in report:
        return _error(
            "timing_convention_required",
            "execution_report.timing_convention is required.",
        )
    timing_convention = report["timing_convention"]
    if (
        not isinstance(timing_convention, str)
        or timing_convention not in _TIMING_CONVENTIONS
    ):
        return _error(
            "invalid_timing_convention",
            "execution_report.timing_convention is not supported.",
        )

    if strategy_shape == "fill_ledger":
        if "decision_lag_bars" in report:
            return _error(
                "decision_lag_forbidden",
                "execution_report.decision_lag_bars is forbidden for fill_ledger.",
            )
        if "payoff_binding" in report:
            return _error(
                "payoff_binding_forbidden",
                "execution_report.payoff_binding is forbidden for fill_ledger.",
            )
        if report.get("asset_columns") is not None:
            return _error(
                "asset_columns_forbidden",
                "execution_report.asset_columns is forbidden for fill_ledger.",
            )
        mark_binding = report.get("mark_binding")
        if mark_binding is not None and (
            not isinstance(mark_binding, str) or not mark_binding.strip()
        ):
            return _error(
                "invalid_mark_binding",
                "execution_report.mark_binding must be a non-empty string.",
            )
        return ParsedExecutionReport(
            schema_version=1,
            strategy_shape=strategy_shape,
            timing_convention=timing_convention,
            decision_lag_bars=None,
            payoff_binding=None,
            asset_columns=None,
            mark_binding=mark_binding,
        )

    if "decision_lag_bars" not in report:
        return _error(
            "decision_lag_required",
            "execution_report.decision_lag_bars is required for bar-close strategies.",
        )
    decision_lag_bars = report["decision_lag_bars"]
    if (
        isinstance(decision_lag_bars, bool)
        or not isinstance(decision_lag_bars, int)
        or decision_lag_bars < 0
    ):
        return _error(
            "invalid_decision_lag",
            "execution_report.decision_lag_bars must be an integer greater than or equal to 0.",
        )

    if "payoff_binding" not in report:
        return _error(
            "payoff_binding_required",
            "execution_report.payoff_binding is required for bar-close strategies.",
        )
    payoff_binding = _parse_payoff_binding(report["payoff_binding"])
    if isinstance(payoff_binding, ExecutionTypingError):
        return payoff_binding

    if strategy_shape == "bar_close_matrix":
        if "asset_columns" not in report:
            return _error(
                "asset_columns_required",
                "execution_report.asset_columns is required for bar_close_matrix.",
            )
        asset_columns = _parse_asset_columns(report["asset_columns"])
        if isinstance(asset_columns, ExecutionTypingError):
            return asset_columns
    else:
        if report.get("asset_columns") is not None:
            return _error(
                "asset_columns_forbidden",
                "execution_report.asset_columns is forbidden for bar_close_vector.",
            )
        asset_columns = None
    if report.get("mark_binding") is not None:
        return _error(
            "mark_binding_forbidden",
            "execution_report.mark_binding is forbidden for bar-close strategies.",
        )

    return ParsedExecutionReport(
        schema_version=1,
        strategy_shape=strategy_shape,
        timing_convention=timing_convention,
        decision_lag_bars=decision_lag_bars,
        payoff_binding=payoff_binding,
        asset_columns=asset_columns,
        mark_binding=None,
    )


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _float_token(value: Any) -> str:
    number = float(value)
    if np.isnan(number):
        return "nan"
    if np.isposinf(number):
        return "inf"
    if np.isneginf(number):
        return "-inf"
    return number.hex()


def _series_sha256(value: pd.Series) -> str:
    return _canonical_sha256(
        {
            "type": "series",
            "index": [str(item) for item in value.index],
            "index_name": None if value.index.name is None else str(value.index.name),
            "name": None if value.name is None else str(value.name),
            "values_float64": [_float_token(item) for item in value.to_numpy()],
        }
    )


def _frame_sha256(value: pd.DataFrame) -> str:
    return _canonical_sha256(
        {
            "type": "dataframe",
            "index": [str(item) for item in value.index],
            "index_name": None if value.index.name is None else str(value.index.name),
            "columns": [str(item) for item in value.columns],
            "columns_name": (
                None if value.columns.name is None else str(value.columns.name)
            ),
            "values_float64": [
                [_float_token(item) for item in row]
                for row in value.to_numpy(dtype="float64")
            ],
        }
    )


def _timing_audit(report: ParsedExecutionReport) -> dict[str, Any]:
    binding = report.payoff_binding
    horizon = binding.horizon_bars if binding is not None else None
    if report.timing_convention == "payoff_end_indexed":
        payoff_start_time = (
            f"index_minus_{horizon}_bars" if horizon is not None else None
        )
        payoff_end_time = "index"
    else:
        payoff_start_time = "index"
        payoff_end_time = (
            f"index_plus_{horizon}_bars" if horizon is not None else None
        )
    return {
        "timing_convention": report.timing_convention,
        "decision_lag_bars": report.decision_lag_bars,
        "payoff_start_time": payoff_start_time,
        "payoff_end_time": payoff_end_time,
    }


def _failed_derivation(
    report: ParsedExecutionReport,
    code: str,
    message: str,
    *,
    unsupported_shape: bool = False,
) -> TypedDerivation:
    return TypedDerivation(
        engine_net=None,
        engine_positions=None,
        payoff=None,
        executed_restricted=None,
        audit=_timing_audit(report),
        failure=_error(code, message),
        unsupported_shape=unsupported_shape,
    )


def _carrier_value(carriers: ExecutionCarriers | Mapping[str, Any], name: str) -> Any:
    if isinstance(carriers, ExecutionCarriers):
        return getattr(carriers, name)
    if isinstance(carriers, Mapping):
        return carriers.get(name)
    return None


def _position_series(value: Any, name: str) -> pd.Series | ExecutionTypingError:
    if not isinstance(value, pd.Series):
        return _error(
            f"invalid_{name}",
            f"{name} must be a pandas Series for bar_close_vector.",
        )
    if not isinstance(value.index, pd.DatetimeIndex):
        return _error(
            f"invalid_{name}_index",
            f"{name} must use a DatetimeIndex.",
        )
    if not value.index.is_unique or not value.index.is_monotonic_increasing:
        return _error(
            f"invalid_{name}_index",
            f"{name} index must be unique and monotonically increasing.",
        )
    try:
        numeric = pd.to_numeric(value, errors="raise").to_numpy(
            dtype="float64", na_value=np.nan
        )
    except (TypeError, ValueError, OverflowError):
        return _error(
            f"invalid_{name}",
            f"{name} must contain numeric values.",
        )
    if np.isinf(numeric).any():
        return _error(
            f"invalid_{name}",
            f"{name} must not contain infinity.",
        )
    return pd.Series(numeric, index=value.index, name=value.name, dtype="float64")


def _position_frame(
    value: Any,
    name: str,
    asset_columns: tuple[str, ...],
) -> pd.DataFrame | ExecutionTypingError:
    if not isinstance(value, pd.DataFrame):
        return _error(
            f"invalid_{name}",
            f"{name} must be a pandas DataFrame for bar_close_matrix.",
        )
    if not isinstance(value.index, pd.DatetimeIndex):
        return _error(
            f"invalid_{name}_index",
            f"{name} must use a DatetimeIndex.",
        )
    if not value.index.is_unique or not value.index.is_monotonic_increasing:
        return _error(
            f"invalid_{name}_index",
            f"{name} index must be unique and monotonically increasing.",
        )
    if not value.columns.is_unique:
        return _error(
            f"invalid_{name}_columns",
            f"{name} columns must be unique.",
        )
    if set(value.columns) != set(asset_columns):
        return _error(
            "carrier_asset_columns_mismatch",
            (
                f"{name} columns must exactly match "
                "execution_report.asset_columns."
            ),
        )
    try:
        ordered = value.loc[:, list(asset_columns)]
        numeric = ordered.apply(pd.to_numeric, errors="raise").to_numpy(
            dtype="float64", na_value=np.nan
        )
    except (TypeError, ValueError, OverflowError, KeyError):
        return _error(
            f"invalid_{name}",
            f"{name} must contain numeric values.",
        )
    if np.isinf(numeric).any():
        return _error(
            f"invalid_{name}",
            f"{name} must not contain infinity.",
        )
    return pd.DataFrame(
        numeric,
        index=value.index,
        columns=list(asset_columns),
        dtype="float64",
    )


def _bundle_series(bundle: Any, name: str) -> pd.Series | ExecutionTypingError:
    getter = getattr(bundle, "get", None)
    item = getter(name) if callable(getter) else None
    if item is None:
        series_map = getattr(bundle, "series", None)
        item = series_map.get(name) if isinstance(series_map, Mapping) else None
    if item is None or getattr(item, "available", True) is False:
        return _error(
            "payoff_series_unavailable",
            f"declared payoff series {name!r} is absent from the bundle.",
        )
    data = getattr(item, "data", item)
    if not isinstance(data, pd.Series) or not isinstance(
        data.index, pd.DatetimeIndex
    ):
        return _error(
            "invalid_payoff_series",
            f"declared payoff series {name!r} is not a datetime-indexed Series.",
        )
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        return _error(
            "invalid_payoff_series_index",
            f"declared payoff series {name!r} index must be unique and monotonically increasing.",
        )
    try:
        numeric = pd.to_numeric(data, errors="raise").to_numpy(
            dtype="float64", na_value=np.nan
        )
    except (TypeError, ValueError, OverflowError):
        return _error(
            "invalid_payoff_series",
            f"declared payoff series {name!r} could not be converted to float64.",
        )
    index = pd.DatetimeIndex(data.index)
    if index.tz is None:
        index = index.tz_localize("UTC")
    else:
        index = index.tz_convert("UTC")
    return pd.Series(
        numeric, index=index, name=data.name, dtype="float64"
    ).sort_index(kind="mergesort")


@dataclass(frozen=True)
class _FillLedgerRow:
    trade_id: str
    info_cutoff_time: pd.Timestamp
    order_time: pd.Timestamp
    fill_time: pd.Timestamp
    fill_qty: float
    fill_price: float
    exit_time: pd.Timestamp
    exit_price: float
    mark_binding: str
    notional_base: float
    charges_frac: float | None


def _ledger_trade_label(ledger: pd.DataFrame, row_number: int = 0) -> str:
    if "trade_id" not in ledger.columns or row_number >= len(ledger):
        return "<unknown>"
    try:
        return str(ledger.iloc[row_number]["trade_id"])
    except Exception:  # noqa: BLE001 - only used to improve a typed error
        return "<unknown>"


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def _fill_ledger_bindings(
    report: ParsedExecutionReport,
    value: Any,
) -> tuple[str, ...] | ExecutionTypingError:
    """Read bindings without touching bundle data, preserving undeclared-read safety."""

    if not isinstance(value, pd.DataFrame):
        return _error(
            "invalid_fill_ledger",
            "fill_ledger must be a pandas DataFrame.",
        )
    if value.empty:
        return _error(
            "empty_fill_ledger",
            "fill_ledger must contain at least one row (trade_id '<none>').",
        )
    if not value.columns.is_unique or any(
        not isinstance(column, str) for column in value.columns
    ):
        return _error(
            "invalid_fill_ledger_columns",
            "fill_ledger columns must be unique strings "
            f"(trade_id {_ledger_trade_label(value)!r}).",
        )
    unknown = sorted(set(value.columns) - _FILL_LEDGER_ALLOWED_COLUMNS)
    if unknown:
        return _error(
            "unknown_fill_ledger_column",
            f"fill_ledger contains unknown column {unknown[0]!r} "
            f"(trade_id {_ledger_trade_label(value)!r}).",
        )
    missing = sorted(_FILL_LEDGER_REQUIRED_COLUMNS - set(value.columns))
    if missing:
        return _error(
            "missing_fill_ledger_column",
            f"fill_ledger is missing required column {missing[0]!r} "
            f"(trade_id {_ledger_trade_label(value)!r}).",
        )
    if "mark_binding" not in value.columns and report.mark_binding is None:
        return _error(
            "mark_binding_required",
            "fill_ledger requires mark_binding at report level or per row "
            f"(trade_id {_ledger_trade_label(value)!r}).",
        )

    bindings: set[str] = set()
    for row_number in range(len(value)):
        trade_id = _ledger_trade_label(value, row_number)
        row_binding = (
            value.iloc[row_number]["mark_binding"]
            if "mark_binding" in value.columns
            else None
        )
        if _is_missing_scalar(row_binding) or (
            isinstance(row_binding, str) and not row_binding.strip()
        ):
            row_binding = None
        if row_binding is not None and not isinstance(row_binding, str):
            return _error(
                "invalid_mark_binding",
                "fill_ledger.mark_binding must be a non-empty string "
                f"(trade_id {trade_id!r}).",
            )
        if (
            report.mark_binding is not None
            and row_binding is not None
            and row_binding != report.mark_binding
        ):
            return _error(
                "mark_binding_mismatch",
                "fill_ledger.mark_binding disagrees with "
                "execution_report.mark_binding "
                f"(trade_id {trade_id!r}).",
            )
        binding = row_binding or report.mark_binding
        if binding is None:
            return _error(
                "mark_binding_required",
                "fill_ledger row has no mark_binding "
                f"(trade_id {trade_id!r}).",
            )
        bindings.add(binding)
    return tuple(sorted(bindings))


def _ledger_timestamp(
    value: Any,
    field: str,
    trade_id: str,
) -> pd.Timestamp | ExecutionTypingError:
    try:
        timestamp = pd.to_datetime(value, utc=True, errors="raise")
    except (TypeError, ValueError, OverflowError):
        return _error(
            f"invalid_{field}",
            f"fill_ledger.{field} must be a finite datetime "
            f"(trade_id {trade_id!r}).",
        )
    if not isinstance(timestamp, pd.Timestamp) or pd.isna(timestamp):
        return _error(
            f"invalid_{field}",
            f"fill_ledger.{field} must be a finite datetime "
            f"(trade_id {trade_id!r}).",
        )
    return timestamp


def _ledger_float(
    value: Any,
    field: str,
    trade_id: str,
) -> float | ExecutionTypingError:
    if isinstance(value, (bool, np.bool_)):
        return _error(
            f"invalid_{field}",
            f"fill_ledger.{field} must be finite "
            f"(trade_id {trade_id!r}).",
        )
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return _error(
            f"invalid_{field}",
            f"fill_ledger.{field} must be finite "
            f"(trade_id {trade_id!r}).",
        )
    if not np.isfinite(number):
        return _error(
            f"invalid_{field}",
            f"fill_ledger.{field} must be finite "
            f"(trade_id {trade_id!r}).",
        )
    return number


def _validated_fill_ledger(
    report: ParsedExecutionReport,
    value: Any,
) -> tuple[_FillLedgerRow, ...] | ExecutionTypingError:
    bindings = _fill_ledger_bindings(report, value)
    if isinstance(bindings, ExecutionTypingError):
        return bindings
    ledger = value
    rows: list[_FillLedgerRow] = []
    for row_number in range(len(ledger)):
        raw = ledger.iloc[row_number]
        raw_trade_id = raw["trade_id"]
        trade_id = str(raw_trade_id)
        if not isinstance(raw_trade_id, str) or not raw_trade_id.strip():
            return _error(
                "invalid_trade_id",
                "fill_ledger.trade_id must be a non-empty string "
                f"(trade_id {trade_id!r}).",
            )

        timestamps: dict[str, pd.Timestamp] = {}
        for field in (
            "info_cutoff_time",
            "order_time",
            "fill_time",
            "exit_time",
        ):
            timestamp = _ledger_timestamp(raw[field], field, trade_id)
            if isinstance(timestamp, ExecutionTypingError):
                return timestamp
            timestamps[field] = timestamp
        if not (
            timestamps["info_cutoff_time"]
            <= timestamps["order_time"]
            <= timestamps["fill_time"]
            <= timestamps["exit_time"]
        ):
            return _error(
                "ill_ordered_fill",
                "fill_ledger requires info_cutoff_time <= order_time <= "
                "fill_time <= exit_time "
                f"(trade_id {trade_id!r}).",
            )

        numbers: dict[str, float] = {}
        for field in ("fill_qty", "fill_price", "exit_price", "notional_base"):
            number = _ledger_float(raw[field], field, trade_id)
            if isinstance(number, ExecutionTypingError):
                return number
            numbers[field] = number
        if numbers["notional_base"] <= 0.0:
            return _error(
                "invalid_notional_base",
                "fill_ledger.notional_base must be greater than 0 "
                f"(trade_id {trade_id!r}).",
            )

        charges_frac = None
        if (
            "charges_frac" in ledger.columns
            and not _is_missing_scalar(raw["charges_frac"])
        ):
            parsed_charges = _ledger_float(
                raw["charges_frac"], "charges_frac", trade_id
            )
            if isinstance(parsed_charges, ExecutionTypingError):
                return parsed_charges
            charges_frac = parsed_charges

        row_binding = (
            raw["mark_binding"] if "mark_binding" in ledger.columns else None
        )
        if _is_missing_scalar(row_binding) or (
            isinstance(row_binding, str) and not row_binding.strip()
        ):
            row_binding = None
        mark_binding = str(row_binding or report.mark_binding)
        rows.append(
            _FillLedgerRow(
                trade_id=trade_id,
                info_cutoff_time=timestamps["info_cutoff_time"],
                order_time=timestamps["order_time"],
                fill_time=timestamps["fill_time"],
                fill_qty=numbers["fill_qty"],
                fill_price=numbers["fill_price"],
                exit_time=timestamps["exit_time"],
                exit_price=numbers["exit_price"],
                mark_binding=mark_binding,
                notional_base=numbers["notional_base"],
                charges_frac=charges_frac,
            )
        )
    return tuple(rows)


def _mark_bracket(
    mark: pd.Series,
    timestamp: pd.Timestamp,
    *,
    higher_is_worse: bool,
    trade_id: str,
    leg: str,
) -> tuple[float, pd.Timestamp, float, pd.Timestamp] | ExecutionTypingError:
    """Return a conservative bracket price plus the mandatory next-bar mark."""

    values = mark.to_numpy(dtype="float64")
    finite_positions = np.flatnonzero(np.isfinite(values))
    if not len(finite_positions):
        return _error(
            "mark_series_unavailable",
            f"declared mark series has no finite observations "
            f"(trade_id {trade_id!r}, {leg}).",
        )
    finite_index = mark.index[finite_positions]
    insertion = int(finite_index.searchsorted(timestamp, side="left"))
    if insertion >= len(finite_positions):
        return _error(
            "next_mark_unavailable",
            f"no next available mark at or after {leg}_time "
            f"(trade_id {trade_id!r}).",
        )
    next_position = int(finite_positions[insertion])
    next_price = float(values[next_position])
    next_timestamp = pd.Timestamp(mark.index[next_position])
    exact_observation = next_timestamp == timestamp
    previous_position = (
        int(finite_positions[insertion - 1])
        if insertion > 0 and not exact_observation
        else next_position
    )
    previous_price = float(values[previous_position])
    previous_timestamp = pd.Timestamp(mark.index[previous_position])
    if higher_is_worse:
        use_previous = previous_price > next_price
    else:
        use_previous = previous_price < next_price
    if use_previous:
        return previous_price, previous_timestamp, next_price, next_timestamp
    return next_price, next_timestamp, next_price, next_timestamp


def _bundle_frame_item(
    bundle: Any,
    name: str,
) -> pd.DataFrame | None:
    getter = getattr(bundle, "get", None)
    item = getter(name) if callable(getter) else None
    if item is None:
        series_map = getattr(bundle, "series", None)
        item = series_map.get(name) if isinstance(series_map, Mapping) else None
    if item is None or getattr(item, "available", True) is False:
        return None
    data = getattr(item, "data", item)
    return data if isinstance(data, pd.DataFrame) else None


def _bundle_matrix(
    bundle: Any,
    binding: PayoffBinding,
    asset_columns: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, str]] | ExecutionTypingError:
    """Resolve a declared logical panel from bundle data in contract column order."""

    raw_panel = _bundle_frame_item(bundle, binding.series)
    source_hashes: dict[str, str] = {}
    if raw_panel is not None:
        if not isinstance(raw_panel.index, pd.DatetimeIndex):
            return _error(
                "invalid_payoff_panel",
                f"declared payoff panel {binding.series!r} is not datetime-indexed.",
            )
        if (
            not raw_panel.index.is_unique
            or not raw_panel.index.is_monotonic_increasing
        ):
            return _error(
                "invalid_payoff_panel_index",
                (
                    f"declared payoff panel {binding.series!r} index must be "
                    "unique and monotonically increasing."
                ),
            )
        if not raw_panel.columns.is_unique or set(raw_panel.columns) != set(
            asset_columns
        ):
            return _error(
                "payoff_asset_columns_mismatch",
                (
                    "declared payoff panel columns must exactly match "
                    "execution_report.asset_columns."
                ),
            )
        try:
            ordered = raw_panel.loc[:, list(asset_columns)]
            numeric = ordered.apply(pd.to_numeric, errors="raise").to_numpy(
                dtype="float64", na_value=np.nan
            )
        except (TypeError, ValueError, OverflowError, KeyError):
            return _error(
                "invalid_payoff_panel",
                f"declared payoff panel {binding.series!r} must be numeric.",
            )
        index = pd.DatetimeIndex(raw_panel.index)
        index = (
            index.tz_localize("UTC")
            if index.tz is None
            else index.tz_convert("UTC")
        )
        panel = pd.DataFrame(
            numeric,
            index=index,
            columns=list(asset_columns),
            dtype="float64",
        ).sort_index(kind="mergesort")
        source_hashes[binding.series] = _frame_sha256(panel)
        return panel, source_hashes

    # CrossSectionalAlpha's declared logical ``close`` panel is backed by one
    # contract Series per asset. Resolve those exact bundle declarations here;
    # never accept the executor's returned prices/payoff as a substitute.
    if binding.series != "close":
        return _error(
            "payoff_panel_unavailable",
            f"declared payoff panel {binding.series!r} is absent from the bundle.",
        )
    columns: dict[str, pd.Series] = {}
    for asset in asset_columns:
        series_name = f"{asset}_perp_close_daily_5y"
        source = _bundle_series(bundle, series_name)
        if isinstance(source, ExecutionTypingError):
            return _error(
                "payoff_panel_unavailable",
                (
                    f"declared payoff panel {binding.series!r} is missing "
                    f"asset {asset!r} ({series_name!r})."
                ),
            )
        source_hashes[series_name] = _series_sha256(source)
        # Match CrossSectionalAlpha's declared-series boundary: each asset
        # drops unavailable observations before the logical panel takes the
        # inner intersection. The source hash above still covers the exact
        # bundle-delivered series, including those unavailable observations.
        columns[asset] = source.dropna()
    panel = (
        pd.concat(columns, axis=1, join="inner")
        .sort_index(kind="mergesort")
        .rename_axis(columns=None)
    )
    return panel.loc[:, list(asset_columns)], source_hashes


def _transform_payoff(
    source: pd.Series, binding: PayoffBinding
) -> pd.Series:
    if binding.transform == "arith_return":
        return source.pct_change(
            periods=binding.horizon_bars,
            fill_method=None,
        )
    if binding.transform == "log_return":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(source).diff(periods=binding.horizon_bars)
    if binding.transform == "diff":
        return source.diff(periods=binding.horizon_bars)
    return source.copy()


def _t001_mismatch(
    report: ParsedExecutionReport,
    target: pd.Series | pd.DataFrame,
    executed: pd.Series | pd.DataFrame,
) -> bool:
    target_values = target.to_numpy(dtype="float64")
    executed_values = executed.to_numpy(dtype="float64").copy()
    if report.timing_convention == "decision_indexed":
        expected_values = target_values
    else:
        lag = int(report.decision_lag_bars or 0)
        expected_values = np.zeros_like(target_values)
        if lag < len(target_values):
            # Construct the declared lag without shifting either engine carrier.
            # Only the structural head is filled; interior NaNs propagate exactly.
            expected_values[lag:] = target_values[: len(target_values) - lag]
        if lag:
            structural_head = executed_values[:lag]
            structural_head[np.isnan(structural_head)] = 0.0
    return not np.array_equal(
        executed_values,
        expected_values,
        equal_nan=True,
    )


def _derive_fill_ledger_net(
    report: ParsedExecutionReport,
    carriers: ExecutionCarriers | Mapping[str, Any],
    bundle: Any,
    resolved: ResolvedCost,
) -> TypedDerivation:
    validated = _validated_fill_ledger(
        report, _carrier_value(carriers, "fill_ledger")
    )
    if isinstance(validated, ExecutionTypingError):
        return _failed_derivation(report, validated.code, validated.message)

    # Canonical row order makes aggregation and hashing independent of the
    # incoming DataFrame's incidental row order.
    rows = sorted(
        validated,
        key=lambda row: (
            row.exit_time.isoformat(),
            row.trade_id,
            row.fill_time.isoformat(),
            row.order_time.isoformat(),
            row.info_cutoff_time.isoformat(),
            _float_token(row.fill_qty),
            _float_token(row.notional_base),
            row.mark_binding,
            _float_token(row.fill_price),
            _float_token(row.exit_price),
            "" if row.charges_frac is None else _float_token(row.charges_frac),
        ),
    )
    marks: dict[str, pd.Series] = {}
    mark_hashes: dict[str, str] = {}
    for binding in sorted({row.mark_binding for row in rows}):
        mark = _bundle_series(bundle, binding)
        if isinstance(mark, ExecutionTypingError):
            return _failed_derivation(
                report,
                "mark_series_unavailable",
                f"declared mark series {binding!r} is unavailable "
                f"(trade_id {next(row.trade_id for row in rows if row.mark_binding == binding)!r}).",
            )
        marks[binding] = mark
        mark_hashes[binding] = _series_sha256(mark)

    exit_stamps: list[pd.Timestamp] = []
    row_nets: list[float] = []
    row_turnovers: list[float] = []
    audit_rows: list[dict[str, Any]] = []
    canonical_rows: list[dict[str, Any]] = []
    for row in rows:
        mark = marks[row.mark_binding]
        entry = _mark_bracket(
            mark,
            row.fill_time,
            higher_is_worse=row.fill_qty > 0.0,
            trade_id=row.trade_id,
            leg="fill",
        )
        if isinstance(entry, ExecutionTypingError):
            return _failed_derivation(report, entry.code, entry.message)
        (
            mark_entry,
            entry_mark_time,
            next_entry_mark,
            next_entry_mark_time,
        ) = entry
        if row.info_cutoff_time > entry_mark_time:
            return _failed_derivation(
                report,
                "info_cutoff_after_entry_mark",
                "fill_ledger.info_cutoff_time is after the mark timestamp "
                f"used for entry repricing (trade_id {row.trade_id!r}).",
            )

        exit_mark = _mark_bracket(
            mark,
            row.exit_time,
            higher_is_worse=row.fill_qty < 0.0,
            trade_id=row.trade_id,
            leg="exit",
        )
        if isinstance(exit_mark, ExecutionTypingError):
            return _failed_derivation(
                report, exit_mark.code, exit_mark.message
            )
        (
            mark_exit,
            exit_mark_time,
            next_exit_mark,
            next_exit_mark_time,
        ) = exit_mark

        gross = (
            row.fill_qty * (mark_exit - mark_entry) / row.notional_base
        )
        # ResolvedCost is an all-in round-trip fraction. Scale it by the
        # engine-repriced entry notional for this complete round-trip row.
        row_turnover = (
            abs(row.fill_qty) * abs(mark_entry) / row.notional_base
        )
        engine_cost = row_turnover * resolved.cost_frac
        row_net = gross - engine_cost
        if not all(
            np.isfinite(value)
            for value in (gross, row_turnover, engine_cost, row_net)
        ):
            return _failed_derivation(
                report,
                "nonfinite_fill_reconstruction",
                "fill-ledger reconstruction produced a non-finite value "
                f"(trade_id {row.trade_id!r}).",
            )

        is_buy = row.fill_qty > 0.0
        entry_quote_better = (
            row.fill_price < next_entry_mark
            if is_buy
            else row.fill_price > next_entry_mark
        )
        exit_quote_better = (
            row.exit_price > next_exit_mark
            if is_buy
            else row.exit_price < next_exit_mark
        )
        exit_stamps.append(row.exit_time)
        row_nets.append(float(row_net))
        row_turnovers.append(float(row_turnover))
        audit_rows.append(
            {
                "trade_id": row.trade_id,
                "mark_binding": row.mark_binding,
                "entry_mark_time": entry_mark_time.isoformat(),
                "entry_mark": mark_entry,
                "next_entry_mark_time": next_entry_mark_time.isoformat(),
                "next_entry_mark": next_entry_mark,
                "module_fill_price": row.fill_price,
                "module_entry_better_than_next_mark": bool(
                    entry_quote_better
                ),
                "entry_price_divergence": row.fill_price - mark_entry,
                "exit_mark_time": exit_mark_time.isoformat(),
                "exit_mark": mark_exit,
                "next_exit_mark_time": next_exit_mark_time.isoformat(),
                "next_exit_mark": next_exit_mark,
                "module_exit_price": row.exit_price,
                "module_exit_better_than_next_mark": bool(exit_quote_better),
                "exit_price_divergence": row.exit_price - mark_exit,
                "module_charges_frac": row.charges_frac,
                "row_turnover": row_turnover,
                "engine_cost": engine_cost,
                "engine_net": row_net,
            }
        )
        canonical_rows.append(
            {
                "trade_id": row.trade_id,
                "info_cutoff_time": row.info_cutoff_time.isoformat(),
                "order_time": row.order_time.isoformat(),
                "fill_time": row.fill_time.isoformat(),
                "fill_qty": _float_token(row.fill_qty),
                "fill_price_audit_only": _float_token(row.fill_price),
                "exit_time": row.exit_time.isoformat(),
                "exit_price_audit_only": _float_token(row.exit_price),
                "mark_binding": row.mark_binding,
                "notional_base": _float_token(row.notional_base),
                "charges_frac_audit_only": (
                    None
                    if row.charges_frac is None
                    else _float_token(row.charges_frac)
                ),
            }
        )

    row_net_series = pd.Series(
        row_nets,
        index=pd.DatetimeIndex(exit_stamps, name="exit_time"),
        dtype="float64",
    )
    scored = row_net_series.groupby(level=0, sort=True).sum(min_count=1)
    scored.name = "engine_fill_ledger_net"
    row_turnover_series = pd.Series(
        row_turnovers,
        index=pd.DatetimeIndex(exit_stamps, name="exit_time"),
        dtype="float64",
    )
    engine_positions = row_turnover_series.groupby(
        level=0, sort=True
    ).sum(min_count=1)
    engine_positions.name = "engine_fill_ledger_turnover"
    mark_source = {
        "series_sha256s": dict(sorted(mark_hashes.items())),
        "module_prices_scored": False,
        "module_charges_scored": False,
        "repricing": "worse_side_of_previous_and_next_finite_mark",
        "canonical_stamp": "declared_exit_time_utc",
        "cost_basis": "abs(fill_qty)*abs(engine_entry_mark)/notional_base",
    }
    derivation_sha256 = _canonical_sha256(
        {
            "schema_version": report.schema_version,
            "strategy_shape": report.strategy_shape,
            "cost_frac": _float_token(resolved.cost_frac),
            "mark_source": mark_source,
            "fill_ledger_rows": canonical_rows,
            "engine_net_sha256": _series_sha256(scored),
            "engine_positions_sha256": _series_sha256(engine_positions),
            "timing": _timing_audit(report),
        }
    )
    return TypedDerivation(
        engine_net=scored,
        engine_positions=engine_positions,
        payoff=None,
        executed_restricted=None,
        audit={
            "mark_source": mark_source,
            "fill_repricing": audit_rows,
            "derivation_sha256": derivation_sha256,
            **_timing_audit(report),
        },
    )


def _derive_engine_net(
    report: ParsedExecutionReport,
    carriers: ExecutionCarriers | Mapping[str, Any],
    bundle: Any,
    resolved: ResolvedCost,
) -> TypedDerivation:
    if report.strategy_shape == "fill_ledger":
        return _derive_fill_ledger_net(report, carriers, bundle, resolved)

    asset_columns = report.asset_columns
    if report.strategy_shape == "bar_close_matrix":
        if asset_columns is None:
            return _failed_derivation(
                report,
                "asset_columns_required",
                "bar_close_matrix derivation requires asset_columns.",
            )
        target = _position_frame(
            _carrier_value(carriers, "target_position"),
            "target_position",
            asset_columns,
        )
        executed = _position_frame(
            _carrier_value(carriers, "executed_position"),
            "executed_position",
            asset_columns,
        )
    else:
        target = _position_series(
            _carrier_value(carriers, "target_position"), "target_position"
        )
        executed = _position_series(
            _carrier_value(carriers, "executed_position"), "executed_position"
        )
    if isinstance(target, ExecutionTypingError):
        return _failed_derivation(report, target.code, target.message)
    if isinstance(executed, ExecutionTypingError):
        return _failed_derivation(report, executed.code, executed.message)
    if not target.index.equals(executed.index):
        return _failed_derivation(
            report,
            "carrier_index_mismatch",
            "target_position and executed_position must share the same full index.",
        )

    binding = report.payoff_binding
    if binding is None:
        return _failed_derivation(
            report,
            "payoff_binding_required",
            "bar-close derivation requires a payoff binding.",
        )
    if report.strategy_shape == "bar_close_matrix":
        panel_result = _bundle_matrix(bundle, binding, asset_columns or ())
        if isinstance(panel_result, ExecutionTypingError):
            return _failed_derivation(
                report, panel_result.code, panel_result.message
            )
        source, source_hashes = panel_result
        payoff = source.pct_change(
            periods=binding.horizon_bars,
            fill_method=None,
        )
        if binding.transform != "arith_return":
            payoff = _transform_payoff(source, binding)
        payoff = payoff.reindex(executed.index).loc[:, list(asset_columns or ())]
        if binding.adjustments:
            return _failed_derivation(
                report,
                "matrix_adjustments_unsupported",
                "bar_close_matrix payoff adjustments are unsupported.",
            )

        # Keep this operation order byte-identical to
        # cross_sectional_alpha.py:588-594. Every cross-asset reduction uses
        # report.asset_columns order, never the incoming DataFrame order.
        gross_matrix = executed * payoff
        executed_zero = executed.fillna(0.0)
        turnover = executed_zero.diff().abs().sum(axis=1).fillna(
            executed_zero.abs().sum(axis=1)
        )
        cost = turnover * resolved.cost_frac
        net = (
            gross_matrix.loc[:, list(asset_columns or ())].sum(
                axis=1, min_count=1
            )
            - cost
        ).replace([np.inf, -np.inf], np.nan)
    else:
        source = _bundle_series(bundle, binding.series)
        if isinstance(source, ExecutionTypingError):
            return _failed_derivation(report, source.code, source.message)
        payoff = _transform_payoff(source, binding)
        source_hashes = {binding.series: _series_sha256(source)}
        for adjustment in binding.adjustments:
            adjustment_series = _bundle_series(bundle, adjustment.series)
            if isinstance(adjustment_series, ExecutionTypingError):
                return _failed_derivation(
                    report, adjustment_series.code, adjustment_series.message
                )
            source_hashes[adjustment.series] = _series_sha256(adjustment_series)
            payoff = payoff - adjustment_series.reindex(payoff.index)

        # Keep this operation order byte-identical to formulaic_signal.py:294-297:
        # gross on same-row executed exposure; turnover on the FULL carrier index;
        # cost subtraction; inf replacement; only then drop missing scored rows.
        gross = executed * payoff
        executed_zero = executed.fillna(0.0)
        turnover = executed_zero.diff().abs().fillna(executed_zero.abs())
        cost = turnover * resolved.cost_frac
        net = (gross - cost).replace([np.inf, -np.inf], np.nan)
    scored = net.dropna()
    restricted = executed.reindex(scored.index)
    engine_positions = (
        restricted.abs().sum(axis=1)
        if isinstance(restricted, pd.DataFrame)
        else restricted
    )
    t001_violation = _t001_mismatch(report, target, executed)
    payoff_source = {
        "series": binding.series,
        "transform": binding.transform,
        "horizon_bars": binding.horizon_bars,
        "adjustments": [asdict(item) for item in binding.adjustments],
        "series_sha256s": dict(sorted(source_hashes.items())),
    }
    derivation_sha256 = _canonical_sha256(
        {
            "schema_version": report.schema_version,
            "strategy_shape": report.strategy_shape,
            "cost_frac": _float_token(resolved.cost_frac),
            "payoff_source": payoff_source,
            "asset_columns": (
                list(asset_columns) if asset_columns is not None else None
            ),
            "target_position_sha256": (
                _frame_sha256(target)
                if isinstance(target, pd.DataFrame)
                else _series_sha256(target)
            ),
            "executed_position_sha256": (
                _frame_sha256(executed)
                if isinstance(executed, pd.DataFrame)
                else _series_sha256(executed)
            ),
            "engine_net_sha256": _series_sha256(scored),
            "timing": _timing_audit(report),
            "t001_violation": t001_violation,
        }
    )
    return TypedDerivation(
        engine_net=scored,
        engine_positions=engine_positions,
        payoff=payoff,
        executed_restricted=restricted,
        audit={
            "payoff_source": payoff_source,
            "derivation_sha256": derivation_sha256,
            **_timing_audit(report),
        },
        t001_violation=t001_violation,
    )


def derive_engine_net(
    report: ParsedExecutionReport,
    carriers: ExecutionCarriers | Mapping[str, Any],
    bundle: Any,
    resolved: ResolvedCost,
) -> TypedDerivation:
    """Re-derive a typed net exclusively from declared bundle data."""

    if not isinstance(resolved, ResolvedCost):
        raise TypeError("derive_engine_net requires ResolvedCost")
    if not isinstance(report, ParsedExecutionReport):
        fallback = ParsedExecutionReport(
            schema_version=1,
            strategy_shape="bar_close_vector",
            timing_convention="payoff_end_indexed",
            decision_lag_bars=0,
            payoff_binding=None,
            asset_columns=None,
            mark_binding=None,
        )
        return _failed_derivation(
            fallback,
            "invalid_parsed_report",
            "derive_engine_net requires a validated execution report.",
        )
    try:
        return _derive_engine_net(report, carriers, bundle, resolved)
    except Exception:  # noqa: BLE001 - untrusted carrier/bundle boundary fails closed
        return _failed_derivation(
            report,
            "derivation_failed",
            "engine net derivation failed on malformed typed inputs.",
        )


def summarize_net_divergence(
    module_net: Any,
    engine_net: pd.Series,
) -> dict[str, float | int | str | None]:
    """Return an exact, deterministic comparison on the shared index only."""

    unavailable = {
        "max_abs": None,
        "n_diverging_rows": None,
        "first_diverging_ts": None,
    }
    if not isinstance(module_net, pd.Series) or not isinstance(engine_net, pd.Series):
        return unavailable
    try:
        common = module_net.index.intersection(engine_net.index, sort=False)
        module_values = pd.to_numeric(
            module_net.reindex(common), errors="coerce"
        ).to_numpy(dtype="float64", na_value=np.nan)
        engine_values = pd.to_numeric(
            engine_net.reindex(common), errors="coerce"
        ).to_numpy(dtype="float64", na_value=np.nan)
    except (TypeError, ValueError, KeyError):
        return unavailable
    equal = np.equal(module_values, engine_values) | (
        np.isnan(module_values) & np.isnan(engine_values)
    )
    divergent_positions = np.flatnonzero(~equal)
    absolute = np.abs(module_values - engine_values)
    max_abs = (
        float(np.nanmax(absolute))
        if len(absolute) and not np.isnan(absolute).all()
        else None
    )
    return {
        "max_abs": max_abs,
        "n_diverging_rows": int(len(divergent_positions)),
        "first_diverging_ts": (
            str(common[int(divergent_positions[0])])
            if len(divergent_positions)
            else None
        ),
    }


def nets_are_bit_exact(module_net: Any, engine_net: Any) -> bool:
    """Require the same scored index and ``array_equal`` float64 values."""

    if not isinstance(module_net, pd.Series) or not isinstance(engine_net, pd.Series):
        return False
    if not module_net.index.equals(engine_net.index):
        return False
    try:
        module_values = pd.to_numeric(
            module_net, errors="raise"
        ).to_numpy(dtype="float64", na_value=np.nan)
        engine_values = pd.to_numeric(
            engine_net, errors="raise"
        ).to_numpy(dtype="float64", na_value=np.nan)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(np.array_equal(module_values, engine_values))


def vector_nets_are_bit_exact(module_net: Any, engine_net: Any) -> bool:
    """Backward-compatible alias for the shape-independent exact parity check."""

    return nets_are_bit_exact(module_net, engine_net)


def spec_declares_typing(spec: Any) -> bool:
    """Return whether a frozen spec explicitly opts in to schema version 1."""

    if not isinstance(spec, Mapping):
        return False
    value = spec.get("execution_typing")
    return isinstance(value, int) and not isinstance(value, bool) and value == 1


def _nonrealizable_timing_failure(
    report: ParsedExecutionReport,
) -> ExecutionTypingError | None:
    """Reject bar-close contracts that cannot be realized at decision time."""

    binding = report.payoff_binding
    backward_transform = (
        binding is not None
        and binding.transform in {"arith_return", "log_return", "diff"}
    )
    if (
        report.strategy_shape in {"bar_close_vector", "bar_close_matrix"}
        and backward_transform
    ):
        if report.timing_convention == "decision_indexed":
            return _error(
                "nonrealizable_timing",
                "decision_indexed is not supported for a backward-looking payoff transform",
            )
        if int(report.decision_lag_bars or 0) < 1:
            return _error(
                "nonrealizable_lag",
                (
                    "payoff_end_indexed backward-transform requires "
                    "decision_lag_bars >= 1 (a lag-0 position uses same-bar "
                    "information)"
                ),
            )
    return None


def resolve_typed_authority(
    spec: Any,
    module_result: Mapping[str, Any],
    bundle: Any,
    resolved: ResolvedCost,
) -> TypedAuthorityResolution:
    """Resolve the audit-only or opted-in authority result from frozen inputs."""

    if not isinstance(resolved, ResolvedCost):
        raise TypeError("resolve_typed_authority requires ResolvedCost")
    opted_in = spec_declares_typing(spec)
    raw_report = module_result.get("execution_report")
    if raw_report is None:
        return TypedAuthorityResolution(
            opted_in=opted_in,
            audit=None,
            failure=(
                _error(
                    "execution_report_required",
                    "execution_report is required for an opted-in spec",
                )
                if opted_in
                else None
            ),
        )

    parsed = parse_execution_report(raw_report)
    unavailable_divergence = {
        "max_abs": None,
        "n_diverging_rows": None,
        "first_diverging_ts": None,
    }
    if isinstance(parsed, ExecutionTypingError):
        audit = {
            "authority": "module",
            "strategy_shape": None,
            "engine_net_available": False,
            "module_net_divergence": unavailable_divergence,
            "t001_violation": False,
            "unsupported_shape": False,
            "reason": asdict(parsed),
            "audit": {},
        }
        return TypedAuthorityResolution(
            opted_in=opted_in,
            audit=audit,
            failure=parsed if opted_in else None,
        )

    from ..receipt import spec_input_names

    binding = parsed.payoff_binding
    bound_names = (
        {
            binding.series,
            *(item.series for item in binding.adjustments),
        }
        if binding is not None
        else set()
    )
    fill_ledger_value = None
    if parsed.strategy_shape == "fill_ledger":
        fill_ledger_value = module_result.get("fill_ledger")
        ledger_bindings = _fill_ledger_bindings(
            parsed, fill_ledger_value
        )
        if isinstance(ledger_bindings, ExecutionTypingError):
            audit = {
                "authority": "module",
                "strategy_shape": parsed.strategy_shape,
                "engine_net_available": False,
                "module_net_divergence": unavailable_divergence,
                "t001_violation": False,
                "unsupported_shape": False,
                "reason": asdict(ledger_bindings),
                "audit": {},
            }
            return TypedAuthorityResolution(
                opted_in=opted_in,
                audit=audit,
                failure=ledger_bindings if opted_in else None,
            )
        bound_names.update(ledger_bindings)
    matrix_close_contract = (
        parsed.strategy_shape == "bar_close_matrix"
        and binding is not None
        and binding.series == "close"
        and isinstance(spec, Mapping)
        and (
            spec.get("claim_type") == "cross_sectional_alpha"
            or spec.get("strategy_class") == "cross_sectional_alpha"
        )
    )
    if matrix_close_contract:
        bound_names.discard("close")
    undeclared = sorted(bound_names - set(spec_input_names(spec)))
    if undeclared:
        trade_suffix = ""
        if (
            parsed.strategy_shape == "fill_ledger"
            and isinstance(fill_ledger_value, pd.DataFrame)
        ):
            undeclared_binding = undeclared[0]
            for row_number in range(len(fill_ledger_value)):
                raw_binding = (
                    fill_ledger_value.iloc[row_number]["mark_binding"]
                    if "mark_binding" in fill_ledger_value.columns
                    else None
                )
                if _is_missing_scalar(raw_binding) or (
                    isinstance(raw_binding, str) and not raw_binding.strip()
                ):
                    raw_binding = parsed.mark_binding
                if raw_binding == undeclared_binding:
                    trade_suffix = (
                        f" (trade_id "
                        f"{_ledger_trade_label(fill_ledger_value, row_number)!r})"
                    )
                    break
        failure = _error(
            "undeclared_payoff_binding",
            "execution report binds undeclared series: "
            + ", ".join(undeclared)
            + trade_suffix,
        )
        audit = {
            "authority": "module",
            "strategy_shape": parsed.strategy_shape,
            "engine_net_available": False,
            "module_net_divergence": unavailable_divergence,
            "t001_violation": False,
            "unsupported_shape": False,
            "reason": asdict(failure),
            "audit": {},
        }
        return TypedAuthorityResolution(
            opted_in=opted_in,
            audit=audit,
            failure=failure if opted_in else None,
        )

    nonrealizable_failure = _nonrealizable_timing_failure(parsed)
    derivation = derive_engine_net(
        parsed,
        ExecutionCarriers(
            target_position=module_result.get("target_position"),
            executed_position=module_result.get("executed_position"),
            fill_ledger=module_result.get("fill_ledger"),
        ),
        bundle,
        resolved,
    )
    divergence = (
        summarize_net_divergence(module_result.get("net"), derivation.engine_net)
        if derivation.engine_net_available and derivation.engine_net is not None
        else unavailable_divergence
    )
    audit = {
        "authority": "module",
        "strategy_shape": parsed.strategy_shape,
        "engine_net_available": derivation.engine_net_available,
        "module_net_divergence": divergence,
        "t001_violation": derivation.t001_violation,
        "unsupported_shape": derivation.unsupported_shape,
        "audit": derivation.audit,
    }
    if derivation.failure is not None:
        audit["reason"] = asdict(derivation.failure)
    if nonrealizable_failure is not None:
        audit["nonrealizable"] = True
        audit["reason"] = asdict(nonrealizable_failure)
    if not opted_in:
        return TypedAuthorityResolution(opted_in=False, audit=audit)

    failure = None
    if nonrealizable_failure is not None:
        failure = nonrealizable_failure
    elif derivation.unsupported_shape:
        failure = derivation.failure or _error(
            "unsupported_shape",
            f"{parsed.strategy_shape} derivation is unsupported",
        )
    elif derivation.failure is not None:
        failure = derivation.failure
    elif derivation.t001_violation:
        failure = _error(
            "t001_violation",
            (
                "executed position does not follow from target position at the "
                "declared lag (T-001)"
            ),
        )
    elif not derivation.engine_net_available:
        failure = _error(
            "engine_net_unavailable",
            "engine net derivation is unavailable",
        )
    elif parsed.strategy_shape != "fill_ledger" and not nets_are_bit_exact(
        module_result.get("net"), derivation.engine_net
    ):
        failure = _error(
            (
                "malformed_module_net"
                if divergence["n_diverging_rows"] is None
                else "module_net_divergence"
            ),
            (
                "module net is malformed for bit-exact divergence validation"
                if divergence["n_diverging_rows"] is None
                else (
                    "module net divergence from engine-derived net "
                    f"({parsed.strategy_shape} requires bit-exact parity)"
                )
            ),
        )
    if failure is not None:
        return TypedAuthorityResolution(
            opted_in=True,
            audit=audit,
            failure=failure,
        )

    audit["authority"] = "engine"
    return TypedAuthorityResolution(
        opted_in=True,
        audit=audit,
        derivation=derivation,
    )

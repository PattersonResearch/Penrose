from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest

from penrose.pipeline.execution_typing import (
    ExecutionTypingError,
    ParsedExecutionReport,
    PayoffAdjustment,
    PayoffBinding,
    parse_execution_report,
    spec_declares_typing,
)


def _vector_report() -> dict:
    return {
        "schema_version": 1,
        "strategy_shape": "bar_close_vector",
        "timing_convention": "payoff_end_indexed",
        "decision_lag_bars": 1,
        "payoff_binding": {
            "series": "equity_spy",
            "transform": "arith_return",
            "horizon_bars": 1,
            "adjustments": [
                {"series": "funding_pnl_series", "op": "subtract"},
            ],
        },
        "asset_columns": None,
    }


def _set(path, value):
    def mutate(report):
        target = report
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def _drop(path):
    def mutate(report):
        target = report
        for key in path[:-1]:
            target = target[key]
        target.pop(path[-1])

    return mutate


def test_valid_vector_report_parses_from_mapping_and_json():
    expected = ParsedExecutionReport(
        schema_version=1,
        strategy_shape="bar_close_vector",
        timing_convention="payoff_end_indexed",
        decision_lag_bars=1,
        payoff_binding=PayoffBinding(
            series="equity_spy",
            transform="arith_return",
            horizon_bars=1,
            adjustments=(
                PayoffAdjustment(series="funding_pnl_series", op="subtract"),
            ),
        ),
        asset_columns=None,
    )

    assert parse_execution_report(_vector_report()) == expected
    assert parse_execution_report(json.dumps(_vector_report())) == expected
    assert parse_execution_report(json.dumps(_vector_report()).encode("utf-8")) == expected

    with pytest.raises(FrozenInstanceError):
        expected.decision_lag_bars = 2


@pytest.mark.parametrize(
    "transform",
    ["arith_return", "log_return", "diff", "level_passthrough"],
)
@pytest.mark.parametrize(
    "timing_convention",
    ["payoff_end_indexed", "decision_indexed"],
)
def test_all_declared_transform_and_timing_enums_parse(transform, timing_convention):
    raw = _vector_report()
    raw["timing_convention"] = timing_convention
    raw["payoff_binding"]["transform"] = transform

    parsed = parse_execution_report(raw)

    assert isinstance(parsed, ParsedExecutionReport)
    assert parsed.timing_convention == timing_convention
    assert parsed.payoff_binding is not None
    assert parsed.payoff_binding.transform == transform


def test_valid_matrix_report_preserves_declared_asset_order():
    raw = _vector_report()
    raw["strategy_shape"] = "bar_close_matrix"
    raw["asset_columns"] = ["z_asset", "a_asset"]

    parsed = parse_execution_report(raw)

    assert isinstance(parsed, ParsedExecutionReport)
    assert parsed.asset_columns == ("z_asset", "a_asset")


def test_valid_fill_ledger_report_has_no_bar_close_fields():
    parsed = parse_execution_report(
        {
            "schema_version": 1,
            "strategy_shape": "fill_ledger",
            "timing_convention": "decision_indexed",
        }
    )

    assert parsed == ParsedExecutionReport(
        schema_version=1,
        strategy_shape="fill_ledger",
        timing_convention="decision_indexed",
        decision_lag_bars=None,
        payoff_binding=None,
        asset_columns=None,
    )


@pytest.mark.parametrize(
    ("raw", "code", "message"),
    [
        (None, "invalid_report", "execution_report must be a JSON object."),
        ([], "invalid_report", "execution_report must be a JSON object."),
        ("{", "invalid_json", "execution_report is not valid JSON."),
        (
            '["not","an","object"]',
            "invalid_report",
            "execution_report must be a JSON object.",
        ),
        (
            '{"schema_version":1,"schema_version":1}',
            "duplicate_field",
            "execution_report contains duplicate field 'schema_version'.",
        ),
        (
            {1: "not-a-string-key"},
            "invalid_report",
            "execution_report field names must be strings.",
        ),
    ],
)
def test_raw_document_failures_are_typed(raw, code, message):
    assert parse_execution_report(raw) == ExecutionTypingError(code, message)


@pytest.mark.parametrize(
    ("mutate", "code", "message"),
    [
        (
            _set(("extra",), True),
            "unknown_field",
            "execution_report contains unknown field 'extra'.",
        ),
        (
            _drop(("schema_version",)),
            "schema_version_required",
            "execution_report.schema_version is required.",
        ),
        (
            _set(("schema_version",), 2),
            "unsupported_schema_version",
            "execution_report.schema_version must be the supported version 1.",
        ),
        (
            _set(("schema_version",), True),
            "unsupported_schema_version",
            "execution_report.schema_version must be the supported version 1.",
        ),
        (
            _drop(("strategy_shape",)),
            "strategy_shape_required",
            "execution_report.strategy_shape is required.",
        ),
        (
            _set(("strategy_shape",), "daily_vector"),
            "invalid_strategy_shape",
            "execution_report.strategy_shape is not supported.",
        ),
        (
            _set(("strategy_shape",), []),
            "invalid_strategy_shape",
            "execution_report.strategy_shape is not supported.",
        ),
        (
            _drop(("timing_convention",)),
            "timing_convention_required",
            "execution_report.timing_convention is required.",
        ),
        (
            _set(("timing_convention",), "same_bar"),
            "invalid_timing_convention",
            "execution_report.timing_convention is not supported.",
        ),
        (
            _drop(("decision_lag_bars",)),
            "decision_lag_required",
            "execution_report.decision_lag_bars is required for bar-close strategies.",
        ),
        (
            _set(("decision_lag_bars",), -1),
            "invalid_decision_lag",
            "execution_report.decision_lag_bars must be an integer greater than or equal to 0.",
        ),
        (
            _set(("decision_lag_bars",), True),
            "invalid_decision_lag",
            "execution_report.decision_lag_bars must be an integer greater than or equal to 0.",
        ),
        (
            _set(("decision_lag_bars",), 1.0),
            "invalid_decision_lag",
            "execution_report.decision_lag_bars must be an integer greater than or equal to 0.",
        ),
        (
            _drop(("payoff_binding",)),
            "payoff_binding_required",
            "execution_report.payoff_binding is required for bar-close strategies.",
        ),
        (
            _set(("payoff_binding",), []),
            "invalid_payoff_binding",
            "execution_report.payoff_binding must be a JSON object.",
        ),
        (
            _set(("payoff_binding", "extra"), True),
            "unknown_field",
            "execution_report.payoff_binding contains unknown field 'extra'.",
        ),
        (
            _drop(("payoff_binding", "series")),
            "payoff_series_required",
            "execution_report.payoff_binding.series is required.",
        ),
        (
            _set(("payoff_binding", "series"), ""),
            "invalid_payoff_series",
            "execution_report.payoff_binding.series must be a non-empty string.",
        ),
        (
            _drop(("payoff_binding", "transform")),
            "payoff_transform_required",
            "execution_report.payoff_binding.transform is required.",
        ),
        (
            _set(("payoff_binding", "transform"), "simple_return"),
            "invalid_payoff_transform",
            "execution_report.payoff_binding.transform is not supported.",
        ),
        (
            _set(("payoff_binding", "transform"), {}),
            "invalid_payoff_transform",
            "execution_report.payoff_binding.transform is not supported.",
        ),
        (
            _drop(("payoff_binding", "horizon_bars")),
            "payoff_horizon_required",
            "execution_report.payoff_binding.horizon_bars is required.",
        ),
        (
            _set(("payoff_binding", "horizon_bars"), 0),
            "invalid_payoff_horizon",
            "execution_report.payoff_binding.horizon_bars must be an integer greater than or equal to 1.",
        ),
        (
            _set(("payoff_binding", "horizon_bars"), True),
            "invalid_payoff_horizon",
            "execution_report.payoff_binding.horizon_bars must be an integer greater than or equal to 1.",
        ),
        (
            _drop(("payoff_binding", "adjustments")),
            "adjustments_required",
            "execution_report.payoff_binding.adjustments is required.",
        ),
        (
            _set(("payoff_binding", "adjustments"), {}),
            "invalid_adjustments",
            "execution_report.payoff_binding.adjustments must be a list.",
        ),
        (
            _set(("asset_columns",), ["unexpected"]),
            "asset_columns_forbidden",
            "execution_report.asset_columns is forbidden for bar_close_vector.",
        ),
    ],
)
def test_report_and_payoff_binding_failures_are_specific(mutate, code, message):
    raw = deepcopy(_vector_report())
    mutate(raw)

    assert parse_execution_report(raw) == ExecutionTypingError(code, message)


@pytest.mark.parametrize(
    ("adjustments", "code", "message"),
    [
        (
            ["not-an-object"],
            "invalid_adjustment",
            "execution_report.payoff_binding.adjustments[0] must be a JSON object.",
        ),
        (
            [{1: "bad-key"}],
            "invalid_adjustment",
            "execution_report.payoff_binding.adjustments[0] field names must be strings.",
        ),
        (
            [{"series": "funding", "op": "subtract", "extra": 1}],
            "unknown_field",
            "execution_report.payoff_binding.adjustments[0] contains unknown field 'extra'.",
        ),
        (
            [{"op": "subtract"}],
            "adjustment_series_required",
            "execution_report.payoff_binding.adjustments[0].series is required.",
        ),
        (
            [{"series": " ", "op": "subtract"}],
            "invalid_adjustment_series",
            "execution_report.payoff_binding.adjustments[0].series must be a non-empty string.",
        ),
        (
            [{"series": "funding"}],
            "adjustment_op_required",
            "execution_report.payoff_binding.adjustments[0].op is required.",
        ),
        (
            [{"series": "funding", "op": "add"}],
            "invalid_adjustment_op",
            "execution_report.payoff_binding.adjustments[0].op must be 'subtract'.",
        ),
        (
            [{"series": "funding", "op": []}],
            "invalid_adjustment_op",
            "execution_report.payoff_binding.adjustments[0].op must be 'subtract'.",
        ),
    ],
)
def test_adjustment_failures_are_specific(adjustments, code, message):
    raw = _vector_report()
    raw["payoff_binding"]["adjustments"] = adjustments

    assert parse_execution_report(raw) == ExecutionTypingError(code, message)


@pytest.mark.parametrize(
    ("asset_columns", "code", "message"),
    [
        (
            None,
            "invalid_asset_columns",
            "execution_report.asset_columns must be a non-empty list of strings.",
        ),
        (
            [],
            "invalid_asset_columns",
            "execution_report.asset_columns must be a non-empty list of strings.",
        ),
        (
            ["asset", ""],
            "invalid_asset_columns",
            "execution_report.asset_columns must contain only non-empty strings.",
        ),
        (
            ["asset", "asset"],
            "duplicate_asset_columns",
            "execution_report.asset_columns must not contain duplicates.",
        ),
    ],
)
def test_matrix_asset_column_failures_are_specific(asset_columns, code, message):
    raw = _vector_report()
    raw["strategy_shape"] = "bar_close_matrix"
    raw["asset_columns"] = asset_columns

    assert parse_execution_report(raw) == ExecutionTypingError(code, message)


def test_matrix_requires_asset_columns():
    raw = _vector_report()
    raw["strategy_shape"] = "bar_close_matrix"
    raw.pop("asset_columns")

    assert parse_execution_report(raw) == ExecutionTypingError(
        "asset_columns_required",
        "execution_report.asset_columns is required for bar_close_matrix.",
    )


@pytest.mark.parametrize(
    ("field", "value", "code", "message"),
    [
        (
            "decision_lag_bars",
            0,
            "decision_lag_forbidden",
            "execution_report.decision_lag_bars is forbidden for fill_ledger.",
        ),
        (
            "payoff_binding",
            {},
            "payoff_binding_forbidden",
            "execution_report.payoff_binding is forbidden for fill_ledger.",
        ),
        (
            "asset_columns",
            ["asset"],
            "asset_columns_forbidden",
            "execution_report.asset_columns is forbidden for fill_ledger.",
        ),
    ],
)
def test_fill_ledger_forbids_bar_close_fields(field, value, code, message):
    raw = {
        "schema_version": 1,
        "strategy_shape": "fill_ledger",
        "timing_convention": "decision_indexed",
        field: value,
    }

    assert parse_execution_report(raw) == ExecutionTypingError(code, message)


def test_parse_is_deterministic_across_mapping_and_json_key_order():
    raw = _vector_report()
    reversed_json = json.dumps(dict(reversed(list(raw.items()))))

    first = parse_execution_report(raw)
    repeated = parse_execution_report(deepcopy(raw))
    reordered = parse_execution_report(reversed_json)

    assert first == repeated == reordered


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ({"execution_typing": 1}, True),
        ({"execution_typing": True}, False),
        ({"execution_typing": 2}, False),
        ({"execution_typing": "1"}, False),
        ({}, False),
        (None, False),
    ],
)
def test_spec_declares_typing_is_strict(spec, expected):
    assert spec_declares_typing(spec) is expected

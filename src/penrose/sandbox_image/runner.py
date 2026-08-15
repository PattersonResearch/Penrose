"""Minimal child process for the untrusted-extension container.

This file is copied into the reviewed image at build time. It is not generated
or modified by the Penrose runtime.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import resource
import re
import sys
from collections.abc import ItemsView, ValuesView
from pathlib import Path

import numpy as np
import pandas as pd


INPUT = Path("/work/in")
OUTPUT = Path("/work/out")
MODULE = Path("/mod/impl.py")
ENGINE = Path("/opt/penrose-sandbox/engine")
MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_JSON_BYTES = 64 * 1024
MAX_OUTPUT_COLUMNS = 64
MAX_ACCESS_RECORDS = 4096
MAX_ACCESS_NAME_CHARS = 256
OUTPUT_ROW_MULTIPLIER = 4
OUTPUT_ROW_MIN_FLOOR = 10_000
OUTPUT_ROW_ABSOLUTE_CAP = 5_000_000
OUTPUT_CONTRACT_FAILURE_KIND = "output_contract_violation"

_KEY_FILLER = {"usd", "close", "px", "last", "value", "series", "the", "rate"}


class OutputContractViolation(Exception):
    """A generated module returned a carrier unsafe to serialize."""


def _key_tokens(name, *, drop_filler):
    value = (name or "").lower().strip()
    if "." in value:
        value = value.split(".")[-1]
    tokens = [token for token in re.split(r"[^a-z0-9]+", value) if token]
    if drop_filler:
        tokens = [token for token in tokens if token not in _KEY_FILLER]
    return tokens


def _norm_key(name):
    return "_".join(sorted(_key_tokens(name, drop_filler=True)))


def _has_qualifier_sibling(hit, all_keys):
    base = set(_key_tokens(hit, drop_filler=True))
    if not base:
        return False
    for other in all_keys:
        if other == hit:
            continue
        other_tokens = set(_key_tokens(other, drop_filler=False))
        if base.issubset(other_tokens) and len(other_tokens - base) == 1:
            return True
    return False


def _unique_alias_hit(target, index, all_keys):
    direct = index.get(target) or []
    if len(direct) == 1:
        hit = direct[0]
        return None if _has_qualifier_sibling(hit, all_keys) else hit
    if direct:
        return None
    target_parts = target.split("_")
    if len(target_parts) < 2:
        return None
    hits = []
    for normalized, keys in index.items():
        if len(keys) != 1:
            continue
        normalized_parts = normalized.split("_")
        if len(normalized_parts) < 2:
            continue
        if (normalized.startswith(f"{target}_") or normalized.endswith(f"_{target}")
                or target.startswith(f"{normalized}_") or target.endswith(f"_{normalized}")):
            hits.append(keys[0])
    if len(set(hits)) != 1:
        return None
    hit = hits[0]
    return None if _has_qualifier_sibling(hit, all_keys) else hit


class _Series:
    def __init__(self, data, provenance, name=None):
        self.name = name
        self.data = data
        self.available = True
        self.provenance = provenance


class _TrackingItemsView(ItemsView):
    def __iter__(self):
        for key in self._mapping:
            yield key, self._mapping[key]


class _TrackingValuesView(ValuesView):
    def __iter__(self):
        for key in self._mapping:
            yield self._mapping[key]


class _TrackingSeriesMapping(dict):
    """Runner-owned mapping that records only successful value reads."""

    def __init__(self, on_read):
        super().__init__()
        self.__on_read = on_read

    def __getitem__(self, key):
        value = dict.__getitem__(self, key)
        self.__on_read(key, key)
        return value

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return self[key]
        return default

    def items(self):
        return _TrackingItemsView(self)

    def values(self):
        return _TrackingValuesView(self)


class _Bundle:
    def __init__(self):
        self.__accesses = set()
        self.__norm_index = None
        self.__norm_index_keys = None
        self.series = _TrackingSeriesMapping(self._record)

    def _record(self, requested_name, resolved_key):
        requested = str(requested_name)
        resolved = str(resolved_key)
        if len(requested) > MAX_ACCESS_NAME_CHARS or len(resolved) > MAX_ACCESS_NAME_CHARS:
            raise ValueError("series access name exceeded the runner capture bound")
        self.__accesses.add((requested, resolved))
        if len(self.__accesses) > MAX_ACCESS_RECORDS:
            raise ValueError("series access capture exceeded the runner record bound")

    def get(self, name):
        # Bundle-level resolution records the requested-to-canonical mapping itself.
        # Bypass the mapping hook here so an alias read does not also create a false
        # canonical-to-canonical record.
        series = dict.get(self.series, name)
        if series is not None:
            _Bundle._record(self, name, name)
            return series
        if not name:
            return None
        target = _norm_key(name)
        if not target:
            return None
        keys = frozenset(self.series)
        if self.__norm_index is None or self.__norm_index_keys != keys:
            index = {}
            for key in self.series:
                normalized = _norm_key(key)
                if normalized:
                    index.setdefault(normalized, []).append(key)
            self.__norm_index = index
            self.__norm_index_keys = keys
        hit = _unique_alias_hit(target, self.__norm_index, keys)
        if hit:
            _Bundle._record(self, name, hit)
            return dict.get(self.series, hit)
        return None

    def access_document(self):
        return {
            "schema_version": 1,
            "reads": [
                {"requested_name": requested, "resolved_key": resolved}
                for requested, resolved in sorted(self.__accesses)
            ],
        }


def _write_access_document(value):
    (OUTPUT / "access.json").write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )


def _max_output_rows(max_input_len):
    scaled = math.ceil(OUTPUT_ROW_MULTIPLIER * max(0, int(max_input_len)))
    return min(OUTPUT_ROW_ABSOLUTE_CAP, max(scaled, OUTPUT_ROW_MIN_FLOOR))


def _validate_index(name, value):
    if len(value.index) != len(value):
        raise OutputContractViolation(
            f"output {name!r}: index length {len(value.index)} does not match "
            f"value length {len(value)}"
        )
    if not value.index.is_unique:
        raise OutputContractViolation(f"output {name!r}: index must be unique")
    if not value.index.is_monotonic_increasing:
        raise OutputContractViolation(
            f"output {name!r}: index must be monotonically increasing"
        )


def _validate_finite(name, value):
    try:
        numbers = pd.to_numeric(value, errors="raise").to_numpy(
            dtype="float64", na_value=np.nan
        )
        finite = np.isfinite(numbers).all()
    except (TypeError, ValueError, OverflowError):
        finite = False
    if not finite:
        raise OutputContractViolation(f"output {name!r}: values must all be finite numbers")


def _validate_series(name, value, max_rows):
    try:
        series = pd.Series(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OutputContractViolation(
            f"output series {name!r}: could not be represented as a one-dimensional series"
        ) from exc
    if len(series) > max_rows:
        raise OutputContractViolation(
            f"output series {name!r}: {len(series)} rows exceeds cap {max_rows} "
            "(expected about one row per input observation; likely a runaway/Cartesian module)"
        )
    _validate_index(f"series {name}", series)
    _validate_finite(f"series {name}", series)
    return series


def _validate_frame(name, value, max_rows):
    try:
        frame = pd.DataFrame(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OutputContractViolation(
            f"output frame {name!r}: could not be represented as a rectangular frame"
        ) from exc
    if len(frame) > max_rows:
        raise OutputContractViolation(
            f"output frame {name!r}: {len(frame)} rows exceeds cap {max_rows} "
            "(expected about one row per input observation; likely a runaway/Cartesian module)"
        )
    _validate_index(f"frame {name}", frame)
    if not frame.columns.is_unique:
        raise OutputContractViolation(f"output frame {name!r}: columns must be unique")
    for column in frame.columns:
        _validate_finite(f"frame {name}.{column}", frame[column])
    return frame


def _validate_position_carrier(name, value, max_rows):
    if isinstance(value, pd.DataFrame):
        position = _validate_frame(name, value, max_rows)
        if (
            not 1 <= len(position.columns) <= MAX_OUTPUT_COLUMNS
            or any(
                not isinstance(column, str)
                or not column
                or len(column) > 128
                or column == "t"
                for column in position.columns
            )
        ):
            raise OutputContractViolation(
                f"output position {name!r}: columns violate the typed carrier bounds"
            )
        return position
    return _validate_series(name, value, max_rows)


def _validate_fill_ledger(value, max_rows):
    try:
        frame = pd.DataFrame(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OutputContractViolation(
            "output frame 'fill_ledger': could not be represented as a rectangular frame"
        ) from exc
    if len(frame) > max_rows:
        raise OutputContractViolation(
            f"output frame 'fill_ledger': {len(frame)} rows exceeds cap {max_rows} "
            "(expected about one row per input observation; likely a runaway/Cartesian module)"
        )
    if (
        not 1 <= len(frame.columns) <= MAX_OUTPUT_COLUMNS
        or not frame.columns.is_unique
        or any(
            not isinstance(column, str) or not column or len(column) > 128
            for column in frame.columns
        )
    ):
        raise OutputContractViolation(
            "output frame 'fill_ledger': columns violate the typed carrier bounds"
        )
    return frame


def _validate_execution_report(value):
    if not isinstance(value, dict):
        raise OutputContractViolation(
            "output 'execution_report': value must be a JSON object"
        )
    try:
        payload = json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise OutputContractViolation(
            "output 'execution_report': value must be JSON serializable"
        ) from exc
    if len(payload) > MAX_JSON_BYTES:
        raise OutputContractViolation(
            f"output 'execution_report': {len(payload)} bytes exceeds cap {MAX_JSON_BYTES}"
        )
    return payload


def _validated_outputs(result, max_input_len):
    # Shape-only admission: inspect no performance statistic and validate every
    # carrier before the first CSV is opened.
    max_rows = _max_output_rows(max_input_len)
    validated = {}
    for key in ("net", "positions", "payoff", "position_signed"):
        if result.get(key) is not None:
            validated[key] = _validate_series(key, result[key], max_rows)
    if result.get("wf_frame") is not None:
        validated["wf_frame"] = _validate_frame("wf_frame", result["wf_frame"], max_rows)
    for key in ("target_position", "executed_position"):
        if result.get(key) is not None:
            validated[key] = _validate_position_carrier(key, result[key], max_rows)
    if result.get("fill_ledger") is not None:
        validated["fill_ledger"] = _validate_fill_ledger(result["fill_ledger"], max_rows)
    if result.get("execution_report") is not None:
        validated["execution_report"] = _validate_execution_report(
            result["execution_report"]
        )
    return validated


def _write_series(name, series):
    with (OUTPUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("t", "v"))
        writer.writerows((str(timestamp), item) for timestamp, item in series.items())


def _write_frame(frame):
    frame.to_csv(OUTPUT / "wf_frame.csv", index=False, lineterminator="\n")


def _write_position_carrier(name, position):
    if isinstance(position, pd.DataFrame):
        position.to_csv(
            OUTPUT / f"{name}.csv",
            index=True,
            index_label="t",
            lineterminator="\n",
        )
    else:
        _write_series(name, position)


def _write_fill_ledger(frame):
    frame.to_csv(OUTPUT / "fill_ledger.csv", index=False, lineterminator="\n")


def _write_execution_report(payload):
    (OUTPUT / "execution_report.json").write_bytes(payload)


def _load_module():
    spec = importlib.util.spec_from_file_location("penrose_untrusted_extension", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reproduce_verdict(manifest):
    callable_name = str(manifest.get("callable") or "")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", callable_name):
        raise ValueError("invalid reproduction callable")
    inputs = {}
    for name, relative in manifest.get("inputs", {}).items():
        path = INPUT / relative
        value = json.loads(path.read_text(encoding="utf-8"))
        observations = value.get("observations") if isinstance(value, dict) else None
        if value.get("schema_version") != 1 or not isinstance(observations, list):
            raise ValueError("invalid reproduction input")
        if isinstance(value.get("series_metadata"), dict):
            inputs[name] = value
        else:
            inputs[name] = {str(item[0]): item[1] for item in observations}
    sys.path.insert(0, str(ENGINE))
    function = getattr(_load_module(), callable_name)
    result = function(inputs, manifest.get("parameters") or {})
    verdict = result.get("verdict") if isinstance(result, dict) else result
    access = result.get("series_access") if isinstance(result, dict) else None
    if access is not None:
        _write_access_document({"schema_version": 1, "reads": access})
    output = {"ok": isinstance(verdict, str), "verdict": verdict}
    if not output["ok"]:
        output = {"ok": False, "reason": "reproduction returned no verdict"}
    (OUTPUT / "verdict.json").write_text(
        json.dumps(output, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )


def main():
    # Defense in depth over Docker's process/file limits.
    _, inherited_file_hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    bounded_file_limit = (
        MAX_FILE_BYTES
        if inherited_file_hard == resource.RLIM_INFINITY
        else min(MAX_FILE_BYTES, inherited_file_hard)
    )
    resource.setrlimit(resource.RLIMIT_FSIZE, (bounded_file_limit, inherited_file_hard))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    reproduction_path = INPUT / "reproduction.json"
    if reproduction_path.is_file():
        manifest = json.loads(reproduction_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or manifest.get("mode") != "reproduce_verdict":
            raise ValueError("invalid reproduction manifest")
        _reproduce_verdict(manifest)
        return

    manifest = json.loads((INPUT / "manifest.json").read_text(encoding="utf-8"))
    bundle = _Bundle()
    max_input_len = 0
    for name, metadata in manifest["series"].items():
        if metadata.get("format") == "penrose.series.v1":
            sys.path.insert(0, str(ENGINE))
            from penrose.pipeline.reproducibility import series_from_canonical

            document = json.loads(
                (INPUT / f"series__{metadata['idx']}.json").read_text(encoding="utf-8")
            )
            data = series_from_canonical(document)
        else:
            frame = pd.read_parquet(INPUT / f"series__{metadata['idx']}.parquet")
            data = pd.Series(frame["v"].values, index=pd.to_datetime(frame["t"]))
        bundle.series[name] = _Series(data, metadata.get("provenance", ""), name=name)
        max_input_len = max(max_input_len, len(data))

    claim_values = json.loads((INPUT / "claim.json").read_text(encoding="utf-8"))
    claim = type("Claim", (), {})()
    for key, value in claim_values.items():
        setattr(claim, key, value)

    module = _load_module()
    result = module.run(bundle, claim, manifest["cost_frac"])

    # The reviewed runner overwrites the fixed output only after untrusted run()
    # returns.  A module-authored access.json is therefore never authoritative.
    _write_access_document(_Bundle.access_document(bundle))

    output = {"ok": bool(isinstance(result, dict) and result.get("ok"))}
    if output["ok"]:
        try:
            validated = _validated_outputs(result, max_input_len)
            for key in ("net", "positions", "payoff", "position_signed"):
                if key in validated:
                    _write_series(key, validated[key])
            if "wf_frame" in validated:
                _write_frame(validated["wf_frame"])
            for key in ("target_position", "executed_position"):
                if key in validated:
                    _write_position_carrier(key, validated[key])
            if "fill_ledger" in validated:
                _write_fill_ledger(validated["fill_ledger"])
            if "execution_report" in validated:
                _write_execution_report(validated["execution_report"])
            output.update(
                bars_per_year=float(result.get("bars_per_year", 0) or 0),
                n_trades=int(result.get("n_trades", 0) or 0),
                outputs=list(validated),
            )
        except OutputContractViolation as exc:
            output = {
                "ok": False,
                "failure_kind": OUTPUT_CONTRACT_FAILURE_KIND,
                "reason": f"output-contract violation: {exc}",
            }
    else:
        reason = ((result or {}).get("reason", "module returned not-ok")
                  if isinstance(result, dict) else "module returned non-dict")
        output["reason"] = str(reason)[:300]
    (OUTPUT / "result.json").write_text(
        json.dumps(output, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

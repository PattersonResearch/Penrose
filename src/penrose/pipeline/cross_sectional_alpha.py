"""Deterministic WorldQuant-style cross-sectional formulaic alpha executor."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from penrose.data.contract import Series


class CrossSectionalAlphaError(ValueError):
    """Raised for invalid cross-sectional alpha syntax or semantics."""


UNIVERSE = ("btc", "eth", "sol", "bnb", "xrp", "doge")
FIELDS = {"open", "high", "low", "close", "volume", "vwap", "returns", "cap"}
TIME_FUNCS = {
    "delay", "delta", "sum", "product", "stddev", "ts_min", "ts_max",
    "ts_argmax", "ts_argmin", "ts_rank", "correlation", "covariance", "decay_linear",
}
ALLOWED_FUNCS = TIME_FUNCS | {
    "rank", "scale", "abs", "log", "sign", "signedpower", "min", "max", "ternary",
}
FUNC_ARITY = {
    "rank": (1, 1),
    "scale": (1, 2),
    "abs": (1, 1),
    "log": (1, 1),
    "sign": (1, 1),
    "signedpower": (2, 2),
    "min": (2, 2),
    "max": (2, 2),
    "delay": (2, 2),
    "delta": (2, 2),
    "sum": (2, 2),
    "product": (2, 2),
    "stddev": (2, 2),
    "ts_min": (2, 2),
    "ts_max": (2, 2),
    "ts_argmax": (2, 2),
    "ts_argmin": (2, 2),
    "ts_rank": (2, 2),
    "correlation": (3, 3),
    "covariance": (3, 3),
    "decay_linear": (2, 2),
    "ternary": (3, 3),
}


@dataclass(frozen=True)
class Node:
    kind: str
    value: Any = None
    args: tuple["Node", ...] = ()


@dataclass(frozen=True)
class Token:
    kind: str
    text: str


TOKEN_PATTERN = (
    r"\s*(?:(\d+(?:\.\d*)?|\.\d+)|([A-Za-z_][A-Za-z0-9_\.]*)|"
    r"(<=|>=|==|!=|\|\||&&|[+\-*/^(),?:<>]))"
)


def _tokens(text: str) -> list[Token]:
    out: list[Token] = []
    pos = 0
    while pos < len(text):
        m = re.match(TOKEN_PATTERN, text[pos:])
        if not m:
            raise CrossSectionalAlphaError(f"formula syntax error near {text[pos:pos + 20]!r}")
        pos += m.end()
        if m.group(1) is not None:
            out.append(Token("num", m.group(1)))
        elif m.group(2) is not None:
            out.append(Token("id", m.group(2)))
        else:
            out.append(Token("op", m.group(3)))
    out.append(Token("eof", ""))
    return out


class Parser:
    def __init__(self, text: str):
        self.tokens = _tokens(text)
        self.i = 0

    def peek(self) -> Token:
        return self.tokens[self.i]

    def take(self, text: str | None = None) -> Token:
        tok = self.peek()
        if text is not None and tok.text != text:
            raise CrossSectionalAlphaError(f"expected {text!r}, got {tok.text!r}")
        self.i += 1
        return tok

    def parse(self) -> Node:
        expr = self.ternary()
        if self.peek().kind != "eof":
            raise CrossSectionalAlphaError(f"unexpected token {self.peek().text!r}")
        return expr

    def ternary(self) -> Node:
        cond = self.logical_or()
        if self.peek().text == "?":
            self.take("?")
            yes = self.ternary()
            self.take(":")
            no = self.ternary()
            return Node("call", "ternary", (cond, yes, no))
        return cond

    def logical_or(self) -> Node:
        node = self.logical_and()
        while self.peek().text == "||":
            op = self.take().text
            node = Node("bin", op, (node, self.logical_and()))
        return node

    def logical_and(self) -> Node:
        node = self.compare()
        while self.peek().text == "&&":
            op = self.take().text
            node = Node("bin", op, (node, self.compare()))
        return node

    def compare(self) -> Node:
        node = self.add()
        while self.peek().text in {"<", ">", "<=", ">=", "==", "!="}:
            op = self.take().text
            node = Node("bin", op, (node, self.add()))
        return node

    def add(self) -> Node:
        node = self.mul()
        while self.peek().text in {"+", "-"}:
            op = self.take().text
            node = Node("bin", op, (node, self.mul()))
        return node

    def mul(self) -> Node:
        node = self.power()
        while self.peek().text in {"*", "/"}:
            op = self.take().text
            node = Node("bin", op, (node, self.power()))
        return node

    def power(self) -> Node:
        node = self.unary()
        if self.peek().text == "^":
            self.take("^")
            node = Node("call", "signedpower", (node, self.power()))
        return node

    def unary(self) -> Node:
        if self.peek().text == "-":
            self.take("-")
            return Node("neg", None, (self.unary(),))
        return self.primary()

    def primary(self) -> Node:
        tok = self.peek()
        if tok.kind == "num":
            self.take()
            value = float(tok.text)
            if not math.isfinite(value):
                raise CrossSectionalAlphaError("constants must be finite")
            return Node("num", value)
        if tok.kind == "id":
            name = self.take().text
            low = name.lower()
            if self.peek().text == "(":
                if low == "indneutralize":
                    raise CrossSectionalAlphaError("indneutralize unsupported for crypto cross-section")
                self.take("(")
                args = []
                if self.peek().text != ")":
                    while True:
                        args.append(self.ternary())
                        if self.peek().text != ",":
                            break
                        self.take(",")
                self.take(")")
                if "." in low:
                    raise CrossSectionalAlphaError(f"unsupported namespace {name}")
                if low not in ALLOWED_FUNCS:
                    raise CrossSectionalAlphaError(f"unsupported function {name}")
                mn, mx = FUNC_ARITY[low]
                if not (mn <= len(args) <= mx):
                    raise CrossSectionalAlphaError(f"{low} expects {mn if mn == mx else f'{mn}-{mx}'} arguments")
                return Node("call", low, tuple(args))
            if "." in low:
                raise CrossSectionalAlphaError(f"unsupported name {name}")
            if low == "indneutralize":
                raise CrossSectionalAlphaError("indneutralize unsupported for crypto cross-section")
            return Node("name", low)
        if tok.text == "(":
            self.take("(")
            node = self.ternary()
            self.take(")")
            return node
        raise CrossSectionalAlphaError(f"unexpected token {tok.text!r}")


def parse_formula(formula: str) -> Node:
    text = str(formula or "").strip()
    if not text:
        raise CrossSectionalAlphaError("missing alpha formula")
    try:
        return Parser(text).parse()
    except RecursionError as exc:
        raise CrossSectionalAlphaError("formula too deeply nested") from exc


def referenced_fields(formula: str) -> set[str]:
    root = parse_formula(formula)
    out: set[str] = set()

    def walk(node: Node) -> None:
        if node.kind == "name":
            name = str(node.value)
            if name.startswith("adv") and name[3:].isdigit():
                out.add(name)
            elif name in FIELDS:
                out.add(name)
            else:
                raise CrossSectionalAlphaError(f"unknown field {name}")
        for arg in node.args:
            walk(arg)

    walk(root)
    return out


def validate_formula(formula: str) -> None:
    referenced_fields(formula)


def _window(value: Any, func: str) -> int:
    if isinstance(value, pd.DataFrame):
        if value.shape != (1, 1) or not np.isfinite(value.iloc[0, 0]):
            raise CrossSectionalAlphaError(f"{func} window must be scalar")
        value = float(value.iloc[0, 0])
    if isinstance(value, bool):
        raise CrossSectionalAlphaError(f"{func} window must be > 0")
    try:
        n = int(float(value))
    except (TypeError, ValueError) as exc:
        raise CrossSectionalAlphaError(f"{func} window must be > 0") from exc
    if n <= 0:
        raise CrossSectionalAlphaError(f"{func} window must be > 0")
    return n


def _frame(value: Any, index: pd.DatetimeIndex, columns: list[str]) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.reindex(index=index, columns=columns).astype("float64")
    return pd.DataFrame(float(value), index=index, columns=columns)


def _rank_row(row: pd.Series) -> pd.Series:
    vals = row.to_numpy(dtype="float64")
    valid = np.isfinite(vals)
    out = np.full(len(vals), np.nan)
    n = int(valid.sum())
    if n == 0:
        return pd.Series(out, index=row.index)
    order = np.argsort(vals[valid], kind="mergesort")
    ranks = np.empty(n, dtype="float64")
    ranks[order] = 0.5 if n == 1 else np.arange(n, dtype="float64") / float(n - 1)
    out[np.where(valid)[0]] = ranks
    return pd.Series(out, index=row.index)


def cs_rank(x: pd.DataFrame) -> pd.DataFrame:
    return x.apply(_rank_row, axis=1)


def _scale(x: pd.DataFrame, a: float) -> pd.DataFrame:
    denom = x.abs().sum(axis=1, min_count=1).replace(0.0, np.nan)
    return x.mul(float(a), axis=0).div(denom, axis=0)


def _rolling_rank_current(values: np.ndarray) -> float:
    if not np.all(np.isfinite(values)):
        return np.nan
    n = len(values)
    if n == 1:
        return 0.5
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype="float64")
    ranks[order] = np.arange(n, dtype="float64")
    return float(ranks[-1] / (n - 1))


def _arg_extreme(values: np.ndarray, which: str) -> float:
    # ts_argmax/ts_argmin convention: the window is chronological (values[0]=oldest, values[-1]=today),
    # so the returned index is 0=OLDEST bar in the window, d-1=today. This matches the common open-source
    # Alpha-101 replication (`rolling(d).apply(np.argmax)`). NB: this is a reflection-sensitive operator —
    # a flipped convention would sign-flip any argmax/argmin alpha (pinned by test_ts_argmax_convention).
    if not np.all(np.isfinite(values)):
        return np.nan
    return float(np.argmax(values) if which == "max" else np.argmin(values))


def _bars_per_year(index) -> float:
    """Observations per calendar year from the actual bar cadence (365 for 24/7 crypto, ~252 for equities)."""
    try:
        if len(index) < 2:
            return 252.0
        span_days = (index[-1] - index[0]).days
        if span_days <= 0:
            return 252.0
        return round(len(index) / (span_days / 365.25), 1)
    except Exception:  # noqa: BLE001 — never break the executor over annualization
        return 252.0


def _decay(values: np.ndarray) -> float:
    if not np.all(np.isfinite(values)):
        return np.nan
    n = len(values)
    # Canonical WQ/Kakushadze decay_linear: MOST-RECENT sample gets the highest weight (n), decaying to 1
    # for the oldest. `values` is chronological (values[-1] = newest), so weights ascend 1..n.
    weights = np.arange(1, n + 1, dtype="float64")
    return float(np.dot(values, weights) / weights.sum())


def _eval(node: Node, env: dict[str, pd.DataFrame], index: pd.DatetimeIndex, columns: list[str]):
    if node.kind == "num":
        return float(node.value)
    if node.kind == "name":
        name = str(node.value)
        if name not in env:
            raise CrossSectionalAlphaError(f"unknown field {name}")
        return env[name]
    if node.kind == "neg":
        return -_eval(node.args[0], env, index, columns)
    if node.kind == "bin":
        left = _eval(node.args[0], env, index, columns)
        right = _eval(node.args[1], env, index, columns)
        lf, rf = _frame(left, index, columns), _frame(right, index, columns)
        op = str(node.value)
        if op == "+":
            return lf + rf
        if op == "-":
            return lf - rf
        if op == "*":
            return lf * rf
        if op == "/":
            return lf / rf
        if op == "<":
            return (lf < rf).astype("float64")
        if op == ">":
            return (lf > rf).astype("float64")
        if op == "<=":
            return (lf <= rf).astype("float64")
        if op == ">=":
            return (lf >= rf).astype("float64")
        if op == "==":
            return (lf == rf).astype("float64")
        if op == "!=":
            return (lf != rf).astype("float64")
        if op == "||":
            return ((lf != 0.0) | (rf != 0.0)).astype("float64")
        if op == "&&":
            return ((lf != 0.0) & (rf != 0.0)).astype("float64")
    if node.kind == "call":
        func = str(node.value)
        args = [_eval(arg, env, index, columns) for arg in node.args]
        if func == "rank":
            return cs_rank(_frame(args[0], index, columns))
        if func == "scale":
            a = float(args[1]) if len(args) > 1 else 1.0
            return _scale(_frame(args[0], index, columns), a)
        if func == "abs":
            return _frame(args[0], index, columns).abs()
        if func == "log":
            return np.log(_frame(args[0], index, columns))
        if func == "sign":
            return np.sign(_frame(args[0], index, columns))
        if func == "signedpower":
            x = _frame(args[0], index, columns)
            return np.sign(x) * np.power(np.abs(x), _frame(args[1], index, columns))
        if func == "min":
            return pd.DataFrame(
                np.minimum(_frame(args[0], index, columns), _frame(args[1], index, columns)),
                index=index, columns=columns,
            )
        if func == "max":
            return pd.DataFrame(
                np.maximum(_frame(args[0], index, columns), _frame(args[1], index, columns)),
                index=index, columns=columns,
            )
        if func == "ternary":
            cond = _frame(args[0], index, columns)
            return _frame(args[1], index, columns).where(cond != 0.0, _frame(args[2], index, columns))

        x = _frame(args[0], index, columns)
        d = _window(args[-1], func)
        if func == "delay":
            return x.shift(d)
        if func == "delta":
            return x - x.shift(d)
        if func == "sum":
            return x.rolling(d).sum()
        if func == "product":
            return x.rolling(d).apply(np.prod, raw=True)
        if func == "stddev":
            return x.rolling(d).std()
        if func == "ts_min":
            return x.rolling(d).min()
        if func == "ts_max":
            return x.rolling(d).max()
        if func == "ts_argmax":
            return x.rolling(d).apply(lambda v: _arg_extreme(v, "max"), raw=True)
        if func == "ts_argmin":
            return x.rolling(d).apply(lambda v: _arg_extreme(v, "min"), raw=True)
        if func == "ts_rank":
            return x.rolling(d).apply(_rolling_rank_current, raw=True)
        if func == "decay_linear":
            return x.rolling(d).apply(_decay, raw=True)
        if func == "correlation":
            y = _frame(args[1], index, columns)
            return x.rolling(d).corr(y)
        if func == "covariance":
            y = _frame(args[1], index, columns)
            return x.rolling(d).cov(y)
    raise CrossSectionalAlphaError(f"unsupported syntax {node.kind}")


def compute_alpha(formula: str, env: dict[str, pd.DataFrame]) -> pd.DataFrame:
    root = parse_formula(formula)
    if not env:
        raise CrossSectionalAlphaError("no alpha inputs")
    first = next(iter(env.values()))
    index = pd.DatetimeIndex(first.index)
    columns = list(first.columns)
    out = _eval(root, env, index, columns)
    alpha = _frame(out, index, columns).replace([np.inf, -np.inf], np.nan)
    return alpha


def _utc_series(raw: Any, name: str) -> pd.Series | None:
    if isinstance(raw, Series):
        raw = raw.data
    if raw is None or not isinstance(raw, pd.Series) or raw.empty:
        return None
    s = pd.to_numeric(raw, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return None
    s = s.sort_index(kind="mergesort")
    idx = pd.DatetimeIndex(s.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return pd.Series(s.to_numpy(dtype="float64"), index=idx, name=name)


def _series(bundle, name: str) -> pd.Series | None:
    got = bundle.get(name) if bundle is not None and callable(getattr(bundle, "get", None)) else None
    if not isinstance(got, Series):
        return None
    return _utc_series(got, name)


def _panel_from_names(bundle, names: dict[str, str], field: str) -> pd.DataFrame | None:
    cols = {}
    for coin, series_name in names.items():
        s = _series(bundle, series_name)
        if s is None:
            return None
        cols[coin] = s
    return pd.concat(cols, axis=1, join="inner").sort_index(kind="mergesort").rename_axis(columns=None)


def _field_names(spec: dict, universe: tuple[str, ...], field: str) -> dict[str, str]:
    declared = spec.get("field_series") if isinstance(spec.get("field_series"), dict) else {}
    if isinstance(declared.get(field), dict):
        return {c: str(declared[field].get(c) or "").strip() for c in universe}
    if field == "volume":
        return {c: f"{c}_perp_volume_daily" for c in universe}
    if field == "cap":
        return {c: f"crypto_{c}_mktcap" for c in universe}
    return {c: f"{c}_perp_{field}_daily_5y" for c in universe}


def _build_env(spec: dict, bundle, fields: set[str]) -> tuple[dict[str, pd.DataFrame], list[str], str]:
    universe = tuple(str(x).lower() for x in (spec.get("universe") or UNIVERSE))
    missing: list[str] = []
    panels: dict[str, pd.DataFrame] = {}

    need_base = set(fields)
    if "returns" in fields or any(f.startswith("adv") for f in fields):
        need_base.add("close")
    if any(f.startswith("adv") for f in fields):
        need_base.add("volume")
    if "vwap" in fields:
        need_base.update({"high", "low", "close"})

    for field in sorted(f for f in need_base if f in {"open", "high", "low", "close", "volume", "cap"}):
        names = _field_names(spec, universe, field)
        absent = [c for c, nm in names.items() if not nm or _series(bundle, nm) is None]
        if absent:
            missing.append(f"{field}: " + ", ".join(f"{c}={names.get(c) or '(unset)'}" for c in absent))
            continue
        panel = _panel_from_names(bundle, names, field)
        if panel is None or panel.empty:
            missing.append(field)
        else:
            panels[field] = panel
    if missing:
        return {}, missing, ""

    env: dict[str, pd.DataFrame] = {}
    for field in sorted(fields):  # LOW-3: deterministic iteration order (set order is PYTHONHASHSEED-dependent)
        if field in panels:
            env[field] = panels[field]
        elif field == "returns":
            env[field] = panels["close"].pct_change()
        elif field == "vwap":
            env[field] = (panels["high"] + panels["low"] + panels["close"]) / 3.0
        elif field.startswith("adv") and field[3:].isdigit():
            d = int(field[3:])
            env[field] = (panels["close"] * panels["volume"]).rolling(d).mean()
        else:
            missing.append(field)
    common_index = None
    for frame in env.values():
        common_index = frame.index if common_index is None else common_index.intersection(frame.index)
    if common_index is None or len(common_index) == 0:
        return {}, ["no_common_alpha_dates"], ""
    env = {k: v.reindex(common_index).loc[:, list(universe)] for k, v in env.items()}
    prov = "catalog:6_perp_daily; vwap=(high+low+close)/3 disclosed approximation"
    return env, [], prov


def dollar_neutral_positions(alpha: pd.DataFrame) -> pd.DataFrame:
    def row_weights(row: pd.Series) -> pd.Series:
        valid = np.isfinite(row.to_numpy(dtype="float64"))
        out = pd.Series(0.0, index=row.index, dtype="float64")
        if int(valid.sum()) < 2:
            return out
        vals = row[valid].astype("float64")
        demeaned = vals - vals.mean()
        gross = float(demeaned.abs().sum())
        if gross <= 0.0 or not math.isfinite(gross):
            return out
        out.loc[vals.index] = demeaned / gross
        return out

    return alpha.apply(row_weights, axis=1)


@dataclass
class CrossSectionalAlphaModule:
    spec: dict
    claim_id: str
    strategy_class: str

    __auto_generated__ = False
    __file__ = __file__

    def __post_init__(self) -> None:
        self.__module_id__ = str(self.spec.get("module_id") or f"cross_sectional_alpha_{self.claim_id}")
        self.__strategy_class__ = self.strategy_class or "cross_sectional_alpha"
        self.__strategy_class_aliases__ = [self.__strategy_class__]
        self.__description__ = "Deterministic WorldQuant cross-sectional alpha executor."

    def run(self, bundle, claim, cost_frac):  # noqa: ARG002
        try:
            formula = str(self.spec.get("formula") or self.spec.get("alpha") or "").strip()
            fields = referenced_fields(formula)
            env, missing, provenance = _build_env(self.spec, bundle, fields)
            if missing:
                return {"ok": False, "reason": "data_unavailable: " + "; ".join(missing)}
            alpha = compute_alpha(formula, env)
            close = env["close"] if "close" in env else _build_env(self.spec, bundle, {"close"})[0].get("close")
            if close is None or close.empty:
                return {"ok": False, "reason": "data_unavailable: close"}
            rets = close.pct_change().reindex(alpha.index).replace([np.inf, -np.inf], np.nan)
            target = dollar_neutral_positions(alpha)
            positions = target.shift(1).fillna(0.0)
            turnover = positions.diff().abs().sum(axis=1).fillna(positions.abs().sum(axis=1))
            cost = turnover * float(cost_frac or 0.0)
            net = (positions * rets).sum(axis=1, min_count=1) - cost
            net = net.replace([np.inf, -np.inf], np.nan).dropna()
            if net.empty:
                return {"ok": False, "reason": "data_unavailable: no_finite_cross_sectional_alpha_trades"}
            executed_position = positions
            positions = positions.reindex(net.index).fillna(0.0)
            # Universe-agnostic annualization: derive bars/year from the actual bar cadence (crypto 24/7 -> ~365,
            # equities -> ~252), spec-overridable. A hardcoded 252 mis-annualized every crypto Sharpe by ~0.83x.
            bars_per_year = float(self.spec.get("bars_per_year") or _bars_per_year(net.index))
            return {
                "ok": True,
                "net": net.rename("cross_sectional_alpha_net"),
                "positions": positions,
                "bars_per_year": bars_per_year,
                "n_trades": int(len(net)),
                "payoff": rets.reindex(net.index),
                "position_signed": positions,
                "prices": close.reindex(net.index),
                "target_position": target,
                "executed_position": executed_position,
                "execution_report": {
                    "schema_version": 1,
                    "strategy_shape": "bar_close_matrix",
                    "timing_convention": "payoff_end_indexed",
                    "decision_lag_bars": 1,
                    "asset_columns": list(target.columns),
                    "payoff_binding": {
                        "series": "close",
                        "transform": "arith_return",
                        "horizon_bars": 1,
                        "adjustments": [],
                    },
                },
                "regime_schemes": {},
                "cross_sectional_alpha": {
                    "formula": formula,
                    "fields": sorted(fields),
                    "universe": list(positions.columns),
                    "provenance": provenance,
                    "cost_frac": float(cost_frac or 0.0),
                    "structural_execution_lag": 1,
                    "position_rule": "demean_cross_section_normalize_gross_1",
                },
            }
        except CrossSectionalAlphaError as exc:
            return {"ok": False, "reason": f"cross_sectional_alpha_invalid: {exc}"}
        except (TypeError, ValueError) as exc:
            return {"ok": False, "reason": f"cross_sectional_alpha_invalid: {exc}"}
        except RecursionError:
            return {"ok": False, "reason": "cross_sectional_alpha_invalid: formula too deeply nested"}


def build_module(spec: dict, claim) -> CrossSectionalAlphaModule:
    strategy_class = (
        str(spec.get("strategy_class") or "")
        or str(getattr(claim, "applicable_strategy_class", "") or "")
        or "cross_sectional_alpha"
    )
    return CrossSectionalAlphaModule(
        spec=dict(spec or {}),
        claim_id=str(getattr(claim, "claim_id", "") or "unknown"),
        strategy_class=strategy_class,
    )

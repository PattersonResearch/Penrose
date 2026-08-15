"""Decision-facing execution realism and optional captured-book replay.

Availability is deliberately separate from cost and the statistical verdict.
Captured books are optional: a replay is attached only when a frozen entry has
an at-or-before-entry snapshot for its market.  Missing books are therefore a
literal no-op, not a new data requirement.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol

import pandas as pd

from ..brain import Claim


BOOK_REPLAY_VERSION = "book-replay-v1"
BOOK_REPLAY_LIMITATION = (
    "book snapshots are not a trade tape: replay measures crossable liquidity "
    "and spread toll, but not fill toxicity or adverse selection; estimated "
    "execution cost is therefore a lower bound"
)


@dataclass(frozen=True)
class EntryIntent:
    """An order decision made only from the book visible at entry time."""

    tail: str
    buy_side: str
    opposite_book_side: str
    mid: float
    idealized_cost_per_unit: float


class ExecutionModel(Protocol):
    """Frozen strategy-facing seam used by historical execution adapters."""

    model_id: str

    def frozen_parameters(self) -> Mapping[str, Any]: ...

    def intent_at_entry(
        self, entry: Mapping[str, Any], snapshot: Sequence[Mapping[str, Any]],
    ) -> EntryIntent | None: ...

    def fee_per_unit(self, fill_cost: float) -> float: ...


@dataclass(frozen=True)
class BinaryTailFadeExecutionModel:
    """Kalshi-style binary tail fade, ported from weather_fade/fill_backtest.py."""

    cheap_tail_max: float = 0.10
    rich_tail_min: float = 0.90
    fee_rate: float = 0.07
    model_id: str = "binary-tail-fade-v1"

    def frozen_parameters(self) -> Mapping[str, Any]:
        return {
            "model_id": self.model_id,
            "cheap_tail_max": self.cheap_tail_max,
            "rich_tail_min": self.rich_tail_min,
            "fee_rate": self.fee_rate,
        }

    def intent_at_entry(
        self, entry: Mapping[str, Any], snapshot: Sequence[Mapping[str, Any]],
    ) -> EntryIntent | None:
        del entry
        yes_bid = _first_finite(snapshot, "yes_bid")
        yes_ask = _first_finite(snapshot, "yes_ask")
        if yes_bid is None:
            yes_bid = _best_bid(snapshot, "yes")
        if yes_ask is None:
            no_bid = _best_bid(snapshot, "no")
            yes_ask = None if no_bid is None else 1.0 - no_bid
        if yes_bid is None or yes_ask is None:
            return None
        mid = (yes_bid + yes_ask) / 2.0
        if 0.0 < mid <= self.cheap_tail_max:
            # Cheap YES tail => fade by buying NO, crossing resting YES bids.
            return EntryIntent("cheap", "no", "yes", mid, 1.0 - mid)
        if self.rich_tail_min <= mid < 1.0:
            # Rich YES tail => fade by buying YES, crossing resting NO bids.
            return EntryIntent("rich", "yes", "no", mid, mid)
        return None

    def fee_per_unit(self, fill_cost: float) -> float:
        return self.fee_rate * fill_cost * (1.0 - fill_cost)


def _records(table: Any) -> list[dict[str, Any]]:
    if table is None:
        return []
    if isinstance(table, pd.DataFrame):
        return [dict(row) for row in table.to_dict(orient="records")]
    if isinstance(table, Mapping):
        return [dict(table)]
    if isinstance(table, Iterable) and not isinstance(table, (str, bytes)):
        records = []
        for row in table:
            if not isinstance(row, Mapping):
                raise TypeError("book replay rows must be mappings")
            records.append(dict(row))
        return records
    raise TypeError("book replay input must be a DataFrame or iterable of mappings")


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        ts = pd.Timestamp(value)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC")
        return ts.isoformat()
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _sha256_json(value: Any) -> str:
    payload = json.dumps(
        _json_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def book_snapshot_content_hash(snapshots: Any) -> str:
    """Return an order-insensitive semantic hash for a captured depth table."""
    rows = [_json_value(row) for row in _records(snapshots)]
    rows.sort(key=lambda row: json.dumps(row, sort_keys=True, separators=(",", ":")))
    return _sha256_json({"version": BOOK_REPLAY_VERSION, "snapshots": rows})


def _market_id(row: Mapping[str, Any]) -> str:
    return str(row.get("market_id") or row.get("ticker") or "")


def _timestamp(row: Mapping[str, Any], *names: str) -> pd.Timestamp | None:
    value = next((row.get(name) for name in names if row.get(name) is not None), None)
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _first_finite(rows: Sequence[Mapping[str, Any]], name: str) -> float | None:
    for row in rows:
        value = _finite(row.get(name))
        if value is not None:
            return value
    return None


def _best_bid(rows: Sequence[Mapping[str, Any]], side: str) -> float | None:
    prices = [
        value for row in rows if str(row.get("side") or "").lower() == side
        for value in [_finite(row.get("price"))] if value is not None
    ]
    return max(prices) if prices else None


def _entry_hash_payload(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [_json_value(dict(entry)) for entry in entries]


def freeze_book_replay_strategy(
    entries: Any,
    execution_model: ExecutionModel,
    *,
    frozen_at: str,
    strategy_id: str = "frozen-strategy",
) -> dict[str, Any]:
    """Seal entries and execution parameters before captured books are tested."""
    rows = _records(entries)
    payload = {
        "version": BOOK_REPLAY_VERSION,
        "strategy_id": str(strategy_id),
        "frozen_at": str(frozen_at),
        "execution_model": _json_value(dict(execution_model.frozen_parameters())),
        "entries": _entry_hash_payload(rows),
    }
    return {**payload, "frozen_strategy_sha256": _sha256_json(payload)}


def _validate_freeze(frozen_strategy: Mapping[str, Any], model: ExecutionModel) -> list[dict]:
    payload = {
        key: frozen_strategy.get(key)
        for key in ("version", "strategy_id", "frozen_at", "execution_model", "entries")
    }
    if payload["version"] != BOOK_REPLAY_VERSION:
        raise ValueError("unsupported frozen book-replay strategy version")
    if frozen_strategy.get("frozen_strategy_sha256") != _sha256_json(payload):
        raise ValueError("frozen book-replay strategy content hash mismatch")
    if _json_value(dict(model.frozen_parameters())) != payload["execution_model"]:
        raise ValueError("execution model parameters differ from the frozen strategy")
    return _records(payload["entries"])


def _latest_snapshot(
    rows: Sequence[Mapping[str, Any]], market_id: str, entry_time: pd.Timestamp,
) -> list[dict[str, Any]]:
    candidates = []
    for row in rows:
        if _market_id(row) != market_id:
            continue
        ts = _timestamp(row, "snapshot_time", "timestamp")
        if ts is not None and ts <= entry_time:
            candidates.append((ts, row))
    if not candidates:
        return []
    latest = max(ts for ts, _row in candidates)
    return [dict(row) for ts, row in candidates if ts == latest]


def _crossable_fill(
    snapshot: Sequence[Mapping[str, Any]], opposite_side: str, intended_size: float,
) -> tuple[float, float | None]:
    levels = []
    for order, row in enumerate(snapshot):
        if str(row.get("side") or "").lower() != opposite_side:
            continue
        price = _finite(row.get("price"))
        quantity = _finite(row.get("qty") if row.get("qty") is not None else row.get("quantity"))
        if price is not None and quantity is not None and 0.0 <= price <= 1.0 and quantity > 0.0:
            levels.append((price, order, quantity))
    # Highest opposite-side bid is the cheapest executable fade contract.
    levels.sort(key=lambda item: (-item[0], item[1]))
    filled = 0.0
    spend = 0.0
    for price, _order, quantity in levels:
        take = min(intended_size - filled, quantity)
        if take <= 0.0:
            break
        filled += take
        spend += take * (1.0 - price)
    return filled, (spend / filled if filled > 0.0 else None)


def _outcome_value(entry: Mapping[str, Any], buy_side: str) -> float | None:
    result = str(entry.get("outcome") or entry.get("result") or "").strip().lower()
    if result not in {"yes", "no"}:
        return None
    return 1.0 if result == buy_side else 0.0


def _proxy_cost(entry: Mapping[str, Any], default: float | None) -> float | None:
    for name in (
        "proxy_cost_upper_per_unit", "proxy_c_u_per_unit",
        "predicted_spread_cost_per_unit", "cost_upper_bound_frac",
    ):
        value = _finite(entry.get(name))
        if value is not None and value >= 0.0:
            return value
    return default


def _quantile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    location = (len(ordered) - 1) * probability
    lower = int(math.floor(location))
    upper = int(math.ceil(location))
    if lower == upper:
        return ordered[lower]
    weight = location - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _distribution(values: Sequence[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 10) if values else None,
        "min": round(min(values), 10) if values else None,
        "p50": round(_quantile(values, 0.50), 10) if values else None,
        "p90": round(_quantile(values, 0.90), 10) if values else None,
        "p95": round(_quantile(values, 0.95), 10) if values else None,
        "max": round(max(values), 10) if values else None,
    }


def _bucket(value: float | None, boundaries: Sequence[tuple[float, str]], missing: str) -> str:
    if value is None:
        return missing
    for ceiling, label in boundaries:
        if value <= ceiling:
            return label
    return boundaries[-1][1].replace("<=", ">")


def _group_calibration(rows: Sequence[Mapping[str, Any]], field: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row[field]), []).append(row)
    result = []
    for label in sorted(grouped):
        group = grouped[label]
        fillable = [row for row in group if row["filled_qty"] > 0.0]
        comparable = [
            row for row in fillable
            if row["predicted_spread_cost_per_unit"] is not None
        ]
        actual = [row["actual_spread_cost_per_unit"] for row in comparable]
        predicted = [
            row["predicted_spread_cost_per_unit"] for row in comparable
        ]
        result.append({
            "bucket": label,
            "opportunities": len(group),
            "fill_rate": round(len(fillable) / len(group), 10),
            "partial_fill_rate": round(
                sum(bool(row["partial_fill"]) for row in group) / len(group), 10,
            ),
            "empty_side_frequency": round(
                sum(bool(row["empty_side"]) for row in group) / len(group), 10,
            ),
            "mean_actual_spread_cost_per_unit": (
                round(sum(actual) / len(actual), 10) if actual else None
            ),
            "mean_predicted_spread_cost_per_unit": (
                round(sum(predicted) / len(predicted), 10) if predicted else None
            ),
        })
    return result


def proxy_calibration_report(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare frozen C_U predictions with book costs; never changes config."""
    fillable = [row for row in rows if row["filled_qty"] > 0.0]
    comparable = [
        row for row in fillable if row["predicted_spread_cost_per_unit"] is not None
    ]
    actual = [row["actual_spread_cost_per_unit"] for row in comparable]
    predicted = [row["predicted_spread_cost_per_unit"] for row in comparable]
    residuals = [a - p for a, p in zip(actual, predicted)]
    count = len(rows)
    return {
        "status": "reported_not_applied",
        "opportunities": count,
        "comparable_fills": len(comparable),
        "actual_vs_predicted_spread_toll": {
            "mean_actual_spread_cost_per_unit": (
                round(sum(actual) / len(actual), 10) if actual else None
            ),
            "mean_actual_realistic_minus_idealized_net_per_unit": (
                round(-sum(actual) / len(actual), 10) if actual else None
            ),
            "mean_predicted_spread_cost_per_unit": (
                round(sum(predicted) / len(predicted), 10) if predicted else None
            ),
            "mean_proxy_underestimation_per_unit": (
                round(sum(residuals) / len(residuals), 10) if residuals else None
            ),
        },
        "proxy_underestimation_distribution": _distribution(residuals),
        "fill_rate": round(len(fillable) / count, 10) if count else None,
        "partial_fill_rate": round(
            sum(bool(row["partial_fill"]) for row in rows) / count, 10,
        ) if count else None,
        "empty_side_frequency": round(
            sum(bool(row["empty_side"]) for row in rows) / count, 10,
        ) if count else None,
        "fill_rate_by_time_to_close": _group_calibration(rows, "time_to_close_bucket"),
        "fill_rate_by_volume": _group_calibration(rows, "volume_bucket"),
        "fill_rate_by_size": _group_calibration(rows, "size_bucket"),
        "configuration_action": "none_human_calibration_required",
    }


class BookReplayAdapter:
    """Optional deterministic adapter for captured order-book depth snapshots."""

    def __init__(self, execution_model: ExecutionModel | None = None):
        self.execution_model = execution_model or BinaryTailFadeExecutionModel()

    def freeze(
        self, entries: Any, *, frozen_at: str, strategy_id: str = "frozen-strategy",
    ) -> dict[str, Any]:
        return freeze_book_replay_strategy(
            entries, self.execution_model, frozen_at=frozen_at, strategy_id=strategy_id,
        )

    def replay(
        self,
        frozen_strategy: Mapping[str, Any],
        snapshots: Any,
        *,
        expected_snapshot_sha256: str | None,
        default_proxy_cost_upper_per_unit: float | None = None,
    ) -> dict[str, Any]:
        books = _records(snapshots)
        if not books:
            return {"status": "no_book_data", "available": False}
        entries = _validate_freeze(frozen_strategy, self.execution_model)

        selected: list[tuple[dict, list[dict]]] = []
        missing_entries = 0
        for entry in entries:
            market_id = _market_id(entry)
            entry_time = _timestamp(entry, "entry_time", "timestamp")
            snapshot = (
                _latest_snapshot(books, market_id, entry_time)
                if market_id and entry_time is not None else []
            )
            if snapshot:
                selected.append((entry, snapshot))
            else:
                missing_entries += 1
        # Unrelated captures or post-entry-only captures are absence, not an empty book.
        if not selected:
            return {"status": "no_book_data", "available": False}

        observed_hash = book_snapshot_content_hash(books)
        if not expected_snapshot_sha256:
            raise ValueError("captured order books require an expected_snapshot_sha256 pin")
        if observed_hash != expected_snapshot_sha256:
            raise ValueError("captured order-book content hash mismatch")

        default_proxy = _finite(default_proxy_cost_upper_per_unit)
        replay_rows = []
        not_tail = 0
        for entry, snapshot in selected:
            intent = self.execution_model.intent_at_entry(entry, snapshot)
            if intent is None:
                not_tail += 1
                continue
            intended_size = _finite(
                entry.get("intended_size") if entry.get("intended_size") is not None
                else entry.get("target_size")
            )
            if intended_size is None or intended_size <= 0.0:
                raise ValueError("each frozen replay entry requires a positive intended_size")
            filled_qty, fill_cost = _crossable_fill(
                snapshot, intent.opposite_book_side, intended_size,
            )
            payout = _outcome_value(entry, intent.buy_side)
            ideal_net = (
                payout - intent.idealized_cost_per_unit
                - self.execution_model.fee_per_unit(intent.idealized_cost_per_unit)
                if payout is not None else None
            )
            real_net = (
                payout - fill_cost - self.execution_model.fee_per_unit(fill_cost)
                if payout is not None and fill_cost is not None else None
            )
            spread_effect = (
                real_net - ideal_net
                if real_net is not None and ideal_net is not None else None
            )
            actual_spread_cost = (
                -spread_effect if spread_effect is not None
                else (
                    fill_cost + self.execution_model.fee_per_unit(fill_cost)
                    - intent.idealized_cost_per_unit
                    - self.execution_model.fee_per_unit(intent.idealized_cost_per_unit)
                    if fill_cost is not None else None
                )
            )
            entry_time = _timestamp(entry, "entry_time", "timestamp")
            close_time = _timestamp(entry, "close_time") or _timestamp(snapshot[0], "close_time")
            time_to_close = (
                max(0.0, (close_time - entry_time).total_seconds())
                if entry_time is not None and close_time is not None else None
            )
            volume = _finite(entry.get("volume"))
            if volume is None:
                volume = _first_finite(snapshot, "volume")
            predicted = _proxy_cost(entry, default_proxy)
            replay_rows.append({
                "entry_id": str(entry.get("entry_id") or len(replay_rows)),
                "market_id": _market_id(entry),
                "entry_time": entry_time.isoformat() if entry_time is not None else None,
                "tail": intent.tail,
                "buy_side": intent.buy_side,
                "mid_at_entry": round(intent.mid, 10),
                "intended_size": intended_size,
                "filled_qty": round(filled_qty, 10),
                "fill_rate": round(filled_qty / intended_size, 10),
                "partial_fill": bool(0.0 < filled_qty < intended_size),
                "empty_side": bool(filled_qty == 0.0),
                "idealized_cost_per_unit": round(intent.idealized_cost_per_unit, 10),
                "realistic_fill_cost_per_unit": (
                    round(fill_cost, 10) if fill_cost is not None else None
                ),
                "idealized_net_per_unit": round(ideal_net, 10) if ideal_net is not None else None,
                "realistic_net_per_unit": round(real_net, 10) if real_net is not None else None,
                "spread_toll_realistic_minus_idealized_net_per_unit": (
                    round(spread_effect, 10) if spread_effect is not None else None
                ),
                "actual_spread_cost_per_unit": (
                    round(actual_spread_cost, 10) if actual_spread_cost is not None else None
                ),
                "predicted_spread_cost_per_unit": predicted,
                "proxy_underestimation_per_unit": (
                    round(actual_spread_cost - predicted, 10)
                    if actual_spread_cost is not None and predicted is not None else None
                ),
                "time_to_close_seconds": time_to_close,
                "time_to_close_bucket": _bucket(
                    time_to_close, ((3600, "<=1h"), (86400, "<=1d"), (604800, "<=7d")),
                    "unknown",
                ),
                "volume": volume,
                "volume_bucket": _bucket(
                    volume, ((0, "zero"), (100, "<=100"), (1000, "<=1000")), "unknown",
                ),
                "size_bucket": _bucket(
                    intended_size, ((1, "<=1"), (10, "<=10"), (100, "<=100")), "unknown",
                ),
            })

        if not replay_rows:
            return {"status": "no_book_data", "available": False}
        opportunities = len(replay_rows)
        fillable = [row for row in replay_rows if row["filled_qty"] > 0.0]
        known_real = [row for row in fillable if row["realistic_net_per_unit"] is not None]
        total_filled = sum(row["filled_qty"] for row in fillable)
        realistic_mean = (
            sum(row["realistic_net_per_unit"] * row["filled_qty"] for row in known_real)
            / sum(row["filled_qty"] for row in known_real)
            if known_real else None
        )
        mean_spread_effect = (
            sum(
                row["spread_toll_realistic_minus_idealized_net_per_unit"]
                * row["filled_qty"]
                for row in known_real
            ) / sum(row["filled_qty"] for row in known_real)
            if known_real else None
        )
        known_ideal = [row for row in replay_rows if row["idealized_net_per_unit"] is not None]
        idealized_mean = (
            sum(row["idealized_net_per_unit"] for row in known_ideal) / len(known_ideal)
            if known_ideal else None
        )
        no_fill = total_filled <= 0.0
        negative_edge = realistic_mean is not None and realistic_mean <= 0.0
        decisive_reason = (
            "no_fillable_opportunity" if no_fill
            else "negative_executable_edge" if negative_edge else None
        )
        return {
            "status": "replayed",
            "available": True,
            "execution_evidence": "replayed",
            "adapter_version": BOOK_REPLAY_VERSION,
            "execution_model": dict(self.execution_model.frozen_parameters()),
            "frozen_strategy_sha256": frozen_strategy["frozen_strategy_sha256"],
            "book_snapshot_sha256": observed_hash,
            "entries_frozen": len(entries),
            "entries_with_book_data": len(selected),
            "entries_without_book_data": missing_entries,
            "entries_not_tail_at_entry": not_tail,
            "book_coverage_rate": round(len(selected) / len(entries), 10) if entries else None,
            "opportunities": opportunities,
            "filled_opportunities": len(fillable),
            "total_intended_qty": round(sum(row["intended_size"] for row in replay_rows), 10),
            "total_filled_qty": round(total_filled, 10),
            "fill_rate": round(len(fillable) / opportunities, 10),
            "quantity_fill_rate": round(
                total_filled / sum(row["intended_size"] for row in replay_rows), 10,
            ),
            "partial_fill_rate": round(
                sum(row["partial_fill"] for row in replay_rows) / opportunities, 10,
            ),
            "empty_side_frequency": round(
                sum(row["empty_side"] for row in replay_rows) / opportunities, 10,
            ),
            "idealized_mean_net_per_unit": (
                round(idealized_mean, 10) if idealized_mean is not None else None
            ),
            "realistic_mean_net_per_filled_unit": (
                round(realistic_mean, 10) if realistic_mean is not None else None
            ),
            "spread_toll_realistic_minus_idealized_net_per_filled_unit": (
                round(mean_spread_effect, 10) if mean_spread_effect is not None else None
            ),
            "decisive_negative": bool(no_fill or negative_edge),
            "decisive_negative_reason": decisive_reason,
            "limitation": BOOK_REPLAY_LIMITATION,
            "calibration": proxy_calibration_report(replay_rows),
            "entries": replay_rows,
        }

    def apply(
        self,
        backtest: Mapping[str, Any],
        frozen_strategy: Mapping[str, Any],
        snapshots: Any,
        *,
        expected_snapshot_sha256: str | None,
        default_proxy_cost_upper_per_unit: float | None = None,
    ) -> dict[str, Any]:
        """Attach replay output without mutating the supplied backtest or config."""
        proxy_default = default_proxy_cost_upper_per_unit
        if proxy_default is None:
            cost_sensitivity = backtest.get("cost_sensitivity")
            if isinstance(cost_sensitivity, Mapping):
                proxy_default = cost_sensitivity.get("cost_upper_bound_frac")
        replay = self.replay(
            frozen_strategy,
            snapshots,
            expected_snapshot_sha256=expected_snapshot_sha256,
            default_proxy_cost_upper_per_unit=proxy_default,
        )
        result = dict(backtest)
        if replay.get("status") == "replayed":
            result["book_replay"] = replay
            result["execution_evidence"] = "replayed"
        return result


def book_replay_decision_effect(backtest: Mapping[str, Any]) -> tuple[bool, str | None]:
    """Return only verified adapter output that may lower a survivor verdict."""
    replay = backtest.get("book_replay")
    if type(replay) is not dict or replay.get("status") != "replayed":
        return False, None
    hashes = (
        replay.get("frozen_strategy_sha256"), replay.get("book_snapshot_sha256"),
    )
    if replay.get("adapter_version") != BOOK_REPLAY_VERSION or any(
        re.fullmatch(r"[0-9a-f]{64}", str(value or "")) is None for value in hashes
    ):
        return False, None
    if replay.get("decisive_negative") is not True:
        return False, None
    reason = replay.get("decisive_negative_reason")
    if reason == "no_fillable_opportunity":
        return True, "book replay found no fillable opportunity at the frozen entries"
    return True, "book replay found non-positive executable edge at crossable prices"


def decision_availability(
    backtest: Mapping[str, Any],
    claim: Any,
    *,
    claim_type: str,
    non_trading: bool,
) -> dict:
    existing = backtest.get("availability")
    if non_trading:
        return dict(existing) if isinstance(existing, Mapping) else {
            "status": "not_applicable",
            "availability_unverified": False,
            "hazard": None,
            "reasons": [],
        }

    if isinstance(existing, Mapping):
        result = dict(existing)
        reasons = list(result.get("reasons") or [])
    else:
        result = {
            "status": "unverified",
            "availability_unverified": True,
            "hazard": "availability_unverified",
        }
        reasons = ["trade_tape_unavailable"]

    # P8 must not invoke arbitrary late claim properties. Structural execution
    # flags belong in P7's frozen execution_context; event-market metadata is
    # the only decision-level fallback needed for older modules.
    claim_text = ""
    if type(claim) is Claim:
        claim_text = " ".join((
            claim.statement, claim.mechanism, claim.scope, claim.horizon,
        ))
    event_market = backtest.get("event_market")
    event_text = str(event_market) if type(event_market) is dict else ""
    text = f"{claim_type} {event_text} {claim_text}".lower()
    structural_patterns = (
        (r"\b(?:near[- ]close|final[- ]hour)\b", "near_close_entry"),
        (r"\b(?:settlement[- ]window|pre[- ]settlement|pre[- ]resolution)\b",
         "settlement_window_entry"),
        (r"\b(?:passive[- ]limit|passive fill|maker order)\b", "passive_limit_fill"),
        (r"\b(?:sparse[- ]trading|thinly traded|zero[- ]volume)\b",
         "sparse_trading_interval"),
        (r"\b(?:binary market|prediction market|kalshi|polymarket|event[_ ]market)\b",
         "binary_prediction_market"),
    )
    for pattern, reason in structural_patterns:
        if re.search(pattern, text):
            reasons.append(reason)

    reasons = sorted(set(str(reason) for reason in reasons if reason))
    hazard = bool(reasons) or bool(result.get("availability_unverified"))
    result.update({
        "status": "unverified" if hazard else result.get("status", "proxy_passed"),
        "availability_unverified": hazard,
        "hazard": "availability_unverified" if hazard else None,
        "reasons": reasons,
    })
    return result


def execution_hazards(availability: Mapping[str, Any]) -> list[str]:
    return (
        ["availability_unverified"]
        if availability.get("availability_unverified") else []
    )

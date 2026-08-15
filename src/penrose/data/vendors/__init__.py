"""Data-vendor adapter framework (generalizes the BYO Databento pattern).

Each vendor is a small module exposing a common protocol:

    NAME: str
    PROVENANCE_GRADE: "point_in_time" | "as_displayed"
    available() -> bool
        True ONLY if the vendor's API-key env var is set AND any needed lib is
        importable. Never raises.
    fetch(spec: dict) -> tuple[pandas.Series, str] | None
        Series indexed by tz-aware UTC dates; second item is a provenance string.
        Returns None on ANY failure — must never raise.

BYO model (mirrors BYO LLM tokens / Databento): the USER brings their own vendor
account. With no key / no package, that vendor is simply UNAVAILABLE — its series
never enter the bundle, the claim falls to an honest `needs_data`, and a run never
crashes. No license burden on penrose.

Vendor-series CONFIG lives HERE (DEFAULT_SERIES), not in config.py, so the whole
framework — registry, specs, fold-in — is self-contained in this package.

HARD RULE — fail-open everywhere: a missing or broken vendor must NEVER raise or
crash `fetch_bundle`, and must NEVER override a series the bundle already carries.

Provenance grades:
  * point_in_time — survivorship-aware, as-of-date snapshots (e.g. Databento). The
    strongest defense against look-ahead; a kill on such data is worth far more.
  * as_displayed   — current/revised values as the vendor displays them today
    (e.g. FRED, most equity-bar vendors). Honest, but may embed revisions.

Only FRED is CERTIFIED (wired + live-key tested). The others are framework-ready
EXPERIMENTAL skeletons until verified against a live key.
"""
from __future__ import annotations

from ...failures import DataUnavailable
from ..contract import _norm_key, _unique_alias_hit
from . import alpaca, alphavantage, fred, kenfrench, polygon, pysystemtrade, stooq, tiingo, tiingo_iex

# Adapter registry: NAME -> module. Each module implements the protocol above.
ADAPTERS = {
    fred.NAME: fred,
    polygon.NAME: polygon,
    tiingo.NAME: tiingo,
    tiingo_iex.NAME: tiingo_iex,
    alpaca.NAME: alpaca,
    alphavantage.NAME: alphavantage,
    stooq.NAME: stooq,
    pysystemtrade.NAME: pysystemtrade,
    kenfrench.NAME: kenfrench,
}


def fetch_required(mod, spec: dict, *, series_name: str):
    """Fetch one required vendor series or raise the shared typed data failure.

    Individual adapter ``fetch`` functions keep their public fail-open ``None``
    contract.  Engine boundaries use this wrapper so a miss has a typed cause
    before it is deliberately converted back to the existing ``needs_data`` flow.
    """
    try:
        result = mod.fetch(spec)
    except DataUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - fail-open vendor boundary (allowlisted)
        # The adapter contract is "fetch() returns None on ANY failure, never
        # raises". A raising adapter (AttributeError/IndexError/JSONDecodeError/
        # vendor-lib error on a malformed response) is therefore a data-unavailable
        # condition: wrap it in the typed DataUnavailable so it degrades to the
        # honest needs_data flow instead of escaping to a whole-run engine_error.
        # KeyboardInterrupt/SystemExit are not Exception subclasses and pass through.
        raise DataUnavailable(
            f"Required vendor series {series_name!r} is unavailable.",
            audit_detail={"series": series_name, "vendor": getattr(mod, "NAME", ""),
                          "error": exc},
            cause=exc,
        ) from exc
    if result is None:
        raise DataUnavailable(f"Required vendor series {series_name!r} is unavailable.")
    return result

# Logical bundle key -> {"vendor": <NAME>, ...vendor-specific spec}.
# Kept HERE (not config.py). Empty by default: the framework is opt-in — a user
# adds entries (or sets keys) to enable real fetches. Example shape:
#   "us_10y_treasury": {"vendor": "fred", "series_id": "DGS10",
#                       "start": "2023-01-01", "unit": "pct", "field": "us_10y"},
DEFAULT_SERIES: dict[str, dict] = {
    # FRED 10y treasury constant-maturity yield — the canonical certified example.
    # Active whenever FRED_API_KEY is set; otherwise fail-open (simply absent).
    "us_10y_treasury": {
        "vendor": "fred",
        "series_id": "DGS10",
        "start": "2023-01-01",
        "unit": "pct",
    },
    # Alpha Vantage SPY daily close — the canonical certified equities example.
    # Active whenever ALPHAVANTAGE_API_KEY is set; otherwise fail-open (simply absent).
    # outputsize="compact" (~100 trading days): "full" is an Alpha Vantage PREMIUM feature,
    # so the free tier must use compact, and the adapter fails open on the premium/throttle note.
    "us_equity_spy": {
        "vendor": "alphavantage",
        "symbol": "SPY",
        "field": "4. close",
        "outputsize": "compact",
        "unit": "usd",
    },
    # Stooq keyless long-history ETF closes. These are additive and never override
    # the Alpha Vantage SPY logical key above.
    "us_equity_spy_stooq": {
        "vendor": "stooq",
        "symbol": "spy.us",
        "field": "close",
        "unit": "usd",
    },
    "us_equity_qqq_stooq": {
        "vendor": "stooq",
        "symbol": "qqq.us",
        "field": "close",
        "unit": "usd",
    },
    "us_equity_iwm_stooq": {
        "vendor": "stooq",
        "symbol": "iwm.us",
        "field": "close",
        "unit": "usd",
    },
    # Ken French keyless research returns (daily, decimal). General infrastructure
    # for U.S. equity factor/anomaly claims; the momentum trio below is what the
    # intramonth-momentum paper's claims are expressed against. Values are daily
    # returns (percent / 100). WML = winners-minus-losers momentum factor; the
    # Lo/Hi PRIOR decile portfolios let a module study the loser-leg asymmetry.
    "us_equity_momentum_wml": {
        "vendor": "kenfrench",
        "dataset": "F-F_Momentum_Factor_daily",
        "column": "Mom",
        "start": "1990-01-01",
        "unit": "ret",
    },
    "us_equity_momentum_decile_lo": {
        "vendor": "kenfrench",
        "dataset": "10_Portfolios_Prior_12_2_Daily",
        "column": "Lo PRIOR",
        "section": 0,
        "start": "1990-01-01",
        "unit": "ret",
    },
    "us_equity_momentum_decile_hi": {
        "vendor": "kenfrench",
        "dataset": "10_Portfolios_Prior_12_2_Daily",
        "column": "Hi PRIOR",
        "section": 0,
        "start": "1990-01-01",
        "unit": "ret",
    },
    # Ken French benchmark factor families for factor-spanning claims. These are
    # keyless current/as-displayed research returns, decimal daily returns.
    "us_equity_ff3_mkt_rf": {
        "vendor": "kenfrench",
        "dataset": "F-F_Research_Data_Factors_daily",
        "column": "Mkt-RF",
        "start": "1990-01-01",
        "unit": "ret",
    },
    "us_equity_ff3_smb": {
        "vendor": "kenfrench",
        "dataset": "F-F_Research_Data_Factors_daily",
        "column": "SMB",
        "start": "1990-01-01",
        "unit": "ret",
    },
    "us_equity_ff3_hml": {
        "vendor": "kenfrench",
        "dataset": "F-F_Research_Data_Factors_daily",
        "column": "HML",
        "start": "1990-01-01",
        "unit": "ret",
    },
    "us_equity_ff3_rf": {
        "vendor": "kenfrench",
        "dataset": "F-F_Research_Data_Factors_daily",
        "column": "RF",
        "start": "1990-01-01",
        "unit": "ret",
    },
    "us_equity_ff5_mkt_rf": {
        "vendor": "kenfrench",
        "dataset": "F-F_Research_Data_5_Factors_2x3_daily",
        "column": "Mkt-RF",
        "start": "1990-01-01",
        "unit": "ret",
    },
    "us_equity_ff5_smb": {
        "vendor": "kenfrench",
        "dataset": "F-F_Research_Data_5_Factors_2x3_daily",
        "column": "SMB",
        "start": "1990-01-01",
        "unit": "ret",
    },
    "us_equity_ff5_hml": {
        "vendor": "kenfrench",
        "dataset": "F-F_Research_Data_5_Factors_2x3_daily",
        "column": "HML",
        "start": "1990-01-01",
        "unit": "ret",
    },
    "us_equity_ff5_rmw": {
        "vendor": "kenfrench",
        "dataset": "F-F_Research_Data_5_Factors_2x3_daily",
        "column": "RMW",
        "start": "1990-01-01",
        "unit": "ret",
    },
    "us_equity_ff5_cma": {
        "vendor": "kenfrench",
        "dataset": "F-F_Research_Data_5_Factors_2x3_daily",
        "column": "CMA",
        "start": "1990-01-01",
        "unit": "ret",
    },
    "us_equity_ff5_rf": {
        "vendor": "kenfrench",
        "dataset": "F-F_Research_Data_5_Factors_2x3_daily",
        "column": "RF",
        "start": "1990-01-01",
        "unit": "ret",
    },
    # Local pysystemtrade adjusted futures. Active only when PENROSE_FUTURES_DIR
    # or PYSYS_DIR points at a pysystemtrade-shaped directory; otherwise absent.
    "futures_sp500": {
        "vendor": "pysystemtrade",
        "instrument": "SP500",
        "unit": "index",
    },
    "futures_us10": {
        "vendor": "pysystemtrade",
        "instrument": "US10",
        "unit": "price",
    },
    "futures_gold": {
        "vendor": "pysystemtrade",
        "instrument": "GOLD",
        "unit": "usd",
    },
}


def enabled_adapters() -> dict:
    """Return {NAME: module} for every adapter whose `available()` is True.

    Fail-open: an adapter whose `available()` raises is treated as unavailable.
    """
    out = {}
    for name, mod in ADAPTERS.items():
        try:
            if mod.available():
                out[name] = mod
        except Exception:  # noqa: BLE001 — a broken adapter is just unavailable
            continue
    return out


def add_vendor_series(bundle, *, insert=None) -> None:
    """Fold every ENABLED adapter's configured series into `bundle`, vendor-tagged.

    Fail-open at every level: a missing/broken vendor, a bad spec, or a failed
    fetch is silently skipped — it NEVER raises and NEVER crashes `fetch_bundle`.
    An existing series in the bundle is NEVER overridden.

    Each added series carries provenance (vendor string) and grade (the adapter's
    PROVENANCE_GRADE), appended to the provenance so a verdict can weight by it.
    """
    try:
        from ..contract import Series  # local import keeps the package import-light
    except Exception:  # noqa: BLE001
        return

    enabled = enabled_adapters()
    if not enabled:
        return

    for key, spec in (DEFAULT_SERIES or {}).items():
        try:
            if key in getattr(bundle, "series", {}):
                continue                      # never override an existing series
            if not isinstance(spec, dict):
                continue
            mod = enabled.get(spec.get("vendor"))
            if mod is None:
                continue                      # vendor disabled / unknown -> skip
            try:
                r = fetch_required(mod, spec, series_name=key)
            except DataUnavailable:
                continue
            s, prov = r
            if s is None or len(s) == 0:
                continue
            grade = getattr(mod, "PROVENANCE_GRADE", "as_displayed")
            s.name = key
            value = Series(key, s, f"{prov} [{grade}]", spec.get("unit", ""),
                           note=f"vendor:{mod.NAME}:{key}")
            if insert is None:
                bundle.series[key] = value
            else:
                insert(key, value)
        except Exception:  # noqa: BLE001 — one bad series never breaks the rest
            continue


def resolve_vendor_spec(series_name: str) -> tuple[str, dict] | None:
    """Resolve a requested logical series name to one enabled vendor spec.

    This is deliberately conservative: it only resolves through the same exact
    normalized-key alias rules used by DataBundle, over the registered
    DEFAULT_SERIES keys, and only when the target vendor is enabled. Unknown,
    ambiguous, disabled, or malformed names return None so the caller preserves
    the existing honest needs_data behavior.
    """
    try:
        target = _norm_key(series_name)
        if not target:
            return None
        specs = DEFAULT_SERIES or {}
        index: dict[str, list[str]] = {}
        for key in specs:
            nk = _norm_key(key)
            if nk:
                index.setdefault(nk, []).append(key)
        hit = _unique_alias_hit(target, index, specs.keys())
        if not hit:
            return None
        spec = specs.get(hit)
        if not isinstance(spec, dict):
            return None
        vendor = spec.get("vendor")
        if not vendor or vendor not in enabled_adapters():
            return None
        return hit, dict(spec)
    except Exception:  # noqa: BLE001 — resolver is fail-open
        return None

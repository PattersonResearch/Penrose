from __future__ import annotations

import sys
import warnings

import pytest

from penrose import config
from penrose.brain import Claim
from penrose.pipeline import relevance, spec_gen
from penrose.pipeline.p1_ingest import IngestedSource


def _clear_catalog_caches() -> None:
    sys.modules.pop("loader", None)


@pytest.fixture(autouse=True)
def _catalog_isolation():
    _clear_catalog_caches()
    yield
    _clear_catalog_caches()


def test_catalog_awareness_fail_open_without_catalog(monkeypatch, tmp_path):
    monkeypatch.delenv("PENROSE_DATA_DIR", raising=False)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "missing")
    assert relevance._data_domains() == relevance._BASE_DOMAINS
    assert spec_gen._catalog_vocab() == ""


def _write_catalog(directory, payload="series: {}\n"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "catalog.yaml").write_text(payload, encoding="utf-8")


def test_data_dir_default_is_repo_anchored_and_independent_of_cwd(monkeypatch, tmp_path):
    monkeypatch.delenv("PENROSE_DATA_DIR", raising=False)
    repo = tmp_path / "repo"
    elsewhere = tmp_path / "elsewhere"
    repo.mkdir()
    elsewhere.mkdir()
    monkeypatch.setattr(config, "ROOT", repo)
    monkeypatch.chdir(elsewhere)

    assert config._resolve_data_dir() == repo / "data"


def test_data_dir_explicit_path_is_expanded_and_always_wins(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    home = tmp_path / "home"
    _write_catalog(repo / "data")
    _write_catalog(tmp_path / "penrose-data")
    home.mkdir()
    monkeypatch.setattr(config, "ROOT", repo)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PENROSE_DATA_DIR", "~/operator-catalog")
    monkeypatch.setattr(config, "_LEGACY_DATA_WARNING_EMITTED", False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert config._resolve_data_dir() == home / "operator-catalog"

    assert caught == []


def test_legacy_sibling_is_honored_once_with_warning_when_local_is_unusable(
    monkeypatch, tmp_path,
):
    monkeypatch.delenv("PENROSE_DATA_DIR", raising=False)
    repo = tmp_path / "repo"
    legacy = tmp_path / "penrose-data"
    _write_catalog(repo / "data", "not: [valid")
    _write_catalog(legacy)
    monkeypatch.setattr(config, "ROOT", repo)
    monkeypatch.setattr(config, "_LEGACY_DATA_WARNING_EMITTED", False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert config._resolve_data_dir() == legacy
        assert config._resolve_data_dir() == legacy

    assert len(caught) == 1
    message = str(caught[0].message)
    assert "deprecated" in message
    assert "PENROSE_DATA_DIR" in message
    assert "next breaking release" in message


def test_legacy_sibling_is_not_honored_when_repo_local_catalog_is_usable(
    monkeypatch, tmp_path,
):
    monkeypatch.delenv("PENROSE_DATA_DIR", raising=False)
    repo = tmp_path / "repo"
    legacy = tmp_path / "penrose-data"
    _write_catalog(repo / "data")
    _write_catalog(legacy)
    monkeypatch.setattr(config, "ROOT", repo)
    monkeypatch.setattr(config, "_LEGACY_DATA_WARNING_EMITTED", False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert config._resolve_data_dir() == repo / "data"

    assert caught == []


def test_catalog_domains_and_identity_resolver_light_up(monkeypatch, tmp_path):
    (tmp_path / "loader.py").write_text(
        "def domains():\n"
        "    return ['equity', 'inflation']\n\n"
        "def available():\n"
        "    return ['equity_spy', 'us_breakeven_10y']\n\n"
        "def describe_brief(name):\n"
        "    meta = {\n"
        "        'equity_spy': 'equity_spy [equity, stooq, vendor]',\n"
        "        'us_breakeven_10y': 'us_breakeven_10y [inflation, fred, vendor]',\n"
        "    }\n"
        "    return meta[name]\n\n"
        "def describe(name):\n"
        "    meta = {\n"
        "        'equity_spy': {'identity': {'entity': 'sp500', 'instrument': 'etf', "
        "'field': 'close', 'frequency': 'daily', 'adjustment': 'split_div_adj', "
        "'venue': 'stooq', 'currency': 'usd', 'point_in_time': 'revised'}},\n"
        "        'us_breakeven_10y': {'identity': {'entity': 'us', "
        "'instrument': 'breakeven', 'field': 'yield', 'frequency': 'daily', "
        "'adjustment': 'unadjusted', 'venue': 'fred', 'currency': 'percent', "
        "'point_in_time': 'revised'}},\n"
        "    }\n"
        "    return meta[name]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)

    def fake_screen_call(role, messages, *, temperature):
        assert role == "falsifiability_classifier"
        assert "equity indices / ETFs" in messages[0]["content"]
        assert "inflation expectations / breakevens" in messages[0]["content"]
        return {"relevant": True, "domains": ["equity", "inflation"], "reason": "testable"}, None

    monkeypatch.setattr(relevance.llm, "call_json", fake_screen_call)
    screened = relevance.screen(
        "Crypto and equity risk premia",
        "A crypto-vs-equity note comparing BTC returns with SPY and inflation breakevens.",
    )
    assert screened["relevant"] is True

    def fake_spec_call(role, messages, *, temperature):
        assert role == "module_spec_generator"
        assert "FROZEN CATALOG SNAPSHOT" not in messages[1]["content"]
        assert "equity_spy" not in messages[1]["content"]
        assert "us_breakeven_10y" not in messages[1]["content"]
        return {
            "module_id": "crypto_equity_inflation",
            "strategy_class": "equity_macro",
            "claim_translation": "Compare crypto with equity and inflation proxies.",
            "inputs": ["equity_spy", "us_breakeven_10y"],
            "signal_logic": "Use listed catalog inputs.",
            "kill_criterion": "OOS DSR below threshold.",
            "unknowns": [],
            "data_bindings": [
                {
                    "role": "input_0", "declared_identifier": "equity_spy",
                    "requirement": {
                        "role": "input_0", "domain": "equity",
                        "entity": "SPDR S&P 500 ETF Trust",
                        "instrument": "ETF", "venue": "stooq", "field": "close",
                        "unit_currency": "USD", "frequency": "daily",
                        "adjustment_roll": "adjusted", "point_in_time": "unknown",
                        "required_coverage": "claim sample",
                    },
                },
                {
                    "role": "input_1", "declared_identifier": "us_breakeven_10y",
                    "requirement": {
                        "role": "input_1", "domain": "inflation", "entity": "US",
                        "instrument": "breakeven", "venue": "fred", "field": "yield",
                        "unit_currency": "percent", "frequency": "daily",
                        "adjustment_roll": "raw", "point_in_time": "unknown",
                        "required_coverage": "claim sample",
                    },
                },
            ],
        }, None

    monkeypatch.setattr(spec_gen.llm, "call_json", fake_spec_call)
    claim = Claim(
        claim_id="c1",
        statement="Crypto returns are explained by equity beta and inflation expectations.",
        mechanism="risk premia",
        scope="US liquid markets",
        horizon="daily",
        source_id="s1",
        source_span="Crypto returns are explained by equity beta and inflation expectations.",
        claimed_metric_quote="",
        applicable_strategy_class="equity_macro",
    )
    source = IngestedSource("s1", "source", "text", 1, 4, "sha", [])
    spec = spec_gen._llm_spec(claim, source)
    assert spec["inputs"] == ["equity_spy", "us_breakeven_10y"]


def test_catalog_loader_is_per_call_and_restores_sys_path(monkeypatch, tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "loader.py").write_text("def domains():\n    return ['equity']\n", encoding="utf-8")
    (second / "loader.py").write_text(
        "def domains():\n    return ['inflation']\n",
        encoding="utf-8",
    )
    before = list(sys.path)

    monkeypatch.setattr(config, "DATA_DIR", first)
    assert any("equity indices / ETFs" in d for d in relevance._catalog_domains())
    assert str(first) not in sys.path

    monkeypatch.setattr(config, "DATA_DIR", second)
    assert any("inflation expectations / breakevens" in d for d in relevance._catalog_domains())
    assert str(second) not in sys.path
    assert sys.path == before

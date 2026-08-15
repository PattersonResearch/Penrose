import numpy as np
import pandas as pd

from penrose.brain import Claim
from penrose.data.contract import DataBundle, Series
from penrose.pipeline import impl_gen


def _bundle():
    idx = pd.date_range("2024-01-01", periods=90, freq="D", tz="UTC")
    returns = np.resize(np.array([0.021, -0.013, 0.008, -0.019, 0.026, -0.006]), len(idx))
    prices = 100.0 * np.cumprod(1.0 + returns)
    labels = pd.Series(np.resize(["low_vol", "high_vol", "mid_vol"], len(idx)), index=idx)
    return DataBundle(series={
        "price": Series("price", pd.Series(prices, index=idx), "unit-test", "level"),
        "regime": Series("regime", labels, "unit-test", "label"),
    })


def _claim():
    return Claim("same-bar-fill", "timing probe fixture", "", "", "", "unit", "span", "")


def _write_module(tmp_path, module_id, signed_expression, *, prelude=""):
    impl = tmp_path / f"{module_id}.py"
    impl.write_text(
        "import numpy as np\n"
        "import pandas as pd\n"
        f"__module_id__ = {module_id!r}\n"
        "__strategy_class__ = 'unit-test'\n"
        "def run(bundle, claim, cost_frac):\n"
        "    s = bundle.get('price').data\n"
        f"{prelude}"
        "    ret = s.pct_change()\n"
        f"    signed = {signed_expression}\n"
        "    signed = signed.dropna()\n"
        "    ret = ret.reindex(signed.index)\n"
        "    net = signed * ret - cost_frac * signed.abs()\n"
        "    return {'ok': True, 'net': net, 'positions': signed.abs(),\n"
        "            'position_signed': signed, 'bars_per_year': 1.0,\n"
        "            'n_trades': len(net)}\n"
    )
    return impl


def test_same_bar_fill_probe_rejects_position_derived_from_same_bar(tmp_path):
    bundle = _bundle()
    final_price = float(bundle.get("price").data.iloc[-1])
    bundle.reset_access()
    impl = _write_module(tmp_path, "same_bar_leak", "s.pct_change()")
    meta = {}

    ok, reason = impl_gen._validate_module(
        impl, "same_bar_leak", bundle, _claim(), 0.0, validation_meta=meta
    )

    assert ok is False
    assert reason == (
        "run() ok but position at bar t moved when bar t's own return-ending value was "
        "perturbed - same-bar-fill timing leak (B-004)"
    )
    assert meta["same_bar_fill_probe"] == "detected"
    assert float(bundle.get("price").data.iloc[-1]) == final_price
    assert bundle.get("regime").data.iloc[-1] == "mid_vol"


def test_same_bar_fill_probe_passes_already_lagged_position(tmp_path):
    bundle = _bundle()
    impl = _write_module(tmp_path, "lagged_position", "s.pct_change().shift(1)")
    meta = {}

    ok, result = impl_gen._validate_module(
        impl, "lagged_position", bundle, _claim(), 0.0, validation_meta=meta
    )

    assert ok is True, result
    assert meta["same_bar_fill_probe"] == "pass"


def test_same_bar_fill_probe_constant_position_is_inconclusive(tmp_path):
    bundle = _bundle()
    impl = _write_module(
        tmp_path,
        "constant_position",
        "pd.Series(1.0, index=ret.dropna().index)",
    )
    meta = {}

    ok, result = impl_gen._validate_module(
        impl, "constant_position", bundle, _claim(), 0.0, validation_meta=meta
    )

    assert ok is True, result
    assert meta["same_bar_fill_probe"] == "inconclusive"
    assert all(
        "position series was constant" in reason
        for reason in meta["same_bar_fill_probe_skip_reasons"]
    )


def test_same_bar_fill_probe_is_deterministic(tmp_path):
    impl = _write_module(tmp_path, "deterministic_lag", "s.pct_change().shift(1)")
    outcomes = []

    for _ in range(2):
        meta = {}
        ok, result = impl_gen._validate_module(
            impl, "deterministic_lag", _bundle(), _claim(), 0.0,
            validation_meta=meta,
        )
        assert ok is True, result
        outcomes.append(meta)

    assert outcomes[0] == outcomes[1]
    assert outcomes[0]["same_bar_fill_probe"] == "pass"


def test_same_bar_fill_probe_error_is_recorded_not_raised(tmp_path):
    bundle = _bundle()
    expected_final = float(bundle.get("price").data.iloc[-1])
    impl = _write_module(
        tmp_path,
        "probe_error",
        "s.pct_change().shift(1)",
        prelude=(
            f"    if not np.isclose(float(s.iloc[-1]), {expected_final!r}):\n"
            "        raise RuntimeError('probe fixture rejects changed endpoint')\n"
        ),
    )
    meta = {}

    ok, result = impl_gen._validate_module(
        impl, "probe_error", bundle, _claim(), 0.0, validation_meta=meta
    )

    assert ok is True, result
    assert meta["same_bar_fill_probe"] == "inconclusive"
    assert any(
        "run errored (RuntimeError)" in reason
        for reason in meta["same_bar_fill_probe_skip_reasons"]
    )

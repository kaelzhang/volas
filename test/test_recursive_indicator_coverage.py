"""Scale invariance and continuation of recursive indicators at float64 limits."""

import math
import pickle
from fractions import Fraction

import numpy as np
import pytest

from test.exact import assert_exact
from test.smoothing_reference import t3
from volas import DataFrame


def _frame(data, start=0, end=None):
    end = len(next(iter(data.values()))) if end is None else end
    return DataFrame({k: v[start:end] for k, v in data.items()}, index=np.arange(start, end))


def _exec(data, directive):
    return np.asarray(_frame(data).exec(directive, dtype="float64"), dtype=float)


def _scale(data, power):
    return {k: [math.ldexp(x, power) for x in v] for k, v in data.items()}


def _paths(data, directive, splits):
    expected = _exec(data, directive)
    assert_exact(np.asarray(_frame(data)[directive], dtype=float), expected, directive)
    for split in splits:
        live = _frame(data, end=split)
        assert_exact(np.asarray(live[directive], dtype=float), expected[:split], directive)
        restored = pickle.loads(pickle.dumps(live))
        for row in range(split, len(expected)):
            live.append(_frame(data, row, row + 1))
            live.fulfill()
        restored.append(_frame(data, split))
        restored.fulfill()
        assert_exact(np.asarray(live[directive], dtype=float), expected, f"{directive}, scalar at {split}")
        assert_exact(np.asarray(restored[directive], dtype=float), expected, f"{directive}, pickle at {split}")
    return expected


def _within_ulps(actual, expected, ulps=1):
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    present = ~np.isnan(expected)
    assert np.any(present)
    np.testing.assert_array_max_ulp(actual[present], expected[present], maxulp=ulps)


@pytest.mark.parametrize("directive", ["mama:0.5,0.05", "mama.fama:0.5,0.05"])
def test_mama_decay_agrees_between_full_cache_append_and_pickle(directive):
    data = {"close": [2.0**-380] * 40 + [0.0] * 1650}
    _paths(data, directive, (40, 1594))


@pytest.mark.parametrize("directive", ["ht_trendmode", "ht_dcphase", "ht_sine", "ht_sine.leadsine"])
def test_hilbert_retains_precision_at_tiny_price_levels(directive):
    data = {"close": [2.0**-1022 + (i % 7) * 2.0**-1074 for i in range(80)]}
    got = _paths(data, directive, (70,))
    assert_exact(got, _exec(_scale(data, 1022), directive), directive)
    if directive == "ht_trendmode":
        assert got[-1] == 1.0


@pytest.mark.parametrize(
    "directive, degree",
    [
        ("ht_dcperiod", 0),
        ("ht_dcphase", 0),
        ("ht_sine", 0),
        ("ht_sine.leadsine", 0),
        ("ht_phasor", 1),
        ("ht_phasor.quadrature", 1),
        ("ht_trendline", 1),
    ],
)
def test_hilbert_discriminator_uses_both_bars_exponents(directive, degree):
    data = {"close": [2.0**-750 * (1 + 0.1 * (i % 3)) for i in range(70)]
                     + [2.0**-350 * (1 + 0.1 * (i % 5)) for i in range(50)]}
    got = _paths(data, directive, (70, 71))
    assert np.isfinite(got).any()
    for power in (400, 600):
        expected = _exec(_scale(data, power), directive)
        assert_exact(np.ldexp(got, power * degree), expected, directive)


def _directional_fixture():
    q = 2.0**-1074
    b = 2.0**-1022 + 100 * q
    high = [b] + [b + 50 * q] * 11
    low = [b, b - 40 * q] + [b + 50 * q] * 10
    return {"high": high, "low": low, "close": high.copy()}


@pytest.mark.parametrize("line", ["plus_di", "minus_di"])
def test_wilder_division_keeps_subnormal_directional_carry(line):
    data = _directional_fixture()
    if line == "minus_di":
        high, low = data["high"], data["low"]
        twice_base = 2 * high[0]
        data = {"high": [twice_base - x for x in low],
                "low": [twice_base - x for x in high],
                "close": [twice_base - x for x in high]}
    directive = f"{line}:10"
    got = _paths(data, directive, (11,))
    _within_ulps(got, _exec(_scale(data, 100), directive))
    _within_ulps(got[10:], np.full(2, 500 / 9))


def test_dx_cancels_the_true_range_when_di_would_overflow():
    data = {"high": [-1e300, 0.0], "low": [-1e300, -1e-10], "close": [0.0, 0.0]}
    assert _paths(data, "dx:1", (1,))[-1] == 100.0


def _fraction_adx(data, period):
    high, low, close = ([Fraction(x) for x in data[k]] for k in ("high", "low", "close"))
    plus = minus = tr = Fraction(0)
    adx_sum = Fraction(0)
    avg = Fraction(0)
    out = [None] * len(high)
    for i in range(1, len(high)):
        up, down = high[i] - high[i - 1], low[i - 1] - low[i]
        dp = up if up > max(down, 0) else 0
        dm = down if down > max(up, 0) else 0
        dt = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
        if i < period:
            plus, minus, tr = plus + dp, minus + dm, tr + dt
            continue
        plus, minus, tr = (plus - plus / period + dp, minus - minus / period + dm,
                           tr - tr / period + dt)
        dx = 100 * abs(plus - minus) / (plus + minus) if tr and plus + minus else None
        if i <= 2 * period - 1:
            adx_sum += dx or 0
            if i < 2 * period - 1:
                continue
            avg = adx_sum / period
        elif dx is not None:
            avg = (avg * (period - 1) + dx) / period
        out[i] = avg
    return out


@pytest.mark.parametrize("line", ["adx", "adxr"])
def test_directional_average_and_rating_follow_fraction_wilder_reference(line):
    data = _directional_fixture()
    q = 2.0**-1074
    b = data["high"][0]
    for i in range(12, 40):
        center = b + (i % 7) * 30 * q
        data["high"].append(center + 20 * q)
        data["low"].append(center - 20 * q)
    data["close"] = [b] + [b + 50 * q] * 11 + [b + (i % 7) * 30 * q for i in range(12, 40)]
    ref = _fraction_adx(data, 10)
    if line == "adxr":
        ref = [None] * 28 + [(ref[i] + ref[i - 9]) / 2 for i in range(28, len(ref))]
    expected = np.array([float(x) if x is not None else np.nan for x in ref])
    split = 20 if line == "adx" else 29
    _within_ulps(_paths(data, f"{line}:10", (split, split + 1)), expected, ulps=12)


Q = 2.0**-1074
A = 2.0**-899
PPO_CLOSE = [A, -A, Q] + [0.0] * 16
KCW_CLOSE = [A, -A, Q, Q, Q, Q]


@pytest.mark.parametrize(
    "directive, data, seed",
    [
        ("trix:3", {"close": [1.0, -1.0, 0.0, Q] + [0.0] * 5}, 6),
        ("trix:3", {"close": [A, -A, Q] + [0.0] * 6}, 6),
        *((f"ppo:2,3,{kind}", {"close": PPO_CLOSE}, seed)
          for kind, seed in [(1, 2), (3, 4), (4, 6), (8, 12)]),
        ("tsi:3,2", {"close": [0.0, A, 0.0, Q, Q, Q, Q, Q]}, 4),
        ("mass_index:2", {"high": [A, 0.0] * 4 + [Q] + [0.0] * 15,
                          "low": [0.0, A] * 4 + [0.0] * 16}, 16),
        ("stoch_momentum:1,5", {"high": [2 * A] * 5 + [Q] * 6, "low": [0.0] * 11,
                               "close": [2 * A, 0.0, 2 * A, 0.0, A] + [Q] * 6}, 8),
        ("kcw:3,2,1", dict.fromkeys(("high", "low", "close"), KCW_CLOSE), 2),
    ],
)
def test_recursive_seed_preserves_signed_residuals(directive, data, seed):
    expected = _exec(_scale(data, 500), directive)
    _within_ulps(_paths(data, directive, (seed, seed + 1, seed + 2)), expected)


def test_trix_retains_correctly_rounded_nonzero_fraction_roc():
    closes = [1.0, -1.0, 0.0, Q] + [0.0] * 5
    stages = [Fraction(x) for x in closes]
    for _ in range(3):
        seed = sum(stages[:3]) / 3
        averages = [seed]
        for x in stages[3:]:
            averages.append((x + averages[-1]) / 2)
        stages = averages
    exact = [float(100 * (stages[i] / stages[i - 1] - 1)) for i in (1, 2)]
    assert all(exact)
    got = _exec({"close": closes}, "trix:3")[7:9]
    assert np.all(got != 0.0)
    np.testing.assert_array_max_ulp(got, exact, maxulp=1)


def test_t3_keeps_tiny_volume_factor_terms_through_cancellation():
    a = 2.0**1021
    closes = [0.0] * 13 + [a, -2.5 * a, 2.5 * a, -1.25 * a, 0.3125 * a, -0.03125 * a]
    directive = f"t3:3,{2.0**-400:.17g}"
    assert _paths({"close": closes}, directive, (16, 18))[-1] == -(2.0**-190)


def test_t3_generic_and_period_bank_match_default_volume_factor():
    n = 80
    data = {"close": [100.0 + (i % 7) * 0.25 for i in range(n)], "periods": [3, 4] * (n // 2)}
    t3_3 = _exec(data, "t3:3,0.7")
    assert_exact(_exec(data, "ma:3,8"), t3_3)
    # The period bank seeds every stage at the common 18-row lookback.
    expected = np.full(n, np.nan)
    for period in (3, 4):
        start = 18 - 6 * (period - 1)
        rows = np.arange(18, n)
        rows = rows[np.asarray(data["periods"])[rows] == period]
        reference = np.asarray(t3(data["close"][start:], period))
        expected[rows] = reference[rows - start]
    bank = "mavp:3,4,8@close,periods"
    assert_exact(_paths(data, bank, (24,)), expected, bank)

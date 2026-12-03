"""Extreme intermediate values in KST and CHOP, through each frame path."""

from fractions import Fraction
import math
import pickle

import numpy as np
import pytest

from test.exact import assert_exact
from volas import DataFrame


@pytest.fixture(params=["exec", "cache", "append", "pickle", "window", "slice"])
def values(request):
    def compute(data, directive, cut):
        size = len(data["close"])
        full = DataFrame(data).exec(directive, dtype="float64")
        path = request.param
        if path == "exec":
            return full
        if path == "cache":
            got = DataFrame(data)[directive].to_numpy()
        else:
            head = {name: column[:cut] for name, column in data.items()}
            tail = {name: column[cut:] for name, column in data.items()}
            options = {"window": 1, "max_lookback": [directive]} if path == "window" else {}
            live = DataFrame(head, index=list(range(cut)), **options)
            live[directive]
            if path == "slice":
                live = live.iloc[-1:]
            if path in ("pickle", "slice"):
                live = pickle.loads(pickle.dumps(live))
            live.append(DataFrame(tail, index=list(range(cut, size))))
            got = live[directive].to_numpy()
        assert_exact(got, full[-len(got):])
        return got

    return compute


def _cross_leg_cancellation():
    close = [1.0] * 45
    # The first leg has 12 / 2^-1022, and the third has 4 / -2^-1022.
    # Their weighted means cancel exactly despite each leg exceeding float64.
    close[30], close[40] = math.ldexp(1.0, -1022), 12.0
    close[17], close[37] = -close[30], 4.0
    return close


@pytest.mark.parametrize("close,row", [
    pytest.param([1.0] * 34 + [5e-307] + [1.0] * 12, 44, id="positive"),
    pytest.param([1.0] * 34 + [5e-307, -5e-307] + [1.0] * 12, 45, id="cancelling"),
    pytest.param(_cross_leg_cancellation(), 44, id="cross-leg"),
])
def test_kst_averages_unrounded_roc(close, row, values):
    # Keep the exact binary input values throughout the reference calculation.
    prices = list(map(Fraction, close))
    expected = 0
    for weight, (lag, period) in enumerate(((10, 10), (15, 10), (20, 10), (30, 15)), 1):
        terms = (100 * (prices[i] / prices[i - lag] - 1) for i in range(row + 1 - period, row + 1))
        expected += weight * sum(terms) / period
    data = {"close": close[:row + 1]}
    assert values(data, "kst", row)[-1] == pytest.approx(float(expected), rel=2e-15, abs=0.0)


def test_kst_retains_missing_inputs_and_ieee_zero_denominators(values):
    close = [1.0] * 34 + [-0.0] + [1.0] * 10
    assert values({"close": close}, "kst", 44)[-1] == -np.inf
    close[0] = np.inf
    assert np.isnan(values({"close": close}, "kst", 44)[-1])


@pytest.mark.parametrize("exponent", [400, 511, 512, 600, 800, 1000])
def test_chop_takes_log_before_rounding_an_oversized_ratio(exponent, values):
    a = math.ldexp(1.0, -exponent)
    b = math.ldexp(1.0, exponent)
    data = {"high": [b, 2 * a, 2 * a], "low": [b, a, a], "close": [b, a, a]}
    # The last two true ranges sum to b; the window width is a.
    assert values(data, "chop:2", 2)[-1] == pytest.approx(200.0 * exponent, rel=2e-15)


@pytest.mark.parametrize("significand,tr_exponent,width_exponent", [
    pytest.param(1.0, 800, 800, id="zero"),
    pytest.param(1.25, 537, 537, id="subnormal"),
    pytest.param(1.0, 1074, 800, id="rounded-mean"),
])
def test_chop_takes_log_before_rounding_an_undersized_ratio(significand, tr_exponent, width_exponent, values):
    a = math.ldexp(significand, -tr_exponent)
    b = math.ldexp(1.0, width_exponent)
    # The kernel also accepts closes outside the high–low interval. Here the
    # gaps to prior closes vanish, leaving a true-range sum of a and width b.
    data = {"high": [0.0, a, b], "low": [0.0, 0.0, b], "close": [0.0, b, b]}
    expected = 100.0 * (math.log2(significand) - tr_exponent - width_exponent)
    assert values(data, "chop:2", 2)[-1] == pytest.approx(expected, rel=2e-15)


def test_chop_takes_log_of_recovered_true_range_sum(values):
    largest = np.finfo(np.float64).max
    data = {"high": [-largest, largest, 0.0], "low": [-largest, largest, 0.0],
            "close": [-largest, largest, 0.0]}
    assert values(data, "chop:2", 2)[-1] == pytest.approx(100.0 * math.log2(3.0), rel=2e-15)


def test_chop_recovery_reaches_a_dependent_directive():
    a, b = math.ldexp(1.0, -800), math.ldexp(1.0, 800)
    frame = DataFrame({"high": [b, 2 * a, 2 * a], "low": [b, a, a], "close": [b, a, a]})
    assert frame.exec("chop:2 > 100", dtype="float64")[-1] == 1.0

"""Volatility observers preserve the recursive values across checkpoints."""

import pickle

import numpy as np
import pytest

from volas import NA, DataFrame

from .exact import assert_exact


def test_keltner_upper_combines_the_averages_before_subnormal_rounding():
    # One minimum subnormal seeds the three-close EMA at q/3 and the
    # two-range ATR at q/2. Both project to zero, but their sum rounds to q.
    q = 2.0 ** -1074
    prices = [q, 0.0, 0.0]
    frame = DataFrame({"high": prices, "low": prices, "close": prices})
    assert float(frame.exec("atr:2")[2]).hex() == 0.0.hex()
    assert float(frame.exec("keltner:3")[2]).hex() == 0.0.hex()
    assert float(frame.exec("keltner.upper:3,2,1")[2]).hex() == q.hex()


@pytest.mark.parametrize(
    ("directive", "seed", "tail"),
    [
        ("atr:2", 5e-201, 2.5e-201),
        ("natr:2", 50.0, 25.0),
        ("keltner:2", 1e-200, 1e-200),
        ("keltner.upper:2,2,2", 2e-200, 1.5e-200),
        ("keltner.lower:2,2,2", 0.0, 5e-201),
        ("kcw:2,2,2", 2.0, 1.0),
        ("supertrend:2,2", 2e-200, 1e-200),
        ("supertrend.direction:2,2", -1.0, -1.0),
    ],
)
def test_volatility_long_decay_and_pulse_match_every_continuation(directive, seed, tail):
    # A single high-price pulse seeds ATR at half its range. The prices
    # then stay flat through four anchors before a second high-price pulse.
    price = 1e-200
    prices = [price] * 2103
    high = prices.copy()
    high[1] = high[-2] = 2.0 * price

    def frame(start, end):
        values = prices[start:end]
        return DataFrame({"high": high[start:end], "low": values, "close": values}, index=list(range(start, end)))

    def check(actual, reference):
        assert_exact(np.asarray(actual).view("uint64"), np.asarray(reference).view("uint64"))

    end = len(prices)
    expected = frame(0, end).exec(directive, dtype="float64")
    assert_exact(expected[2:3], [seed])
    assert_exact(expected[-1:], [tail])
    cached = frame(0, end)
    check(cached[directive], expected)

    prefix = frame(0, 3)
    check(prefix[directive], expected[:3])
    for start, stop in [(3, 512), (512, 1025), (1025, 2101)]:
        prefix.append(frame(start, stop))
        prefix.fulfill()
        check(prefix[directive], expected[:stop])

    sliced = cached.iloc[2039:2101]
    restored = pickle.loads(pickle.dumps(prefix.iloc[2039:]))
    for continuation in (sliced, restored):
        continuation.append(frame(2101, end))
        check(continuation[directive], expected[2039:])

    prefix.append(frame(2101, end))
    check(prefix[directive], expected)
    stepped = frame(0, 3)
    stepped[directive]
    for row in range(3, end):
        stepped.append(frame(row, row + 1))
    check(stepped[directive], expected)


def test_keltner_width_reads_below_both_zero_projections():
    # From row 3 onward the Wilder and three-price EMA seeds halve together.
    # With matching starting activity, the width remains exactly 2.
    price = 2.0 ** -600
    prices = [price] * 3 + [0.0] * 480
    frame = DataFrame({"high": prices, "low": prices, "close": prices})
    assert_exact(frame.exec("atr:2")[-1:], [0.0])
    assert_exact(frame.exec("keltner:3")[-1:], [0.0])
    assert_exact(frame.exec("kcw:3,2,1")[-1:], [2.0])


def test_period_one_keeps_the_wide_true_range_for_each_projection():
    extreme = float.fromhex("0x1.fffffffffffffp+1023")
    frame = DataFrame({"high": [0.0, extreme], "low": [0.0, -extreme], "close": [0.0, extreme]})
    assert_exact(frame.exec("atr:1")[1:], [float("inf")])
    assert_exact(frame.exec("natr:1")[1:], [200.0])
    assert_exact(frame.exec("keltner.lower:1,1,0.25")[1:], [extreme / 2.0])


def test_supertrend_turns_up_and_down_at_its_trailing_bands():
    prices = [10.0, 10.0, 20.0, 5.0]
    frame = DataFrame({"high": prices, "low": prices, "close": prices})
    assert_exact(frame.exec("supertrend.direction:1,0.5")[1:], [-1.0, 1.0, -1.0])
    assert_exact(frame.exec("supertrend:1,0.5")[1:], [10.0, 15.0, 12.5])


def test_pickle_rejects_a_different_volatility_observer():
    import volas_rs

    from .test_pickle_copy import state_of

    prices = [8.0, 12.0, 18.0, 10.0]
    atr_frame = DataFrame({"high": prices, "low": prices, "close": prices})
    atr_frame["atr:2"]
    natr_frame = DataFrame({"high": prices, "low": prices, "close": prices})
    natr_frame["natr:2"]
    atr_state = state_of(atr_frame)
    natr_state = state_of(natr_frame)
    assert atr_state["version"] == 9 and isinstance(atr_state["continuation"], bytes)
    tampered = dict(atr_state, continuation=natr_state["continuation"])
    with pytest.raises(ValueError, match="live continuation does not match"):
        volas_rs._unpickle(tampered)


def test_a_missing_high_in_a_cached_block_leaves_the_prior_close_intact():
    prices = [2.0, 4.0, 8.0]
    frame = DataFrame({"high": prices, "low": prices, "close": prices}, index=[0, 1, 2])
    assert_exact(frame["atr:2"][-1:], [3.0])
    # The missing high makes the close of 100 irrelevant to the following
    # true range. That range is 12 - 8 and averages with the carried 3.
    frame.append(DataFrame({"high": [None, 12.0], "low": [100.0, 12.0], "close": [100.0, 12.0]}, index=[3, 4]))
    frame.fulfill()
    assert frame["atr:2"].iloc[-2] is NA
    assert_exact(frame["atr:2"][-2:], [float("nan"), 3.5])

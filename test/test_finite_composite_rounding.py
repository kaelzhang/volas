"""An independent rational reference for the final finite-composite projection."""

from fractions import Fraction
from math import isnan, isqrt, nan, nextafter, ulp
from struct import pack

from volas import DataFrame


def _sma(values):
    return sum(values, Fraction()) / len(values)


def _wma(values):
    period = len(values)
    return sum((i * x for i, x in enumerate(values, 1)), Fraction()) / (period * (period + 1) // 2)


def _oscillator(prices, fast, slow, signal, smooth):
    line = [
        _wma(prices[end - fast:end]) - _wma(prices[end - slow:end])
        for end in range(len(prices) - signal + 1, len(prices) + 1)
    ]
    return smooth(line)


def _assert_paths(prices, directive, reference):
    expected = pack(">d", float(reference(list(map(Fraction, prices)))))
    full = DataFrame({"close": prices})
    assert pack(">d", full.exec(directive).tolist()[-1]) == expected, directive
    assert pack(">d", full[directive].to_list()[-1]) == expected, directive

    split = len(prices) - 1
    live = DataFrame({"close": prices[:split]})
    assert isnan(live.exec(directive).tolist()[-1]), directive
    _ = live[directive]
    live.append(DataFrame({"close": prices[split:]}, index=[split]))
    assert pack(">d", live[directive].to_list()[-1]) == expected, directive

    replacement = nextafter(prices[-1], float("inf"))
    live.append(DataFrame({"close": [replacement]}, index=[split]))
    replaced = reference(list(map(Fraction, [*prices[:split], replacement])))
    assert pack(">d", live[directive].to_list()[-1]) == pack(">d", float(replaced)), directive

    padded = DataFrame({"close": [nan, *prices]})
    assert pack(">d", padded.exec(directive).tolist()[-1]) == expected, directive


def test_large_integer_weights_round_once():
    def hull(prices, period):
        root = isqrt(period)
        signal = root + (period > root * (root + 1))
        half = period // 2
        return _wma([
            2 * _wma(prices[end - half:end]) - _wma(prices[end - period:end])
            for end in range(len(prices) - signal + 1, len(prices) + 1)
        ])

    for period, outer in [(9, 3), (5001, 71)]:
        size = period + outer - 1
        prices = [float((11 * i) % 17 - 8) for i in range(size)]
        if period == 5001:
            # The unrounded divisor is 99_943_625_703_195_000.
            assert hull(list(map(Fraction, prices)), period) == Fraction(
                -38_631_691_943_178, 99_943_625_703_195_000,
            )
        _assert_paths(prices, f"hma:{period}", lambda rows: hull(rows, period))

    for fast, slow, signal in [(3, 5, 2), (2011, 2027, 113)]:
        prices = [float((7 * i) % 23 - 11) for i in range(slow + signal - 1)]
        _assert_paths(
            prices, f"macdext.signal:{fast},2,{slow},2,{signal},2",
            lambda rows: _oscillator(rows, fast, slow, signal, _wma),
        )

    for periods in [(3, 4, 5, 7), (10_001, 10_003, 10_007, 10_009)]:
        prices = [float((13 * i) % 29 - 14) for i in range(max(periods))]
        _assert_paths(prices, "bbi:" + ",".join(map(str, periods)),
                      lambda rows: _sma([_sma(rows[-p:]) for p in periods]))

    # Two adjacent doubles form an exact halfway case when averaged. An even
    # period on each leg keeps the midpoint independent of the four divisors.
    midpoint_periods = (10_002, 10_004, 10_006, 10_010)
    midpoint = [1.0, nextafter(1.0, 2.0)] * (max(midpoint_periods) // 2)
    _assert_paths(midpoint, "bbi:" + ",".join(map(str, midpoint_periods)),
                  lambda rows: _sma([_sma(rows[-p:]) for p in midpoint_periods]))

    for sign in (-1.0, 1.0):
        _assert_paths([sign * ulp(0.0), 0.0, 0.0, 0.0, 0.0], "hma:4",
                      lambda rows: hull(rows, 4))

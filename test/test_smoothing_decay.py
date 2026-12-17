"""Recursive averages retain the bits below their binary64 projection."""

from fractions import Fraction

import pytest

from volas import DataFrame


@pytest.mark.parametrize(
    ("directive", "period", "row"),
    [("ema:3", 3, 392), ("smma:2", 2, 391), ("ma:3,1", 3, 392), ("keltner:3", 3, 392)],
)
def test_half_decay_rounds_the_projection_once(directive, period, row):
    # The seed rounds once and every following zero halves it exactly.
    price = 1e-200
    seed = Fraction(float(Fraction(price) / period))
    expected = float(seed * Fraction(2) ** (period - 1 - row))
    actual = float(DataFrame({"close": [price] + [0.0] * row}).exec(directive)[row])
    assert actual.hex() == expected.hex()


def _pulse_prices(period):
    # The power-of-two seed is exact. At the checkpoint the carry still
    # breaks the halfway tie formed by halving the smallest subnormal pulse.
    first = 2.0 ** -600
    pulse = 2.0 ** -1074
    return [first] * period + [0.0] * (514 - period) + [pulse, 0.0, 0.0, pulse, 0.0]


def _half_decay_reference(prices, period):
    live = Fraction(prices[0])
    projected = [float("nan")] * (period - 1) + [float(live)]
    for price in prices[period:]:
        live = (live + Fraction(price)) / 2
        projected.append(float(live))
    return projected


@pytest.mark.parametrize(
    ("directive", "period"),
    [("ema:3", 3), ("smma:2", 2), ("ma:3,1", 3), ("keltner:3", 3)],
)
def test_subnormal_pulses_recover_across_cache_boundaries(directive, period):
    import pickle

    from .exact import assert_exact

    prices = _pulse_prices(period)

    def frame(start, end):
        return DataFrame({"close": prices[start:end]}, index=list(range(start, end)))

    batch = frame(0, len(prices)).exec(directive, dtype="float64")
    expected = _half_decay_reference(prices, period)
    assert_exact(batch, expected)
    assert expected[513] == 0.0
    assert expected[514] == 2.0 ** -1074

    prefix = frame(0, period - 1)
    assert_exact(prefix[directive], expected[: period - 1])
    for start, end in zip([period - 1, period, 511, 512], [period, 511, 512, 514], strict=True):
        prefix.append(frame(start, end))
        prefix.fulfill()
        assert_exact(prefix[directive], expected[:end])

    restored = pickle.loads(pickle.dumps(prefix.iloc[510:]))
    restored.append(restored.iloc[:0][["close"]])
    assert_exact(restored[directive], expected[510:514])
    restored.append(frame(514, len(prices)))
    assert_exact(restored[directive], expected[510:])

    for row in range(514, len(prices)):
        prefix.append(frame(row, row + 1))
        assert_exact(prefix[directive], expected[: row + 1])


@pytest.mark.parametrize(
    ("directive", "seed", "following"),
    [
        ("ema:3", "0x1.4888888888889p+3", ["0x1.4dddddddddddep+3", "0x1.7222222222222p+3"]),
        ("smma:2", "0x1.3cccccccccccdp+3", [
            "0x1.4e66666666666p+3", "0x1.50cccccccccccp+3", "0x1.7399999999999p+3",
        ]),
    ],
)
def test_ordinary_smoothing_keeps_the_unfused_rounding_order(directive, seed, following):
    # These decimal inputs exercise seed division and rounding of each update.
    result = DataFrame({"close": [9.5, 10.3, 11.0, 10.6, 12.7]}).exec(directive)
    expected = [seed, *following]
    assert [float(value).hex() for value in result[-len(expected):]] == expected


def test_pickle_rejects_a_snapshot_from_a_different_smoother():
    import volas_rs

    from .test_pickle_copy import state_of

    ema_df = DataFrame({"close": [8.0, 12.0, 18.0, 10.0]})
    ema_df["ema:2"]
    smma_df = DataFrame({"close": [8.0, 12.0, 18.0, 10.0]})
    smma_df["smma:2"]
    ema_state = state_of(ema_df)
    smma_state = state_of(smma_df)
    assert ema_state["version"] == 9 and isinstance(ema_state["continuation"], bytes)
    tampered = dict(ema_state, continuation=smma_state["continuation"])
    with pytest.raises(ValueError, match="live continuation does not match"):
        volas_rs._unpickle(tampered)

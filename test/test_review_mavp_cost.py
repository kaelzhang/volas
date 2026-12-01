"""Unused declared periods require no first-computation work."""

import time

import numpy as np
import pytest

from volas import DataFrame


def test_cached_mavp_work_tracks_periods_used():
    rows = 4000
    close = np.arange(rows, dtype=float)
    periods = np.resize([5., 10., 20., 50.], rows)
    directive = "mavp:2,3000,0@close,p"
    frame = DataFrame({"close": close, "p": periods})
    expected = frame.exec(directive, dtype="float64")
    start = time.process_time()
    actual = frame[directive].to_numpy()
    assert time.process_time() - start < .08
    np.testing.assert_array_equal(actual, expected)

    for price, period in [(4000., 23.), (4001., 29.), (4002., 23.)]:
        frame.append({"close": price, "p": period})
        np.testing.assert_array_equal(frame[directive].to_numpy(), frame.exec(directive, dtype="float64"))


@pytest.mark.parametrize("kind", [0, 2, 5])
def test_mavp_admits_new_finite_periods_after_compaction(kind):
    rng = np.random.default_rng(71)
    prices = 30 + rng.normal(size=420)
    periods = np.repeat([5., 11., 19., 3.], [320, 32, 32, 36])
    directive = f"mavp:2,21,{kind}@close,p"
    frame = DataFrame(
        {"close": prices[:100], "p": periods[:100]},
        window=8, max_lookback=[directive],
    )
    for row in range(100, len(prices)):
        frame.append({"close": prices[row], "p": periods[row]})
        if row in (319, 320, 350, 352, 384, 419):
            expected = DataFrame({"close": prices[:row + 1], "p": periods[:row + 1]})
            np.testing.assert_array_equal(
                frame[directive].to_numpy(), expected.exec(directive, dtype="float64")[-8:],
            )

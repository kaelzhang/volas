"""Unused declared periods require no first-computation work."""

import pickle
import time

import numpy as np
import pytest

from volas import DataFrame


@pytest.mark.parametrize(('kind', 'hi', 'rows'), [(1, 3000, 6000), (8, 1000, 7000)])
def test_cached_recursive_mavp_work_tracks_periods_used(kind, hi, rows):
    rng = np.random.default_rng(72)
    prices = 100 + rng.normal(size=rows + 3)
    periods = np.resize([5., 10., 20., 50.], rows + 3)
    periods[rows:] = [23., 29., 23.]
    directive = f'mavp:2,{hi},{kind}@close,p'
    frame = DataFrame({'close': prices[:rows], 'p': periods[:rows]})
    start = time.process_time()
    for stop in range(rows, rows + 4):
        if stop > rows:
            frame.append({'close': prices[stop - 1], 'p': periods[stop - 1]})
        actual = frame[directive].to_numpy()
    elapsed = time.process_time() - start
    assert elapsed < .08, f'{directive}: {elapsed:.3f}s CPU'
    np.testing.assert_array_equal(actual, frame.exec(directive, dtype='float64'))


def test_recursive_mavp_live_state_size_depends_on_selected_periods():
    prices = 100 + np.sin(np.arange(3_200, dtype=float))
    periods = np.resize([3., 7.], len(prices))

    def widths(hi):
        directive = f'mavp:2,{hi},1@close,p'
        frame = DataFrame({'close': prices, 'p': periods})
        frame[directive]
        state = frame.__reduce__()[1][0]
        assert state['version'] == 9 and isinstance(state['continuation'], bytes)
        return len(state['continuation'])

    assert abs(widths(3_000) - widths(10)) <= 16


@pytest.mark.parametrize('kind', [1, 3, 4, 6, 7, 8])
@pytest.mark.parametrize('missing', [False, True])
@pytest.mark.parametrize('nested', [False, True])
def test_recursive_mavp_replays_previously_unselected_periods(kind, missing, nested):
    rng = np.random.default_rng(73)
    prices = 100 + rng.normal(size=980).cumsum()
    periods = np.repeat([5., 11., 19., 5., 1.], [760, 35, 35, 35, 115])
    if missing:
        prices[::29] = np.inf
        periods[::31] = np.nan
        prices = np.ma.array(prices, mask=np.isinf(prices))
        periods = np.ma.array(periods, mask=np.isnan(periods))
    directive = f'mavp:1,21,{kind}@close,p'
    if nested:
        directive = f'ema:3@(mavp:1,21,{kind}@(ema:4),p)'

    def data(start, end):
        return {'close': prices[start:end], 'p': periods[start:end]}

    def append(frame, start, end):
        for i in range(start, end):
            price, period = prices[i], periods[i]
            frame.append({'close': None if np.ma.is_masked(price) else price,
                          'p': None if np.ma.is_masked(period) else period})

    def check(frame, end):
        expected = DataFrame(data(0, end)).exec(directive, dtype='float64')[-len(frame):]
        actual = frame[directive].to_numpy()
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        np.testing.assert_array_equal(actual[~np.isnan(actual)].view('u8'),
                                      expected[~np.isnan(expected)].view('u8'))
        assert np.isfinite(expected).any()

    plain = DataFrame(data(0, 750))
    check(plain, 750)
    bounded = DataFrame(data(0, 700), window=16, max_lookback=[directive])
    check(bounded, 700)
    append(bounded, 700, 750)
    check(bounded, 750)
    state = bounded.__reduce__()[1][0]
    assert state['version'] == 9 and isinstance(state['continuation'], bytes)
    assert bounded._physical_height < 750
    sliced = plain.iloc[-65:]
    middle = plain.iloc[625:725]
    append(middle, 725, 750)
    check(middle, 750)
    check(sliced, 750)
    for frame in (plain, bounded, sliced, middle, pickle.loads(pickle.dumps(bounded)),
                  pickle.loads(pickle.dumps(sliced)), pickle.loads(pickle.dumps(middle))):
        for start, end in [(750, 760), (760, 761), (761, 800), (800, 860), (860, 980)]:
            append(frame, start, end)
            check(frame, end)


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

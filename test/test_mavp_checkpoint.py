"""CPU budget and exactness across recursive MAVP history boundaries."""

import os
import pickle
import time

import numpy as np
import pytest

from volas import DataFrame

PATHS = ("window", "iloc", "pickle")
RECURSIVE_TYPES = [1, 3, 4, 6, 7, 8]


def assert_release_cpu_budget(path, elapsed_ms):
    # The coverage pass still runs the operation and its exactness assertions.
    # Its instrumented development extension is outside the release CPU budget.
    if "LLVM_PROFILE_FILE" not in os.environ:
        assert elapsed_ms < 80, f"{path}: {elapsed_ms:.3f} ms CPU (budget 80 ms)"


def make_data(rows, *, seed=72):
    prices = 100 + np.random.default_rng(seed).normal(size=rows + 4)
    periods = np.resize([5., 10., 20., 50.], rows + 4)
    return prices, periods


def columns(prices, periods, end, start=0):
    return {"close": prices[start:end], "p": periods[start:end]}


def boundary(path, data, directive):
    if path == "window":
        frame = DataFrame(data, window=100, max_lookback=[directive])
        return lambda: frame

    frame = DataFrame(data)
    frame[directive]

    def derive():
        result = frame.iloc[len(frame) // 2:]
        if path == "pickle":
            result = pickle.loads(pickle.dumps(result, protocol=5))
        return result

    return derive


def append_at(frame, prices, periods, row):
    frame.append({"close": prices[row], "p": periods[row]})


def equal_bits(actual, expected):
    mask = np.isnan(expected)
    assert np.isfinite(expected).any()
    np.testing.assert_array_equal(np.isnan(actual), mask)
    np.testing.assert_array_equal(actual[~mask].view("u8"), expected[~mask].view("u8"))


@pytest.mark.parametrize("path", PATHS)
def test_wide_recursive_mavp_checkpoint_cpu_budget(path):
    rows, hi = 24_000, 4_000
    prices, periods = make_data(rows)
    periods[rows] = hi
    directive = f"mavp:2,{hi},1@close,p"
    data = columns(prices, periods, rows)
    prepare = None if path == "window" else boundary(path, data, directive)

    started = time.process_time_ns()
    frame = boundary(path, data, directive)() if prepare is None else prepare()
    append_at(frame, prices, periods, rows)
    actual = frame[directive].to_numpy()
    elapsed_ms = (time.process_time_ns() - started) / 1e6

    expected = DataFrame(columns(prices, periods, rows + 1)).exec(directive, dtype="float64")
    equal_bits(actual, expected[-len(frame):])
    assert_release_cpu_budget(path, elapsed_ms)


def test_wide_recursive_mavp_second_compaction_cpu_budget():
    hi = 4_000
    capacity = 100 + hi - 1
    stop = 3 * capacity
    prices, periods = make_data(stop)
    periods[stop] = hi
    directive = f"mavp:2,{hi},1@close,p"
    frame = DataFrame(columns(prices, periods, capacity), window=100, max_lookback=[directive])
    for row in range(capacity, stop - 1):
        append_at(frame, prices, periods, row)
    assert frame._physical_height < stop - 1
    assert frame.__reduce__()[1][0]["version"] == 9

    started = time.process_time_ns()
    append_at(frame, prices, periods, stop - 1)
    elapsed_ms = (time.process_time_ns() - started) / 1e6

    assert frame._physical_height <= capacity
    assert isinstance(frame.__reduce__()[1][0]["continuation"], bytes)
    append_at(frame, prices, periods, stop)
    actual = frame[directive].to_numpy()
    expected = DataFrame(columns(prices, periods, stop + 1)).exec(directive, dtype="float64")
    equal_bits(actual, expected[-len(frame):])
    assert_release_cpu_budget("second compaction", elapsed_ms)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("kind", RECURSIVE_TYPES)
@pytest.mark.parametrize("missing", [False, True, "ieee"])
@pytest.mark.parametrize("nested", [False, True])
def test_recursive_mavp_checkpoint_matches_full_exec(path, kind, missing, nested):
    rows, hi = 2_400, 128
    prices, periods = make_data(rows, seed=73)
    periods[rows:] = [hi, 83., 1., 15.]
    if missing:
        prices[::29] = np.inf
        periods[::31] = np.nan
    if missing is True:
        prices = np.ma.array(prices, mask=np.isinf(prices))
        periods = np.ma.array(periods, mask=np.isnan(periods))

    directive = f"mavp:1,{hi},{kind}@close,p"
    if nested:
        directive = f"ema:3@(mavp:1,{hi},{kind}@(ema:4),p)"
    frame = boundary(path, columns(prices, periods, rows), directive)()
    state = frame.__reduce__()[1][0]
    assert state["version"] == 9
    assert isinstance(state["continuation"], bytes) and len(state["continuation"]) > 0
    assert frame._physical_height < rows

    for stop in range(rows, rows + 5):
        if stop > rows:
            append_at(frame, prices, periods, stop - 1)
        full = DataFrame(columns(prices, periods, stop))
        expected = full.exec(directive, dtype="float64")[-len(frame):]
        actual = frame[directive]
        if missing == "ieee":
            np.testing.assert_array_equal(np.isnan(actual.to_numpy()), np.isnan(expected))
            observed = ~np.isnan(expected)
            np.testing.assert_array_equal(actual.to_numpy()[observed].view("u8"), expected[observed].view("u8"))
            assert actual.isna().to_list() == full[directive].isna().to_list()[-len(frame):]
        else:
            equal_bits(actual.to_numpy(), expected)


def extreme_prices(steps, magnitude):
    prices = 0.75 + (steps * 13 % 17) / 32
    prices = np.ldexp(prices, 664 if magnitude == "large" else 1023)
    if magnitude == "opposite-sign":
        prices[1::2] *= -1
    return prices


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("kind", RECURSIVE_TYPES)
@pytest.mark.parametrize("magnitude", ["large", "positive-wide", "opposite-sign"])
def test_recursive_mavp_checkpoint_matches_full_exec_at_extreme_magnitudes(path, kind, magnitude):
    rows, hi = 1_200, 16
    steps = np.arange(rows + 4)
    prices = extreme_prices(steps, magnitude)
    volume = np.ldexp(1.0 + (steps % 7) / 8, 664)
    periods = np.resize([3., 5., 8.], len(prices))
    periods[rows:] = [hi, 11., 2., 1.]
    data = {"close": prices, "volume": volume, "p": periods}
    directive = f"mavp:1,{hi},{kind}@close,p"

    frame = boundary(path, {k: v[:rows] for k, v in data.items()}, directive)()
    state = frame.__reduce__()[1][0]
    assert state["version"] == 9
    assert isinstance(state["continuation"], bytes) and len(state["continuation"]) > 0
    assert frame._physical_height < rows

    for stop in range(rows, len(prices) + 1):
        if stop > rows:
            frame.append({k: v[stop - 1] for k, v in data.items()})
        expected = DataFrame({k: v[:stop] for k, v in data.items()}).exec(directive, dtype="float64")
        equal_bits(frame[directive].to_numpy(), expected[-len(frame):])


@pytest.mark.parametrize("magnitude", ["positive-wide", "opposite-sign"])
def test_kama_checkpoint_recovers_extremes_that_arrive_between_compactions(magnitude):
    window, hi = 100, 16
    capacity = window + hi
    stop = 3 * capacity
    prices, periods = make_data(stop)
    prices[capacity:] = extreme_prices(np.arange(len(prices) - capacity), magnitude)
    periods[:stop] = 3.
    periods[stop] = hi
    directive = f"mavp:2,{hi},6@close,p"
    frame = DataFrame(columns(prices, periods, capacity), window=window, max_lookback=[directive])
    for row in range(capacity, stop - 1):
        append_at(frame, prices, periods, row)
    assert frame._physical_height < stop - 1
    assert frame.__reduce__()[1][0]["version"] == 9

    append_at(frame, prices, periods, stop - 1)
    assert frame._physical_height <= capacity
    append_at(frame, prices, periods, stop)
    expected = DataFrame(columns(prices, periods, stop + 1)).exec(directive, dtype="float64")
    equal_bits(frame[directive].to_numpy(), expected[-len(frame):])


@pytest.mark.parametrize("kind", RECURSIVE_TYPES)
def test_recursive_mavp_advances_a_checkpoint_from_before_warmup(kind):
    initial, stop, hi = 1_000, 1_400, 40
    prices, periods = make_data(stop)
    prices[:initial] = np.nan
    prices = np.ma.array(prices, mask=np.isnan(prices))
    periods[stop] = hi
    directive = f"mavp:1,{hi},{kind}@close,p"
    frame = DataFrame(columns(prices, periods, initial), window=16, max_lookback=[directive])

    def check_v9_compacted(total_rows):
        state = frame.__reduce__()[1][0]
        assert state["version"] == 9
        assert isinstance(state["continuation"], bytes) and len(state["continuation"]) > 0
        assert frame._physical_height < total_rows

    check_v9_compacted(initial)
    for row in range(initial, stop + 1):
        append_at(frame, prices, periods, row)
    check_v9_compacted(stop + 1)
    expected = DataFrame(columns(prices, periods, stop + 1)).exec(directive, dtype="float64")
    equal_bits(frame[directive].to_numpy(), expected[-len(frame):])


def test_ema_can_keep_distinct_bits_after_a_million_identical_inputs():
    hi, prefix, suffix = 50, 256, 1_000_000
    periods = np.full(prefix + suffix + 1, 5.0)
    periods[-1] = hi
    prices = np.ones(len(periods))
    raised = prices.copy()
    raised[:prefix] = 1.0 + 2.0 ** -48
    directive = f"mavp:2,{hi},1@close,p"
    ends = [
        DataFrame(columns(x, periods, len(periods))).exec(directive, dtype="float64")[-1]
        for x in (prices, raised)
    ]
    print("identical suffix, terminal float bits:", [float(value).hex() for value in ends])
    assert ends[0] == 1.0 < ends[1]


@pytest.mark.parametrize("matype", [0, 2, 5])
@pytest.mark.parametrize("path", ["append", "slice", "pickle"])
def test_finite_mavp_dormant_stage_with_a_sliced_operand(matype, path):
    directive = f"mavp:2,5,{matype}@(hhv:30 + close),p"
    rows = np.arange(90)
    high = 100.0 + rows % 7 * 0.5
    close = 100.0 + rows % 5 * 0.3
    close[36:40] = np.nan
    close[40] = 100_000.0
    close[44:80:4] = np.nan
    periods = np.full(len(rows), 2.0)
    periods[[40, 80]] = 5.0
    data = {"high": high, "close": close, "p": periods}
    expected = DataFrame(data).exec(directive, dtype="float64")
    frame = DataFrame({name: values[:80] for name, values in data.items()})
    equal_bits(frame[directive].to_numpy(), expected[:80])
    if path != "append":
        frame = frame.iloc[50:]
    if path == "pickle":
        frame = pickle.loads(pickle.dumps(frame, protocol=5))
    frame.append({name: values[80] for name, values in data.items()})
    equal_bits(frame[directive].to_numpy(), expected[81 - len(frame):81])

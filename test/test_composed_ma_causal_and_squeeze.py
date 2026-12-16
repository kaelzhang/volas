"""Purpose-built regressions for causal composed MA scaling and TTM Squeeze wide TR."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

from volas import NA, DataFrame


def _bits_equal(a: np.ndarray, b: np.ndarray, label: str) -> None:
    assert a.shape == b.shape, f"{label}: shape {a.shape} != {b.shape}"
    for i, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
        if math.isnan(x) and math.isnan(y):
            continue
        assert x == y and math.copysign(1.0, x) == math.copysign(1.0, y), (
            f"{label} row {i}: {x!r} ({x.hex()}) != {y!r} ({y.hex()})"
        )


@pytest.mark.parametrize(
    ("directive", "check_row"),
    [
        ("macd.signal:1,4,1", 3),
        ("macd.signal:1,10,4", 13),
        ("macd.histogram:1,10,4", 13),
        ("apo:2,3,3", 13),
        ("apo:2,3,4", 13),
        ("apo:2,3,8", 13),
        ("macdext:2,3,3,3", 13),
        ("macdext.signal:1,0,3,0,2,0", 13),
        ("macdext.histogram:1,0,3,0,2,0", 13),
        ("macdext.signal:1,0,3,0,2,1", 13),
        ("dma.ama:1,3,2", 13),
        ("dma.ama:1,3,1", 13),
    ],
)
def test_composed_ma_tiny_prefix_is_invariant_to_future_extremes(directive: str, check_row: int) -> None:
    head = [(i * i) * 2.0**-1020 for i in range(1, 15)]
    if directive == "macd.signal:1,4,1":
        head = [i * 2.0**-1020 for i in range(1, 5)]
    tail = [-1.7e308] * 10 + [1.7e308]
    full_data = head + tail

    head_df = DataFrame({"close": head})
    want_head = head_df.exec(directive, dtype="float64")
    assert math.isfinite(float(want_head[check_row])) and float(want_head[check_row]) != 0.0

    full_df = DataFrame({"close": full_data})
    batch = full_df.exec(directive, dtype="float64")
    cached = full_df[directive].to_numpy()

    # Chunked append after caching the tiny head
    live = DataFrame({"close": head})
    _ = live[directive]
    live.append(DataFrame({"close": tail}))
    chunked = live[directive].to_numpy()

    # Pickle round-trip after caching head, then row-by-row append
    pickled = pickle.loads(pickle.dumps(DataFrame({"close": head})))
    _ = pickled[directive]
    pickled = pickle.loads(pickle.dumps(pickled))
    for x in tail:
        pickled.append({"close": x})
    row_by_row = pickled[directive].to_numpy()

    # Contiguous slice of head followed by append
    sliced = DataFrame({"close": head})
    _ = sliced[directive]
    sliced = sliced.iloc[: len(head)]
    sliced.append(DataFrame({"close": tail}))
    sliced_vals = sliced[directive].to_numpy()

    _bits_equal(batch[: len(head)], want_head, f"{directive} batch prefix")
    _bits_equal(cached, batch, f"{directive} cached vs batch")
    _bits_equal(chunked, batch, f"{directive} chunked vs batch")
    _bits_equal(row_by_row, batch, f"{directive} row_by_row vs batch")
    _bits_equal(sliced_vals, batch, f"{directive} sliced vs batch")


def test_composed_ma_boolean_expression_preserves_tiny_prefix_truth() -> None:
    head = [i * 2.0**-1020 for i in range(1, 5)]
    tail = [-1.7e308] * 4 + [1.7e308]

    for expr, row in [("macd.signal:1,4,1 > 0", 3), ("dma.ama:1,3,1 > 0", 3)]:
        head_val = DataFrame({"close": head}).exec(expr, dtype="float64")[row]
        full_df = DataFrame({"close": head + tail})
        full_exec = full_df.exec(expr, dtype="float64")[row]
        full_cached = full_df[expr].to_numpy(dtype="float64", na_value=np.nan)[row]

        live = DataFrame({"close": head})
        _ = live[expr]
        live.append(DataFrame({"close": tail}))
        live_val = live[expr].to_numpy(dtype="float64", na_value=np.nan)[row]

        assert head_val == 1.0
        assert full_exec == 1.0
        assert full_cached == 1.0
        assert live_val == 1.0


@pytest.mark.parametrize(
    "directive",
    [
        "dma.ama:1,3,1",
        "dma.ama:1,3,2",
        "macdext.signal:1,0,3,0,1,0",
        "macdext.signal:1,0,3,0,2,0",
        "macdext.signal:1,0,3,0,2,2",
        "macdext.signal:1,0,3,0,3,5",
        "macdext.histogram:1,0,3,0,2,0",
    ],
)
def test_finite_composed_ma_recovers_subnormal_variation_after_extreme_leaves(directive: str) -> None:
    m = 2.0**-1022
    q = 2.0**-1074
    small = [m, m + 2.0 * q, m + 4.0 * q, m + 8.0 * q] if directive.endswith(",5") else [m, m + 2.0 * q, m + 4.0 * q]
    extreme = [-1.7e308] * 4 + [1.7e308]
    tail = small * 4
    data = extreme + tail

    want_last = float(DataFrame({"close": tail}).exec(directive, dtype="float64")[-1])
    if directive in ("dma.ama:1,3,1", "macdext.signal:1,0,3,0,1,0"):
        assert want_last == 2.0 * q
    assert math.isfinite(want_last) and want_last != 0.0

    full_df = DataFrame({"close": data})
    batch = full_df.exec(directive, dtype="float64")
    cached = full_df[directive].to_numpy()

    # Cache right after the extreme overflow, pickle round-trip, then append row-by-row
    live = DataFrame({"close": extreme})
    _ = live[directive]
    live = pickle.loads(pickle.dumps(live))
    for x in tail:
        live.append({"close": x})
    inc = live[directive].to_numpy()

    # Contiguous slice after extreme, then chunked append
    sliced = DataFrame({"close": extreme})
    _ = sliced[directive]
    sliced = sliced.iloc[: len(extreme)]
    sliced.append(DataFrame({"close": tail}))
    sliced_vals = sliced[directive].to_numpy()

    assert float(batch[-1]) == want_last
    _bits_equal(cached, batch, f"{directive} cached vs batch")
    _bits_equal(inc, batch, f"{directive} pickle+row-append vs batch")
    _bits_equal(sliced_vals, batch, f"{directive} slice+append vs batch")


def test_finite_composed_ma_boolean_recovers_after_extreme_leaves() -> None:
    m = 2.0**-1022
    q = 2.0**-1074
    small = [m, m + 2.0 * q, m + 4.0 * q]
    extreme = [-1.7e308] * 4 + [1.7e308]
    tail = small * 4

    for expr in ("dma.ama:1,3,1 > 0", "macdext.signal:1,0,3,0,1,0 > 0"):
        full = DataFrame({"close": extreme + tail})
        assert full.exec(expr, dtype="float64")[-1] == 1.0
        assert full[expr].to_numpy(dtype="float64", na_value=np.nan)[-1] == 1.0
        live = DataFrame({"close": extreme})
        _ = live[expr]
        live.append(DataFrame({"close": tail}))
        assert live[expr].to_numpy(dtype="float64", na_value=np.nan)[-1] == 1.0


@pytest.mark.parametrize("power", [0, 1023, -1070])
@pytest.mark.parametrize(("inverted", "expected"), [(True, 0.0), (False, 1.0)])
def test_ttm_squeeze_on_is_power_of_two_scale_invariant(
    power: int, inverted: bool, expected: float
) -> None:
    s = 2.0**power
    high = [-1.5 * s] * 3 if inverted else [1.5 * s] * 3
    low = [1.5 * s] * 3 if inverted else [-1.5 * s] * 3
    close = [-0.75 * s, 0.75 * s, 1.0 * s]
    directive = "ttm_squeeze.on:2,20,1"

    full = DataFrame({"high": high, "low": low, "close": close})
    batch = full.exec(directive, dtype="float64").tolist()
    cached = full[directive].to_numpy().tolist()

    # Cache first two rows, pickle round-trip, then append the third row
    live = DataFrame({"high": high[:2], "low": low[:2], "close": close[:2]})
    _ = live[directive]
    live = pickle.loads(pickle.dumps(live))
    live.append({"high": high[2], "low": low[2], "close": close[2]})
    appended = live[directive].to_numpy().tolist()

    for label, vals in (("batch", batch), ("cached", cached), ("appended", appended)):
        assert math.isnan(vals[0]) and math.isnan(vals[1]), f"{label} warmup: {vals}"
        assert vals[2] == expected, f"{label} power={power} inverted={inverted}: {vals}"

@pytest.mark.parametrize("basis", ["observations", "rows"])
def test_ttm_squeeze_omits_generated_nan_true_range_before_comparing_widths(
    basis: str,
) -> None:
    frame = DataFrame(
        {
            "high": [1.0, 3.0, 3.0, math.inf, 4.0, 5.0],
            "low": [0.0, 0.0, 0.0, math.inf, 0.0, 0.0],
            "close": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    directive = "ttm_squeeze.on:2,1,1"
    with pytest.raises(ValueError):
        frame.exec(directive, nan_policy="raise", window_basis=basis)

    values = frame.exec(
        directive, dtype="object", nan_policy="omit", window_basis=basis
    ).tolist()
    # The range at row 3 is NaN. The previous participating range is 3,
    # and row 4 has range 4. The close deviation on row 4 is 1/2.
    assert values[:4] == [NA, NA, 1.0, NA]
    assert values[4:] == ([1.0, 1.0] if basis == "observations" else [NA, 1.0])

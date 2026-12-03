"""Purpose-built regressions for differences from local price midpoints, typical
prices, and sliding means across every DataFrame execution and continuation path.
"""

from __future__ import annotations

import math
import pickle
from fractions import Fraction

import pytest

from volas import DataFrame


def _assert_series_bits(label: str, actual: list[float], expected: list[float]) -> None:
    assert len(actual) == len(expected), f"{label}: length {len(actual)} != {len(expected)}"
    for i, (got, want) in enumerate(zip(actual, expected)):
        if math.isnan(want):
            assert math.isnan(got), f"{label}[{i}]: expected NaN, got {got!r}"
        else:
            assert got == want and math.copysign(1.0, got) == math.copysign(1.0, want), (
                f"{label}[{i}]: got {got!r} != {want!r}"
            )


def _check_all_paths(
    data: dict[str, list[float]],
    directive: str,
    split: int,
    window: int | None = None,
) -> list[float]:
    """Verify batch, first-cache, step append, batch append, pickle, slice and window paths."""
    full_df = DataFrame(data)
    batch = full_df.exec(directive).tolist()

    # First cache on the full frame
    cached_df = DataFrame(data)
    cached = cached_df[directive].to_list()
    _assert_series_bits(f"{directive} first-cache", cached, batch)

    # Batch append from split
    head = {k: v[:split] for k, v in data.items()}
    tail = {k: v[split:] for k, v in data.items()}
    app_df = DataFrame(head)
    _ = app_df[directive]
    app_df.append(DataFrame(tail))
    _assert_series_bits(f"{directive} batch-append", app_df[directive].to_list(), batch)

    # Step-by-step append from split
    step_df = DataFrame(head)
    _ = step_df[directive]
    for i in range(split, len(batch)):
        step_df.append({k: v[i] for k, v in data.items()})
    _assert_series_bits(f"{directive} step-append", step_df[directive].to_list(), batch)

    # Pickle round-trip at split followed by append
    pickled_df = pickle.loads(pickle.dumps(DataFrame(head)))
    _ = pickled_df[directive]
    pickled_df = pickle.loads(pickle.dumps(pickled_df))
    pickled_df.append(DataFrame(tail))
    _assert_series_bits(f"{directive} pickle-append", pickled_df[directive].to_list(), batch)

    # Contiguous slice ending at split followed by append
    src_df = DataFrame(data)
    _ = src_df[directive]
    sliced = src_df.iloc[:split]
    sliced.append(DataFrame(tail))
    _assert_series_bits(f"{directive} slice-append", sliced[directive].to_list(), batch)

    # Bounded window frame compaction + append
    if window is not None:
        win_df = DataFrame(head, window=window, max_lookback=[directive])
        _ = win_df[directive]
        for i in range(split, len(batch)):
            win_df.append({k: v[i] for k, v in data.items()})
        got_win = win_df[directive].to_list()
        _assert_series_bits(f"{directive} window-append", got_win, batch[-len(got_win):])

    return batch


@pytest.mark.parametrize(
    ("close_at_high", "expected"),
    [(True, 100.0), (False, -100.0)],
)
@pytest.mark.parametrize(
    "directive",
    ["stoch_momentum:1,1", "stoch_momentum:1,3", "stoch_momentum.signal:1,1,3"],
)
def test_smi_one_ulp_range_all_paths(close_at_high: bool, expected: float, directive: str) -> None:
    low = 1.0
    high = math.nextafter(low, math.inf)
    close = high if close_at_high else low
    data = {"high": [high] * 10, "low": [low] * 10, "close": [close] * 10}
    out = _check_all_paths(data, directive, split=6, window=4)
    assert out[-1] == expected


def test_smi_signal_mixed_narrow_to_wide_transition_all_paths() -> None:
    low = 1.0
    high = math.nextafter(low, math.inf)
    data = {
        "high": [high, high, high, 2.0, high, 2.0],
        "low": [low, low, low, 0.0, low, 0.0],
        "close": [high, high, high, 1.0, low, 1.0],
    }
    out = _check_all_paths(data, "stoch_momentum.signal:1,1,3", split=3, window=3)
    assert math.isnan(out[0]) and math.isnan(out[1])
    assert out[2] == 100.0
    assert out[3] == 50.0


def test_cci_narrow_linear_typical_price_all_paths() -> None:
    u = math.ulp(1.0)
    data = {
        "high": [1.0, 1.0 + u, 1.0 + u, 1.0 + u, 1.0 + 2 * u, 1.0 + 2 * u],
        "low": [1.0, 1.0, 1.0 + u, 1.0 + u, 1.0 + u, 1.0 + 2 * u],
        "close": [1.0, 1.0, 1.0, 1.0 + u, 1.0 + u, 1.0 + u],
    }
    out = _check_all_paths(data, "cci:3", split=3, window=3)
    assert math.isnan(out[0]) and math.isnan(out[1])
    assert out[2:] == [100.0, 100.0, 100.0, 100.0]


def test_mfi_narrow_typical_price_direction_all_paths() -> None:
    u = math.ulp(1.0)
    data = {
        "high": [1.0 + u] * 5,
        "low": [1.0 + u, 1.0 + u, 1.0, 1.0 + u, 1.0],
        "close": [1.0, 1.0 + u, 1.0, 1.0 + u, 1.0],
        "volume": [1.0, 1e6, 1.0, 1e6, 1.0],
    }
    out = _check_all_paths(data, "mfi:2", split=3, window=3)
    assert math.isnan(out[0]) and math.isnan(out[1])
    # Exact Fraction check for bar 2: +u/3 bar (vol=1e6) followed by -2u/3 bar (vol=1).
    tp1 = (Fraction(data["high"][1]) + Fraction(data["low"][1]) + Fraction(data["close"][1])) / 3
    tp2 = (Fraction(data["high"][2]) + Fraction(data["low"][2]) + Fraction(data["close"][2])) / 3
    pos = tp1 * Fraction(10**6)
    neg = tp2 * Fraction(1)
    exact = float(100 * pos / (pos + neg))
    assert math.isclose(out[2], exact, rel_tol=1e-14)
    assert math.isclose(out[4], exact, rel_tol=1e-14)


def test_emv_narrow_midpoint_difference_all_paths() -> None:
    u = math.ulp(1.0)
    data = {
        "high": [1.0, 1.0 + u, 1.0 + 2 * u, 1.0 + 3 * u, 1.0 + 4 * u],
        "low": [1.0, 1.0, 1.0 + u, 1.0 + 2 * u, 1.0 + 3 * u],
        "volume": [1.0] * 5,
    }
    out = _check_all_paths(data, "emv:1", split=3, window=3)
    assert math.isnan(out[0])
    uf = Fraction(u)
    want1 = float((uf / 2) * uf * Fraction(10**8))
    want2 = float(uf * uf * Fraction(10**8))
    assert math.isclose(out[1], want1, rel_tol=1e-14)
    assert math.isclose(out[2], want2, rel_tol=1e-14)
    assert math.isclose(out[3], want2, rel_tol=1e-14)


def test_ttm_squeeze_momentum_narrow_midpoint_and_sma_all_paths() -> None:
    u = math.ulp(1.0)
    for close_val, expected in [(1.0, -u / 4.0), (1.0 + u, u / 4.0)]:
        data = {"high": [1.0 + u] * 8, "low": [1.0] * 8, "close": [close_val] * 8}
        out = _check_all_paths(data, "ttm_squeeze:3", split=5, window=4)
        assert out[-1] == expected

    sma_only = {
        "high": [1.0 + u] * 8,
        "low": [1.0 + u] * 8,
        "close": [1.0, 1.0, 1.0 + u, 1.0, 1.0, 1.0 + u, 1.0, 1.0],
    }
    out = _check_all_paths(sma_only, "ttm_squeeze:3", split=5, window=4)
    assert math.isclose(out[4], -5.0 * u / 6.0, rel_tol=1e-14)
    assert math.isclose(out[5], u / 6.0, rel_tol=1e-14)


def test_dpo_narrow_sma_residual_all_paths() -> None:
    u = math.ulp(1.0)
    data = {"close": [1.0, 1.0, 1.0 + u, 1.0, 1.0, 1.0 + u]}
    out = _check_all_paths(data, "dpo:3", split=4, window=3)
    assert math.isnan(out[0]) and math.isnan(out[1])
    assert math.isclose(out[2], -u / 3.0, rel_tol=1e-14)
    assert math.isclose(out[3], -u / 3.0, rel_tol=1e-14)
    assert math.isclose(out[4], 2.0 * u / 3.0, rel_tol=1e-14)

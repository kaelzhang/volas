"""Purpose-built regressions for differences from local price midpoints, typical
prices, and sliding means across every DataFrame execution and continuation path.
"""

from __future__ import annotations

import math
import pickle
import struct
from fractions import Fraction

import pytest

from volas import DataFrame, NA
from volas_rs import NAType


def _assert_series_bits(label: str, actual: list[float | NAType], expected: list[float | NAType]) -> None:
    assert len(actual) == len(expected), f"{label}: length {len(actual)} != {len(expected)}"
    for i, (got, want) in enumerate(zip(actual, expected)):
        if want is NA:
            assert got is NA, f"{label}[{i}]: expected NA, got {got!r}"
            continue
        assert isinstance(got, float), f"{label}[{i}]: expected a valid float, got {got!r}"
        assert struct.pack("d", got) == struct.pack("d", want), f"{label}[{i}]: got {got!r} != {want!r}"


def _check_all_paths(
    data: dict[str, list[float]],
    directive: str,
    split: int,
    window: int | None = None,
) -> list[float | NAType]:
    """Verify batch, first-cache, step append, batch append, pickle, slice and window paths."""
    full_df = DataFrame(data)
    batch = full_df.exec(directive, dtype="object").tolist()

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

    # Contiguous slice -> pickle -> append
    src_df2 = DataFrame(data)
    _ = src_df2[directive]
    sliced_pickled = pickle.loads(pickle.dumps(src_df2.iloc[:split]))
    sliced_pickled.append(DataFrame(tail))
    _assert_series_bits(f"{directive} slice-pickle-append", sliced_pickled[directive].to_list(), batch)

    # Bounded window frame compaction + append (and pickle after compaction + append)
    if window is not None:
        win_df = DataFrame(head, window=window, max_lookback=[directive])
        _ = win_df[directive]
        for i in range(split, len(batch)):
            win_df.append({k: v[i] for k, v in data.items()})
        got_win = win_df[directive].to_list()
        _assert_series_bits(f"{directive} window-append", got_win, batch[-len(got_win):])

        win_p = DataFrame(head, window=window, max_lookback=[directive])
        _ = win_p[directive]
        win_p = pickle.loads(pickle.dumps(win_p))
        for i in range(split, len(batch)):
            win_p.append({k: v[i] for k, v in data.items()})
        got_win_p = win_p[directive].to_list()
        _assert_series_bits(f"{directive} window-pickle-append", got_win_p, batch[-len(got_win_p):])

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
    assert out[0] is NA and out[1] is NA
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
    assert out[0] is NA and out[1] is NA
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
    assert out[0] is NA and out[1] is NA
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
    assert out[0] is NA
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
    assert out[0] is NA and out[1] is NA
    assert math.isclose(out[2], -u / 3.0, rel_tol=1e-14)
    assert math.isclose(out[3], -u / 3.0, rel_tol=1e-14)
    assert math.isclose(out[4], 2.0 * u / 3.0, rel_tol=1e-14)


@pytest.mark.parametrize("directive", ["dkx", "dkx.ma:3"])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_dkx_overflow_recovery_exact_zero_and_scaled_control_all_paths(
    directive: str, k: int
) -> None:
    d = -(1.5 + k * 2.0**-52) * 2.0**1022
    assert (3 * Fraction(d) + Fraction(d) + 2 * Fraction(-2.0 * d)) / 6 == 0
    bars = {
        "open": [-2.0 * d] * 25,
        "high": [-2.0 * d] * 25,
        "low": [d] * 25,
        "close": [d] * 25,
    }
    small = {name: [math.ldexp(x, -64) for x in col] for name, col in bars.items()}
    control = math.ldexp(DataFrame(small).exec(directive)[-1], 64)
    assert control == 0.0

    out = _check_all_paths(bars, directive, split=22, window=23)
    assert out[-1] == 0.0
    assert out[-1] == control


@pytest.mark.parametrize(
    "directive",
    ["stoch_momentum:1,1", "stoch_momentum:1,3", "stoch_momentum.signal:1,1,3"],
)
def test_smi_subnormal_midpoint_residual_all_paths(directive: str) -> None:
    q = math.ulp(0.0)
    h = math.ldexp(1.0, -800)
    c = h / 2.0
    expected = float(100 * (2 * Fraction(c) - Fraction(h) - Fraction(q)) / (Fraction(h) - Fraction(q)))
    assert expected != 0.0

    bars = {"high": [h] * 8, "low": [q] * 8, "close": [c] * 8}
    scaled = {name: [math.ldexp(x, 500) for x in col] for name, col in bars.items()}
    control = DataFrame(scaled).exec(directive)[-1]
    assert control == expected

    out = _check_all_paths(bars, directive, split=5, window=4)
    assert out[-1] == expected
    assert out[-1] == control


def _exact_cci3(high: list[float], low: list[float], close: list[float]) -> float:
    tp = [(Fraction(h) + Fraction(lo) + Fraction(c)) / 3 for h, lo, c in zip(high, low, close)]
    mean = sum(tp) / 3
    mad = sum(abs(t - mean) for t in tp) / 3
    return float((tp[-1] - mean) / (Fraction(0.015) * mad))


def test_cci_wide_window_near_zero_last_deviation_all_paths() -> None:
    u = math.ulp(1.0)
    s = 2.0**-18

    # Sign-flip case: wide window whose last-row deviation is near zero.
    close3 = [1.0 - s, 1.0 + s, 1.0]
    high3 = [close3[0], close3[1] + 5.0 * u, 1.0 + 2.0 * u]
    low3 = list(close3)
    expected = _exact_cci3(high3, low3, close3)
    assert expected < 0.0

    bars = {"high": high3 * 3, "low": low3 * 3, "close": close3 * 3}
    scaled = {name: [math.ldexp(x, -1000) for x in col] for name, col in bars.items()}
    control = DataFrame(scaled).exec("cci:3")[-1]
    assert control == expected

    out = _check_all_paths(bars, "cci:3", split=5, window=4)
    assert out[2] == expected
    assert out[-1] == expected
    assert out[-1] == control
    assert DataFrame({"high": high3, "low": low3, "close": close3})["cci:3 > 0"].to_list()[-1] is False

    # False-zeroing case: rounded typical prices give zero numerator while exact value is negative.
    high_zero = [close3[0], close3[1] + u, 1.0]
    expected_zero = _exact_cci3(high_zero, low3, close3)
    assert expected_zero < 0.0
    out_zero = _check_all_paths(
        {"high": high_zero * 2, "low": low3 * 2, "close": close3 * 2},
        "cci:3",
        split=3,
        window=3,
    )
    assert out_zero[-1] == expected_zero

    # Opposite-sign bars cancelling center to zero while window spread is large.
    opp_h = [1.0 + u, -1.0, 0.0]
    opp_l = [1.0, -1.0, 0.0]
    opp_c = [1.0, -1.0, 0.0]
    expected_opp = _exact_cci3(opp_h, opp_l, opp_c)
    assert expected_opp < 0.0
    out_opp = _check_all_paths(
        {"high": opp_h * 2, "low": opp_l * 2, "close": opp_c * 2},
        "cci:3",
        split=3,
        window=3,
    )
    assert math.isclose(out_opp[-1], expected_opp, rel_tol=1e-12)

    # Both sides of the recovery threshold stay accurate with the right sign.
    for offset in (2.0**-21, 2.0**-19):
        c_t = [1.0 - s, 1.0 + s, 1.0 + offset]
        h_t = [c_t[0], c_t[1] + 5.0 * u, c_t[2] + 2.0 * u]
        want_t = _exact_cci3(h_t, c_t, c_t)
        got_t = _check_all_paths(
            {"high": h_t * 2, "low": c_t * 2, "close": c_t * 2},
            "cci:3",
            split=3,
            window=3,
        )[-1]
        assert got_t > 0.0
        assert math.isclose(got_t, want_t, rel_tol=1e-9)


def test_cci_prefix_invariance_signals_pickle_and_chaining():
    """CCI recovery decisions depend only on the current window (never future rows)."""
    import pickle

    def make_frame(values, *, with_period=False):
        data = {k: list(values) for k in ("high", "low", "close")}
        if with_period:
            data["p"] = [1.0] * len(values)
        return DataFrame(data)

    for sign, signal in ((1.0, "cci:4 < -66.66666666666666"), (-1.0, "cci:4 > 66.66666666666666")):
        base = [sign * 1e308, sign * 1e308, -sign * 1e308, -sign * 1e308]
        short = make_frame(base, with_period=True)
        short_exec = float(short.exec("cci:4")[3])
        short_cached = float(short["cci:4"].to_numpy()[3])
        assert short_exec.hex() == short_cached.hex()
        short_sig = short[signal].to_list()[3]

        for suffix in (1.0, 1e-300, float("nan")):
            ext = make_frame(base + [suffix], with_period=True)
            ext_exec = float(ext.exec("cci:4")[3])
            ext_cached = float(ext["cci:4"].to_numpy()[3])
            assert ext_exec.hex() == short_exec.hex(), f"suffix={suffix}: {ext_exec.hex()} != {short_exec.hex()}"
            assert ext_cached.hex() == short_cached.hex()
            assert ext[signal].to_list()[3] == short_sig

            # Pickle round-trip after 3 rows + append 4th row must match batch bit-for-bit.
            live = make_frame(base[:3], with_period=True)
            _ = live["cci:4"]
            live = pickle.loads(pickle.dumps(live, protocol=5))
            live.append({"high": base[3], "low": base[3], "close": base[3], "p": 1.0})
            assert float(live["cci:4"].to_numpy()[3]).hex() == ext_cached.hex()

            # Chained indicators must also agree at row 3 across prefix and extended batch.
            for chain in ("ma:1@(cci:4)", "mavp:1,1,0@(cci:4),p"):
                assert float(ext[chain].to_numpy()[3]).hex() == float(short[chain].to_numpy()[3]).hex()
                assert float(live[chain].to_numpy()[3]).hex() == float(ext[chain].to_numpy()[3]).hex()


def test_linreg_batch_cache_slice_pickle_resume_and_signals_match():
    """Linear-regression recovery shares one lossless-scaling criterion across all paths."""
    import pickle

    big = 2.0**1023
    cases = [
        ("linearreg:3", [big, big, 1.0, big]),
        ("linearreg_intercept:3", [big, big, 1.0, big]),
        ("tsf:3", [big, big, 1.0, big]),
        ("linearreg_angle:3", [big, big, 1.0, big]),
        ("linearreg_slope:4", [big, 1.0, 0.7 * big, 0.2 * big] * 3),
        # Exponent span boundaries: 1022, 1023, 1043, 1074 (lossless) and 1075 (lossy).
        ("linearreg:3", [big, big, 2.0, big]),
        ("linearreg:3", [big, big, 2.0**-20, big]),
        ("linearreg:3", [big, big, 2.0**-51, big]),
        ("linearreg:3", [big, big, 2.0**-52, big]),
    ]
    for directive, values in cases:
        full = DataFrame({"close": values})
        batch = float(full.exec(directive, dtype="float64")[-1])
        cached = float(full[directive].to_numpy()[-1])
        assert batch.hex() == cached.hex(), f"{directive}: exec vs cached"

        # Cache + append without pickle
        live = DataFrame({"close": values[:-1]})
        _ = live[directive]
        live.append({"close": values[-1]})
        assert float(live[directive].to_numpy()[-1]).hex() == batch.hex(), f"{directive}: live append"

        # Cache + pickle + append
        pickled = DataFrame({"close": values[:-1]})
        _ = pickled[directive]
        pickled = pickle.loads(pickle.dumps(pickled, protocol=5))
        pickled.append({"close": values[-1]})
        assert float(pickled[directive].to_numpy()[-1]).hex() == batch.hex(), f"{directive}: pickle append"

        # Contiguous slice + pickle + append
        sliced = DataFrame({"close": values[:-1]})
        _ = sliced[directive]
        tail = pickle.loads(pickle.dumps(sliced.iloc[1:], protocol=5))
        tail.append({"close": values[-1]})
        assert float(tail[directive].to_numpy()[-1]).hex() == batch.hex(), f"{directive}: slice pickle append"

    # Comparison signal and chained propagation must agree across batch, cache+append, and pickle+append.
    x = [big, big, 1.0, big]
    level = float(DataFrame({"close": x}).exec("linearreg:3", dtype="float64")[-1])
    full_sig = DataFrame({"close": x, "level": [level] * len(x), "p": [1.0] * len(x)})
    want_cmp = full_sig["linearreg:3 > level"].to_list()[-1]
    want_ma = float(full_sig["ma:1@(linearreg:3)"].to_numpy()[-1])
    want_mavp = float(full_sig["mavp:1,1,0@(linearreg:3),p"].to_numpy()[-1])
    assert want_cmp is False

    for use_pickle in (False, True):
        live = DataFrame({"close": x[:-1], "level": [level] * (len(x) - 1), "p": [1.0] * (len(x) - 1)})
        _ = live["linearreg:3"]
        _ = live["linearreg:3 > level"]
        _ = live["ma:1@(linearreg:3)"]
        _ = live["mavp:1,1,0@(linearreg:3),p"]
        if use_pickle:
            live = pickle.loads(pickle.dumps(live, protocol=5))
        live.append({"close": x[-1], "level": level, "p": 1.0})
        assert live["linearreg:3 > level"].to_list()[-1] == want_cmp
        assert float(live["ma:1@(linearreg:3)"].to_numpy()[-1]).hex() == want_ma.hex()
        assert float(live["mavp:1,1,0@(linearreg:3),p"].to_numpy()[-1]).hex() == want_mavp.hex()

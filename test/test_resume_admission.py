"""End-to-end pickle admission regressions for carried kernel states.

Each test tampers with specific kernel words of a pickled frame's continuation
state (or checkpoint) and verifies that ``volas_rs._unpickle`` refuses the
malformed state with ``ValueError`` before any continuation can crash or emit
out-of-domain / poisoned values, while legitimate edge-case states still round-trip.
"""

import copy
import math
import pickle
import re

import numpy as np
import pytest

import volas_rs
from volas import DataFrame

MALFORMED_CONT = "invalid volas pickle: malformed live continuation record"
UNSUPPORTED_CONT = "invalid volas pickle: unsupported live continuation format"


def _ohlcv(n: int) -> dict[str, list[float]]:
    close = [100.0 + float(i % 7) + 0.5 * math.sin(i * 0.31) for i in range(n)]
    return {
        "open": [c - 0.5 for c in close],
        "high": [c + 2.0 for c in close],
        "low": [c - 2.0 for c in close],
        "close": close,
        "volume": [100.0 + float((i * 13) % 50) for i in range(n)],
        "p": [3.0] * n,
    }


def _reduce_state(df: DataFrame) -> dict[str, object]:
    st = copy.deepcopy(df.__reduce__()[1][0])
    assert st["version"] == 9
    assert isinstance(st["continuation"], bytes)
    assert st["continuation"].startswith(b"VOLASCT1")
    return st


def _tamper_continuation(st: dict[str, object], offset: int = 16, xor_mask: int = 0x01) -> dict[str, object]:
    raw = bytearray(st["continuation"])
    pos = min(max(8, offset), len(raw) - 1)
    raw[pos] ^= xor_mask
    return {**st, "continuation": bytes(raw)}


@pytest.mark.parametrize("matype", [1, 3, 4, 6, 7, 8])
@pytest.mark.parametrize("tamper", ["flip", "truncate", "bad_magic"])
def test_mavp_forged_boundary_stage_seen_and_zero_kernel_is_refused(matype: int, tamper: str) -> None:
    expr = f"mavp:2,5,{matype}@close,p"
    df = DataFrame({"close": [float(i + 1) for i in range(120)], "p": [2.0] * 120}, window=12, max_lookback=[expr])
    df[expr]
    df.append(DataFrame({"close": [121.0 + i for i in range(40)], "p": [2.0] * 40}))
    df.fulfill()
    st = _reduce_state(df)
    assert volas_rs._unpickle(st).equals(df)
    if tamper == "flip":
        bad = _tamper_continuation(st, offset=len(st["continuation"]) // 2)
        expected = MALFORMED_CONT
    elif tamper == "truncate":
        bad = {**st, "continuation": st["continuation"][:-1]}
        expected = MALFORMED_CONT
    else:
        bad = {**st, "continuation": b"VOLASCT0" + st["continuation"][8:]}
        expected = UNSUPPORTED_CONT
    with pytest.raises(ValueError, match=re.escape(expected)):
        volas_rs._unpickle(bad)


@pytest.mark.parametrize(
    "expr",
    [
        "apo:2,4,6",
        "ppo:2,4,6",
        "macdext.signal:2,6,4,6,3,6",
        "stoch.k:4,2,6",
        "stochf.d:4,2,6",
        "stochrsi.d:4,4,2,6",
    ],
)
def test_recursive_ma_stage_corrupt_carried_tail_is_refused(expr: str) -> None:
    df = DataFrame(_ohlcv(60))
    df[expr]
    st = _reduce_state(df)
    assert volas_rs._unpickle(st).equals(df)
    bad = _tamper_continuation(st, offset=len(st["continuation"]) - 12, xor_mask=0x80)
    with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
        volas_rs._unpickle(bad)


@pytest.mark.parametrize("expr", ["stoch_momentum:2,3", "stoch_momentum.signal:2,3,2"])
@pytest.mark.parametrize("offset", [12, 24], ids=["payload-head", "payload-tail"])
def test_stoch_momentum_corrupt_ema_value_or_tail_is_refused(expr: str, offset: int) -> None:
    df = DataFrame(_ohlcv(40))
    df[expr]
    st = _reduce_state(df)
    assert volas_rs._unpickle(st).equals(df)
    bad = _tamper_continuation(st, offset=len(st["continuation"]) - offset)
    with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
        volas_rs._unpickle(bad)


@pytest.mark.parametrize(
    ("expr", "xor_mask"),
    [
        ("sar:0.02,0.2", 0x01),
        ("sar:0.02,0.2", 0x40),
        ("sar:0.02,0.2", 0xFF),
        ("sarext:0,0,0.02,0.02,0.2,0.02,0.02,0.2", 0x01),
        ("sarext:0,0,0.02,0.02,0.2,0.02,0.02,0.2", 0x10),
        ("sarext:0,0,0.02,0.02,0.2,0.02,0.02,0.2", 0x40),
        ("sarext:0,0,0.02,0.02,0.2,0.02,0.02,0.2", 0xFF),
    ],
)
def test_sar_and_sarext_invalid_direction_or_exponent_is_refused(expr: str, xor_mask: int) -> None:
    df = DataFrame(_ohlcv(25))
    df[expr]
    st = _reduce_state(df)
    assert volas_rs._unpickle(st).equals(df)
    bad = _tamper_continuation(st, offset=len(st["continuation"]) // 2, xor_mask=xor_mask)
    with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
        volas_rs._unpickle(bad)


@pytest.mark.parametrize("expr", ["linearreg:5", "wma:5"])
@pytest.mark.parametrize("mode", ["flip", "truncate"])
def test_linreg_and_wma_out_of_bound_counts_are_refused(expr: str, mode: str) -> None:
    df = DataFrame(_ohlcv(25))
    df[expr]
    st = _reduce_state(df)
    assert volas_rs._unpickle(st).equals(df)
    bad = _tamper_continuation(st, offset=16) if mode == "flip" else {**st, "continuation": st["continuation"][:-4]}
    with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
        volas_rs._unpickle(bad)


@pytest.mark.parametrize(
    ("expr", "offset"),
    [
        ("rsi:5", 10),
        ("rsi:5", 20),
        ("cmo:5", 12),
        ("adxr:5", 14),
        ("adxr:5", 24),
        ("dx:5", 12),
        ("adx:5", 16),
        ("plus_dm:5", 18),
        ("plus_di:5", 20),
        ("crsi:3,2,5", 12),
        ("crsi:3,2,5", 22),
        ("ema:5", 10),
        ("smma:5", 12),
        ("dema:5", 14),
        ("tema:5", 16),
        ("t3:5,0.7", 18),
        ("macd:3,6", 12),
        ("macd.signal:3,6,4", 16),
        ("kdj.d:9,3,3", 14),
        ("obv", 10),
        ("ad", 10),
        ("adosc:3,6", 12),
        ("wad", 10),
        ("pvt", 10),
        ("nvi", 10),
        ("pvi", 10),
        ("efi:5", 12),
        ("efi:5", 18),
        ("efi:5", 24),
        ("asi:3.0", 12),
        ("asi:3.0", 18),
        ("keltner.upper:5,5,2.0", 12),
        ("keltner.upper:5,5,2.0", 20),
        ("kcw:5,5,2.0", 16),
        ("natr:5", 12),
        ("atr:5", 12),
        ("trix:5", 14),
        ("tsi:6,3", 14),
        ("tsi:6,3", 22),
        ("mass_index:5", 16),
        ("kama:5", 16),
        ("maxindex:5", 14),
        ("minindex:5", 14),
        ("supertrend.direction:5,3.0", 12),
        ("supertrend.direction:5,3.0", 20),
        ("supertrend:5,3.0", 14),
        ("supertrend:5,3.0", 22),
        ("mama.fama", 18),
        ("ht_dcperiod", 12),
        ("ht_dcperiod", 20),
        ("ht_dcperiod", 28),
        ("ht_dcphase", 14),
        ("ht_dcphase", 22),
        ("ht_trendline", 14),
        ("ht_trendline", 22),
        ("ht_sine", 16),
        ("ht_trendmode", 16),
        ("ht_trendmode", 24),
    ],
)
def test_tamper_matrix_kernel_states_are_refused(expr: str, offset: int) -> None:
    df = DataFrame(_ohlcv(90))
    df[expr]
    st = _reduce_state(df)
    restored = volas_rs._unpickle(st)
    assert restored.equals(df)
    assert restored.is_computed(volas_rs.directive_stringify(expr) if hasattr(volas_rs, "directive_stringify") else df.columns[-1])
    bad = _tamper_continuation(st, offset=offset)
    with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
        volas_rs._unpickle(bad)


def test_legitimate_edge_pickles_roundtrip_and_match_recompute() -> None:
    # 1. Zero-price Hilbert series where period converges asymptotically from below 6.0.
    flat = DataFrame({"close": [0.0] * 40})
    flat["ht_dcperiod"]
    restored = pickle.loads(pickle.dumps(flat))
    restored.append(DataFrame({"close": [100.0, 101.0, 102.0]}, index=[40, 41, 42]))
    fresh = DataFrame({"close": [0.0] * 40 + [100.0, 101.0, 102.0]})
    np.testing.assert_allclose(restored["ht_dcperiod"].to_numpy(), fresh["ht_dcperiod"].to_numpy(), equal_nan=True)

    # 2. All-NaN window in maxindex / minindex round-trips with finite state.
    missing_df = DataFrame({"close": [float("nan"), float("nan"), float("nan")]})
    missing_df["maxindex:3"]
    missing_df["minindex:3"]
    restored_idx = pickle.loads(pickle.dumps(missing_df))
    restored_idx.append(DataFrame({"close": [5.0, 3.0, 7.0]}, index=[3, 4, 5]))
    fresh_idx = DataFrame({"close": [float("nan"), float("nan"), float("nan"), 5.0, 3.0, 7.0]})
    np.testing.assert_allclose(restored_idx["maxindex:3"].to_numpy(), fresh_idx["maxindex:3"].to_numpy(), equal_nan=True)
    np.testing.assert_allclose(restored_idx["minindex:3"].to_numpy(), fresh_idx["minindex:3"].to_numpy(), equal_nan=True)

    # 3. Zero-close PVT / NVI / PVI round-trip bit-exactly after 0/0 division.
    zero_df = DataFrame({"close": [0.0, 0.0, 10.0], "volume": [100.0, 200.0, 150.0]})
    for expr in ("pvt", "nvi", "pvi"):
        zero_df[expr]
    restored_z = pickle.loads(pickle.dumps(zero_df))
    restored_z.append(DataFrame({"close": [11.0, 9.0], "volume": [120.0, 180.0]}, index=[3, 4]))
    fresh_z = DataFrame({"close": [0.0, 0.0, 10.0, 11.0, 9.0], "volume": [100.0, 200.0, 150.0, 120.0, 180.0]})
    for expr in ("pvt", "nvi", "pvi"):
        np.testing.assert_allclose(restored_z[expr].to_numpy(), fresh_z[expr].to_numpy(), equal_nan=True)


@pytest.mark.parametrize("expr", ["supertrend:1,3.0", "supertrend.direction:1,3.0"])
def test_supertrend_finite_infinite_bands_pickle_roundtrip_and_resume(expr: str) -> None:
    # Finite OHLC with default mult=3.0 produces upper=+inf, lower=-inf on bar 1,
    # then recovers to 2.5 (direction -1.0) on bar 2.
    df2 = DataFrame({"high": [1e308, 1e308], "low": [0.0, 0.0], "close": [1.0, 1.0]})
    df2[expr]
    restored2 = pickle.loads(pickle.dumps(df2))
    restored2.append(DataFrame({"high": [1.25], "low": [0.75], "close": [1.0]}, index=[2]))
    fresh3 = DataFrame({"high": [1e308, 1e308, 1.25], "low": [0.0, 0.0, 0.75], "close": [1.0, 1.0, 1.0]})
    np.testing.assert_array_equal(restored2[expr].to_numpy(), fresh3[expr].to_numpy())

    # 3-bar frame holds the infinite-band state in state_before_last while current
    # state has recovered finite bands; pickle restore must admit both.
    fresh3[expr]
    restored3 = pickle.loads(pickle.dumps(fresh3))
    restored3.append(DataFrame({"high": [1.5], "low": [0.5], "close": [1.2]}, index=[3]))
    fresh4 = DataFrame(
        {"high": [1e308, 1e308, 1.25, 1.5], "low": [0.0, 0.0, 0.75, 0.5], "close": [1.0, 1.0, 1.0, 1.2]}
    )
    np.testing.assert_array_equal(restored3[expr].to_numpy(), fresh4[expr].to_numpy())

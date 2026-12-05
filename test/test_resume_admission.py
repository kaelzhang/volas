"""End-to-end pickle admission regressions for carried kernel states.

Each test tampers with specific kernel words of a pickled frame's continuation
state (or checkpoint) and verifies that ``volas_rs._unpickle`` refuses the
malformed state with ``ValueError`` before any continuation can crash or emit
out-of-domain / poisoned values, while legitimate edge-case states still round-trip.
"""

import copy
import math
import pickle

import numpy as np
import pytest

import volas_rs
from volas import DataFrame

NOT_OWN = "continuation is not its own"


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
    return copy.deepcopy(df.__reduce__()[1][0])


def _tamper_kernel_state(df: DataFrame, expr: str, edits: list[tuple[int, float]]) -> dict[str, object]:
    df[expr]
    st = _reduce_state(df)
    computed = st["computed"]
    assert isinstance(computed, list)
    entry = computed[0]
    at, words = entry["state"]
    arr = list(words)
    for k_idx, val in edits:
        arr[6 + k_idx] = val
    entry["state"] = (at, np.array(arr, dtype=np.float64))
    entry["state_before_last"] = None
    return st


@pytest.mark.parametrize("matype", [1, 3, 4, 6, 7, 8])
@pytest.mark.parametrize("bad_kernel", [0.0, float("nan")])
def test_mavp_forged_boundary_stage_seen_and_zero_kernel_is_refused(matype: int, bad_kernel: float) -> None:
    expr = f"mavp:2,5,{matype}@close,p"
    df = DataFrame({"close": [float(i + 1) for i in range(120)], "p": [2.0] * 120}, window=12, max_lookback=[expr])
    df[expr]
    df.append(DataFrame({"close": [121.0 + i for i in range(40)], "p": [2.0] * 40}))
    df.fulfill()
    st = _reduce_state(df)
    computed = st["computed"]
    assert isinstance(computed, list)
    entry = computed[0]
    cp = entry["checkpoint"]
    assert cp is not None
    words = list(cp["state"])
    tail_len = int(words[6 + 1])
    first_entry = 6 + 2 + tail_len
    lanes = 1 if matype == 7 else 4
    stride = (len(words) - first_entry) // lanes
    # Forge stage_seen=0 on a seeded boundary and overwrite the first entry's kernel words.
    words[first_entry + 1] = 0.0
    for j in range(first_entry + 2, first_entry + stride):
        words[j] = bad_kernel
    cp["state"] = np.array(words, dtype=np.float64)
    entry["state"] = None
    entry["state_before_last"] = None
    with pytest.raises(ValueError, match=NOT_OWN):
        volas_rs._unpickle(st)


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
    computed = st["computed"]
    assert isinstance(computed, list)
    entry = computed[0]
    at, words = entry["state"]
    arr = list(words)
    k_len = int(arr[0])
    # Last word of the stage kernel is a carried complete input tail word (except PPO,
    # whose last 2 words are scale words; step back 3 words for PPO).
    target = 6 + k_len - (3 if expr.startswith("ppo:") else 1)
    arr[target] = float("nan")
    entry["state"] = (at, np.array(arr, dtype=np.float64))
    entry["state_before_last"] = None
    with pytest.raises(ValueError, match=NOT_OWN):
        volas_rs._unpickle(st)


@pytest.mark.parametrize("expr", ["stoch_momentum:2,3", "stoch_momentum.signal:2,3,2"])
@pytest.mark.parametrize("offset", [1, 3])
def test_stoch_momentum_corrupt_ema_value_or_tail_is_refused(expr: str, offset: int) -> None:
    df = DataFrame(_ohlcv(40))
    st = _tamper_kernel_state(df, expr, [(offset, float("nan"))])
    with pytest.raises(ValueError, match=NOT_OWN):
        volas_rs._unpickle(st)


@pytest.mark.parametrize(
    ("expr", "bad_dir"),
    [
        ("sar:0.02,0.2", -1.0),
        ("sar:0.02,0.2", float("nan")),
        ("sar:0.02,0.2", 2.0),
        ("sarext:0,0,0.02,0.02,0.2,0.02,0.02,0.2", -1.0),
        ("sarext:0,0,0.02,0.02,0.2,0.02,0.02,0.2", 500.0),
        ("sarext:0,0,0.02,0.02,0.2,0.02,0.02,0.2", 2.0),
        ("sarext:0,0,0.02,0.02,0.2,0.02,0.02,0.2", float("nan")),
    ],
)
def test_sar_and_sarext_invalid_direction_or_exponent_is_refused(expr: str, bad_dir: float) -> None:
    df = DataFrame(_ohlcv(25))
    st = _tamper_kernel_state(df, expr, [(0, bad_dir)])
    with pytest.raises(ValueError, match=NOT_OWN):
        volas_rs._unpickle(st)


@pytest.mark.parametrize("expr", ["linearreg:5", "wma:5"])
@pytest.mark.parametrize("edits", [[(4, 999.0)], [(5, 999.0)]])
def test_linreg_and_wma_out_of_bound_counts_are_refused(expr: str, edits: list[tuple[int, float]]) -> None:
    df = DataFrame(_ohlcv(25))
    st = _tamper_kernel_state(df, expr, edits)
    with pytest.raises(ValueError, match=NOT_OWN):
        volas_rs._unpickle(st)


@pytest.mark.parametrize(
    ("expr", "edits"),
    [
        ("rsi:5", [(1, -10.0)]),
        ("rsi:5", [(0, float("nan"))]),
        ("cmo:5", [(0, -5.0)]),
        ("adxr:5", [(5, -999.0)]),
        ("adxr:5", [(5, 150.0)]),
        ("dx:5", [(5, -1.0)]),
        ("adx:5", [(5, float("inf"))]),
        ("plus_dm:5", [(0, -1.0)]),
        ("plus_di:5", [(2, float("nan"))]),
        ("crsi:3,2,5", [(8, float("inf"))]),
        ("crsi:3,2,5", [(8, 1.5)]),
        ("ema:5", [(0, float("nan"))]),
        ("smma:5", [(0, float("inf"))]),
        ("dema:5", [(1, float("inf"))]),
        ("tema:5", [(2, float("nan"))]),
        ("t3:5,0.7", [(5, float("nan"))]),
        ("macd:3,6", [(0, float("nan"))]),
        ("macd.signal:3,6,4", [(2, float("nan"))]),
        ("kdj.d:9,3,3", [(0, float("inf"))]),
        ("obv", [(3, float("inf"))]),
        ("ad", [(0, float("nan"))]),
        ("adosc:3,6", [(1, float("inf"))]),
        ("wad", [(3, float("inf"))]),
        ("pvt", [(3, float("inf"))]),
        ("nvi", [(2, float("inf"))]),
        ("pvi", [(1, float("nan"))]),
        ("efi:5", [(3, float("inf"))]),
        ("efi:5", [(2, float("inf"))]),
        ("efi:5", [(0, float("nan"))]),
        ("asi:3.0", [(2, float("inf"))]),
        ("asi:3.0", [(3, float("nan"))]),
        ("keltner.upper:5,5,2.0", [(0, float("nan"))]),
        ("keltner.upper:5,5,2.0", [(3, float("inf"))]),
        ("kcw:5,5,2.0", [(3, float("nan"))]),
        ("natr:5", [(0, float("nan"))]),
        ("atr:5", [(0, float("inf"))]),
        ("trix:5", [(1, float("nan"))]),
        ("tsi:6,3", [(2, -1.0)]),
        ("tsi:6,3", [(6, float("inf"))]),
        ("mass_index:5", [(0, float("nan"))]),
        ("kama:5", [(0, float("nan"))]),
        ("maxindex:5", [(1, float("nan"))]),
        ("minindex:5", [(1, float("inf"))]),
        ("supertrend.direction:5,3.0", [(0, float("nan"))]),
        ("supertrend.direction:5,3.0", [(0, 0.0)]),
        ("supertrend:5,3.0", [(1, float("nan")), (2, float("nan"))]),
        ("supertrend:5,3.0", [(3, float("inf"))]),
        ("mama.fama", [(62, float("nan"))]),
        ("ht_dcperiod", [(45, -100.0), (46, -100.0)]),
        ("ht_dcperiod", [(45, float("nan"))]),
        ("ht_dcperiod", [(0, float("inf"))]),
        ("ht_dcphase", [(45, -100.0), (46, -100.0)]),
        ("ht_dcphase", [(61, float("nan"))]),
        ("ht_trendline", [(45, -100.0), (46, -100.0)]),
        ("ht_trendline", [(61, float("inf"))]),
        ("ht_sine", [(45, -100.0), (46, -100.0)]),
        ("ht_trendmode", [(45, -100.0), (46, -100.0)]),
        ("ht_trendmode", [(118, 2.0)]),
    ],
)
def test_tamper_matrix_kernel_states_are_refused(expr: str, edits: list[tuple[int, float]]) -> None:
    df = DataFrame(_ohlcv(90))
    st = _tamper_kernel_state(df, expr, edits)
    with pytest.raises(ValueError, match=NOT_OWN):
        volas_rs._unpickle(st)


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

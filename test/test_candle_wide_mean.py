"""Purpose-built regressions for extended-exponent candle window means."""

from __future__ import annotations

import math
import pickle

import pytest

import volas


def _cancelling_overflow_subnormal_ohlc() -> dict[str, list[float]]:
    """Two opposite overflowing HighLow ranges cancel, leaving eight subnormal bars.

    At row 10 the 10-bar HighLow mean is exactly 0.8 * 2^-1070, so the 0.1 * mean
    Doji threshold is 0.08 * 2^-1070, strictly above bar 10's 0.05 * 2^-1070 body.
    """
    big = math.ldexp(1.5, 1023)
    sm = math.ldexp(1.0, -1070)
    return {
        "open": [0.0] * 11,
        "high": [big, -big] + [sm] * 9,
        "low": [-big, big] + [0.0] * 9,
        "close": [0.0] * 10 + [0.05 * sm],
    }


def _slice_dict(data: dict[str, list[float]], start: int, stop: int) -> dict[str, list[float]]:
    return {k: v[start:stop] for k, v in data.items()}


@pytest.mark.parametrize("directive", ["cdl.doji", "cdl.longleggeddoji"])
def test_candle_wide_mean_keeps_subnormal_bars_across_all_paths(directive: str) -> None:
    data = _cancelling_overflow_subnormal_ohlc()

    # 1. exec
    df_exec = volas.DataFrame(data)
    exec_vals = df_exec.exec(directive).tolist()
    assert exec_vals[10] == 100.0

    # 2. cache
    df_cache = volas.DataFrame(data)
    cache_vals = df_cache[directive].to_list()
    assert cache_vals[10] == 100.0

    # 3. append
    df_append = volas.DataFrame(_slice_dict(data, 0, 10))
    _ = df_append[directive]
    df_append.append(volas.DataFrame(_slice_dict(data, 10, 11), index=[10]))
    assert df_append[directive].to_list()[10] == 100.0

    # 4. pickle + append
    df_pickle = volas.DataFrame(_slice_dict(data, 0, 10))
    _ = df_pickle[directive]
    restored = pickle.loads(pickle.dumps(df_pickle))
    restored.append(volas.DataFrame(_slice_dict(data, 10, 11), index=[10]))
    assert restored[directive].to_list()[10] == 100.0

    # 5. slice + append
    df_base = volas.DataFrame(data)
    _ = df_base[directive]
    df_sliced = df_base.iloc[:10]
    df_sliced.append(volas.DataFrame(_slice_dict(data, 10, 11), index=[10]))
    assert df_sliced[directive].to_list()[10] == 100.0

    # 6. window=
    df_win = volas.DataFrame(_slice_dict(data, 0, 10), window=11, max_lookback=[directive])
    df_win.append(volas.DataFrame(_slice_dict(data, 10, 11), index=[10]))
    assert df_win[directive].to_list()[-1] == 100.0

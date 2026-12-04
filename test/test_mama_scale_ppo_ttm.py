"""Purpose-built regressions for finite-MA PPO/BIAS subnormal cancellation and
TTM Squeeze zero-multiplier overflow / MIN_POSITIVE boundary invariance.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import volas

MP = float(np.finfo(np.float64).tiny)  # 2^-1022
SUBNORMAL_UNIT = 2.0**-1074
SCALE_UP = 2.0**500


def _assert_bits_equal(got: np.ndarray, want: np.ndarray, label: str) -> None:
    assert len(got) == len(want), f"{label}: length mismatch {len(got)} vs {len(want)}"
    for i, (a, b) in enumerate(zip(got, want, strict=True)):
        if np.isnan(b):
            assert np.isnan(a), f"{label} row {i}: expected NaN, got {a!r}"
        else:
            assert float(a).hex() == float(b).hex(), (
                f"{label} row {i}: got {a!r} ({float(a).hex()}) != want {b!r} ({float(b).hex()})"
            )


@pytest.mark.parametrize(
    ("expr", "base"),
    [
        ("ppo:2,4,0@x", [2.0**-800, -2.0**-800, SUBNORMAL_UNIT, SUBNORMAL_UNIT]),
        ("bias:4@x", [2.0**-800, -2.0**-800, SUBNORMAL_UNIT, SUBNORMAL_UNIT]),
        ("ppo:2,4,2@x", [2.0**-799, -2.0**-800, SUBNORMAL_UNIT, SUBNORMAL_UNIT]),
        ("ppo:2,6,5@x", [2.0**-799, 0.0, 0.0, 2.0**-1071, 0.0, -2.0**-799]),
        ("ppo:2,4,0@x", [1.0, -1.0, SUBNORMAL_UNIT, SUBNORMAL_UNIT]),
        ("bias:4@x", [1.0, -1.0, SUBNORMAL_UNIT, SUBNORMAL_UNIT]),
        ("ppo:2,4,2@x", [2.0, -1.0, SUBNORMAL_UNIT, SUBNORMAL_UNIT]),
        ("ppo:2,6,5@x", [2.0, 0.0, 0.0, 2.0**-1071, 0.0, -2.0]),
        ("ppo:2,4,0@x", [MP, MP, MP, MP - SUBNORMAL_UNIT]),
        ("bias:4@x", [MP, MP, MP, MP - SUBNORMAL_UNIT]),
        ("ppo:2,4,2@x", [MP, MP, MP, MP - SUBNORMAL_UNIT]),
        ("ppo:2,4,5@x", [MP, MP, MP, MP - SUBNORMAL_UNIT]),
        (
            "ppo:2,7,0@x",
            [2.0**-1020] * 6 + [2.0**-1020 + 3.0 * 2.0**-1072],
        ),
        ("ppo:2,4,0@x", [1.0, -1.0, SUBNORMAL_UNIT, -SUBNORMAL_UNIT]),
    ],
)
def test_finite_ppo_and_bias_scale_invariant_across_all_paths(
    expr: str, base: list[float]
) -> None:
    # Prepend one zero warm-up row so the head frame is past lookback and carries state
    # before appending the final cancellation / boundary row.
    series = np.array([0.0, *base], dtype=np.float64)
    scaled = np.array([v * SCALE_UP for v in series], dtype=np.float64)
    want = volas.DataFrame({"x": scaled}).exec(expr)

    # 1. Pure exec and cached read
    df_full = volas.DataFrame({"x": series})
    _assert_bits_equal(df_full.exec(expr), want, f"{expr} exec")
    _assert_bits_equal(df_full[expr].to_numpy(), want, f"{expr} cached")

    # 2. Incremental append
    cut = len(series) - 1
    df_inc = volas.DataFrame({"x": series[:cut]})
    _ = df_inc[expr]
    df_inc.append(volas.DataFrame({"x": series[cut:]}))
    _assert_bits_equal(df_inc[expr].to_numpy(), want, f"{expr} append")

    # 3. Pickle round-trip then append
    df_head = volas.DataFrame({"x": series[:cut]})
    _ = df_head[expr]
    df_pk = pickle.loads(pickle.dumps(df_head))
    df_pk.append({"x": float(series[cut])})
    _assert_bits_equal(df_pk[expr].to_numpy(), want, f"{expr} pickle+append")

    # 4. Contiguous tail slice then append
    df_sl = df_head[1:]
    df_sl.append({"x": float(series[cut])})
    _assert_bits_equal(df_sl[expr].to_numpy(), want[1:], f"{expr} slice+append")


def test_finite_ppo_and_bias_windowed_and_multi_row_series() -> None:
    u = SUBNORMAL_UNIT
    series = np.array(
        [
            2.0**-800,
            -2.0**-800,
            u,
            u,
            2.0 * u,
            3.0 * u,
            1.0,
            1.0,
            MP,
            MP,
            MP,
            MP - u,
            2.0**-799,
            0.0,
            0.0,
            2.0**-1071,
            0.0,
            -2.0**-799,
        ],
        dtype=np.float64,
    )
    scaled = series * SCALE_UP

    for expr in ("ppo:2,4,0@x", "bias:4@x", "ppo:2,4,2@x", "ppo:2,6,5@x"):
        want = volas.DataFrame({"x": scaled}).exec(expr)
        df_w = volas.DataFrame({"x": series[:7]}, window=10, max_lookback=[expr])
        _ = df_w[expr]
        for v in series[7:]:
            df_w.append({"x": float(v)})
        _assert_bits_equal(df_w[expr].to_numpy(), want[-10:], f"{expr} windowed")


@pytest.mark.parametrize("exp", [0, 1022, 1023])
def test_ttm_squeeze_on_zero_kc_mult_with_overflowed_atr(exp: int) -> None:
    s = 2.0**exp
    df = volas.DataFrame(
        {
            "high": np.full(4, 1.5 * s, dtype=np.float64),
            "low": np.full(4, -1.5 * s, dtype=np.float64),
            "close": np.zeros(4, dtype=np.float64),
        }
    )
    want = np.array([np.nan, np.nan, 0.0, 0.0], dtype=np.float64)
    for expr in ("ttm_squeeze.on:2,2.0,0.0", "ttm_squeeze.on:2,0.0,0.0"):
        _assert_bits_equal(df.exec(expr), want, f"{expr} exp={exp} exec")
        _assert_bits_equal(df[expr].to_numpy(), want, f"{expr} exp={exp} cached")

    df_var = volas.DataFrame(
        {
            "high": np.full(4, 1.5 * s, dtype=np.float64),
            "low": np.full(4, -1.5 * s, dtype=np.float64),
            "close": np.array([-s, s, -s, s], dtype=np.float64),
        }
    )
    want_bb0 = np.array([np.nan, np.nan, 1.0, 1.0], dtype=np.float64)
    _assert_bits_equal(
        df_var.exec("ttm_squeeze.on:2,0.0,1.5"), want_bb0, f"bb=0 exp={exp}"
    )

    # Append + pickle parity across the overflowing row.
    df_head = volas.DataFrame(
        {
            "high": np.full(3, 1.5 * s, dtype=np.float64),
            "low": np.full(3, -1.5 * s, dtype=np.float64),
            "close": np.zeros(3, dtype=np.float64),
        }
    )
    _ = df_head["ttm_squeeze.on:2,2.0,0.0"]
    df_pk = pickle.loads(pickle.dumps(df_head))
    df_pk.append({"high": 1.5 * s, "low": -1.5 * s, "close": 0.0})
    _assert_bits_equal(
        df_pk["ttm_squeeze.on:2,2.0,0.0"].to_numpy(),
        want,
        f"ttm_squeeze.on exp={exp} pickle+append",
    )


def test_ttm_squeeze_on_min_positive_round_up_edges() -> None:
    u = SUBNORMAL_UNIT
    # True stddev = mp - 0.5*u < mp = atr, but unscaled f64 stddev rounds up to mp.
    h = np.array([0.0, MP, MP], dtype=np.float64)
    l = np.zeros(3, dtype=np.float64)
    c = np.array([0.0, 0.0, 2.0 * MP - u], dtype=np.float64)
    got = volas.DataFrame({"high": h, "low": l, "close": c}).exec(
        "ttm_squeeze.on:2,1.0,1.0"
    )
    want = volas.DataFrame(
        {"high": h * SCALE_UP, "low": l, "close": c * SCALE_UP}
    ).exec("ttm_squeeze.on:2,1.0,1.0")
    assert want[2] == 1.0
    _assert_bits_equal(got, want, "ttm_squeeze.on sd round-up to MIN_POSITIVE")

    # Product bb_mult * sd rounds up to MIN_POSITIVE while strictly below kc_mult * atr.
    bb_m = 2.0**-500
    df_prod = volas.DataFrame(
        {"high": h * SCALE_UP, "low": l, "close": c * SCALE_UP}
    )
    got_prod = df_prod.exec(f"ttm_squeeze.on:2,{bb_m!r},{bb_m!r}")
    _assert_bits_equal(got_prod, want, "ttm_squeeze.on bb product round-up to MIN_POSITIVE")

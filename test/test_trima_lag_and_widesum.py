"""Purpose-built regressions for TRIMA serialized inexact lag windows and WideSum ties.

Each fixture is hand-built for a specific numerical edge case and checked against
exact rational (`fractions.Fraction`) references and across batch, step, chunk
resume, pickle round-trip, contiguous slice, and windowed-frame paths.
"""

from fractions import Fraction
import math
import pickle

import numpy as np
import pytest

from volas import DataFrame


# Five ordinary finite floats whose exact sum needs 3 non-overlapping words, so
# Csum serializes it as [hi, NaN]. At the 5-row inner window its two-word mean
# (mean_of_words) differs by 1.0 (1 ULP) from Exact::divided_by, exposing any
# mismatch between the entering and leaving inner-mean read rules.
THREE_WORD_WINDOW = [
    float.fromhex("0x1.8000000000000p+54"),
    float.fromhex("0x1.0000000000001p+0"),
    float.fromhex("-0x1.0000000000000p-60"),
    -1.5,
    -3.0,
]


def _exact_post_exit_trima_row15(values: list[float]) -> float:
    """Exact Fraction TRIMA(10) = SMA(6, SMA(5, values)) at row 15.

    At row 15, the 3-word window (rows 5..9) has just left the outer 6-row window;
    the 6 remaining inner windows (rows 6..10 through 11..15) hold only small terms
    whose exact rational inner means agree bit-for-bit with two-word means.
    """
    inner = [sum(Fraction(v) for v in values[j - 4 : j + 1]) / 5 for j in range(10, 16)]
    return float(sum(inner) / 6)


def _assert_bit_exact(got: np.ndarray, want: np.ndarray, label: str) -> None:
    got_f = np.asarray(got, dtype=np.float64)
    want_f = np.asarray(want, dtype=np.float64)
    assert got_f.shape == want_f.shape, label
    both_nan = np.isnan(got_f) & np.isnan(want_f)
    same_bits = got_f.view(np.uint64) == want_f.view(np.uint64)
    assert bool(np.all(both_nan | same_bits)), (
        f"{label}: first mismatch at {np.flatnonzero(~(both_nan | same_bits))[:5]}: "
        f"got={got_f[~(both_nan | same_bits)][:5]} want={want_f[~(both_nan | same_bits)][:5]}"
    )


@pytest.mark.parametrize(
    "expr",
    [
        "trima:10@x",
        "ma:10,5@x",
        "apo:5,10,5@x",
        "ppo:5,10,5@x",
        "macdext:5,5,10,5@x",
    ],
)
def test_trima_and_wrappers_clear_inexact_three_word_lag_across_paths(expr: str) -> None:
    xs = np.array([0.0] * 5 + THREE_WORD_WINDOW + [0.0] * 40, dtype=np.float64)
    batch = np.asarray(DataFrame({"x": xs}).exec(expr), dtype=np.float64)

    # Exact Fraction checks after the 3-word inner window exits:
    if expr in ("trima:10@x", "ma:10,5@x"):
        assert batch[15].hex() == _exact_post_exit_trima_row15(xs.tolist()).hex()
        assert batch[49] == 0.0
    else:
        assert batch[49] == 0.0

    # Chunk resume from row 11 (prior to exit)
    df_chunk = DataFrame({"x": xs[:11]})
    _ = df_chunk[expr]
    df_chunk.append(DataFrame({"x": xs[11:]}))
    _assert_bit_exact(df_chunk[expr].to_numpy(), batch, f"{expr} chunk resume")

    # Single-row step resume from row 11
    df_step = DataFrame({"x": xs[:11]})
    _ = df_step[expr]
    for k in range(11, len(xs)):
        df_step.append({"x": float(xs[k])})
    _assert_bit_exact(df_step[expr].to_numpy(), batch, f"{expr} 1-by-1 step")

    # Fresh frame cached at row 16 -> pickle round-trip -> append
    df_fresh = DataFrame({"x": xs[:16]})
    _ = df_fresh[expr]
    df_pk = pickle.loads(pickle.dumps(df_fresh))
    df_pk.append(DataFrame({"x": xs[16:]}))
    _assert_bit_exact(df_pk[expr].to_numpy(), batch, f"{expr} pickle->append")

    # Fresh frame cached at row 16 -> contiguous slice -> append
    df_sl = df_fresh[2:]
    df_sl.append(DataFrame({"x": xs[16:]}))
    _assert_bit_exact(df_sl[expr].to_numpy(), batch[2:], f"{expr} slice->append")

    # Windowed frame with 1-by-1 append
    df_win = DataFrame({"x": xs[:11]}, window=20, max_lookback=[expr])
    _ = df_win[expr]
    for k in range(11, len(xs)):
        df_win.append({"x": float(xs[k])})
    _assert_bit_exact(df_win[expr].to_numpy(), batch[-20:], f"{expr} window=20")


def test_trima_mavp_and_large_scale_inexact_lag_stay_bit_exact() -> None:
    xs = np.array([0.0] * 5 + THREE_WORD_WINDOW + [0.0] * 40, dtype=np.float64)
    periods = np.full(len(xs), 10.0, dtype=np.float64)
    expr = "mavp:2,10,5@x,p"
    batch = np.asarray(DataFrame({"x": xs, "p": periods}).exec(expr), dtype=np.float64)
    assert batch[15].hex() == _exact_post_exit_trima_row15(xs.tolist()).hex()
    assert batch[49] == 0.0

    df_mv = DataFrame({"x": xs[:11], "p": periods[:11]})
    _ = df_mv[expr]
    df_mv.append(DataFrame({"x": xs[11:], "p": periods[11:]}))
    _assert_bit_exact(df_mv[expr].to_numpy(), batch, "mavp chunk resume")

    df_win = DataFrame({"x": xs[:11], "p": periods[:11]}, window=20, max_lookback=[expr])
    _ = df_win[expr]
    for k in range(11, len(xs)):
        df_win.append({"x": float(xs[k]), "p": 10.0})
    _assert_bit_exact(df_win[expr].to_numpy(), batch[-20:], "mavp window=20")

    # Power-of-two scaled copy (2^546 brings 1.5*2^54 to 1.5*2^600): exact scaling invariant.
    scaled = np.ldexp(xs, 546)
    batch_scaled = np.asarray(DataFrame({"x": scaled}).exec("trima:10@x"), dtype=np.float64)
    df_s = DataFrame({"x": scaled[:11]})
    _ = df_s["trima:10@x"]
    df_s.append(DataFrame({"x": scaled[11:]}))
    _assert_bit_exact(df_s["trima:10@x"].to_numpy(), batch_scaled, "trima 2^600 scale resume")
    assert batch_scaled[49] == 0.0


def test_correl_five_word_half_ulp_tie_preserves_tail_tie_breaker_across_paths() -> None:
    # Pair of equal band_mid terms placed at x=1 and x=0 contributes strictly zero to
    # 16*sum(x*y) - sum(x)*sum(y), yet lifts sxy from 4 words to 5 words. The top-4
    # numerator equals 2^605 + 2^552, an exact half-ULP tie against divisor 2^606, so
    # the 5th word (+2^104 or -2^104) decides the rounding bit.
    big_a = 2.0**600
    big_b = 2.0**548
    band_hi = 2.0**400
    band_mid = 2.0**300
    band_lo = 2.0**100

    x_win = [1.0] * 8 + [0.0] * 8
    y_four_pos = [
        big_a, big_a, big_b, band_hi, 0.0, band_lo, 0.0, 0.0,
        -big_a, -big_a, -big_b, band_hi, 0.0, -band_lo, 0.0, 0.0,
    ]
    y_five_pos = [
        big_a, big_a, big_b, band_hi, band_mid, band_lo, 0.0, 0.0,
        -big_a, -big_a, -big_b, band_hi, band_mid, -band_lo, 0.0, 0.0,
    ]
    y_five_neg = [
        big_a, big_a, big_b, band_hi, band_mid, -band_lo, 0.0, 0.0,
        -big_a, -big_a, -big_b, band_hi, band_mid, band_lo, 0.0, 0.0,
    ]

    # Exact Fraction proof of the numerator relative to the exact midpoint (0.5 + 2^-54) * 2^606:
    divisor_exact = Fraction(2**606)
    for y_vals, want in (
        (y_four_pos, float.fromhex("0x1.0000000000001p-1")),
        (y_five_pos, float.fromhex("0x1.0000000000001p-1")),
        (y_five_neg, float.fromhex("0x1.0000000000000p-1")),
    ):
        xf = [Fraction(v) for v in x_win]
        yf = [Fraction(v) for v in y_vals]
        cxy_exact = 16 * sum(a * b for a, b in zip(xf, yf)) - sum(xf) * sum(yf)
        assert float(cxy_exact / divisor_exact).hex() == want.hex()

        # Pad with 2 leading rows and 2 trailing rows so step/resume/pickle/slice/window
        # paths execute correl_step directly across the target 16-row window (index 17).
        x_full = np.array([0.0, 1.0] + x_win + [0.0, 1.0], dtype=np.float64)
        y_full = np.array([1.0, 2.0] + y_vals + [3.0, 4.0], dtype=np.float64)
        expr = "correl:16@x,y"

        batch = np.asarray(DataFrame({"x": x_full, "y": y_full}).exec(expr), dtype=np.float64)
        assert float(batch[17]).hex() == want.hex()

        # Chunk resume
        df_chunk = DataFrame({"x": x_full[:16], "y": y_full[:16]})
        _ = df_chunk[expr]
        df_chunk.append(DataFrame({"x": x_full[16:], "y": y_full[16:]}))
        _assert_bit_exact(df_chunk[expr].to_numpy(), batch, f"correl chunk {want.hex()}")

        # 1-by-1 step resume
        df_step = DataFrame({"x": x_full[:16], "y": y_full[:16]})
        _ = df_step[expr]
        for k in range(16, len(x_full)):
            df_step.append({"x": float(x_full[k]), "y": float(y_full[k])})
        _assert_bit_exact(df_step[expr].to_numpy(), batch, f"correl step {want.hex()}")

        # Pickle round-trip -> append
        df_pk = pickle.loads(pickle.dumps(df_chunk.iloc[:16]))
        df_pk.append(DataFrame({"x": x_full[16:], "y": y_full[16:]}))
        _assert_bit_exact(df_pk[expr].to_numpy(), batch, f"correl pickle {want.hex()}")

        # Contiguous slice -> append
        df_base = DataFrame({"x": x_full[:17], "y": y_full[:17]})
        _ = df_base[expr]
        df_sl = df_base[1:]
        df_sl.append(DataFrame({"x": x_full[17:], "y": y_full[17:]}))
        _assert_bit_exact(df_sl[expr].to_numpy(), batch[1:], f"correl slice {want.hex()}")

        # Windowed frame
        df_win = DataFrame({"x": x_full[:16], "y": y_full[:16]}, window=18, max_lookback=[expr])
        _ = df_win[expr]
        for k in range(16, len(x_full)):
            df_win.append({"x": float(x_full[k]), "y": float(y_full[k])})
        _assert_bit_exact(df_win[expr].to_numpy(), batch[-18:], f"correl window {want.hex()}")
        assert math.isfinite(float(df_win[expr].to_numpy()[-3]))

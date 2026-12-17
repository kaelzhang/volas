"""Exact final projections and continuation parity for indicators."""

from decimal import Decimal, localcontext
from fractions import Fraction as F
import math
import pickle

import numpy as np
import pytest

from volas import DataFrame


Q = math.ulp(0.0)


def _paths(data, directive, cut=None):
    full = DataFrame(data)
    yield np.asarray(full.exec(directive, dtype="float64"), dtype=np.float64)
    yield full[directive].to_numpy()
    if cut is None:
        cut = len(next(iter(data.values()))) - 1
    for restore in (False, True):
        frame = DataFrame({name: values[:cut] for name, values in data.items()})
        frame[directive]
        if restore:
            frame = pickle.loads(pickle.dumps(frame))
        frame.append(DataFrame({name: values[cut:] for name, values in data.items()}))
        yield frame[directive].to_numpy()


def _scaled(data, scale):
    return {name: [value * scale for value in values] for name, values in data.items()}


def _bits(value):
    return np.float64(value).view(np.uint64)


def _assert_paths_last(data, directive, expected):
    for result in _paths(data, directive):
        assert _bits(result[-1]) == _bits(expected), directive


def _assert_ulp(actual, expected):
    assert math.isfinite(actual)
    assert abs(actual - expected) <= math.ulp(expected)


def test_pvt_preserves_true_infinity_before_scaling_volume():
    for result in _paths({"close": [0.0, 1.0], "volume": [1.0, 2.0**-1020]}, "pvt"):
        np.testing.assert_array_equal(result.view(np.uint64), np.array([0.0, math.inf]).view(np.uint64))


def test_pvt_and_nvi_do_not_round_the_inverted_overflow_recovery():
    prior, current = 0.6, 1.5e308
    expected = float((F(current) - F(prior)) * F(Q) / F(prior))
    _assert_paths_last({"close": [prior, current], "volume": [1.0, Q]}, "pvt", expected)
    data = {"close": [1000.0, Q, prior, current], "volume": [100.0, 50.0, 60.0, 40.0]}
    _assert_paths_last(data, "nvi", float(F(current) * F(Q) / F(prior)))


@pytest.mark.parametrize("volume", [1.0, 1e-300])
def test_cmf_retains_flow_that_underflows_before_the_volume_quotient(volume):
    data = {"high": [1e100] * 4, "low": [-1e100] * 4, "close": [1.0] * 4, "volume": [volume] * 4}
    expected = float(1 / F(1e100))
    for result in _paths(data, "cmf:2"):
        assert math.isnan(result[0])
        np.testing.assert_array_equal(result[1:], [expected] * 3)


@pytest.mark.parametrize(
    "h,l,c,v",
    [
        (64.0 + 2.0**-46, 2.0**-48, 32.0 + 2.0**-47, 1e16),
        (1.0 + math.ulp(1.0), -1.0, math.ulp(1.0) / 2 - 1e-24, 1e16),
        (1.0 + math.ulp(1.0), -1.0, math.nextafter(math.ulp(1.0) / 2, 0.0), 1e16),
    ],
)
def test_close_location_recovers_partial_cancellation(h, l, c, v):
    ratio = (2 * F(c) - F(h) - F(l)) / (F(h) - F(l))
    data = {"high": [h, h], "low": [l, l], "close": [c, c], "volume": [v, v]}
    for directive in ("iii", "ad", "cmf:1"):
        expected = float(ratio if directive == "cmf:1" else ratio * F(v))
        for result in _paths(data, directive):
            assert _bits(result[0]) == _bits(expected)
    no_flow_then_flow = {"high": [h, h], "low": [l, l], "close": [c, c], "volume": [0.0, v]}
    cumulative_flow = float(ratio * F(v))
    want = cumulative_flow - float(F(2, 3) * F(cumulative_flow))
    for result in _paths(no_flow_then_flow, "adosc:1,2"):
        _assert_ulp(result[-1], want)


def test_bollinger_projections_use_the_unrounded_dispersion():
    data = {"close": [Q, 2 * Q]}
    _assert_paths_last(data, "bbw:2", float(F(4, 3)))
    for side, direction in (("upper", 1), ("lower", -1)):
        for multiplier in (1e308, -1e308):
            expected = float((3 * F(Q) + direction * F(multiplier) * F(Q)) / 2)
            for result in _paths(data, f"boll.{side}:2,{multiplier:g}"):
                _assert_ulp(result[-1], expected)


def test_mean_does_not_round_the_division_correction_in_subnormal_units():
    x = [
        math.ldexp(float.fromhex(h), -1020)
        for h in (
            "0x1.15ed1a93cfbecp+0", "0x1.3c9f9d052defdp+0", "0x1.cd2052c72e6dep+0",
            "0x1.95089239de860p+0", "0x1.1818d0900a160p+0",
        )
    ]
    expected = float(sum(map(F, x)) / 5)
    _assert_paths_last({"close": x}, "ma:5", expected)
    series = DataFrame({"close": x})["close"]
    assert _bits(series.rolling(5).mean().to_numpy()[-1]) == _bits(expected)
    assert _bits(series.expanding().mean().to_numpy()[-1]) == _bits(expected)
    assert _bits(series.mean()) == _bits(expected)


@pytest.mark.parametrize("directive,weights", [("wma:5", [1, 2, 3, 4, 5]), ("trima:5", [1, 2, 3, 2, 1])])
@pytest.mark.parametrize("exponent", [-1015, -1018, -1020])
def test_weighted_mean_rounds_after_accumulating_the_products(directive, weights, exponent):
    x = [
        math.ldexp(float.fromhex(h), exponent)
        for h in (
            "-0x1.77921c13c75a4p+0", "0x1.46f2f7b9af89bp+0", "-0x1.154727d303bb0p+0",
            "0x1.e55c9b2ef9010p+0", "-0x1.6e111e134dad8p+0",
        )
    ]
    if directive == "trima:5" and exponent == -1015:
        # Away from the underflow boundary TRIMA rounds each of the two SMAs.
        inner = [float(sum(map(F, x[i:i + 3])) / 3) for i in range(3)]
        expected = float(sum(map(F, inner)) / 3)
    else:
        expected = float(sum(F(v) * w for v, w in zip(x, weights)) / sum(weights))
    _assert_paths_last({"close": x}, directive, expected)


def test_relative_vigor_retains_residuals_at_normal_boundary():
    unit = 2.0**-1020
    data = {"open": [0.0] * 4, "low": [0.0] * 4, "close": [0.0, unit, 0.0, 0.0],
            "high": [unit, unit, unit, 0.0]}
    _assert_paths_last(data, "relative_vigor:1", float(F(2, 5)))


@pytest.mark.parametrize(
    "directive,rows,expected",
    [
        ("linearreg:3", [0.0, 0.0, Q], Q),
        ("tsf:3", [0.0, 0.0, Q], Q),
        ("linearreg_intercept:3", [Q, 0.0, 0.0], Q),
        ("linearreg_angle:3", [0.0, 0.0, Q], 29 * Q),
        ("linearreg_angle:3", [Q, 0.0, 0.0], -29 * Q),
    ],
)
def test_linear_regression_projects_before_rounding_the_fit(directive, rows, expected):
    _assert_paths_last({"close": rows}, directive, expected)


def _last_point(rows):
    y = list(map(F, rows))
    n = len(y)
    x = [F(i) for i in range(n)]
    mx, my = sum(x) / n, sum(y) / n
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    return my + slope * (x[-1] - mx)


def test_ttm_momentum_keeps_the_unrounded_linear_response():
    data = {"high": [2 * Q] * 5, "low": [-2 * Q] * 5, "close": [0.0] * 4 + [Q]}
    residuals = [F(0), F(0), F(5, 6) * F(Q)]
    _assert_paths_last(data, "ttm_squeeze:3", float(_last_point(residuals)))


@pytest.mark.parametrize(
    "directive,data,degree",
    [
        ("emv:1", {"high": [2.0, 3.0], "low": [1.0, 2.0], "volume": [1.0, 1.0]}, 2),
        ("ichimoku.senkou_a:1,2,2", {"high": [2.0] + [1.0] * 5, "low": [0.0] * 6, "close": [1.0] * 6}, 1),
        ("ttm_squeeze:2", {"high": [3.0] * 8, "low": [0.0] * 8, "close": [1.0] * 8}, 1),
        ("supertrend.direction:1,1", {"high": [2.0, 2.0, 3.0, 3.0], "low": [1.0, 1.0, 2.0, 2.0],
                                     "close": [1.0, 1.0, 3.0, 3.0]}, 0),
        ("supertrend:1,1", {"high": [2.0, 2.0, 3.0, 3.0], "low": [1.0, 1.0, 2.0, 2.0],
                           "close": [1.0, 1.0, 3.0, 3.0]}, 1),
    ],
)
def test_midpoints_remain_unrounded_through_the_next_operation(directive, data, degree):
    price_scale = 2.0**-537 if degree == 2 else Q
    factor = float(F(price_scale)**degree)
    expected = np.asarray(DataFrame(data).exec(directive, dtype="float64"), dtype=float) * factor
    tiny = _scaled(data, price_scale)
    if directive == "emv:1":
        tiny["volume"] = data["volume"]
    for result in _paths(tiny, directive):
        np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
        for actual, want in zip(result[np.isfinite(expected)], expected[np.isfinite(expected)]):
            assert _bits(actual) == _bits(want), directive
        if directive.startswith("ichimoku"):
            assert result[3] == Q
        elif directive.startswith("supertrend.direction"):
            assert result[-1] == 1.0


def test_normal_boundary_vwma_keeps_a_product_error_below_the_float_lattice():
    c = 2.0**-511
    b = (1 - 2.0**-53) * c
    want = float((F(c) * F(b) - F(c) ** 2) / (F(b) + F(c)))
    assert want != 0.0
    _assert_paths_last({"close": [c, -c], "volume": [b, c]}, "vwma:2", want)


def test_mfi_recovers_normal_boundary_flow_cancellation():
    c = 2.0**-511
    b = (1 - 2.0**-53) * c
    prices = [0.0, b, c]
    data = {"high": prices, "low": prices, "close": prices, "volume": [1.0, c, -c]}
    _assert_paths_last(data, "mfi:2", 100.0)


def test_boundary_money_flow_families_keep_the_product_residual():
    a = 2.0**511
    c = 2.0**-511
    b = (1 - 2.0**-53) * c
    volume = 2.0**1022
    data = {"open": [0.0, 0.0], "high": [a, a], "low": [0.0, 0.0],
            "close": [b, -c], "volume": [volume, volume]}
    _assert_paths_last(data, "wvad:2", float((F(b) - F(c)) * F(volume) / F(a)))
    data = {"high": [a, a], "low": [-b, c], "close": [a / 2, a / 2], "volume": [volume, volume]}
    terms = [float(F(volume) * loc) for loc in (F(b) / (F(a) + F(b)), -F(c) / (F(a) - F(c)))]
    _assert_paths_last(data, "sum:2@(iii)", float(sum(map(F, terms))))


def test_boundary_compound_percentages():
    a = 2.0**511
    b = (1 - 2.0**-53) * 2.0**-511
    expected = float(100 * F(b) / F(a))
    for directive, data in (
        ("rocr100:1", {"close": [a, b]}),
        ("rsv:1", {"high": [a, a], "low": [0.0, 0.0], "close": [b, b]}),
        ("ultosc:1,1,1", {"high": [0.0, a], "low": [0.0, 0.0], "close": [0.0, b]}),
    ):
        for result in _paths(data, directive):
            _assert_ulp(result[-1], expected)
    data = {"open": [0.0, 0.0], "high": [0.0, b], "low": [0.0, 0.0], "close": [0.0, b]}
    directive = f"asi:{a:.20e}"
    reference = np.asarray(DataFrame(_scaled(data, 1024)).exec(directive, dtype="float64"))[-1] / 1024
    for result in _paths(data, directive):
        _assert_ulp(result[-1], reference)


def test_acceleration_bands_fit_extrema_without_losing_a_normal_bit():
    lo = 2.0**-1022
    hi = math.nextafter(lo, 1.0)
    data = {"high": [hi] * 3, "low": [lo] * 3, "close": [lo] * 3}
    _assert_paths_last(data, "accbands.upper:2", float.fromhex("0x1.0000000000003p-1022"))
    regular = np.asarray(DataFrame(_scaled(data, 2.0**100)).exec("accbands.lower:2", dtype="float64"))
    _assert_paths_last(data, "accbands.lower:2", regular[-1] * 2.0**-100)


@pytest.mark.parametrize("name,count", [
    ("vortex.plus", 5), ("vortex.plus", 9), ("vortex.minus", 9),
    ("brar.ar", 9), ("brar.br", 9), ("vr", 9),
])
def test_range_ratios_do_not_fit_normal_means_into_subnormals(name, count):
    lo = 2.0**-1022
    hi = math.nextafter(lo, 1.0)
    size = count + 1
    if name == "vortex.plus":
        data = {"high": [0.0] * size, "low": [-lo] * size, "close": [-hi] * size}
    elif name == "vortex.minus":
        data = {"high": [lo] * size, "low": [0.0] * size, "close": [hi] * size}
    elif name.startswith("brar"):
        size += 1
        data = {"high": [lo] * size, "low": [-hi] * size, "close": [0.0] * size, "open": [0.0] * size}
    else:
        vu = float.fromhex("0x1.8000000000009p-1020")
        data = {"close": [100.0, 101.0, 102.0, 103.0, 102.0, 101.0, 100.0, 100.0, 100.0, 100.0],
                "volume": [1.0] + [vu] * 3 + [6 * lo] * 3 + [12 * lo] * 3}
    directive = f"{name}:{count}"
    reference = np.asarray(DataFrame(_scaled(data, 2.0**100)).exec(directive, dtype="float64"))
    _assert_paths_last(data, directive, reference[-1])


def _ratios(xs):
    return [F(x) / F(p) for p, x in zip(xs, xs[1:])]


@pytest.mark.parametrize("rows,rank", [
    ([3.0, 5.0, 25.0 / 3.0], 1),
    ([3.0 * 2.0**-1023, 10.0, 5.0 * 2.0**-1023, 50.0 / 3.0], 2),
])
def test_crsi_compares_cross_products_for_equal_projected_ratios(rows, rank):
    ratios = _ratios(rows)
    assert all(value < ratios[-1] for value in ratios[:-1])
    _assert_paths_last({"close": rows}, f"crsi:1,1,{rank}", 100.0)


def _rsi(rows, period):
    delta = [F(x) - F(p) for p, x in zip(rows, rows[1:])]
    gain = sum(max(0, value) for value in delta[:period]) / period
    loss = sum(max(0, -value) for value in delta[:period]) / period
    for value in delta[period:]:
        gain = ((period - 1) * gain + max(0, value)) / period
        loss = ((period - 1) * loss + max(0, -value)) / period
    return 100 * gain / (gain + loss) if gain or loss else F(0)


@pytest.mark.parametrize("negative", [False, True])
def test_crsi_strict_ranks_at_both_signed_normal_boundaries(negative):
    a = 2.0**511
    c = 2.0**-511
    b = (1 - 2.0**-53) * c
    rows = [a, -c, a, -b] if negative else [a, b, a, c]
    ratios = _ratios(rows)
    pct = 50 * sum(value < ratios[-1] for value in ratios[-3:-1])
    streak = [0]
    for p, x in zip(rows, rows[1:]):
        side = (x > p) - (x < p)
        streak.append(streak[-1] + side if side * streak[-1] > 0 else side)
    expected = float((_rsi(rows, 2) + _rsi(streak, 2) + pct) / 3)
    for result in _paths({"close": rows}, "crsi:2,2,2"):
        _assert_ulp(result[-1], expected)


def _correlation(cross, xx, yy):
    def decimal(value):
        return Decimal(value.numerator) / Decimal(value.denominator)

    with localcontext() as context:
        context.prec = 100
        return float(decimal(cross) / decimal(xx * yy).sqrt())


def test_ewm_cross_moment_keeps_weighted_cancellation():
    q = 2.0**-54
    x = [q, 2.0, 2.0]
    y = [q, 2.0, -1.0]
    expected = float(3 * F(q)**2 / 16 - 3 * F(q) / 8)
    frame = DataFrame({"x": x, "y": y})
    right = frame["y"]
    ewm = frame["x"].ewm(alpha=0.5, adjust=False)
    assert _bits(ewm.cov(right, bias=True).to_numpy()[-1]) == _bits(expected)
    weights = [F(1, 4), F(1, 4), F(1, 2)]
    dx = [F(a) - sum(w * F(b) for w, b in zip(weights, x)) for a in x]
    dy = [F(a) - sum(w * F(b) for w, b in zip(weights, y)) for a in y]
    expected_corr = _correlation(
        sum(w * a * b for w, a, b in zip(weights, dx, dy)),
        sum(w * a**2 for w, a in zip(weights, dx)),
        sum(w * b**2 for w, b in zip(weights, dy)),
    )
    _assert_ulp(ewm.corr(right).to_numpy()[-1], expected_corr)


def test_correl_cancellation_is_independent_of_origin_and_scale():
    e = 3.4e-8
    x, y = [1.0, -1.0, 1.0, -1.0, e], [1.0, -1.0, -1.0, 1.0, e]
    sx, sy = sum(map(F, x)), sum(map(F, y))
    dx = [5 * F(a) - sx for a in x]
    dy = [5 * F(b) - sy for b in y]
    expected = _correlation(sum(a * b for a, b in zip(dx, dy)), sum(a**2 for a in dx), sum(b**2 for b in dy))
    bits = None
    for data in ({"x": x, "y": y}, {"x": [0.0] + x, "y": [0.0] + y}, _scaled({"x": x, "y": y}, 2.0**600)):
        for result in _paths(data, "correl:5@x,y"):
            _assert_ulp(result[-1], expected)
            if bits is None:
                bits = _bits(result[-1])
            assert _bits(result[-1]) == bits


def test_supertrend_pickle_refuses_tampered_continuation_and_resumes():
    # Supertrend nine-direction-encoding semantic check is pinned in crates/volas-compute/tests/continuation_decode_kernels.rs.
    frame = DataFrame({"high": [2.0, 2.0, 3.0], "low": [1.0, 1.0, 2.0], "close": [1.0, 1.0, 3.0]})
    directive = "supertrend:1,1"
    frame[directive]
    restore, (payload,) = frame.__reduce__()[:2]
    assert payload["version"] == 9 and isinstance(payload["continuation"], bytes)
    cont = payload["continuation"]
    assert cont.startswith(b"VOLASCT1")

    restored = restore(payload)
    assert restored.is_computed(directive)
    assert restored.equals(frame)
    restored.append(DataFrame({"high": [4.0], "low": [2.5], "close": [3.5]}, index=[3]))
    expected = DataFrame(
        {"high": [2.0, 2.0, 3.0, 4.0], "low": [1.0, 1.0, 2.0, 2.5], "close": [1.0, 1.0, 3.0, 3.5]},
    )[directive].to_numpy()
    np.testing.assert_array_equal(restored[directive].to_numpy().view(np.uint64), expected.view(np.uint64))

    flipped = cont[:-1] + bytes([cont[-1] ^ 0x01])
    for bad_cont, pattern in (
        (flipped, r"invalid volas pickle: malformed live continuation record"),
        (cont[:-1], r"invalid volas pickle: malformed live continuation record"),
        (cont + b"\x00", r"invalid volas pickle: malformed live continuation record"),
        (b"VOLASCT0" + cont[8:], r"invalid volas pickle: unsupported live continuation format"),
    ):
        with pytest.raises(ValueError, match=pattern):
            restore({**payload, "continuation": bad_cont})
    with pytest.raises(ValueError, match="format or schema version"):
        restore({**payload, "version": 8})
    with pytest.raises(ValueError, match="live continuation does not match the data"):
        restore({**payload, "columns": [c for c in payload["columns"] if c[0] != "high"]})

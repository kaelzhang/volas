"""A later finite bar cannot change already completed numeric results."""

import numpy as np
import pytest

from volas import DataFrame

from .harness.inventory import PERIOD_COLUMN, executable_lines, fixture_form, fixture_periods


@pytest.mark.parametrize("kind", ["std", "var", "cov", "corr"])
@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("ignore_na", [False, True])
@pytest.mark.parametrize("scale", [1., 1e-150, 1e-200, 1e-320])
def test_ewm_prefix_is_independent_of_a_later_large_value(kind, adjust, ignore_na, scale):
    values = np.array([1, np.nan, 2, 3]) * scale

    def compute(rows):
        series = DataFrame({"x": rows})["x"]
        method = getattr(series.ewm(alpha=.5, adjust=adjust, ignore_na=ignore_na), kind)
        return (method(series) if kind in ("cov", "corr") else method()).to_numpy()

    expected = compute(values)
    np.testing.assert_array_equal(compute(np.r_[values, 1e308])[:-1], expected)


@pytest.mark.parametrize("kind", ["var", "cov"])
@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("ignore_na", [False, True])
def test_ewm_moments_recover_after_an_unrepresentable_row(kind, adjust, ignore_na):
    normalized = np.r_[0., 1., np.nan, np.zeros(160)]

    def compute(values):
        series = DataFrame({"x": values}, nan_to_na=True)["x"]
        ewm = series.ewm(alpha=.99, adjust=adjust, ignore_na=ignore_na)
        return (ewm.cov(series, bias=True) if kind == "cov" else ewm.var(bias=True)).to_numpy()

    # The moment at row 1 exceeds float64, but the weight of that observation
    # decays by 1/100 per step. The last moment is representable again.
    actual = compute(normalized * 1e308)
    assert np.isfinite(actual[-1])
    # The reference's variance must itself stay normal during the decay.
    expected = compute(normalized * 1e10)[-1] * 1e298 * 1e298
    assert actual[-1] == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("name", [
    "linearreg", "linearreg_slope", "linearreg_intercept", "linearreg_angle", "tsf",
])
def test_regression_fit_is_repaired_at_the_overflowing_row(name):
    directive = f"{name}:3"
    data = [1., 2., 3., 1e308, 4., 5.]
    short = DataFrame({"close": data[:4]}).exec(directive, dtype="float64")
    long = DataFrame({"close": data}).exec(directive, dtype="float64")
    live = DataFrame({"close": data[:3]})
    live[directive]
    for row, value in enumerate(data[3:], start=3):
        live.append({"close": value})
        np.testing.assert_array_equal(live[directive].to_numpy(), long[:row + 1])
    assert np.isfinite(short[-1])
    np.testing.assert_array_equal(short, long[:4])


def test_regression_projects_the_endpoint_before_rescaling_the_slope():
    close = [-1e308, 1e308]
    frame = DataFrame({"close": close})
    actual = frame.exec("linearreg:2", dtype="float64")
    assert np.isfinite(actual[-1]), actual
    np.testing.assert_allclose(actual[-1], close[-1], rtol=2e-15, atol=0)
    live = DataFrame({"close": close[:1]})
    live["linearreg:2"]
    live.append({"close": close[-1]})
    np.testing.assert_array_equal(live["linearreg:2"].to_numpy(), actual)


def test_ttm_squeeze_retains_the_same_fit_on_append():
    data = np.r_[np.arange(1., 81.), 1e308, 81., 82.]
    directive = "ttm_squeeze"

    def frame(rows):
        return DataFrame({name: rows for name in ("close", "high", "low")})

    short = frame(data[:-2]).exec(directive, dtype="float64")
    long = frame(data).exec(directive, dtype="float64")
    live = frame(data[:-3])
    live[directive]
    for row, value in enumerate(data[-3:], start=len(data) - 3):
        live.append(dict.fromkeys(("close", "high", "low"), float(value)))
        np.testing.assert_allclose(live[directive].to_numpy(), long[:row + 1], rtol=1e-14, atol=0)
    assert np.isfinite(short[-1])
    np.testing.assert_allclose(short, long[:-2], rtol=1e-14, atol=0)


@pytest.mark.parametrize("directive", [
    "ht_dcperiod", "ht_dcphase", "ht_phasor", "ht_phasor.quadrature", "ht_sine",
    "ht_sine.leadsine", "ht_trendline", "ht_trendmode", "mama", "mama.fama",
])
def test_hilbert_prefix_survives_a_later_large_value(directive):
    prefix = (100 + np.sin(np.arange(80) * .25)) * 1e-310
    tail = [1e308, 2e307, 1e307, 1e-308]
    full = np.r_[prefix, tail]
    short = DataFrame({"close": prefix}).exec(directive, dtype="float64")
    long = DataFrame({"close": full}).exec(directive, dtype="float64")
    live = DataFrame({"close": prefix})
    live[directive]
    for row, value in enumerate(tail, start=len(prefix)):
        live.append({"close": value})
        np.testing.assert_array_equal(live[directive].to_numpy(), long[:row + 1])
    np.testing.assert_array_equal(short, long[:len(prefix)])


@pytest.mark.parametrize("scale", [1., 1e-310, 1e-150, 1e150])
def test_numeric_range_fallbacks_keep_published_prefixes(scale):
    forms = {line.form + line.series_suffix for line in executable_lines()}
    forms.update(f"ma:12,{kind}" for kind in range(9))
    forms.update(fixture_form("mavp", min_period=2, max_period=30, matype=kind) for kind in range(9))
    forms.update(f"{name}:5,12,{kind}" for name in ("apo", "ppo") for kind in range(9))
    forms.update(f"macdext.signal:4,{kind},8,{kind},5,{kind}" for kind in range(9))

    rows = np.arange(240, dtype=float)
    close = 100 + .025 * rows + 3 * np.sin(.21 * rows)
    values = {
        "open": (close - .7 * np.sin(.71 * rows)) * scale,
        "high": (close + 1 + .5 * np.cos(.37 * rows)) * scale,
        "low": (close - 1 - .6 * np.sin(.49 * rows)) * scale,
        "close": close * scale,
        "volume": 5000 + 100 * (rows % 7),
        PERIOD_COLUMN[0]: fixture_periods(len(rows)),
    }
    extra = {"open": 5e307, "high": 1e308, "low": 4e307, "close": 8e307, "volume": 1e308, PERIOD_COLUMN[0]: 23.}
    short = DataFrame(values)
    long = DataFrame({key: np.r_[v, extra[key], v[-1]] for key, v in values.items()})
    for form in sorted(forms):
        expected = short.exec(form, dtype="float64")
        actual = long.exec(form, dtype="float64")[:len(rows)]
        np.testing.assert_array_equal(actual, expected, err_msg=form)

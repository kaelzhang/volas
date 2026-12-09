"""Contracts for the directive matrices and the public test inventory."""

import numpy as np
from volas import DataFrame


def _mavp_period_ranges(forms):
    ranges = set()
    for form in forms:
        directive, _, operands = form.partition("@")
        head, _, arguments = directive.partition(":")
        if head == "mavp" and operands == "close,periods":
            lower, upper, *selector = map(int, arguments.split(","))
            ranges.add((selector[0] if selector else 0, lower, upper))
    return ranges


def _assert_varying_periods(periods, ranges):
    for kind, lower, upper in ranges:
        clipped = np.clip(periods, lower, upper)
        np.testing.assert_array_equal(clipped, periods)
        assert np.unique(clipped).size > 1, (kind, lower, upper)


def test_mavp_varies_periods_in_missing_and_magnitude_matrices():
    from test import test_infinity_missing as infinity
    from test import test_magnitude_robustness as magnitude
    from test.test_missing_rows import BASE

    missing_forms = _mavp_period_ranges(infinity.DIRECTIVES)
    scale_forms = _mavp_period_ranges(magnitude.DIRECTIVES)
    extreme_forms = _mavp_period_ranges(magnitude.MAGNITUDE_FORMS)
    assert {kind for kind, _, _ in missing_forms} == set(range(9)), missing_forms
    assert {kind for kind, _, _ in scale_forms} == set(range(9)), scale_forms
    assert any(kind == 0 for kind, _, _ in extreme_forms), extreme_forms

    infinite = infinity._data(7)
    periods = infinite["periods"]
    assert np.isposinf(periods).any() and np.isneginf(periods).any()
    finite = np.isfinite(periods)
    period_series = DataFrame({"periods": periods})["periods"]
    missing = period_series.where(period_series.isfinite())
    np.testing.assert_array_equal(np.where(finite, periods, np.nan), missing.to_numpy())
    _assert_varying_periods(periods[finite], missing_forms)

    for axis, control in (("price", "close"), ("volume", "volume")):
        scaled = magnitude._scaled(10, axis)
        np.testing.assert_array_equal(scaled[control], np.ldexp(BASE[control], 10))
        np.testing.assert_array_equal(scaled["periods"], BASE["periods"])
        _assert_varying_periods(scaled["periods"], scale_forms)

    for kind in ("weighted", "positive", "opposite"):
        normal, exponents = magnitude._extreme_bars(kind)
        scaled = magnitude._scale_bars(normal, exponents)
        np.testing.assert_array_equal(scaled["periods"], BASE["periods"])
        _assert_varying_periods(scaled["periods"], extreme_forms)

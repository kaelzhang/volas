"""Public directive regressions for extreme finite values in recursive kernels."""

import numpy as np
import pytest

import volas
from test.test_resume_extreme_values import _appended


@pytest.mark.parametrize(
    "directive,data,last",
    [
        ("ema:1", {"close": [1e20, 1.0]}, 1.0),
        ("dema:1", {"close": [1e20, 1.0]}, 1.0),
        ("tema:1", {"close": [1e20, 1.0]}, 1.0),
        ("tsi:1,1", {"close": [0.0, 1e20, 0.0, 1.0]}, 100.0),
        ("efi:1", {"close": [0.0, 1e20, 0.0, 1.0], "volume": [1.0] * 4}, 1.0),
        (
            "efi:1",
            {"close": [0.0, 1e300, 1e300 + 1e290], "volume": [1.0, 1e100, 1e-290]},
            ((1e300 + 1e290) - 1e300) * 1e-290,
        ),
        (
            "stoch_momentum:1,1",
            {"high": [1e308, 1e-305, 1e-310], "low": [-1e308, 0.0, 0.0], "close": [0.0, 1e-305, 1e-310]},
            100.0,
        ),
        (
            "stoch_momentum:1,1",
            {"high": [1e308, 100.0, 1e-310], "low": [-1e308, 90.0, 0.0], "close": [0.0, 95.0, 1e-310]},
            100.0,
        ),
        ("crsi:1,1,2", {"close": [1.0, 2e306, 1.0, 3e306]}, 100.0),
        ("crsi:1,1,2", {"close": [1e-100, 2e306, 1e-100, 3e306]}, 100.0),
        ("crsi:1,1,2", {"close": [1e308, 1e-100, 1e308, 2e-100]}, 50.0 / 3.0),
        ("crsi:1,1,2", {"close": [1e308, 3e-16, 1e308, 5e-16]}, 50.0 / 3.0),
        ("kst", {"close": [1e-300] * 20 + [-1e-300] * 10 + [1e6] * 15}, 1.5e308),
    ],
)
@pytest.mark.parametrize("append", [False, True], ids=["batch", "append"])
def test_recursive_kernel_preserves_finite_value(directive, data, last, append):
    if append:
        values = _appended(data, directive, len(data["close"]) - 1)
    else:
        values = np.asarray(volas.DataFrame(data)[directive])
    assert values[-1] == pytest.approx(last, rel=2e-15, abs=0.0)


def test_kama_efficiency_is_bounded_in_both_directions():
    eps = np.finfo(np.float64).eps
    close = np.array([1.0 + 2 * eps, -0.5 * eps, -1.0 - eps])
    slow = 2.0 / 31.0
    weight = (2.0 / 3.0 - slow) + slow
    expected = (close[2] - close[1]) * (weight * weight) + close[1]
    assert np.asarray(volas.DataFrame({"close": close})["kama:2"])[-1] == expected
    assert np.asarray(volas.DataFrame({"close": -close})["kama:2"])[-1] == -expected


@pytest.mark.parametrize("append", [False, True], ids=["batch", "append"])
def test_efi_unit_weight_canonicalizes_zero_after_wide_force(append):
    data = {"close": [0.0, 1e300, 0.0], "volume": [1.0, 1e100, 0.0]}
    values = _appended(data, "efi:1", 2) if append else volas.DataFrame(data)["efi:1"]
    value = np.asarray(values)[-1]
    assert value == 0.0
    assert not np.signbit(value)


@pytest.mark.parametrize("directive", ["tsi:1,3", "tsi:3,1"])
def test_tsi_with_one_unit_weight_matches_a_multirow_resume(directive):
    close = [0.0, 1e20, 0.0, 1.0, 3.0, 2.0, 4.0, 1.0, 2.0]
    cut = 5
    frame = volas.DataFrame({"close": close[:cut]}, index=list(range(cut)))
    frame[directive]
    frame.append(volas.DataFrame({"close": close[cut:]}, index=list(range(cut, len(close)))))
    expected = volas.DataFrame({"close": close}).exec(directive)
    np.testing.assert_array_equal(np.asarray(frame[directive]), np.asarray(expected))


def test_tsi_cached_prefix_ending_at_its_seed_can_continue():
    seed = 512
    close = 10.0 + np.sin(np.arange(seed + 8) / 5.0)
    directive = "tsi:500,12"
    frame = volas.DataFrame({"close": close}, index=list(range(len(close))))
    expected = np.asarray(frame[directive])
    prefix = frame.iloc[:seed]
    prefix.append(volas.DataFrame({"close": close[seed:]}, index=list(range(seed, len(close)))))
    np.testing.assert_array_equal(np.asarray(prefix[directive]), expected)


@pytest.mark.parametrize("append", [False, True], ids=["batch", "append"])
@pytest.mark.parametrize("crosses_stop", [False, True], ids=["continues", "reverses"])
def test_sarext_unit_acceleration_projects_to_extreme_before_clamping(append, crosses_stop):
    high, low = (200.0, 100.0) if crosses_stop else (1e300 + 2e295, 1e300 + 1e295)
    data = {"high": [1e300, 1e300 + 1e295, high], "low": [1e300, 1e300, low]}
    directive = "sarext:-1e300,1e100,1,0,1,0.02,0.02,0.2"
    values = _appended(data, directive, 2) if append else volas.DataFrame(data)[directive]
    # The projection takes bar 1's high and clamps to its low (1e300).
    # Bar 2 either reports that stop or crosses it and reverses to short.
    expected = -np.inf if crosses_stop else 1e300
    assert np.asarray(values)[2] == expected

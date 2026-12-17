import math
import pickle

import numpy as np
import pytest

import volas


def test_numpy_and_bound_reductions_share_na_and_nan_participation():
    frame = volas.DataFrame({"a": [None, 2.0], "b": [float("nan"), 4.0]})
    assert math.isnan(np.sum(frame))
    assert math.isnan(np.mean(frame["b"]))
    assert frame.sum(axis=None, nan_policy="omit") == 6.0
    assert frame.mean(nan_policy="omit").to_list() == [2.0, 4.0]
    assert frame.sum(skipna=False).iat[0] is volas.NA
    assert frame["a"].sum(min_count=2) is volas.NA
    assert np.sum(volas.DataFrame({"x": [None]})["x"]) is volas.NA
    with pytest.raises(ValueError, match="NaN"):
        frame.sum(nan_policy="raise")


def test_whole_frame_reduction_classifies_before_mixed_dtype_arithmetic():
    integer = 2**53 + 1
    frame = volas.DataFrame({"integer": np.array([integer], dtype=np.int64), "float": [float("nan")]})
    assert math.isnan(np.sum(frame))
    with pytest.raises(ValueError, match="NaN"):
        frame.sum(axis=None, nan_policy="raise")
    assert frame.sum(axis=None, nan_policy="omit", min_count=2) is volas.NA
    value = frame.sum(axis=None, nan_policy="omit")
    assert type(value) is np.int64
    assert int(value) == integer

    mixed = volas.DataFrame({"integer": np.array([integer], dtype=np.int64), "float": [0.5]})
    with pytest.raises(volas.errors.PrecisionLossError):
        mixed.sum(axis=None)


def test_to_datetime_applies_cell_error_policy_and_preserves_exact_instants():
    with pytest.raises(ValueError):
        volas.to_datetime(["2026-01-01", "not a date"], errors="raise")
    parsed = volas.to_datetime(["2026-01-01", "not a date", None], errors="coerce")
    assert parsed.dt.year.to_list() == [2026, volas.NA, volas.NA]
    assert parsed.dt.is_month_start.to_list() == [True, volas.NA, volas.NA]
    assert parsed.dt.floor("D").isna().to_list() == [False, True, True]

    with pytest.raises(ValueError, match="NaN"):
        volas.to_datetime([1.0, float("nan"), None], errors="raise")
    assert volas.to_datetime([1.0, float("nan"), None], errors="coerce").isna().to_list() == [False, True, True]
    assert volas.to_datetime([float("nan")], nan_to_na=True).iat[0] is volas.NA
    with pytest.raises(ValueError):
        volas.to_datetime([], unit="unknown", errors="coerce")
    with pytest.raises(TypeError):
        volas.to_datetime([True], errors="coerce")
    epoch = 1_700_000_000_000_000_001
    assert volas.to_datetime([epoch]).astype("int64").to_list() == [epoch]


def test_to_datetime_coerce_preserves_epoch_range_error():
    with pytest.raises(OverflowError):
        volas.to_datetime([1, 2**63 - 1], unit="s", errors="coerce")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_to_datetime_borrowed_series_applies_nan_override_and_keeps_labels(dtype):
    labels = [10, 20, 30, 40]
    values = np.ma.array(
        [1.0, float("nan"), float("inf"), 2.5], dtype=dtype, mask=[False, False, True, False]
    )
    source = volas.DataFrame({"epoch": values}, index=labels)["epoch"]

    with pytest.raises(ValueError, match="NaN"):
        volas.to_datetime(source, unit="s", nan_to_na=False)

    for options in ({"nan_to_na": True}, {"errors": "coerce"}):
        result = volas.to_datetime(source, unit="s", **options)
        assert result.name == "epoch"
        np.testing.assert_array_equal(result.index, labels)
        assert result.astype("int64").to_list() == [1_000_000_000, volas.NA, volas.NA, 2_500_000_000]

    assert source.isna().to_list() == [False, False, True, False]
    assert source.isnan().to_list() == [False, True, False, False]


def test_to_datetime_formatted_text_coerces_only_the_failed_cell():
    values = ["02/01/2026", "unknown", "03/01/2026"]
    result = volas.to_datetime(values, format="%d/%m/%Y", errors="coerce")
    assert result.dt.day.to_list() == [2, volas.NA, 3]


def test_frame_constructor_float_override_changes_only_the_new_frame():
    values = {"value": [None, float("nan"), float("inf"), 3.0]}
    original = volas.DataFrame(values)
    direct = volas.DataFrame(values, nan_to_na=True)
    derived = volas.DataFrame(original, columns=["value"], nan_to_na=True)
    expected = [volas.NA, volas.NA, float("inf"), 3.0]
    assert direct["value"].to_list() == derived["value"].to_list() == expected
    assert original["value"].na_count() == original["value"].nan_count() == 1


def test_generic_window_options_are_stored_on_series_and_frame_factories():
    frame = volas.DataFrame({"value": [1.0, float("nan"), 3.0, 4.0]})
    series = frame["value"]
    rolling = dict(window=2, min_periods=1, min_count=2, nan_policy="omit")
    expected = [volas.NA, volas.NA, volas.NA, 3.5]
    assert series.rolling(**rolling).mean().to_list() == expected
    assert frame.rolling(**rolling).mean()["value"].to_list() == expected
    assert series.expanding(min_count=2, nan_policy="omit").sum().to_list() == [volas.NA, volas.NA, 4.0, 8.0]
    assert frame.ewm(alpha=0.5, ignore_na=True, nan_policy="omit").mean()["value"].iat[2] == pytest.approx(7 / 3)
    with pytest.raises(ValueError, match="NaN"):
        series.rolling(2, nan_policy="raise").mean()
    with pytest.raises(ValueError, match="min_count"):
        frame.expanding(min_count=-1)


def test_declared_directive_keeps_policy_through_append_and_projection():
    frame = volas.DataFrame(
        {"close": [1.0, 2.0, float("nan"), 4.0, 5.0]},
        window=3,
        max_lookback=["ma:2"],
        nan_policy="omit",
    )
    assert frame["ma:2"].to_list() == [volas.NA, 3.0, 4.5]
    frame.append(volas.DataFrame({"close": [6.0]}, index=[5]))
    frame.fulfill()
    assert frame["ma:2"].to_list() == [3.0, 4.5, 5.5]
    assert frame[["ma:2"]]["ma:2"].to_list() == [3.0, 4.5, 5.5]


def test_bounded_cache_keeps_its_bound_options_through_checkpoint_and_pickle():
    directive = "ema:3"
    options = {"nan_policy": "omit", "ignore_na": False}
    seed = [2.0, 4.0, float("nan"), 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]
    source = volas.DataFrame({"close": seed}, window=3, max_lookback=[directive], **options)
    assert source._physical_height == 5

    # Public slicing drops the window, leaving a 5-row unwindowed frame with carried continuation;
    # re-windowing to capacity 5 promotes it while preserving the bound options.
    sliced = volas.DataFrame({"close": seed}, window=5, max_lookback=[directive], **options).iloc[:]
    assert sliced._physical_height == 5 and len(sliced) == 5
    promoted = volas.DataFrame(sliced, window=3, max_lookback=2)
    assert promoted._physical_height == 5
    assert promoted[directive].to_list() == source[directive].to_list()
    with pytest.raises(ValueError, match="different options"):
        promoted.exec(directive, nan_policy="raise")

    # Re-window through an integer lookback so the carried continuation keeps the bound options.
    _, (state,) = source.__reduce__()
    assert state["version"] == 9 and isinstance(state["continuation"], bytes)
    bounded = volas.DataFrame(source, window=3, max_lookback=2)
    _, (bounded_state,) = bounded.__reduce__()
    assert bounded_state["version"] == 9 and isinstance(bounded_state["continuation"], bytes)

    restored = pickle.loads(pickle.dumps(promoted))
    assert restored._physical_height == 5
    assert restored[directive].to_list() == source[directive].to_list()
    with pytest.raises(ValueError, match="different options"):
        restored.exec(directive, nan_policy="raise")

    extra = [float("nan"), 20.0, 22.0, 24.0, 26.0]
    new_rows = volas.DataFrame({"close": extra}, index=list(range(len(seed), len(seed) + len(extra))))
    full = volas.DataFrame({"close": seed + extra})
    expected = full.exec(directive, **options)[-3:]

    promoted.append(new_rows)
    promoted.fulfill()
    assert promoted._physical_height == 5
    np.testing.assert_array_equal(promoted[directive].to_numpy(), expected)

    restored.append(new_rows)
    restored.fulfill()
    assert restored._physical_height == 5
    np.testing.assert_array_equal(restored[directive].to_numpy(), expected)


def test_projection_policy_keeps_default_directive_values_on_source():
    source = volas.DataFrame({"close": [1.0, float("nan"), 3.0]})
    declared = volas.DataFrame(source, columns=["ma:2"], nan_policy="omit")
    assert declared["ma:2"].to_list() == [volas.NA, volas.NA, 2.0]

    values = source["ma:2"].to_list()
    assert values[0] is volas.NA
    assert all(math.isnan(value) for value in values[1:])

    with pytest.raises(ValueError, match="different options"):
        volas.DataFrame(source, columns=["ma:2"], nan_policy="raise")

    assert all(math.isnan(value) for value in source["ma:2"].to_list()[1:])


def test_projection_row_clock_keeps_observation_clock_on_source():
    source = volas.DataFrame({"close": [1.0, None, 3.0]})
    declared = volas.DataFrame(source, columns=["ma:2"], window_basis="rows")
    assert declared["ma:2"].to_list() == [volas.NA, volas.NA, volas.NA]
    assert source["ma:2"].to_list() == [volas.NA, volas.NA, 2.0]


@pytest.mark.parametrize("options", [{"nan_policy": "raise"}, {"ignore_na": False}, {"window_basis": "rows"}])
def test_constructor_indicator_options_require_a_directive_declaration(options):
    data = {"close": [1.0, float("nan"), 3.0]}
    source = volas.DataFrame(data)
    cases = [
        (data, {}),
        (data, {"columns": ["close"]}),
        (source, {}),
        (source, {"columns": ["close"]}),
        (source, {"window": 2, "max_lookback": 2}),
        (source, {"window": 2, "max_lookback": ["close"]}),
    ]
    for seed, shape in cases:
        with pytest.raises(ValueError, match="require a declared directive"):
            volas.DataFrame(seed, **shape, **options)


@pytest.mark.parametrize("options", [{"skipna": False}, {"min_count": 2}])
def test_constructor_reduction_options_require_time_frame(options):
    source = volas.DataFrame({"close": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="requires time_frame"):
        volas.DataFrame(source, columns=["ma:2"], **options)


def bars(minutes, values):
    index = np.asarray(minutes, dtype="datetime64[m]").astype("datetime64[ns]")
    return volas.DataFrame({"volume": values}, index=index)


def test_time_frame_batch_and_live_use_the_same_participation_policy():
    options = dict(nan_policy="omit", min_count=2)
    batch = bars([0, 1, 2, 5, 6], [2.0, None, 7.0, float("nan"), 5.0]).cumulate("5m", **options)
    live = bars([0], [2.0]).cumulate("5m", **options)
    for minute, value in [(1, None), (2, 7.0), (5, float("nan")), (6, 5.0)]:
        live.append(bars([minute], [value]))

    assert batch["volume"].to_list() == [9.0, volas.NA]
    assert live["volume"].to_list() == batch["volume"].to_list()
    assert list(live.index) == list(batch.index)
    assert live["volume"].dtype == batch["volume"].dtype


def test_time_frame_constructor_retains_reduction_options_for_finer_bars():
    seed = bars([0], [2.0])
    live = volas.DataFrame(seed, time_frame="5m", min_count=2, nan_policy="omit")
    live.append(bars([1], [float("nan")]))
    assert live["volume"].iat[0] is volas.NA
    live.append(bars([2], [7.0]))
    assert live["volume"].to_list() == [9.0]
    with pytest.raises(ValueError, match="different cumulators"):
        live.cumulate("5m", min_count=1, nan_policy="omit")


def test_replacing_the_forming_bar_does_not_reuse_the_replaced_contribution():
    live = bars([0], [2.0]).cumulate("5m", nan_policy="omit", min_count=2)
    assert live["volume"].iat[0] is volas.NA
    live.append(bars([1], [float("nan")]))
    assert live["volume"].iat[0] is volas.NA
    live.append(bars([1], [7.0]))
    assert live["volume"].to_list() == [9.0]
    live.append(bars([1], [8.0]))
    assert live["volume"].to_list() == [10.0]


def test_time_frame_count_distinguishes_raw_float_dtype_and_i64_output():
    spec = {"volume": "count"}
    raw = bars([0, 1, 2, 5], [None, float("nan"), 7.0, float("inf")])
    batch = raw.cumulate("5m", cumulators=spec)
    assert batch["volume"].dtype == "int64"
    assert batch["volume"].to_list() == [2, 1]

    live = bars([0, 1], [None, float("nan")]).cumulate("5m", cumulators=spec)
    live.append(bars([2], [7.25]))
    live.append(bars([2, 5], [7.0, float("inf")]))
    assert live["volume"].dtype == "int64"
    assert live["volume"].to_list() == batch["volume"].to_list()


def test_empty_time_frame_count_uses_the_seed_schema():
    spec = {"volume": "count"}
    live = bars([], np.array([], dtype=np.float32)).cumulate("5m", cumulators=spec)
    assert live["volume"].dtype == "int64"
    assert live["volume"].to_list() == []

    with pytest.raises(OverflowError, match="float32"):
        live.append(bars([0], [2.0**128]))
    assert live.shape == (0, 1)

    live.append(bars([0, 5], np.array([1.25, 2.5], dtype=np.float32)))
    live.append(bars([6], np.array([3.75], dtype=np.float32)))
    assert live["volume"].dtype == "int64"
    assert live["volume"].to_list() == [1, 2]


@pytest.mark.parametrize("construct", [False, True])
def test_empty_time_frame_derivation_and_pickle_keep_raw_schema(construct):
    empty = volas.DataFrame(
        {
            "volume": np.array([], dtype=np.float32),
            "trades": np.array([], dtype=np.int32),
            "stamp": np.array([], dtype="datetime64[ns]"),
        },
    ).set_index("stamp")
    spec = {"volume": "count", "trades": "count"}
    counted = (
        volas.DataFrame(empty, time_frame="5m", cumulators=spec) if construct
        else empty.cumulate("5m", spec)
    )
    derived = counted.iloc[:0][["trades", "volume"]].rename({"volume": "size"}).tz_localize("UTC")
    derived["flag"] = np.array([], dtype=np.bool_)

    restored = pickle.loads(pickle.dumps(derived))
    for frame in (derived, restored):
        _, (state,) = frame.__reduce__()
        assert state["version"] == 9 and isinstance(state["continuation"], bytes)
        with pytest.raises(OverflowError, match="float32"):
            frame.append({"stamp": "2024-01-01T00:01:00Z", "size": 2.0**128, "flag": True})
        with pytest.raises(OverflowError, match="int32"):
            frame.append({"stamp": "2024-01-01T00:01:00Z", "trades": 2**40, "size": 1.25, "flag": True})
        frame.append({"stamp": "2024-01-01T00:01:00Z", "size": 1.25, "flag": True})
        assert frame["trades"].dtype == frame["size"].dtype == "int64"
        assert frame["trades"].to_list() == [0]
        assert frame["size"].to_list() == [1]
        assert frame["flag"].to_list() == [True]


def test_live_batch_rejection_preserves_the_open_count_and_sum_checkpoints():
    def mixed_bars(minutes, volume, observed):
        result = bars(minutes, volume)
        result["observed"] = np.asarray(observed, dtype=np.float32)
        return result

    live = mixed_bars([0, 1], [2.0, 3.0], [0.25, 1.25]).cumulate(
        "5m", cumulators={"observed": "count"}, min_count=2, nan_policy="raise"
    )
    index = list(live.index)
    with pytest.raises(ValueError, match="NaN"):
        live.append(mixed_bars([2, 5, 6], [4.0, 5.0, float("nan")], [2.25, 3.25, 4.25]))
    assert list(live.index) == index
    assert live["volume"].to_list() == [5.0]
    assert live["observed"].to_list() == [2]

    live.append(mixed_bars([1], [7.0], [float("nan")]))
    live.append(mixed_bars([2], [4.0], [2.25]))
    assert live["volume"].to_list() == [13.0]
    assert live["observed"].dtype == "int64"
    assert live["observed"].to_list() == [3]


def test_refold_after_restoring_a_seed_uses_the_saved_reduction_options():
    seed = volas.DataFrame(bars([0], [2.0]), time_frame="5m", min_count=2, nan_policy="omit")
    live = pickle.loads(pickle.dumps(seed))
    live.append(bars([1], [float("nan")]))
    assert live["volume"].iat[0] is volas.NA
    live.append(bars([1], [7.0]))
    assert live["volume"].to_list() == [9.0]


def test_refold_rebuilds_the_exact_hidden_prefix_for_later_corrections():
    live = bars([0, 1], [1e20, 1.0]).cumulate("5m", min_count=3)
    restored = pickle.loads(pickle.dumps(live))
    assert restored["volume"].iat[0] is volas.NA

    for last, expected in [(-1e20, 1.0), (0.0, 1e20), (-1e20, 1.0)]:
        restored.append(bars([2], [last]))
        assert restored["volume"].to_list() == [expected]


def test_refold_validates_the_corrected_period_before_publishing():
    seed = bars([0], [float("nan")])
    live = volas.DataFrame(seed, time_frame="5m", min_count=2, nan_policy="raise")
    with pytest.raises(ValueError, match="NaN"):
        live.append(bars([1], [7.0]))
    assert math.isnan(live["volume"].iat[0])

    live.append(bars([0], [2.0]))
    assert live["volume"].iat[0] is volas.NA
    live.append(bars([1], [7.0]))
    assert live["volume"].to_list() == [9.0]


def test_restore_time_frame_accepts_a_count_display_with_float_raw_bars():
    live = bars([0, 1], [None, 1.25]).cumulate("5m", cumulators={"volume": "count"})
    restored = pickle.loads(pickle.dumps(live))
    assert restored["volume"].dtype == "int64"
    assert restored["volume"].to_list() == [1]
    restored.append(bars([2], [2.5]))
    assert restored["volume"].to_list() == [2]


def test_restore_time_frame_rejects_a_display_dtype_inconsistent_with_the_aggregator():
    live = bars([0, 1], [1.25, 2.5]).cumulate("5m", cumulators={"volume": "count"})
    restore, (state,) = live.__reduce__()
    assert state["version"] == 9 and isinstance(state["continuation"], bytes)
    corrupt = {**state, "columns": [("volume", ("float64", np.array([2.0], dtype="float64"), None))]}
    with pytest.raises(ValueError, match='live continuation does not match the data for column "volume"'):
        restore(corrupt)

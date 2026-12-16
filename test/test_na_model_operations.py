import math

import numpy as np
import pytest

import volas


@pytest.mark.parametrize(
    "source",
    [
        np.array([1, 2], dtype=np.int32),
        [True, False],
        ["a", "b"],
        np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[ns]"),
    ],
)
def test_symbolic_na_assignment_retains_existing_column_dtype(source):
    frame = volas.DataFrame({"value": source})
    dtype = frame["value"].dtype

    for missing in (None, volas.NA):
        frame["value"] = missing
        assert frame["value"].dtype == dtype
        assert frame["value"].to_list() == [volas.NA, volas.NA]
    frame["added"] = volas.NA

    assert frame["added"].dtype == "float64"
    assert frame["added"].to_list() == [volas.NA, volas.NA]


def test_nat_assignment_keeps_its_datetime_kind():
    frame = volas.DataFrame({"value": [1, 2]})
    frame["value"] = np.datetime64("NaT")
    assert frame["value"].dtype == "datetime64[ns]"
    assert frame["value"].to_list() == [volas.NA, volas.NA]


def test_nullable_mask_selects_only_true_and_stays_strict_for_writes():
    frame = volas.DataFrame({"value": [10, 20, 30], "keep": [True, None, False]})
    series, condition = frame["value"], frame["keep"]

    assert series[condition].to_list() == [10]
    assert series[~condition].to_list() == [30]
    assert series.loc[condition].to_list() == [10]
    assert series.iloc[~condition].to_list() == [30]
    assert frame[condition]["value"].to_list() == [10]
    assert frame.loc[~condition, "value"].to_list() == [30]
    assert frame.iloc[condition, 0].to_list() == [10]
    with pytest.raises(ValueError, match="NA"):
        series.iloc[condition] = 0
    with pytest.raises(ValueError, match="NA"):
        frame.loc[condition, "value"] = 0
    assert frame["value"].to_list() == [10, 20, 30]

    assert series.where(condition, 0).to_list() == [10, volas.NA, 0]
    assert series.mask(condition, 0).to_list() == [0, volas.NA, 30]


def test_masked_numpy_selector_keeps_the_mask_for_reads_and_writes():
    frame = volas.DataFrame({"value": [10, 20, 30]})
    selector = np.ma.array([True, True, False], mask=[False, True, False])
    assert frame[selector]["value"].to_list() == [10]
    assert frame["value"][~selector].to_list() == [30]
    with pytest.raises(ValueError, match="NA"):
        frame[selector] = 0


def test_unknown_condition_does_not_admit_replacement_and_bool_accepts_zero_one():
    frame = volas.DataFrame({"flag": [True, False, True]})
    where_condition = volas.DataFrame({"flag": [True, None, True]})
    mask_condition = ~where_condition["flag"]

    class InvalidFill:
        pass

    expected = [True, volas.NA, True]
    assert frame["flag"].where(where_condition["flag"], True).to_list() == expected
    assert frame["flag"].mask(mask_condition, True).to_list() == expected
    assert frame.where(where_condition, True)["flag"].to_list() == expected
    with pytest.raises(TypeError):
        frame["flag"].where(where_condition["flag"], InvalidFill())
    with pytest.raises(TypeError):
        frame["flag"].mask(mask_condition, InvalidFill())
    with pytest.raises(TypeError):
        frame.where(where_condition, InvalidFill())

    condition = volas.DataFrame({"flag": [False, None, True]})
    assert frame.where(condition, False)["flag"].to_list() == [False, volas.NA, True]
    assert frame.mask(condition, True)["flag"].to_list() == [True, volas.NA, True]
    assert frame["flag"].where(condition["flag"], False).dtype == "bool"
    with pytest.raises(volas.DTypeError):
        frame.where(condition, 0)
    with pytest.raises(volas.DTypeError):
        frame.mask(condition, 1)
    with pytest.raises(volas.DTypeError):
        frame["flag"].where(condition["flag"], 0)


def test_where_and_mask_only_align_replacements_when_selected():
    source = volas.DataFrame({"value": [1.0, 2.0]})["value"]
    keep = volas.DataFrame({"keep": [True, None]})["keep"]
    unaligned = volas.DataFrame({"value": [3.0, 4.0]}, index=[10, 11])["value"]
    for method, condition in [(source.where, keep), (source.mask, ~keep)]:
        with pytest.raises(ValueError):
            method(condition, unaligned)
        assert method(condition, "unused").to_list() == [1.0, volas.NA]
        with pytest.raises(ValueError):
            method(~condition, unaligned)


def test_where_and_mask_require_ordered_columns_and_aligned_index():
    frame = volas.DataFrame({"a": [1, 2], "b": [3, 4]}, index=[10, 11])
    reordered = volas.DataFrame({"b": [True, True], "a": [False, True]}, index=[10, 11])
    wrong_labels = volas.DataFrame({"a": [False, True], "b": [True, True]}, index=[11, 10])

    for method in (frame.where, frame.mask):
        with pytest.raises(ValueError, match="order"):
            method(reordered)
        with pytest.raises(ValueError):
            method(wrong_labels)

    aligned = reordered[["a", "b"]]
    assert frame.where(aligned, 0)["a"].to_list() == [0, 2]
    assert frame.mask(aligned, 0)["a"].to_list() == [1, 0]


def test_idx_extrema_keep_missing_datetime_labels_and_valid_nan_has_no_label():
    index = np.asarray([1_700_000_000_000_000_001, 1_700_000_000_000_000_002], dtype="datetime64[ns]")
    frame = volas.DataFrame({"missing": [None, None], "finite": [1.0, 2.0]}, index=index)
    missing = frame["missing"]
    assert missing.idxmin() is volas.NA
    assert missing.idxmax() is volas.NA
    for method, epoch in (
        (frame.idxmin, 1_700_000_000_000_000_001),
        (frame.idxmax, 1_700_000_000_000_000_002),
    ):
        result = method()
        assert result.dtype == "datetime64[ns]"
        assert result.iat[0] is volas.NA
        assert result.iat[1].value == epoch

    values = volas.DataFrame({"value": [None, float("nan"), 3.0]}, index=[4, 5, 6])["value"]
    assert values.idxmin() is volas.NA
    assert values.idxmax() is volas.NA
    assert values.idxmin(nan_policy="omit") == 6
    with pytest.raises(ValueError, match="NaN"):
        values.idxmax(nan_policy="raise")


@pytest.mark.parametrize("direction", ["min", "max"])
def test_ordered_extrema_keep_first_ties_and_prefix_participation(direction):
    low = 1_700_000_000_000_000_001
    middle = low + 1
    high = low + 2
    dates = np.array([middle, 0, low, high, low, high], dtype="datetime64[ns]")
    dates[1] = np.datetime64("NaT")
    frame = volas.DataFrame(
        {"text": ["b", None, "a", "c", "a", "c"], "dates": dates},
        index=[10, 11, 12, 13, 14, 15],
    )
    label = 12 if direction == "min" else 13
    idx_method = f"idx{direction}"
    cum_method = f"cum{direction}"

    assert getattr(frame, idx_method)(min_count=5).to_list() == [label, label]
    assert getattr(frame, idx_method)(min_count=6).to_list() == [volas.NA, volas.NA]
    assert getattr(frame, idx_method)(skipna=False).to_list() == [volas.NA, volas.NA]

    frame_result = getattr(frame, cum_method)(min_count=2)
    for name, values in (("text", ("a", "b", "c")), ("dates", (low, middle, high))):
        source = frame[name]
        assert getattr(source, idx_method)(min_count=5) == label
        smallest, first, largest = values
        prefix = [smallest] * 4 if direction == "min" else [first, largest, largest, largest]
        for result, expected in (
            (getattr(source, cum_method)(min_count=2), [volas.NA, volas.NA, *prefix]),
            (frame_result[name], [volas.NA, volas.NA, *prefix]),
            (getattr(source, cum_method)(skipna=False), [first, *([volas.NA] * 5)]),
        ):
            assert result.dtype == source.dtype
            if name == "dates":
                result = result.astype("int64")
            assert result.to_list() == expected


def test_isin_shares_exact_numeric_keys_without_merging_na_and_nan():
    frame = volas.DataFrame({
        "integer": [2**53, 2**53 + 1, 0, 1, -(2**63), 2**63 - 1],
        "float": [-0.0, 1.0, None, float("nan"), float(2**63), float(-(2**63))],
    })
    probe = [float(2**53), -0.0, float(2**63), float(-(2**63))]
    assert frame["integer"].isin(probe).to_list() == [True, False, True, False, True, False]
    assert frame["float"].isin([False, True]).to_list() == [True, True, False, False, False, False]
    assert frame["float"].isin([volas.NA]).to_list() == [False, False, True, False, False, False]
    assert frame["float"].isin([float("nan")]).to_list() == [False, False, False, True, False, False]

    keys = volas.DataFrame({"key": [float("nan"), volas.NA]})["key"]
    assert keys.isin([float("nan"), volas.NA]).to_list() == [True, True]
    valid_nan, missing = (keys == float("nan")).to_list()
    assert valid_nan is False and missing is volas.NA
    valid_nan, missing = (keys == volas.NA).to_list()
    assert valid_nan is volas.NA and missing is volas.NA
    assert keys.isna().to_list() == [False, True]

    matched = frame.isin([0, -(2**63)])
    assert matched["integer"].to_list() == [False, False, True, False, True, False]
    assert matched["float"].to_list() == [True, False, False, False, False, True]


def test_container_and_cell_truth_are_independent():
    for value in (True, 1, None, float("nan")):
        frame = volas.DataFrame({"value": [value]})
        with pytest.raises(ValueError, match="ambiguous"):
            bool(frame)
        with pytest.raises(ValueError, match="ambiguous"):
            bool(frame["value"])
        if value is None:
            with pytest.raises(TypeError):
                bool(frame["value"].iat[0])
        else:
            assert bool(frame["value"].iat[0])

    missing = volas.DataFrame({"value": [None]})["value"]
    assert not missing.any()
    assert missing.all()
    assert missing.any(skipna=False) is volas.NA


def test_na_nan_and_infinity_have_independent_classification_and_fill():
    frame = volas.DataFrame({"value": [None, float("nan"), float("inf"), -float("inf"), 2.0]})
    series = frame["value"]
    assert (series.na_count(), series.nan_count(), series.count()) == (1, 1, 4)
    assert frame.na_count().to_list() == frame.nan_count().to_list() == [1]
    assert frame.count().to_list() == [4]
    assert frame.isna()["value"].to_list() == [True, False, False, False, False]
    assert series.isnan().to_list() == [False, True, False, False, False]
    assert frame.isfinite()["value"].to_list() == [False, False, False, False, True]
    assert series.fillna(8.0).iat[0] == 8.0
    assert math.isnan(series.fillna(8.0).iat[1])
    assert series.fill_nan(7.0).to_list() == [volas.NA, 7.0, float("inf"), -float("inf"), 2.0]
    assert frame.drop_nans()["value"].to_list() == [volas.NA, float("inf"), -float("inf"), 2.0]
    assert math.isnan(series.dropna().iat[0])


def test_describe_count_includes_valid_nan_even_when_omitted():
    frame = volas.DataFrame({"value": [3.0, None, float("nan"), 1.0]})
    series = frame["value"]
    assert series.describe().loc["count"] == 3.0
    omitted = series.describe(nan_policy="omit", min_count=3)
    assert omitted.loc["count"] == 3.0
    assert omitted.loc["min"] is volas.NA
    frame_omitted = frame.describe(nan_policy="omit")["value"]
    assert frame_omitted.loc["count"] == 3.0
    assert frame_omitted.loc["mean"] == 2.0


def test_value_counts_preserves_dense_discrete_groups_and_index_domain():
    dense = volas.DataFrame({"value": [2**53 + 1, 2**53, 2**53 + 1]})["value"]
    result = dense.value_counts(dropna=False)
    assert list(result.index) == [2**53 + 1, 2**53]
    assert result.to_list() == [2, 1]

    nullable = volas.DataFrame({"value": [1, None, 1]})["value"]
    assert nullable.value_counts().to_list() == [2]
    with pytest.raises(ValueError, match="missing-label"):
        nullable.value_counts(dropna=False)
    with pytest.raises(TypeError, match="float index"):
        volas.DataFrame({"value": [1.5]})["value"].value_counts()


@pytest.mark.parametrize("ascending, ordered", [(True, [1.0, 3.0]), (False, [3.0, 1.0])])
def test_sort_values_places_nan_and_na_independently_of_direction(ascending, ordered):
    values = volas.DataFrame({"value": [3.0, None, float("nan"), 1.0]})["value"]
    default = values.sort_values(ascending=ascending).to_list()
    assert default[:2] == ordered
    assert math.isnan(default[2])
    assert default[3] is volas.NA

    nan_first = values.sort_values(ascending=ascending, nan_position="first").to_list()
    assert math.isnan(nan_first[0])
    assert nan_first[1:3] == ordered
    assert nan_first[3] is volas.NA

    both_first = values.sort_values(ascending=ascending, na_position="first", nan_position="first").to_list()
    assert both_first[0] is volas.NA
    assert math.isnan(both_first[1])
    assert both_first[2:] == ordered


def test_nlargest_excludes_nan_and_na_even_when_n_exceeds_the_number_of_values():
    values = volas.DataFrame({"value": [3.0, None, float("nan"), 1.0]})["value"]
    assert values.nlargest(2).to_list() == [3.0, 1.0]
    assert values.nlargest(3).to_list() == [3.0, 1.0]


@pytest.mark.parametrize("pct, ordinary", [(False, (2.0, 1.0)), (True, (1.0, 0.5))])
def test_rank_preserves_na_and_nan_and_ranks_only_ordinary_values(pct, ordinary):
    values = volas.DataFrame({"value": [3.0, None, float("nan"), 1.0]})["value"]
    ranked = values.rank(pct=pct).to_list()
    assert (ranked[0], ranked[3]) == ordinary
    assert ranked[1] is volas.NA
    assert math.isnan(ranked[2])


@pytest.mark.parametrize(
    "columns, expected_any, expected_all",
    [
        ({"a": [None, False], "b": [False, True]}, True, False),
        ({"a": [None, False], "b": [False, False]}, volas.NA, False),
        ({"a": [None, True], "b": [True, True]}, True, volas.NA),
        ({"a": [None, None], "b": [None, None]}, volas.NA, volas.NA),
    ],
)
def test_whole_frame_any_and_all_use_kleene_truth(columns, expected_any, expected_all):
    frame = volas.DataFrame(columns)
    for method, expected in [(frame.any, expected_any), (frame.all, expected_all)]:
        result = method(axis=None, skipna=False)
        if expected is volas.NA:
            assert result is volas.NA
        else:
            assert result == expected


def test_frame_and_series_mode_choose_same_first_value_in_a_nan_tie():
    frame = volas.DataFrame({"value": [float("nan"), 3.0, 1.0, float("nan"), 1.0, 3.0, None]})
    series_modes = frame["value"].mode().to_list()
    assert series_modes[:2] == [1.0, 3.0]
    assert math.isnan(series_modes[2])
    assert frame.mode()["value"].to_list() == series_modes[:1]

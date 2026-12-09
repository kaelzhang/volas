"""Native exports preserve integer width and floating exports check exactness."""

import numpy as np
import pytest

import volas


@pytest.mark.parametrize("value", [2**53 + 1, 2**60 + 1])
@pytest.mark.parametrize("missing", [False, True], ids=["dense", "nullable"])
@pytest.mark.parametrize("entry", ["frame", "frame-fill", "array", "row", "reset-index", "fill-f32", "fill-f64"])
def test_frame_exports_preserve_or_reject_inexact_integers(entry, missing, value):
    df = volas.DataFrame({"quantity": [1, 2], "trade_id": [value, None if missing else 3]})
    out = np.full(df.shape, -1, dtype=np.float32 if entry == "fill-f32" else np.float64)
    export = {
        "frame": df.to_numpy,
        "frame-fill": lambda: df.to_numpy(na_value=0),
        "array": lambda: np.asarray(df),
        "row": df.iloc[0].to_numpy,
        "reset-index": lambda: df.set_index("quantity").reset_index().to_numpy(),
        "fill-f32": lambda: df.fill_into(out),
        "fill-f64": lambda: df.fill_into(out, columns=["quantity", "trade_id"]),
    }[entry]

    if entry in ("fill-f32", "fill-f64"):
        with pytest.raises(OverflowError, match="value at row 0 is not exactly representable"):
            export()
    elif missing and entry in ("frame", "array", "reset-index"):
        with pytest.raises(TypeError, match="int64 column with missing values"):
            export()
    else:
        result = export()
        assert result.dtype == np.int64
        if entry == "row":
            np.testing.assert_array_equal(result, [1, value])
        else:
            np.testing.assert_array_equal(result, [[1, value], [2, 0 if missing else 3]])
    np.testing.assert_array_equal(out, -1)


@pytest.mark.parametrize("value", [2**53 + 1, 2**60 + 1])
@pytest.mark.parametrize("entry", ["series", "series-fill", "array", "exec", "exec-fill", "series-pandas", "frame-pandas"])
def test_nullable_int_exports_preserve_exact_values_when_admitted(entry, value):
    df = volas.DataFrame({"trade_id": [value, None]})
    series = df["trade_id"]
    export = {
        "series": series.to_numpy,
        "series-fill": lambda: series.to_numpy(na_value=0),
        "array": lambda: np.asarray(series),
        "exec": lambda: df.exec("trade_id"),
        "exec-fill": lambda: df.exec("trade_id", na_value=0),
        "series-pandas": series.to_pandas,
        "frame-pandas": df.to_pandas,
    }[entry]

    if entry in ("series", "array", "exec"):
        with pytest.raises(TypeError, match="int64 column with missing values"):
            export()
    elif entry in ("series-fill", "exec-fill"):
        result = export()
        assert result.dtype == np.int64
        np.testing.assert_array_equal(result, [value, 0])
    else:
        result = export()
        if entry == "frame-pandas":
            result = result["trade_id"]
        assert str(result.dtype) == "Int64"
        assert result.iloc[0] == value
        assert result.isna().tolist() == [False, True]


def test_default_exports_keep_exact_boundary_and_missing_values():
    boundary = 2**53
    df = volas.DataFrame({"trade_id": [boundary, None, -boundary], "price": [1.5, 2.5, 3.5]})
    expected = np.array([[boundary, 1.5], [np.nan, 2.5], [-boundary, 3.5]])

    for export in (df.to_numpy, lambda: np.asarray(df), df["trade_id"].to_numpy,
                   lambda: np.asarray(df["trade_id"]), lambda: df.exec("trade_id")):
        with pytest.raises(TypeError, match="int64 column with missing values"):
            export()
    np.testing.assert_array_equal(df.to_numpy(dtype="float64"), expected)
    np.testing.assert_array_equal(np.asarray(df, dtype="float64"), expected)
    row = df.iloc[0].to_numpy()
    assert row.dtype == object and type(row[0]) is int and row.tolist() == [boundary, 1.5]
    for export in (lambda: df["trade_id"].to_numpy(dtype="float64"), lambda: np.asarray(df["trade_id"], dtype="float64"),
                   lambda: df.exec("trade_id", dtype="float64"), lambda: df["trade_id"].to_pandas().to_numpy(dtype="float64"),
                   lambda: df.to_pandas()["trade_id"].to_numpy(dtype="float64")):
        np.testing.assert_array_equal(export(), expected[:, 0])
    for dtype in (np.float32, np.float64):
        out = np.empty(df.shape, dtype=dtype, order="F")
        df.fill_into(out)
        np.testing.assert_array_equal(out, expected.astype(dtype))


@pytest.mark.parametrize("value", [2**53 + 1, 2**60 + 1])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_explicit_float_export_refuses_rounding(value, dtype):
    df = volas.DataFrame({"trade_id": [value, None]})
    series = df["trade_id"]
    for export in (lambda: df.to_numpy(dtype=dtype)[:, 0],
                   lambda: np.asarray(df, dtype=dtype)[:, 0], lambda: series.to_numpy(dtype=dtype),
                   lambda: np.asarray(series, dtype=dtype), lambda: df.exec("trade_id", dtype=dtype)):
        with pytest.raises(OverflowError, match="value at row 0 is not exactly representable"):
            export()


@pytest.mark.parametrize("value", [2**53 + 1, 2**60 + 1])
def test_native_int_and_object_exports_preserve_large_integers(value):
    dense = volas.DataFrame({"trade_id": [value]})
    nullable = volas.DataFrame({"trade_id": [value, None]})
    assert dense["trade_id"].to_numpy().tolist() == [value]
    assert np.asarray(dense["trade_id"]).tolist() == [value]
    assert dense.exec("trade_id").tolist() == [value]
    assert dense.to_pandas()["trade_id"].tolist() == [value]
    assert dense["trade_id"].to_pandas().tolist() == [value]
    assert dense.to_numpy(dtype="int64").tolist() == [[value]]
    assert nullable.to_numpy(dtype="object").tolist() == [[value], [volas.NA]]
    assert nullable.to_pandas(dtype_backend="numpy_nullable")["trade_id"].iloc[0] == value
    assert nullable["trade_id"].to_pandas(dtype_backend="numpy_nullable").iloc[0] == value


def test_default_export_preserves_integers_outside_both_float_domain_boundaries():
    for value in (2**60, -(2**53 + 1), -(2**63)):
        df = volas.DataFrame({"trade_id": [value]})
        assert df.to_numpy().dtype == np.int64
        assert df.to_numpy().tolist() == [[value]]
        if int(float(value)) == value:
            assert df.to_numpy(dtype="float64").tolist() == [[float(value)]]
        else:
            with pytest.raises(OverflowError, match="not exactly representable"):
                df.to_numpy(dtype="float64")


def test_fill_into_checks_only_selected_visible_cells():
    large = 2**53 + 1
    df = volas.DataFrame({"trade_id": [large, 2, 3], "quantity": [1, 2, 3]})
    out = np.empty((3, 1))
    df.fill_into(out, columns=["quantity"])
    np.testing.assert_array_equal(out[:, 0], [1, 2, 3])
    out = np.empty((2, 2))
    df.tail(2).fill_into(out)
    np.testing.assert_array_equal(out, [[2, 2], [3, 3]])


def test_rolling_count_needs_presence_without_float64_exactness():
    series = volas.DataFrame({"trade_id": [2**60 + 1, None, 0]})["trade_id"]
    assert series.rolling(2, min_periods=1).count().to_list() == [1, 1, 1]

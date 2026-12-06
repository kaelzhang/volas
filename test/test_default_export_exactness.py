"""Implicit float64 exports keep int64 values inside the exact domain."""

import numpy as np
import pytest

import volas


@pytest.mark.parametrize("value", [2**53 + 1, 2**60 + 1])
@pytest.mark.parametrize("missing", [False, True], ids=["dense", "nullable"])
@pytest.mark.parametrize("entry", ["frame", "frame-fill", "array", "row", "reset-index", "fill-f32", "fill-f64"])
def test_frame_float64_exports_reject_out_of_range_integers(entry, missing, value):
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

    remedy = r"row.to_dict\(\)" if entry == "row" else "dtype='int64'.*dtype='object'"
    with pytest.raises(TypeError, match=rf"trade_id.*{value}.*{remedy}"):
        export()
    np.testing.assert_array_equal(out, -1)


@pytest.mark.parametrize("value", [2**53 + 1, 2**60 + 1])
@pytest.mark.parametrize("entry", ["series", "series-fill", "array", "exec", "exec-fill", "series-pandas", "frame-pandas"])
def test_nullable_int_exports_reject_out_of_range_integers(entry, value):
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

    with pytest.raises(TypeError, match=f"trade_id.*{value}.*dtype='int64'.*dtype='object'"):
        export()


def test_default_exports_keep_exact_boundary_and_missing_values():
    boundary = 2**53
    df = volas.DataFrame({"trade_id": [boundary, None, -boundary], "price": [1.5, 2.5, 3.5]})
    expected = np.array([[boundary, 1.5], [np.nan, 2.5], [-boundary, 3.5]])

    np.testing.assert_array_equal(df.to_numpy(), expected)
    np.testing.assert_array_equal(np.asarray(df), expected)
    np.testing.assert_array_equal(df.iloc[0].to_numpy(), expected[0])
    for export in (df["trade_id"].to_numpy, lambda: np.asarray(df["trade_id"]),
                   lambda: df.exec("trade_id"), lambda: df["trade_id"].to_pandas().to_numpy(),
                   lambda: df.to_pandas()["trade_id"].to_numpy()):
        np.testing.assert_array_equal(export(), expected[:, 0])
    for dtype in (np.float32, np.float64):
        out = np.empty(df.shape, dtype=dtype, order="F")
        df.fill_into(out)
        np.testing.assert_array_equal(out, expected.astype(dtype))


@pytest.mark.parametrize("value", [2**53 + 1, 2**60 + 1])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_explicit_float_export_allows_rounding(value, dtype):
    df = volas.DataFrame({"trade_id": [value, None]})
    series = df["trade_id"]
    expected = np.array([value, np.nan], dtype=dtype)
    for export in (lambda: df.to_numpy(dtype=dtype)[:, 0],
                   lambda: np.asarray(df, dtype=dtype)[:, 0], lambda: series.to_numpy(dtype=dtype),
                   lambda: np.asarray(series, dtype=dtype), lambda: df.exec("trade_id", dtype=dtype)):
        got = export()
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)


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


def test_default_export_rejects_integers_outside_both_domain_boundaries():
    for value in (2**60, -(2**53 + 1), -(2**63)):
        df = volas.DataFrame({"trade_id": [value]})
        with pytest.raises(TypeError, match=f"trade_id.*{value}"):
            df.to_numpy()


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

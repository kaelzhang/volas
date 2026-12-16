"""CSV validation, array export, pickle round-trips, and frame display."""

import pickle

import numpy as np
import pytest

import volas
from volas import DataFrame, DTypeError, InvalidCastValueError, UnsupportedDTypeError


def _series(values):
    return DataFrame({"a": values})["a"]


# --- Fixed-width text na_value rules across every export entry ---------------

@pytest.mark.parametrize("target", ["U", "U4", "S", "S4"])
@pytest.mark.parametrize("bad_fill", [1, 1.5, True, object()])
def test_fixed_text_export_rejects_non_text_na_value_across_entries(target, bad_fill):
    s = _series([1, volas.NA, 3])
    df = DataFrame({"a": [1, volas.NA, 3]})
    row = df.iloc[1]
    with pytest.raises(DTypeError):
        s.to_numpy(dtype=target, na_value=bad_fill)
    with pytest.raises(DTypeError):
        df.to_numpy(dtype=target, na_value=bad_fill)
    with pytest.raises(DTypeError):
        row.to_numpy(dtype=target, na_value=bad_fill)
    with pytest.raises(DTypeError):
        df.exec("a", dtype=target, na_value=bad_fill)


@pytest.mark.parametrize("target", ["U", "U4"])
def test_unicode_export_rejects_bytes_na_value_and_accepts_str(target):
    s = _series(["a", volas.NA])
    with pytest.raises(DTypeError):
        s.to_numpy(dtype=target, na_value=b"na")
    arr = s.to_numpy(dtype=target, na_value="na")
    assert arr.tolist() == ["a", "na"]


@pytest.mark.parametrize("target", ["S", "S4"])
def test_bytes_export_accepts_bytes_or_ascii_str_and_rejects_non_ascii(target):
    s = _series(["a", volas.NA])
    assert s.to_numpy(dtype=target, na_value=b"na").tolist() == [b"a", b"na"]
    assert s.to_numpy(dtype=target, na_value="na").tolist() == [b"a", b"na"]
    with pytest.raises(InvalidCastValueError):
        s.to_numpy(dtype=target, na_value="é")


# --- DTypeLike support across to_numpy and exec ------------------------------

@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (np.float32, np.dtype(np.float32)),
        (np.dtype("f4"), np.dtype(np.float32)),
        (np.int64, np.dtype(np.int64)),
        (np.dtype("i8"), np.dtype(np.int64)),
        ("float64", np.dtype(np.float64)),
    ],
)
def test_to_numpy_and_exec_accept_numpy_dtype_like(spec, expected):
    s = _series([1, 2, 3])
    df = DataFrame({"a": [1, 2, 3]})
    row = df.iloc[0]
    assert s.to_numpy(dtype=spec).dtype == expected
    assert df.to_numpy(dtype=spec).dtype == expected
    assert row.to_numpy(dtype=spec).dtype == expected
    assert df.exec("a", dtype=spec).dtype == expected


def test_to_numpy_accepts_string_dtype_with_na_object():
    string_dtype = getattr(getattr(np, "dtypes", None), "StringDType", None)
    if string_dtype is None:
        pytest.skip("NumPy StringDType unavailable")
    dt = string_dtype(na_object=np.nan)
    s = _series(["a", volas.NA])
    arr = s.to_numpy(dtype=dt, na_value=np.nan)
    assert arr.dtype == dt
    assert arr[0] == "a" and np.isnan(arr[1])


@pytest.mark.parametrize("bad_dtype", [123, object(), "not_a_real_dtype"])
def test_to_numpy_and_exec_reject_invalid_dtype_with_unsupported_dtype_error(bad_dtype):
    s = _series([1, 2])
    df = DataFrame({"a": [1, 2]})
    row = df.iloc[0]
    with pytest.raises(UnsupportedDTypeError):
        s.to_numpy(dtype=bad_dtype)
    with pytest.raises(UnsupportedDTypeError):
        df.to_numpy(dtype=bad_dtype)
    with pytest.raises(UnsupportedDTypeError):
        row.to_numpy(dtype=bad_dtype)
    with pytest.raises(UnsupportedDTypeError):
        df.exec("a", dtype=bad_dtype)


def test_astype_keeps_str_only():
    s = _series([1, 2])
    with pytest.raises(TypeError):
        s.astype(np.float64)


# --- Stale directive column after source dtype change round-trips via pickle -

@pytest.mark.parametrize("directive", ["ma:2", "mom:2"])
def test_pickle_roundtrip_stale_directive_after_source_dtype_change(directive):
    df = DataFrame({"close": [1, 2, 3, 4]})
    df[directive]
    df["close"] = [1.5, 2.5, 3.5, 4.5]

    copied = df.copy()
    restored = pickle.loads(pickle.dumps(df))

    for candidate in (copied, restored):
        with pytest.raises(ValueError, match="after a column write"):
            candidate.to_numpy()

    copied.fulfill()
    restored.fulfill()
    assert restored.equals(copied)
    assert restored.dtypes == copied.dtypes


# --- read_csv static option validation before reading disk -------------------

def test_read_csv_validates_date_unit_before_opening_file(tmp_path):
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(ValueError, match="date_unit|unit"):
        volas.read_csv(missing, index_col=0, date_unit="bogus")


# --- Display formatting: datetime index precision and tiny/huge floats -------

def test_repr_datetime_index_fractional_precision_is_uniform():
    df = DataFrame(
        {"x": [1.0, 2.0]},
        index=np.array(["2020-01-01 00:00:00", "2020-01-01 00:00:00.500"], dtype="datetime64[ns]"),
    )
    rendered = repr(df)
    assert "2020-01-01 00:00:00.000" in rendered
    assert "2020-01-01 00:00:00.500" in rendered


def test_repr_tiny_nonzero_floats_never_render_as_zero_and_huge_use_scientific():
    tiny = repr(DataFrame({"x": [1e-8, -1e-8, 0.0]}))
    assert "1.000000e-08" in tiny
    assert "-1.000000e-08" in tiny
    huge = repr(DataFrame({"x": [1e300]}))
    assert "1.000000e+300" in huge
    assert len(huge) < 100


def test_declared_epoch_index_treats_nat_as_a_missing_label(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("date,value\n0,10\nnAt,20\n")
    with pytest.raises(ValueError, match="containing volas.NA as an index"):
        volas.read_csv(path, index_col="date", date_unit="ns", keep_default_na=False)
    path.write_text("date,value\n1970-01-01,10\nnAt,20\n")
    with pytest.raises(ValueError, match="containing volas.NA as an index"):
        volas.read_csv(path, index_col="date", parse_dates=["date"], keep_default_na=False)
    path.write_text("date,value\n0,10\n1,20\n")
    frame = volas.read_csv(path, index_col="date", date_unit="ns", keep_default_na=False)
    assert frame.index.dtype == np.dtype("datetime64[ns]")
    assert frame.index.view(np.int64).tolist() == [0, 1]
    assert frame["value"].to_list() == [10, 20]

"""CSV inference, quoting, and round trips for data columns and indices."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import volas

_CSV = "a,b,c,t\n1,1.5,x,2021-01-01\n2,,y,2021-01-02\n,3.5,z,2021-01-03\n"


def _write(tmp_path, text=_CSV):
    p = tmp_path / "data.csv"
    p.write_text(text)
    return str(p)


def test_read_csv_dtypes_and_na(tmp_path):
    df = volas.read_csv(_write(tmp_path))
    assert list(df.columns) == ["a", "b", "c", "t"]
    assert df["b"].dtype == "float64"                 # float column with a gap
    assert df["b"].isna().to_list() == [False, True, False]
    assert df["c"].dtype == "str"                     # string column (never object)
    assert df["c"].to_list() == ["x", "y", "z"]


def test_read_csv_parse_dates(tmp_path):
    df = volas.read_csv(_write(tmp_path), parse_dates=["t"])
    assert str(df["t"].dtype).startswith("datetime64")


@pytest.mark.parametrize("records", ["", "1,2\n"])
def test_read_csv_does_not_create_a_missing_index_column(tmp_path, records):
    path = _write(tmp_path, "a,b\n" + records)
    with pytest.raises(KeyError, match='column "missing" not found'):
        volas.read_csv(path, index_col="missing")


def test_to_csv_roundtrip_preserves_values(tmp_path):
    df = volas.read_csv(_write(tmp_path))
    out = tmp_path / "rt.csv"
    df.to_csv(str(out), index=False)                  # index=False -> no Unnamed:0 (pandas-consistent)
    back = volas.read_csv(str(out))
    assert list(back.columns) == ["a", "b", "c", "t"]
    assert back["b"].isna().to_list() == [False, True, False]


# A gap in integer input is represented by the validity mask.
def test_read_csv_int_with_gap_keeps_int(tmp_path):
    df = volas.read_csv(_write(tmp_path))
    assert df["a"].dtype == "int64"                   # native-NA int, not legacy float
    assert df["a"].isna().to_list() == [False, False, True]


# Commas, quotes, and line breaks must survive cell escaping.
def test_to_csv_quotes_special_chars(tmp_path):
    df = volas.DataFrame({"s": ["a,b", 'q"x', "l1\nl2"], "v": [1.0, 2.0, 3.0]})
    p = tmp_path / "q.csv"
    df.to_csv(str(p), index=False)
    back = volas.read_csv(str(p))                     # must round-trip (RFC-4180)
    assert back["s"].to_list() == ["a,b", 'q"x', "l1\nl2"]


# Duplicate headers receive distinct names in file order.
def test_read_csv_duplicate_header_mangles(tmp_path):
    p = tmp_path / "dup.csv"
    p.write_text("a,a,b\n1,2,3\n")
    assert list(volas.read_csv(str(p)).columns) == ["a", "a.1", "b"]


def test_read_csv_dup_header_collision_with_existing_mangled(tmp_path):
    # the mangle must dodge an EXISTING a.1 column: a, a.1, a -> a, a.1, a.2
    p = tmp_path / "tricky.csv"
    p.write_text("a,a.1,a\n1,2,3\n")
    assert list(volas.read_csv(str(p)).columns) == ["a", "a.1", "a.2"]


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("a,a,a.1", ["a", "a.2", "a.1"]),
        (
            "a,a,a.1,a.2,a,a.4,a.1,a.1.1",
            ["a", "a.3", "a.1", "a.2", "a.5", "a.4", "a.1.2", "a.1.1"],
        ),
        (
            "a.1,a,a,a.1,a.1.1,a.2,a",
            ["a.1", "a", "a.3", "a.1.2", "a.1.1", "a.2", "a.4"],
        ),
        (
            ",Unnamed: 0,Unnamed: 0,Unnamed: 0.1",
            ["Unnamed: 0.3", "Unnamed: 0", "Unnamed: 0.2", "Unnamed: 0.1"],
        ),
    ],
)
def test_read_csv_generated_headers_preserve_original_names(tmp_path, header, expected):
    row = list(range(len(expected)))
    path = _write(tmp_path, header + "\n" + ",".join(map(str, row)) + "\n")
    assert pd.read_csv(path).columns.tolist() == expected
    df = volas.read_csv(path)
    assert list(df.columns) == expected
    assert [df[name].to_list() for name in expected] == [[value] for value in row]


def test_read_csv_index_col_selects_original_suffixed_header(tmp_path):
    path = _write(tmp_path, "a,a,a.1\n10,20,30\n11,21,31\n")
    expected = pd.read_csv(path, index_col="a.1")
    df = volas.read_csv(path, index_col="a.1")
    assert df.index.tolist() == expected.index.tolist() == [30, 31]
    assert list(df.columns) == expected.columns.tolist() == ["a", "a.2"]
    assert df["a.2"].to_list() == [20, 21]


# These fixtures use the default missing marker and integer index labels.
_POOL = {"x": [1.5, float("nan"), 3.25], "s": ["p", None, "r"]}


@pytest.mark.parametrize("sep", [",", ";", "\t"])
@pytest.mark.parametrize("index", [True, False])
@pytest.mark.parametrize("rows", [0, 1, 3])
@pytest.mark.parametrize("names", [[], ["x"], ["s"], ["x", "s"]])
def test_csv_preserves_tested_shapes_with_integer_labels_and_default_missing_marker(tmp_path, names, rows, index, sep):
    labels = np.array([10, 20, 30][:rows], dtype="int64")
    df = volas.DataFrame({n: _POOL[n][:rows] for n in names}, index=labels)
    path = tmp_path / "shape.csv"
    if not names and not index:
        with pytest.raises(ValueError, match="no field"):
            df.to_csv(str(path), sep=sep, index=False)
        return
    df.to_csv(str(path), sep=sep, index=index)
    index_col = 0 if index else None
    back = volas.read_csv(str(path), sep=sep, index_col=index_col)
    assert list(back.columns) == names
    assert len(back) == rows
    assert pd.read_csv(path, sep=sep, index_col=index_col).shape == (rows, len(names))
    if index:
        assert list(back.index) == [10, 20, 30][:rows]
    else:
        assert list(back.index) == list(range(rows))
    for n in names:
        assert back[n].isna().to_list() == df[n].isna().to_list()
        if n == "x":
            assert back[n].isnan().to_list() == df[n].isnan().to_list()
            np.testing.assert_array_equal(back[n].dropna().to_numpy(), df[n].dropna().to_numpy())
        else:
            assert back[n].dropna().to_list() == df[n].dropna().to_list()


@pytest.mark.parametrize(
    ("frame", "kwargs"),
    [
        (volas.DataFrame({"close": [1.0, None, 3.0]}), {"index": False}),
        (volas.DataFrame({"s": ["a", "", None]}), {"index": False}),
        (volas.DataFrame({"": [1, 2]}), {"index": False}),
        (volas.DataFrame({}, index=[0, 1]), {}),
        (volas.DataFrame({"a": [1, 2], "b": [3, 4]}), {"columns": []}),
    ],
    ids=["missing-float", "empty-and-missing-str", "unnamed-column", "index-only", "no-columns-selected"],
)
def test_to_csv_writes_a_lone_empty_field_as_pandas_does(frame, kwargs):
    cells = {n: [None if v is volas.NA else v for v in frame[n].to_list()] for n in kwargs.get("columns", frame.columns)}
    expected = pd.DataFrame(cells,
                            index=list(frame.index)).to_csv(**{k: v for k, v in kwargs.items() if k != "columns"})
    assert frame.to_csv(**kwargs) == expected
    assert '\n\n' not in frame.to_csv(**kwargs)


def test_to_csv_distinguishes_a_valid_nan_from_an_empty_field():
    frame = volas.DataFrame({"close": [1.0, None, float("nan"), 3.0]})
    assert frame.to_csv(index=False).splitlines() == ['close', '1.0', '""', 'NaN', '3.0']


@pytest.mark.parametrize(
    ("keep_default_na", "na_values", "expected"),
    [
        (True, None, [volas.NA, volas.NA, volas.NA, "MISSING", " MISSING "]),
        (True, ["MISSING"], [volas.NA, volas.NA, volas.NA, volas.NA, " MISSING "]),
        (False, ["MISSING"], [volas.NA, volas.NA, "NA", volas.NA, " MISSING "]),
        (False, None, [volas.NA, volas.NA, "NA", "MISSING", " MISSING "]),
    ],
)
def test_csv_read_markers_are_additive_and_empty_fields_are_always_missing(
    tmp_path, keep_default_na, na_values, expected
):
    path = tmp_path / "markers.csv"
    path.write_bytes(b'label,value\na,\nb,""\nc,NA\nd,MISSING\ne," MISSING "\n')
    frame = volas.read_csv(path, index_col="label", keep_default_na=keep_default_na, na_values=na_values)
    assert frame.index.tolist() == ["a", "b", "c", "d", "e"]
    assert frame.columns == ["value"]
    assert frame["value"].to_list() == expected


@pytest.mark.parametrize(
    ("labels", "wire", "inferred", "dtype"),
    [
        (["001", "ok"], b",close\n001,4\nok,7\n", ["001", "ok"], "str"),
        (["001", "2"], b",close\n001,4\n2,7\n", [1, 2], "int64"),
        (["001", "1"], b",close\n001,4\n1,7\n", [1, 1], "int64"),
    ],
)
def test_csv_infers_written_labels_before_building_the_index(tmp_path, labels, wire, inferred, dtype):
    path = tmp_path / "labels.csv"
    volas.DataFrame({"close": [4, 7]}, index=labels).to_csv(path)
    assert path.read_bytes() == wire

    frame = volas.read_csv(path)
    assert frame.index.tolist() == [0, 1]
    assert frame.columns == ["Unnamed: 0", "close"]
    assert frame["Unnamed: 0"].dtype == dtype
    assert frame["Unnamed: 0"].to_list() == inferred
    if inferred[0] == inferred[1]:
        with pytest.raises(ValueError, match="duplicate"):
            volas.read_csv(path, index_col=0)
    else:
        indexed = volas.read_csv(path, index_col=0)
        assert indexed.index.tolist() == inferred
        assert indexed.to_pandas().index.name is None
        assert indexed.columns == ["close"]
        assert indexed["close"].to_list() == [4, 7]


def test_csv_index_dtype_is_checked_before_missing_labels(tmp_path):
    path = tmp_path / "missing_labels.csv"
    path.write_bytes(b"label,close\nMISSING,4\n")
    with pytest.raises(volas.DTypeError):
        volas.read_csv(path, index_col=0, na_values=["MISSING"])

    path.write_bytes(b"label,close\nMISSING,4\nok,7\n")
    with pytest.raises(ValueError, match="missing") as error:
        volas.read_csv(path, index_col=0, na_values=["MISSING"])
    assert type(error.value) is ValueError


@pytest.mark.parametrize("sep", ["", ",,", '"', "\n", "\r", "é"])
def test_to_csv_rejects_a_separator_read_csv_cannot_read(sep):
    df = volas.DataFrame({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(ValueError, match="sep"):
        df.to_csv(sep=sep)


def test_csv_preserves_a_bom_codepoint_in_the_first_column_name(tmp_path):
    path = tmp_path / "header.csv"
    frame = volas.DataFrame({"\ufeffcode": [4], "other": [7]})
    wire = b'"\xef\xbb\xbfcode",other\n4,7\n'
    assert frame.to_csv(index=False).encode() == wire
    frame.to_csv(path, index=False)
    assert path.read_bytes() == wire
    back = volas.read_csv(path)
    assert back.columns == ["\ufeffcode", "other"]
    assert len(back) == 1
    assert back["\ufeffcode"].to_list() == [4]
    assert back["other"].to_list() == [7]


@pytest.mark.parametrize("first", ["\ufeff", "\ufeffz"])
def test_csv_preserves_a_bom_codepoint_in_the_first_headerless_field(tmp_path, first):
    path = tmp_path / "values.csv"
    frame = volas.DataFrame({"x": [first, "\ufeffy"]})
    wire = f'"{first}"\n\ufeffy\n'.encode()
    assert frame.to_csv(index=False, header=False).encode() == wire
    frame.to_csv(path, index=False, header=False)
    assert path.read_bytes() == wire
    back = volas.read_csv(path, header=False)
    assert back.columns == ["0"]
    assert len(back) == 2
    assert back["0"].to_list() == [first, "\ufeffy"]


@pytest.mark.parametrize(
    ("header", "name", "data_name", "wire"),
    [
        (True, "\ufeffkey", "x", b'"\xef\xbb\xbfkey",x\n\xef\xbb\xbfrow,4\nnext,7\n'),
        (False, "0", "1", b'"\xef\xbb\xbfrow",4\nnext,7\n'),
    ],
)
def test_csv_preserves_bom_codepoints_in_index_names_and_labels(
    tmp_path, header, name, data_name, wire
):
    path = tmp_path / "index.csv"
    labels = ["\ufeffrow", "next"]
    frame = volas.DataFrame.from_pandas(
        pd.DataFrame({"x": [4, 7]}, index=pd.Index(labels, name="\ufeffkey"))
    )
    assert frame.to_csv(header=header).encode() == wire
    frame.to_csv(path, header=header)
    assert path.read_bytes() == wire
    for prefix in (b"", b"\xef\xbb\xbf"):
        path.write_bytes(prefix + wire)
        back = volas.read_csv(path, header=header, index_col=0)
        assert len(back) == 2
        assert back.to_pandas().index.name == name
        assert back.index.tolist() == labels
        assert back.columns == [data_name]
        assert back[data_name].to_list() == [4, 7]


@pytest.mark.parametrize("header", [True, False])
def test_read_csv_removes_an_unquoted_stream_bom(tmp_path, header):
    path = tmp_path / "bom.csv"
    data = b"code,other\r\n4,7\r\n" if header else b"4,7\r\n"
    path.write_bytes(b"\xef\xbb\xbf" + data)
    back = volas.read_csv(path, header=header)
    expected_names = ["code", "other"] if header else ["0", "1"]
    assert back.columns == expected_names
    assert len(back) == 1
    assert [back[name].to_list() for name in expected_names] == [[4], [7]]

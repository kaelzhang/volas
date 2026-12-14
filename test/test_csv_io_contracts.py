"""Systematic audit — conversion and interchange CSV I/O census (read_csv / to_csv).

read_csv is the primary ingestion boundary. Most of it is sound (float/str/NA,
parse_dates, round-trip of value columns); the finding is that an integer column
with a gap is demoted to float64 (legacy numpy behaviour) instead of volas's
native int64+validity — inconsistent with volas's OWN constructor.

Cell IDs:  conversion and interchange.read_csv/<param> · conversion and interchange.to_csv.roundtrip
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import volas

_CSV = "a,b,c,t\n1,1.5,x,2021-01-01\n2,,y,2021-01-02\n,3.5,z,2021-01-03\n"


def _write(tmp_path, text=_CSV):
    p = tmp_path / "audit.csv"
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


# read_csv demotes an int column with a gap to float64
# (legacy numpy), while volas's own constructor keeps int64 + native NA
# (DataFrame({'a':[1,None,3]}).dtype == 'int64'). The ingestion boundary should
# follow volas's native-NA model, not legacy float demotion. FIXED.
def test_read_csv_int_with_gap_keeps_int(tmp_path):
    df = volas.read_csv(_write(tmp_path))
    assert df["a"].dtype == "int64"                   # native-NA int, not legacy float
    assert df["a"].isna().to_list() == [False, False, True]


# to_csv has no RFC-4180 quoting — a string with a comma /
# quote / newline is written raw, corrupting the file (volas's own read_csv then
# can't parse it back). Silent data corruption. FIXED: RFC-4180 quoting.
def test_to_csv_quotes_special_chars(tmp_path):
    df = volas.DataFrame({"s": ["a,b", 'q"x', "l1\nl2"], "v": [1.0, 2.0, 3.0]})
    p = tmp_path / "q.csv"
    df.to_csv(str(p), index=False)
    back = volas.read_csv(str(p))                     # must round-trip (RFC-4180)
    assert back["s"].to_list() == ["a,b", 'q"x', "l1\nl2"]


# a CSV with a duplicate header
# must be disambiguated (a, a.1, b), not read as duplicate columns. owner ruling:
# error is unacceptable (the user can't fix the file). FIXED: mangles a.1.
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


# One round-trip contract for every shape: read_csv(to_csv(df)) gives back every
# row, column and missing value — 0, 1 and 2 data columns, with and without the
# index. A record of one empty field is written `""` (a blank line is no record to
# any CSV reader), and an index-only record carries no trailing separator.
_POOL = {"x": [1.5, float("nan"), 3.25], "s": ["p", None, "r"]}


@pytest.mark.parametrize("sep", [",", ";", "\t"])
@pytest.mark.parametrize("index", [True, False])
@pytest.mark.parametrize("rows", [0, 1, 3])
@pytest.mark.parametrize("names", [[], ["x"], ["s"], ["x", "s"]])
def test_to_csv_round_trips_every_shape(tmp_path, names, rows, index, sep):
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


@pytest.mark.parametrize("sep", ["", ",,", '"', "\n", "\r", "é"])
def test_to_csv_rejects_a_separator_read_csv_cannot_read(sep):
    df = volas.DataFrame({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(ValueError, match="sep"):
        df.to_csv(sep=sep)

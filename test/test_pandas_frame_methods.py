"""Spec-to-spec port of pandas's DataFrame method tests.

Ported from pandas/tests/frame/methods/ (head/tail, dropna, sort_index,
reset_index, rename, set_index, astype, copy) — restricted to the all-numeric
frames volas models. Expected values follow pandas semantics and are inlined
(derived from the fixed ``ROWS`` matrix), so the suite is pandas-free.
"""

import numpy as np
import pytest

import volas

nan = float("nan")

# The shared fixture, and its value matrix (row-major: a, b, c).
D = {"a": [3.0, 1.0, 2.0, nan], "b": [10.0, nan, 30.0, 40.0], "c": [5.0, 6.0, 7.0, 8.0]}
ROWS = [[3.0, 10.0, 5.0], [1.0, nan, 6.0], [2.0, 30.0, 7.0], [nan, 40.0, 8.0]]


def _df():
    return volas.DataFrame({k: list(v) for k, v in D.items()})


def _eq(frame, expected):
    got = np.asarray(frame.to_numpy(), dtype=float).reshape(-1)
    exp = np.asarray(expected, dtype=float).reshape(-1)
    assert got.shape == exp.shape, f"{got.shape} != {exp.shape}"
    assert np.array_equal(got, exp, equal_nan=True), f"{got.tolist()} != {exp.tolist()}"


@pytest.mark.parametrize("n", [0, 1, 2, 4, 10])
def test_head(n):
    _eq(_df().head(n), ROWS[:n])


@pytest.mark.parametrize("n", [1, 2, 4, 10])
def test_tail(n):
    _eq(_df().tail(n), ROWS[-n:])


@pytest.mark.parametrize("n", [-1, -3, -4, -10])
def test_head_negative_drops_tail_rows(n):
    # Python slicing semantics (= pandas): head(n) is iloc[:n], so head(-1) is
    # "all but the last row"; -n >= height clamps to an empty frame.
    _eq(_df().head(n), ROWS[:n] if -n < len(ROWS) else [])


@pytest.mark.parametrize("n", [-1, -3, -4, -10])
def test_tail_negative_drops_head_rows(n):
    # tail(n) is iloc[-n:], so tail(-1) drops the first row.
    _eq(_df().tail(n), ROWS[-n:] if -n < len(ROWS) else [])


def test_series_head_tail_negative():
    s = volas.DataFrame({"x": [1.0, 2.0, 3.0]})["x"]
    assert s.head(-1).to_list() == [1.0, 2.0]
    assert s.tail(-1).to_list() == [2.0, 3.0]
    assert len(s.head(-5)) == 0 and len(s.tail(-5)) == 0


def _frame_with_missing_rows():
    return volas.DataFrame({k: [volas.NA if np.isnan(x) else x for x in v] for k, v in D.items()})


def test_dropna_any_drops_rows_with_any_na():
    out = _frame_with_missing_rows().dropna("any")
    _eq(out, [ROWS[0], ROWS[2]])
    assert out.index.tolist() == [0, 2]
    assert out["a"].dtype == out["b"].dtype == "float64"


def test_dropna_all_keeps_partial_rows():
    out = _frame_with_missing_rows().dropna("all")
    _eq(out, ROWS)
    assert out.index.tolist() == [0, 1, 2, 3]
    assert out["b"].iloc[1] is volas.NA and out["a"].iloc[3] is volas.NA


def test_dropna_all_drops_only_fully_na_rows():
    df = volas.DataFrame({"a": [1.0, volas.NA, volas.NA], "b": [2.0, volas.NA, 5.0]})
    out = df.dropna("all")
    _eq(out, [[1.0, 2.0], [nan, 5.0]])
    assert out.index.tolist() == [0, 2]
    assert out["a"].iloc[1] is volas.NA


def test_sort_index_ascending_is_identity_on_rangeindex():
    _eq(_df().sort_index(True), ROWS)


def test_sort_index_descending_reverses_rows():
    _eq(_df().sort_index(False), ROWS[::-1])


def test_sort_index_rejects_datetime_nat_and_column_sort_keeps_nat_last():
    dates = np.array(["2021-01-03", "NaT", "2021-01-01"], dtype="datetime64[ns]")
    d = volas.DataFrame({"date": dates, "v": [3.0, 99.0, 1.0]})
    with pytest.raises(ValueError, match=r"datetime column containing volas\.NA as an index"):
        d.set_index("date")
    # Missing datetime values remain valid columns and sort last in either direction.
    asc = d["date"].sort_values(True)
    desc = d["date"].sort_values(False)
    assert d.loc[asc.index.tolist()]["v"].to_list() == [1.0, 3.0, 99.0]
    assert d.loc[desc.index.tolist()]["v"].to_list() == [3.0, 1.0, 99.0]


def test_sort_index_rejects_multiple_nat_labels_and_column_sort_is_stable():
    dates = np.array(["2021-01-02", "NaT", "2021-01-01", "NaT"], dtype="datetime64[ns]")
    d = volas.DataFrame({"date": dates, "v": [2.0, 98.0, 1.0, 99.0]})
    with pytest.raises(ValueError, match=r"datetime column containing volas\.NA as an index"):
        d.set_index("date")
    ordered = d["date"].sort_values(True)
    asc = d.loc[ordered.index.tolist()]["v"].to_list()
    assert asc[:2] == [1.0, 2.0]
    assert asc[2:] == [98.0, 99.0]


def test_rename_columns():
    r = _df().rename({"a": "A", "c": "Z"})
    assert r.columns == ["A", "b", "Z"]
    _eq(r, ROWS)                                    # values unchanged


def test_set_index_moves_column_to_index():
    v = volas.DataFrame({"A": [1.0, 2.0, 3.0], "k": [7, 8, 9]}).set_index("k")
    assert v.columns == ["A"]                       # 'k' removed from the columns
    assert np.asarray(v.index).tolist() == [7, 8, 9]
    _eq(v, [[1.0], [2.0], [3.0]])


def test_set_index_rejects_na_int_and_str_labels():
    # an int/str index has no missing-label representation, so a column
    # carrying volas.NA used to silently turn each NA into its physical
    # placeholder (0 / '') — an ordinary label that .loc could match. It raises;
    # a former missing label can never be looked up.
    with pytest.raises(ValueError):
        volas.DataFrame({"i": [1, None], "v": [10, 20]}).set_index("i")
    with pytest.raises(ValueError):
        volas.DataFrame({"s": ["a", None], "v": [10, 20]}).set_index("s")


def test_set_index_rejects_datetime_nat_but_keeps_missing_column():
    t = np.array(["2021-01-01", "NaT"], dtype="datetime64[ns]")
    frame = volas.DataFrame({"t": t, "v": [10, 20]})
    with pytest.raises(ValueError, match=r"datetime column containing volas\.NA as an index"):
        frame.set_index("t")
    assert frame.shape == (2, 2)
    assert frame["t"].isna().to_list() == [False, True]


def test_astype_to_int():
    v = volas.DataFrame({"a": [1.0, 2.0, 3.0]}).astype({"a": "int64"})
    assert dict(v.dtypes)["a"] == "int64"
    _eq(v, [[1.0], [2.0], [3.0]])


def test_dtypes_reports_float_and_bool():
    v = volas.DataFrame({"a": [1.0, 2.0], "f": [True, False]})
    assert dict(v.dtypes) == {"a": "float64", "f": "bool"}


def test_to_numpy_is_float64_matrix():
    v = _df()
    assert v.to_numpy().dtype == np.float64
    _eq(v, ROWS)


def test_copy_is_independent():
    df = volas.DataFrame({"a": [1.0, 2.0, 3.0]})
    c = df.copy()
    df["a"] = [9.0, 9.0, 9.0]
    assert np.asarray(c["a"].to_numpy(), dtype=float).tolist() == [1.0, 2.0, 3.0]


def test_reset_index_drop_true():
    v = volas.DataFrame({"A": [1.0, 2.0, 3.0], "k": [7, 8, 9]}).set_index("k")
    r = v.reset_index(True)
    assert r.columns == ["A"]
    assert np.asarray(r.index).tolist() == [0, 1, 2]
    _eq(r, [[1.0], [2.0], [3.0]])


def test_reset_index_restores_set_index_name():
    # set_index records the source column's name on the index, so reset_index
    # restores that original label (pandas parity), not the literal "index".
    df = volas.DataFrame({"A": [1.0, 2.0, 3.0], "k": [7, 8, 9]})
    restored = df.set_index("k").reset_index(False)
    assert restored.columns == ["k", "A"]
    assert np.asarray(restored["k"].to_numpy(), dtype=float).tolist() == [7.0, 8.0, 9.0]


def test_reset_index_unnamed_uses_conventional_name():
    # An unnamed index (the default RangeIndex) resets under the conventional
    # "index" label, exactly as pandas does for an unnamed index.
    df = volas.DataFrame({"A": [1.0, 2.0, 3.0]})
    restored = df.reset_index(False)
    assert restored.columns == ["index", "A"]
    assert np.asarray(restored["index"].to_numpy(), dtype=float).tolist() == [0.0, 1.0, 2.0]

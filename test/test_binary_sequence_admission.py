"""Binary buffer objects (bytes, bytearray, memoryview) are never unpacked as sequences.

Python's sequence protocol exposes bytes, bytearray, and memoryview as sequences of
0..255 integers (or an empty sequence when empty). volas rejects all three at its
single sequence-admission owner the same way it rejects str: scalar label lookups
treat them as absent keys (KeyError), while sequence-expecting positions, columns,
CSV arguments, column builders, and pickle fields raise TypeError.
"""

import numpy as np
import pytest

import volas
import volas_rs
from volas import DataFrame

EMPTY_BINARY = [
    pytest.param(b"", id="bytes-empty"),
    pytest.param(bytearray(), id="bytearray-empty"),
    pytest.param(memoryview(b""), id="memoryview-empty"),
]

TEXT_BINARY = [
    pytest.param(b"ab", id="bytes-ab"),
    pytest.param(bytearray(b"ab"), id="bytearray-ab"),
    pytest.param(memoryview(b"ab"), id="memoryview-ab"),
]

INDEX_BINARY = [
    pytest.param(b"\x00\x02", id="bytes-0-2"),
    pytest.param(bytearray(b"\x00\x02"), id="bytearray-0-2"),
    pytest.param(memoryview(b"\x00\x02"), id="memoryview-0-2"),
]

ALL_BINARY = EMPTY_BINARY + TEXT_BINARY + INDEX_BINARY


def _sample_frame():
    return DataFrame({"a": [10.0, 20.0, 30.0], "b": [1.0, 2.0, 3.0]}, index=[0, 1, 2])


@pytest.mark.parametrize("bad", ALL_BINARY)
def test_iloc_get_and_set_reject_binary_objects(bad):
    df = _sample_frame()
    with pytest.raises(TypeError):
        df.iloc[bad]
    with pytest.raises(TypeError):
        df.iloc[:, bad]
    with pytest.raises(TypeError):
        df.iloc[bad, 0] = 99.0
    with pytest.raises(TypeError):
        df.iloc[0, bad] = 99.0
    assert df["a"].to_list() == [10.0, 20.0, 30.0]
    assert df["b"].to_list() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("bad", ALL_BINARY)
def test_drop_rejects_binary_objects_on_both_axes(bad):
    df_int = _sample_frame()
    df_str = DataFrame({"a": [10.0, 20.0]}, index=["x", "y"])
    with pytest.raises(TypeError):
        df_int.drop(bad, axis=0)
    with pytest.raises(TypeError):
        df_str.drop(bad, axis=0)
    with pytest.raises(TypeError):
        df_int.drop(bad, axis=1)


@pytest.mark.parametrize("bad", ALL_BINARY)
def test_frame_getitem_treats_binary_objects_as_absent_scalar_keys(bad):
    df = _sample_frame()
    with pytest.raises(KeyError):
        df[bad]
    with pytest.raises(KeyError):
        df["a"][bad]


@pytest.mark.parametrize("bad", ALL_BINARY)
def test_loc_column_and_row_axes_treat_binary_objects_as_absent_scalar_keys(bad):
    df = _sample_frame()
    with pytest.raises(KeyError):
        df.loc[:, bad]
    with pytest.raises(KeyError):
        df.loc[bad]
    with pytest.raises(KeyError):
        df["a"].loc[bad]
    with pytest.raises(KeyError):
        df.loc[bad, "a"] = 99.0
    assert df["a"].to_list() == [10.0, 20.0, 30.0]


@pytest.mark.parametrize("bad", ALL_BINARY)
def test_columns_and_directive_sequence_arguments_reject_binary_objects(bad):
    df = _sample_frame()
    with pytest.raises(TypeError):
        DataFrame({"a": [1.0]}, columns=bad)
    with pytest.raises(TypeError):
        df.to_csv(columns=bad)
    with pytest.raises(TypeError):
        df.to_string(columns=bad)
    with pytest.raises(TypeError):
        df.fill_into(np.empty((3, 0)), columns=bad)
    with pytest.raises(TypeError):
        DataFrame({"a": [1.0, 2.0]}, window=2, max_lookback=bad)
    with pytest.raises(TypeError):
        volas_rs._directive_facts("ma:2", columns=bad)


@pytest.mark.parametrize("bad", ALL_BINARY)
def test_read_csv_sequence_arguments_reject_binary_objects(tmp_path, bad):
    csv_path = tmp_path / "mini.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(TypeError):
        volas.read_csv(csv_path, parse_dates=bad)
    with pytest.raises(TypeError):
        volas.read_csv(csv_path, na_values=bad)


@pytest.mark.parametrize("bad", ALL_BINARY)
def test_pickle_sequence_fields_reject_binary_objects(bad):
    empty_state = dict(DataFrame({}).__reduce_ex__(4)[1][0])
    for field in ("names", "columns", "computed", "lead"):
        state = dict(empty_state)
        state[field] = bad
        with pytest.raises(TypeError):
            volas_rs._unpickle(state)

    str_frame = DataFrame({"s": ["x", "y"]}, index=["i", "j"])
    str_state = dict(str_frame.__reduce_ex__(4)[1][0])
    bad_idx = dict(str_state, index=dict(str_state["index"], labels=bad))
    with pytest.raises(TypeError):
        volas_rs._unpickle(bad_idx)
    bad_col = dict(str_state, columns=[("str", bad, None)])
    with pytest.raises(TypeError):
        volas_rs._unpickle(bad_col)

    tf_frame = DataFrame(
        {"close": [1.0, 2.0]},
        index=np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[ns]"),
        time_frame="1d",
    )
    tf_state = dict(tf_frame.__reduce_ex__(4)[1][0])
    bad_tf = dict(tf_state, time_frame=dict(tf_state["time_frame"], cumulators=bad))
    with pytest.raises(TypeError):
        volas_rs._unpickle(bad_tf)

    win_frame = DataFrame({"close": [1.0, 2.0, 3.0]}, window=2, max_lookback=["ma:2"])
    win_state = dict(win_frame.__reduce_ex__(4)[1][0])
    bad_win = dict(win_state, window=dict(win_state["window"], declared=bad))
    with pytest.raises(TypeError):
        volas_rs._unpickle(bad_win)


@pytest.mark.parametrize("field", ["columns", "computed"])
@pytest.mark.parametrize(
    "bad",
    [
        pytest.param("", id="str-empty"),
        pytest.param({}, id="dict-empty"),
        pytest.param(set(), id="set-empty"),
        pytest.param(iter([]), id="iter-empty"),
    ],
)
def test_pickle_columns_and_computed_use_sequence_admission(field, bad):
    empty_state = dict(DataFrame({}).__reduce_ex__(4)[1][0])
    empty_state[field] = bad
    with pytest.raises(TypeError):
        volas_rs._unpickle(empty_state)


@pytest.mark.parametrize("bad", ALL_BINARY)
def test_column_index_and_pandas_column_admission_reject_binary_objects(bad):
    with pytest.raises(TypeError, match="bytes have no volas dtype"):
        DataFrame({"a": bad})
    df = DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(TypeError, match="bytes have no volas dtype"):
        df["c"] = bad
    with pytest.raises(TypeError, match="bytes have no volas dtype"):
        DataFrame({"a": [1.0, 2.0]}, index=bad)

    class _FakePandas:
        columns = bad

    with pytest.raises(TypeError):
        DataFrame.from_pandas(_FakePandas())

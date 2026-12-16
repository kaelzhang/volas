"""A missing truth never reaches NumPy as a value that reads True or False.

NumPy has no missing bool: an object array would hold a ``nan`` (truthy) or ``None``
(falsy), so ``np.where`` / boolean indexing would act on an unknown signal as if it
were decided. A bool column holding NA therefore exports only when the caller says
what a missing cell is — ``na_value=``, ``dtype='float64'`` (``NaN``) or
``dtype='object'`` (``volas.NA``, whose truth value raises). Every NumPy route goes
through that one rule: ``Series.to_numpy``, ``np.asarray`` / ``__array__`` and
``DataFrame.exec``.
"""

import numpy as np
import pytest

import volas
from volas import NA

CLOSE = [1.0, 2.0, 3.0, 2.0, 5.0]
SIGNAL = 'close > ma:3'  # warm-up rows 0, 1 are missing truths


def _frame():
    return volas.DataFrame({'close': CLOSE})


def test_a_bool_series_with_na_refuses_a_bare_numpy_export():
    s = _frame()[SIGNAL]
    for export in (s.to_numpy, lambda: np.asarray(s), lambda: s.__array__()):
        with pytest.raises(TypeError, match='bool column with missing values'):
            export()


def test_exec_of_a_boolean_directive_with_missing_truths_refuses_a_bare_export():
    df = _frame()
    with pytest.raises(TypeError, match='bool column with missing values'):
        df.exec(SIGNAL)
    # the numpy pitfalls this prevents: a missing truth read as True / False
    with pytest.raises(TypeError):
        np.where(df.exec(SIGNAL), 1, 0)
    with pytest.raises(TypeError):
        np.asarray(CLOSE)[df.exec(SIGNAL)]


def test_saying_what_a_missing_cell_is_exports_it():
    df, s = _frame(), _frame()[SIGNAL]
    for got in (s.to_numpy(na_value=False), df.exec(SIGNAL, na_value=False)):
        assert got.dtype == np.bool_ and got.tolist() == [False, False, True, False, True]
    for got in (s.to_numpy(dtype='float64'), df.exec(SIGNAL, dtype='float64'),
                np.asarray(s, dtype=np.float64)):
        assert got.dtype == np.float64
        assert np.isnan(got[:2]).all() and got[2:].tolist() == [1.0, 0.0, 1.0]
    for got in (s.to_numpy(dtype='object'), df.exec(SIGNAL, dtype='object')):
        assert got[0] is NA and got[2] == True  # noqa: E712 - a numpy / Python bool
        with pytest.raises(TypeError):
            bool(got[0])  # an unknown truth has no truth value
    # a float fill into a float target: NaN stays NaN (never coerced through a bool)
    got = s.to_numpy(dtype='float64', na_value=np.nan)
    assert np.isnan(got[:2]).all() and got[2:].tolist() == [1.0, 0.0, 1.0]
    got = s.to_numpy(na_value=-1)  # a non-bool fill keeps every cell as it is
    assert got.dtype == object and got.tolist() == [-1, -1, True, False, True]
    got = s.to_numpy(dtype='object', na_value=-1)
    assert got.dtype == object and got.tolist() == [-1, -1, True, False, True]
    assert s.to_numpy(na_value=np.bool_(True)).tolist() == [True, True, True, False, True]
    with pytest.raises(TypeError, match='dtype bool'):
        s.to_numpy(dtype='bool')
    with pytest.raises(volas.errors.DTypeError):
        s.to_numpy(dtype='datetime64[ns]')
    ints = volas.DataFrame({'n': [None, None, 1, 0, 1]})['n']
    timestamps = ints.to_numpy(dtype='datetime64[ns]')
    assert timestamps.dtype == np.dtype('datetime64[ns]')
    assert np.isnat(timestamps).tolist() == [True, True, False, False, False]
    assert timestamps[2:].view('int64').tolist() == [1, 0, 1]


def test_float_exports_keep_working():
    df = _frame()
    # the Compton idiom: an indicator exported as float64 (warm-up NaN)
    ma = np.asarray(df.exec('ma:3'), dtype=np.float64)
    assert np.isnan(ma[:2]).all()
    # A dense boolean exports as bool. A nullable integer needs a target or filler.
    assert df.exec('close > 0').dtype == np.bool_
    ints = volas.DataFrame({'n': [2**53 + 1, None, 3]})['n']
    with pytest.raises(TypeError):
        ints.to_numpy()
    assert ints.to_numpy(na_value=0).tolist() == [2**53 + 1, 0, 3]
    smaller = volas.DataFrame({'n': [1, None, 3]})['n']
    assert np.isnan(smaller.to_numpy(dtype='float64')[1])


def test_a_frame_export_never_carries_a_truthy_nan_for_a_bool():
    df = _frame()
    df[SIGNAL]
    with pytest.raises(TypeError, match='bool column with missing values'):
        df.to_numpy()
    m = df.to_numpy(dtype='float64')
    assert m.dtype == np.float64 and np.isnan(m[0, 1])
    # … and the object export carries volas.NA
    assert df.to_numpy(dtype='object')[0, 1] is NA
    # pandas gets a masked boolean (pd.NA), not an object column of nan
    pd = pytest.importorskip('pandas')
    col = df.to_pandas()['close>ma:3']  # the canonical cached name
    assert str(col.dtype) == 'boolean' and col.isna().tolist()[:2] == [True, True]
    assert pd.isna(col.iloc[0])


def test_na_value_without_dtype_picks_exact_target_across_bool_and_int_entries():
    df = _frame()
    sig = df[SIGNAL]

    # Bool Series and exec with non-bool na_value export object holding both exact values.
    for got in (sig.to_numpy(na_value=-1), df.exec(SIGNAL, na_value=-1)):
        assert got.dtype == np.dtype('object')
        assert got.tolist() == [-1, -1, True, False, True]
        assert type(got[2]) is bool and type(got[0]) is int

    # Homogeneous bool DataFrame and Row follow the same rule.
    bool_df = volas.DataFrame({'a': [True, None], 'b': [False, None]})
    mat = bool_df.to_numpy(na_value=-1)
    assert mat.dtype == np.dtype('object')
    assert mat.tolist() == [[True, False], [-1, -1]]
    row = bool_df.iloc[1].to_numpy(na_value=-1)
    assert row.dtype == np.dtype('object')
    assert row.tolist() == [-1, -1]

    # Int64 Series / DataFrame / exec: exact float64 when in range, object when > 2**53 or non-numeric.
    small = volas.DataFrame({'n': [1, None, 3]})
    for got in (small['n'].to_numpy(na_value=0.5), small.exec('n', na_value=0.5)):
        assert got.dtype == np.float64
        assert got.tolist() == [1.0, 0.5, 3.0]
    assert small.to_numpy(na_value=0.5).dtype == np.float64
    assert small.to_numpy(na_value=0.5).tolist() == [[1.0], [0.5], [3.0]]

    big = 2**53 + 1
    wide = volas.DataFrame({'n': [big, None, 3]})
    for got in (wide['n'].to_numpy(na_value=0.5), wide.exec('n', na_value=0.5)):
        assert got.dtype == np.dtype('object')
        assert got.tolist() == [big, 0.5, 3]
        assert type(got[0]) is int and got[0] == big
    wide_mat = wide.to_numpy(na_value='missing')
    assert wide_mat.dtype == np.dtype('object')
    assert wide_mat.tolist() == [[big], ['missing'], [3]]

    # Int32 Series / DataFrame: promotes to int64 / float64 / object as needed to stay exact.
    narrow = volas.DataFrame({'n': [1, None, 3]}, dtype='int32')
    promoted_i64 = narrow['n'].to_numpy(na_value=2**40)
    assert promoted_i64.dtype == np.int64
    assert promoted_i64.tolist() == [1, 2**40, 3]
    promoted_f64 = narrow['n'].to_numpy(na_value=0.5)
    assert promoted_f64.dtype == np.float64
    assert promoted_f64.tolist() == [1.0, 0.5, 3.0]
    promoted_obj = narrow.to_numpy(na_value='missing')
    assert promoted_obj.dtype == np.dtype('object')
    assert promoted_obj.tolist() == [[1], ['missing'], [3]]

    # Bare exports without dtype or na_value still raise TypeError.
    for export in (
        bool_df.to_numpy,
        lambda: np.asarray(bool_df),
        wide['n'].to_numpy,
        lambda: np.asarray(wide['n']),
        lambda: wide.exec('n'),
        narrow['n'].to_numpy,
        lambda: np.asarray(narrow),
    ):
        with pytest.raises(TypeError):
            export()


@pytest.mark.parametrize("entry", ["series", "frame", "row", "exec"])
def test_unused_default_fill_is_validated_and_keeps_inferred_float_dtype(entry):
    dense = volas.DataFrame({"x": [1.25]})
    missing = volas.DataFrame({"x": np.array([np.nan])}, nan_to_na=True)
    error = ValueError("index callback")
    calls = []

    class Fill:
        def __index__(self):
            calls.append("index")
            raise error

    def export(frame, fill, **kwargs):
        if entry == "series":
            return frame["x"].to_numpy(na_value=fill, **kwargs)
        if entry == "row":
            return frame.iloc[0].to_numpy(na_value=fill, **kwargs)
        if entry == "exec":
            return frame.exec("x", na_value=fill, **kwargs)
        return frame.to_numpy(na_value=fill, **kwargs)

    for frame in (dense, missing):
        calls.clear()
        with pytest.raises(ValueError) as raised:
            export(frame, Fill())
        assert raised.value is error
        assert calls == ["index"]
        with pytest.raises(TypeError):
            export(frame, "replacement", dtype="float64")
    good = export(dense, "replacement")
    assert good.dtype == np.dtype("float64")
    assert good.ravel().tolist() == [1.25]
    filled = export(missing, "replacement")
    assert filled.dtype == np.dtype("object")
    assert filled.ravel().tolist() == ["replacement"]

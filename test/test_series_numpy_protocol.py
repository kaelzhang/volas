"""A Series under NumPy's protocols: the reduction functions (``np.sum(s)`` …), which
delegate to the method of the same name, binary operators with an array / list on
either side, ``__array__`` with any dtype spelling, unary ``-`` and ``to_pandas``."""

import numpy as np
import pytest

from volas import NA, DataFrame, Series, Timestamp


def series(values, **kwargs):
    return DataFrame({'a': values}, **kwargs)['a']


@pytest.fixture
def s():
    return series([1.0, NA, 3.0, 6.0])


REDUCTIONS = ['sum', 'mean', 'max', 'min', 'prod', 'any', 'all']


@pytest.mark.parametrize('name', REDUCTIONS)
def test_numpy_reductions_are_the_series_methods(s, name):
    expected = getattr(s, name)()
    result = getattr(np, name)(s)
    assert result == expected and type(result) is type(expected)
    assert getattr(np, name)(s, axis=0) == expected
    assert getattr(s, name)(axis=None) == expected


def test_numpy_std_and_var_ask_for_the_population_form(s):
    values = np.array([1.0, 3.0, 6.0])
    assert np.var(s) == s.var(ddof=0) == pytest.approx(values.var())
    assert np.std(s) == s.std(ddof=0) == pytest.approx(values.std())
    assert np.std(s, ddof=1) == s.std() == s.std(ddof=1) == pytest.approx(values.std(ddof=1))
    assert np.var(s, ddof=1) == s.var() == pytest.approx(values.var(ddof=1))
    assert s.var(ddof=3) is NA and s.std(ddof=4) is NA
    assert type(np.std(series(np.array([1, 2], dtype='float32')))) is np.float32


def test_the_pandas_oracle_agrees_on_numpy_reductions(s):
    pd = pytest.importorskip('pandas')
    oracle = pd.Series([1.0, np.nan, 3.0, 6.0])
    for name in REDUCTIONS + ['std', 'var']:
        assert getattr(np, name)(s) == pytest.approx(getattr(np, name)(oracle)), name


def test_numpy_reductions_propagate_present_nan():
    s = series([1.0, np.nan, 3.0, 6.0])
    for name in ('sum', 'mean', 'max', 'min', 'prod', 'std', 'var'):
        assert np.isnan(getattr(np, name)(s))
    assert np.any(s) and np.all(s)


@pytest.mark.parametrize('name', REDUCTIONS + ['std', 'var'])
def test_arguments_a_series_cannot_honour_raise(s, name):
    method = getattr(s, name)
    # Bool is a rejected scalar type under the integer-argument contract.
    with pytest.raises(TypeError, match="axis must be an integer"):
        method(axis=True)
    for axis in (1, -1, 'columns'):
        with pytest.raises(ValueError, match='No axis named .* for object type Series'):
            method(axis=axis)
    with pytest.raises(ValueError, match=f"the 'out' parameter is not supported by Series.{name}"):
        method(out=np.empty(1))
    if name not in ('any', 'all'):
        with pytest.raises(ValueError, match=f"the 'dtype' parameter is not supported by Series.{name}"):
            method(dtype='float32')
    if name in ('sum', 'mean', 'prod', 'std', 'var'):   # the functions that take dtype=
        with pytest.raises(ValueError, match="the 'dtype' parameter"):
            getattr(np, name)(s, dtype='float32')


def test_typed_reductions_keep_their_result_types():
    stamps = series([Timestamp('2024-01-02'), Timestamp('2024-01-01')])
    assert np.max(stamps) == Timestamp('2024-01-02', tz='UTC')
    assert type(np.sum(series([1, 2]))) is np.int64
    with pytest.raises(TypeError):
        np.sum(series(['a', 'b']))


ARRAY = np.array([1.0, 2.0, 4.0])


@pytest.fixture
def f():
    return series([2.0, 2.0, 2.0], index=['x', 'y', 'z'])


@pytest.mark.parametrize('other', [ARRAY, list(ARRAY), tuple(ARRAY)], ids=['ndarray', 'list', 'tuple'])
def test_an_array_operand_pairs_by_position_on_either_side(f, other):
    for result, expected in [
        (f + other, [3.0, 4.0, 6.0]), (other + f, [3.0, 4.0, 6.0]),
        (f - other, [1.0, 0.0, -2.0]), (other - f, [-1.0, 0.0, 2.0]),
        (f * other, [2.0, 4.0, 8.0]), (other * f, [2.0, 4.0, 8.0]),
        (f / other, [2.0, 1.0, 0.5]), (other / f, [0.5, 1.0, 2.0]),
        (f // other, [2.0, 1.0, 0.0]), (other // f, [0.0, 1.0, 2.0]),
        (f > other, [True, False, False]), (f == other, [False, True, False]),
        (f <= other, [False, True, True]), (f != other, [True, False, True]),
    ]:
        assert type(result) is Series and result.to_list() == expected
        assert list(result.index) == ['x', 'y', 'z'] and result.name == 'a'


def test_numpy_defers_reflected_operators_to_the_series(f):
    assert type(ARRAY > f) is Series and (ARRAY > f).to_list() == [False, False, True]
    assert (ARRAY == f).to_list() == [False, True, False]
    scaled = np.float64(2) * f
    assert type(scaled) is Series and scaled.to_list() == [4.0, 4.0, 4.0]
    assert (np.int64(1) + series([1, 2])).dtype == 'int64'
    flags = series([True, False, True])
    mask = np.array([True, True, False])
    assert (flags & mask).to_list() == (mask & flags).to_list() == [True, False, False]
    assert (flags | [False, False, False]).to_list() == [True, False, True]
    assert (flags ^ mask).to_list() == [False, True, True]
    # ufuncs called by name still take the values, as arrays
    assert type(np.sqrt(f)) is np.ndarray and type(np.add(f, 1)) is np.ndarray
    assert np.isnan(series([1.0, np.nan])).tolist() == [False, True]


def test_an_array_of_another_length_or_shape_raises(f):
    with pytest.raises(ValueError, match='a Series of 3 and an array of 2'):
        f + [1.0, 2.0]
    with pytest.raises(ValueError, match='a Series of 3 and an array of 4'):
        np.ones(4) > f
    with pytest.raises(TypeError):
        f + np.ones((3, 2))
    with pytest.raises(TypeError):
        f + ['a', 'b', 'c']


def test_an_array_with_missing_cells_carries_them(f):
    assert (f + [1.0, None, 2.0]).isna().to_list() == [False, True, False]
    ints = series([1, 2, 3])
    assert (ints + [1, None, 1]).to_list() == [2, NA, 4]


@pytest.mark.parametrize('dtype', [np.float32, 'float32', np.dtype('float32'), float, 'f4'])
def test_array_protocol_takes_any_dtype_spelling(dtype):
    values = series([1, 2]).__array__(dtype=dtype)
    assert values.dtype == np.dtype(dtype) and values.tolist() == [1.0, 2.0]
    assert np.asarray(series([1, 2]), dtype=dtype).dtype == np.dtype(dtype)


def test_negation_keeps_the_dtype():
    # the sign flips, of zero and of NaN too, exactly as NumPy negates
    assert (-series([1.5, 0.0, np.nan])).to_numpy().tobytes() == (-np.array([1.5, 0.0, np.nan])).tobytes()
    assert (-series([1.5, NA, np.nan])).isna().to_list() == [False, True, False]
    assert (-series([1.5, NA, np.nan])).isnan().to_list() == [False, False, True]
    assert (-series(np.array([1.5, -2.0], dtype='float32'))).dtype == 'float32'
    assert (-series([1, None, -3])).to_list() == [-1, NA, 3]
    narrow = -series(np.array([1, -2], dtype='int32'))
    assert narrow.dtype == 'int32' and narrow.to_list() == [-1, 2]
    named = -series([1.0], index=['k'])
    assert named.name == 'a' and list(named.index) == ['k']


def test_negation_overflow_and_non_numeric_columns_raise():
    with pytest.raises(OverflowError):
        -series([-2**63])
    with pytest.raises(OverflowError):
        -series(np.array([-2**31], dtype='int32'))
    for values in ([True, False], ['a'], [Timestamp('2024-01-01')]):
        with pytest.raises(TypeError, match='cannot negate a'):
            -series(values)


@pytest.mark.parametrize('backend', ['numpy', 'numpy_nullable'])
def test_to_pandas_is_the_frame_export_of_one_column(backend):
    pd = pytest.importorskip('pandas')
    days = np.array(['2024-01-01', '2024-01-02', '2024-01-03'], dtype='datetime64[ns]')
    df = DataFrame({
        'f': [1.5, np.nan, 3.0], 'i': [1, None, 3], 'b': [True, None, False],
        's': ['x', None, 'z'], 't': [Timestamp('2024-01-02'), None, Timestamp('2024-01-03')],
        'when': days,
    }).set_index('when').tz_localize('Asia/Shanghai')
    frame = df.to_pandas(dtype_backend=backend)
    for name in df.columns:
        exported = df[name].to_pandas(dtype_backend=backend)
        assert type(exported) is pd.Series and exported.name == name
        pd.testing.assert_series_equal(exported, frame[name])
        assert str(exported.index.tz) == 'Asia/Shanghai' and exported.index.name == 'when'


def test_to_pandas_defaults_and_rejects_an_unknown_backend():
    pd = pytest.importorskip('pandas')
    plain = series([1, 2]).rename(None).to_pandas()
    assert plain.name is None and plain.tolist() == [1, 2] and list(plain.index) == [0, 1]
    nullable = series([1, None])
    assert str(nullable.to_pandas().dtype) == 'Int64'
    assert str(nullable.to_pandas(dtype_backend='numpy_nullable').dtype) == 'Int64'
    assert str(nullable.to_pandas(dtype_backend='numpy').dtype) == 'float64'
    assert isinstance(series(['a']).to_pandas(), pd.Series)
    for export in (series([1]).to_pandas, DataFrame({'a': [1]}).to_pandas):
        with pytest.raises(ValueError, match="dtype_backend must be 'numpy_nullable', 'numpy', or 'pyarrow'"):
            export(dtype_backend='arrow')
        assert 'int64[pyarrow]' in str(export(dtype_backend='pyarrow').dtypes)


@pytest.mark.parametrize('dtype', ['(2,)f8', '(2,3)i8', 'f4'])
def test_the_array_protocol_keeps_the_requested_descriptor(dtype):
    # NumPy passes a dtype object: a subarray one must reach the export whole, as the
    # same request does through to_numpy
    frame = DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]})
    series = frame['a']
    want = np.dtype(dtype)
    assert np.array_equal(np.asarray(frame, dtype=want), frame.to_numpy(dtype=dtype))
    assert np.asarray(frame, dtype=want).shape == frame.to_numpy(dtype=dtype).shape
    assert np.array_equal(np.asarray(series, dtype=want), series.to_numpy(dtype=dtype))
    assert np.asarray(series, dtype=want).shape == series.to_numpy(dtype=dtype).shape

"""Pre-release residuals: the DatetimeIndex invariant's own words, NumPy bool arrays read
by value, conversion errors that are the caller's, and mavp's cost over a wide range."""

import time

import numpy as np
import pytest

import volas
from volas import DataFrame


# --- a DatetimeIndex says what it requires -------------------------------------------

def _dates(*days):
    return volas.to_datetime([f'2024-01-{d:02d}' for d in days])


def test_a_plain_frame_names_the_datetime_index_invariant_not_time_frame():
    with pytest.raises(ValueError) as error:
        DataFrame({'a': [1, 2, 3]}, index=_dates(2, 1, 3))
    text = str(error.value)
    assert text == 'a DatetimeIndex must be strictly increasing (monotonic, time-sorted); sort the rows by time first'
    assert 'time_frame' not in text
    with pytest.raises(ValueError) as error:
        DataFrame({'a': [1, 2]}, index=np.array(['2024-01-01', 'NaT'], dtype='datetime64[ns]'))
    text = str(error.value)
    assert text == ('cannot use a datetime column containing volas.NA as an index '
                    '(a missing label has no datetime representation); drop or fill the NA rows first')
    # a frame built for a time frame names the same invariant
    with pytest.raises(ValueError, match='a DatetimeIndex must be strictly increasing'):
        DataFrame({'close': [1.0, 2.0]}, index=_dates(3, 2), time_frame='1d')


# --- NumPy bool arrays are read by value -------------------------------------------------

def _odd_bools():
    """A bool array whose bytes are 0, 1, 2 and 255: NumPy reads the last three as True."""
    bits = np.array([0, 1, 2, 255, 0, 128], dtype=np.uint8).view(bool)
    assert bits.tolist() == [False, True, True, True, False, True]
    return bits


def test_a_bool_array_with_bytes_past_one_is_a_column_of_booleans():
    bits = _odd_bools()
    df = DataFrame({'flag': bits, 'x': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    assert df['flag'].to_list() == bits.tolist()
    assert df['flag'].sum() == 4 and (~df['flag']).to_list() == [True, False, False, False, True, False]
    assert df['flag'].to_numpy().view(np.uint8).tolist() == [0, 1, 1, 1, 0, 1]
    df['again'] = bits[::-1]
    assert df['again'].to_list() == bits[::-1].tolist()


def test_a_bool_array_with_bytes_past_one_selects_and_assigns_as_a_mask():
    bits = _odd_bools()
    df = DataFrame({'x': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    assert df[bits]['x'].to_list() == [2.0, 3.0, 4.0, 6.0]
    assert df['x'][bits].to_list() == [2.0, 3.0, 4.0, 6.0]
    assert df.loc[bits]['x'].to_list() == [2.0, 3.0, 4.0, 6.0]
    assert df.iloc[bits[::-1]]['x'].to_list() == [1.0, 3.0, 4.0, 5.0]
    df[bits] = 0.0
    assert df['x'].to_list() == [1.0, 0.0, 0.0, 0.0, 5.0, 0.0]
    # a strided and an unaligned view of such bytes read the same values
    wide = np.array([[2, 0], [0, 0], [255, 0], [0, 0]], dtype=np.uint8).view(bool)
    assert DataFrame({'f': wide[:, 0]})['f'].to_list() == [True, False, True, False]
    masked = np.ma.MaskedArray(_odd_bools(), mask=[False, False, True, False, False, False])
    assert DataFrame({'f': masked})['f'].to_list() == [False, True, volas.NA, True, False, True]


# --- an error raised while a value converts is the caller's ----------------------------

class Boom(RuntimeError):
    pass


class Floats:
    def __float__(self):
        raise Boom('float')


class Indexes:
    def __index__(self):
        raise Boom('index')


class Iterates:
    def __len__(self):
        return 2

    def __iter__(self):
        raise Boom('iter')

    def __getitem__(self, i):
        raise Boom('getitem')


def _frame():
    return DataFrame({'a': [1.0, 2.0], 'i': [1, 2], 's': ['x', 'y']})


CONVERSIONS = {
    'column of floats': lambda df: df.__setitem__('b', [Floats(), 2.0]),
    'column of ints': lambda df: df.__setitem__('b', [Indexes(), 2]),
    'tuple column': lambda df: df.__setitem__('b', (Floats(), 2.0)),
    'column with None': lambda df: df.__setitem__('b', [None, Floats()]),
    'iterable column': lambda df: df.__setitem__('b', Iterates()),
    'constructor column': lambda df: DataFrame({'a': [Floats(), 1.0]}),
    'constructor iterable': lambda df: DataFrame({'a': Iterates()}),
    'isin values': lambda df: df['a'].isin([Floats()]),
    'appended float': lambda df: df.append({'a': Floats(), 'i': 3, 's': 'z'}),
    'appended int': lambda df: df.append({'a': 1.0, 'i': Indexes(), 's': 'z'}),
    'iat cell': lambda df: df.iat.__setitem__((0, 0), Floats()),
    'at cell': lambda df: df.at.__setitem__((0, 'a'), Floats()),
    'loc cell': lambda df: df.loc.__setitem__((0, 'a'), Floats()),
    'iloc cell': lambda df: df.iloc.__setitem__((0, 0), Floats()),
    'masked rows': lambda df: df.__setitem__(df['a'] > 1, Floats()),
    'replacement': lambda df: df['a'].replace(1.0, Floats()),
    'arithmetic operand': lambda df: df['a'] + Floats(),
    'reflected arithmetic operand': lambda df: Floats() * df['i'],
    'comparison operand': lambda df: df['a'] > Floats(),
    'equality operand': lambda df: df['a'] == Floats(),
    'logical operand': lambda df: (df['a'] > 1) & Indexes(),
    'series fill': lambda df: df['a'].fillna(Floats()),
    'frame fill': lambda df: df.fillna(Floats()),
    'where fill': lambda df: df['a'].where(df['a'] > 1, Floats()),
    'mask fill': lambda df: df['a'].mask(df['a'] > 1, Floats()),
    'frame where fill': lambda df: df.where(df.isna(), Floats()),
    'frame mask fill': lambda df: df.mask(df.notna(), Floats()),
    'frame key': lambda df: df[Iterates()],
    'series key': lambda df: df['a'][Iterates()],
    'loc row key': lambda df: df.loc[Iterates()],
    'iloc row': lambda df: df.iloc[Indexes()],
    'iloc rows': lambda df: df.iloc[[Indexes()]],
    'series iloc': lambda df: df['a'].iloc[Indexes()],
}


@pytest.mark.parametrize('name', CONVERSIONS)
def test_an_error_raised_by_a_value_being_converted_propagates(name):
    df = _frame()
    with pytest.raises(Boom):
        CONVERSIONS[name](df)
    assert df.columns == ['a', 'i', 's'] and df['a'].to_list() == [1.0, 2.0] and len(df) == 2


def _pandas_masked_iterates():
    pd = pytest.importorskip('pandas')

    class _MaskWrap:
        def to_numpy(self):
            return Iterates()

    class _BadSeries:
        dtype = pd.Int64Dtype()
        def isna(self):
            return _MaskWrap()

    class _FakePDF:
        columns = ['a']
        index = pd.RangeIndex(2)
        def __getitem__(self, _):
            return _BadSeries()

    return DataFrame.from_pandas(_FakePDF())


SWEPT = {
    'missing-value check': lambda df, csv: df['a'].where(df['a'] > 1, Floats()),
    'label slice step': lambda df, csv: df.loc[0:1:Indexes()],
    'label zone': lambda df, csv: DataFrame({'a': [1.0]}, index=[Indexes()]),
    'timestamp offset': lambda df, csv: volas.Timestamp(0) + Indexes(),
    'csv missing markers': lambda df, csv: volas.read_csv(csv, na_values=Iterates()),
    'csv index column': lambda df, csv: volas.read_csv(csv, index_col=Indexes()),
    'pandas masked column': lambda df, csv: _pandas_masked_iterates(),
}


@pytest.mark.parametrize('name', SWEPT)
def test_every_other_converter_lets_the_value_s_own_error_through(name, tmp_path):
    csv = tmp_path / 'a.csv'
    csv.write_text('a\n1\n')
    with pytest.raises(Boom):
        SWEPT[name](_frame(), str(csv))


def test_label_entries_match_by_equality_and_never_call_index():
    df = _frame()
    for read in (
        lambda: df.loc[[Indexes()]],
        lambda: df.loc[Indexes()],
        lambda: df.at[Indexes(), 'a'],
        lambda: df['a'].loc[Indexes()],
        lambda: df.drop([Indexes()]),
    ):
        with pytest.raises(KeyError):
            read()
    with pytest.raises(TypeError, match='cannot do slice indexing'):
        df.loc[Indexes():]
    with pytest.raises(TypeError, match='cannot do slice indexing'):
        DataFrame({'a': [1.0]}, index=['x']).loc[Indexes():]
    assert df.columns == ['a', 'i', 's'] and df['a'].to_list() == [1.0, 2.0] and len(df) == 2


def _holes():
    return DataFrame({'a': [1.0, None], 'i': [1, None], 's': ['x', None]})


FILLS = {
    'series fill': lambda df: df['a'].fillna(Floats()),
    'int series fill': lambda df: df['i'].fillna(Indexes()),
    'frame fill': lambda df: df.fillna(Floats()),
    'where fill': lambda df: df['a'].where(df['a'].notna(), Floats()),
    'frame where fill': lambda df: df.where(df.notna(), Floats()),
}


@pytest.mark.parametrize('name', FILLS)
def test_a_fill_raising_while_it_converts_propagates_where_it_fills_a_hole(name):
    df = _holes()
    with pytest.raises(Boom):
        FILLS[name](df)
    assert df['a'].isna().to_list() == [False, True]


IGNORED_FILLS = {
    'series fill': lambda df, v: df['a'].fillna(v),
    'frame fill': lambda df, v: df.fillna(v),
    'where fill': lambda df, v: df['a'].where(df['a'] > 0, v),
    'mask fill': lambda df, v: df['a'].mask(df['a'] > 5, v),
    'frame where fill': lambda df, v: df.where(df.notna(), v),
    'frame mask fill': lambda df, v: df.mask(df.isna(), v),
}

SELECTING_FILLS = {
    'where fill': lambda df, v: df['a'].where(df['a'] > 1, v),
    'mask fill': lambda df, v: df['a'].mask(df['a'] > 1, v),
    'frame where fill': lambda df, v: df.where(df.isna(), v),
    'frame mask fill': lambda df, v: df.mask(df.notna(), v),
}


@pytest.mark.parametrize('name', IGNORED_FILLS)
def test_fill_validation_respects_whether_condition_selects_a_replacement(name):
    df = _frame()
    unused = IGNORED_FILLS[name]
    validate = SELECTING_FILLS.get(name, unused)
    values = 'a' if name.startswith('frame') else slice(None)
    if name in SELECTING_FILLS:
        assert unused(df, object())[values].to_list() == [1.0, 2.0]
        assert unused(df, Floats())[values].to_list() == [1.0, 2.0]
    with pytest.raises(TypeError, match='fill must be'):
        validate(df, object())
    with pytest.raises(Boom):
        validate(df, Floats())
    assert unused(df, 0.0)[values].to_list() == [1.0, 2.0]


def test_where_aligns_a_series_replacement_only_when_selected():
    s = _frame()['a']
    other = DataFrame({'a': [5.0, 6.0]}, index=[7, 8])['a']
    assert s.where(s > 0, other).to_list() == [1.0, 2.0]
    with pytest.raises(ValueError, match='different indexes'):
        s.where(s > 1, other)
    with pytest.raises(ValueError, match='different indexes'):
        s.fillna(other)


def test_frame_fill_errors_exclude_series_while_series_fill_errors_keep_it():
    from volas import Timestamp

    df = DataFrame({'a': [1.0, None]})
    ser = DataFrame({'a': [9.0, 9.0]})['a']

    frame_ops = [
        lambda v: df.fillna(v),
        lambda v: df.where(df.notna(), v),
        lambda v: df.mask(df.isna(), v),
    ]
    for fn in frame_ops:
        with pytest.raises(TypeError) as exc:
            fn(ser)
        assert str(exc.value) == 'fill must be a number, a bool, a string, an instant or volas.NA, not Series'

        with pytest.raises(TypeError) as exc_obj:
            fn(object())
        assert str(exc_obj.value) == 'fill must be a number, a bool, a string, an instant or volas.NA, not object'

        for bad_scalar in ('bad', Timestamp('2024-01-01')):
            with pytest.raises(TypeError) as exc_sc:
                fn(bad_scalar)
            assert str(exc_sc.value) == 'fill must be a number or a matching-dtype scalar'

    series_ops = [
        lambda v: df['a'].fillna(v),
        lambda v: df['a'].where(df['a'].notna(), v),
        lambda v: df['a'].mask(df['a'].isna(), v),
    ]
    for fn in series_ops:
        with pytest.raises(TypeError) as exc_obj:
            fn(object())
        assert str(exc_obj.value) == 'fill must be a number, a bool, a string, an instant, volas.NA or a Series, not object'

        with pytest.raises(TypeError) as exc_sc:
            fn('bad')
        assert str(exc_sc.value) == 'fill must be a number, a matching-dtype scalar, or a Series'


def test_a_reentrant_write_inside_a_conversion_surfaces_as_its_runtime_error():
    df = DataFrame({'a': [1.0, 2.0]})

    class Reenter:
        def __float__(self):
            df.iat[0, 0] = 9.0
            return 1.0

    with pytest.raises(RuntimeError):
        df['b'] = [Reenter(), 2.0]
    assert df.columns == ['a'] and df['a'].to_list() == [1.0, 2.0]


def test_a_value_no_converter_takes_is_still_a_type_error():
    df = _frame()
    with pytest.raises(TypeError, match='column values must be'):
        df['b'] = [object(), 2.0]
    with pytest.raises(TypeError, match='expected a number'):
        df.iat[0, 0] = object()
    with pytest.raises(OverflowError):
        df.iat[0, 1] = 2 ** 70
    with pytest.raises(OverflowError, match='does not fit int64'):
        df['b'] = [2 ** 70, 1]
    with pytest.raises(TypeError, match='column values must be'):
        df['b'] = Floats()   # no sequence, no scalar: nothing of it is converted
    assert df.columns == ['a', 'i', 's']


# --- mavp over a wide period range ----------------------------------------------------

def _mavp_run(matype, hi, n, appends=5):
    """CPU seconds to cache `mavp:1,hi,matype` over `n` rows and append to it, and
    whether the appended frame equals a full computation."""
    rng = np.random.default_rng(1)
    close = 100 + np.cumsum(rng.standard_normal(n + appends))
    periods = rng.integers(1, 61, n + appends).astype(float)
    directive = f'mavp:1,{hi},{matype}@close,p'
    df = DataFrame({'close': close[:n], 'p': periods[:n]})
    began = time.process_time()
    df[directive]
    for i in range(n, n + appends):
        df.append({'close': close[i], 'p': periods[i]})
        df[directive]
    spent = time.process_time() - began
    want = DataFrame({'close': close, 'p': periods}).exec(directive)
    return spent, np.array_equal(df[directive].to_numpy(), want, equal_nan=True)


@pytest.mark.parametrize('matype', [3, 4, 6])
def test_mavp_over_a_wide_range_appends_to_a_full_computation(matype):
    assert _mavp_run(matype, 300, 2500)[1]


def test_mavp_recursive_stages_advance_in_the_time_of_their_kernels():
    """Each period's recursive average advances from its own few words; the series'
    inputs are held once. A T3 over periods 1..900 keeps seeds of up to 5 395 rows: its
    state was built by copying every stage's seed at every row (72 times the EMA's
    time on this case); it now costs a small multiple of the EMA's six-word kernel."""
    ema, exact_ema = _mavp_run(1, 900, 6000)
    t3, exact_t3 = _mavp_run(8, 900, 6000)
    assert exact_ema and exact_t3
    assert t3 < 20 * max(ema, 0.05), f'T3 {t3:.2f} s against EMA {ema:.2f} s of CPU'

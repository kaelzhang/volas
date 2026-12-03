"""Dict inputs are snapshotted once before converting values, so callbacks mutating the
dict never hit PyO3's dict-iterator PanicException and never yield a torn read."""

from __future__ import annotations

import pytest

import volas
from volas import DataFrame


class _MutatingSeq:
    """Sequence whose __len__ runs `mutate` on the caller's dict during conversion."""

    def __init__(self, values, mutate):
        self._values = list(values)
        self._mutate = mutate

    def __len__(self):
        self._mutate()
        return len(self._values)

    def __getitem__(self, index):
        return self._values[index]


class _MutatingFloat:
    """Float-convertible scalar whose __float__ runs `mutate` on the bar dict."""

    def __init__(self, value: float, mutate):
        self._value = value
        self._mutate = mutate

    def __float__(self):
        self._mutate()
        return self._value


def test_dataframe_from_dict_callback_adds_key_uses_snapshot():
    d: dict = {}
    d['a'] = _MutatingSeq([1.0, 2.0], lambda: d.__setitem__('zz', [9.0]))
    d['b'] = [3.0, 4.0]
    df = DataFrame(d)
    assert df.columns == ['a', 'b']
    assert df['a'].to_list() == [1.0, 2.0]
    assert df['b'].to_list() == [3.0, 4.0]
    assert 'zz' in d


def test_dataframe_from_dict_callback_deletes_key_uses_snapshot():
    d: dict = {}
    d['a'] = _MutatingSeq([1.0, 2.0], lambda: d.pop('b', None))
    d['b'] = [3.0, 4.0]
    df = DataFrame(d)
    assert df.columns == ['a', 'b']
    assert df['a'].to_list() == [1.0, 2.0]
    assert df['b'].to_list() == [3.0, 4.0]
    assert 'b' not in d


def test_dataframe_from_dict_callback_swaps_keys_same_size_uses_snapshot():
    d: dict = {}

    def swap():
        if 'a' in d:
            del d['a']
            d['z'] = [9.0, 9.0]

    d['a'] = _MutatingSeq([1.0, 2.0], swap)
    d['b'] = [3.0, 4.0]
    d['c'] = [5.0, 6.0]
    df = DataFrame(d)
    assert df.columns == ['a', 'b', 'c']
    assert df['a'].to_list() == [1.0, 2.0]
    assert df['b'].to_list() == [3.0, 4.0]
    assert df['c'].to_list() == [5.0, 6.0]


def test_dataframe_from_dict_columns_subset_callback_mutates_dict_uses_snapshot():
    d: dict = {}
    d['a'] = _MutatingSeq([1.0, 2.0], lambda: d.pop('b', None))
    d['b'] = [3.0, 4.0]
    d['unused'] = [99.0]
    df = DataFrame(d, columns=['a', 'b'])
    assert df.columns == ['a', 'b']
    assert df['a'].to_list() == [1.0, 2.0]
    assert df['b'].to_list() == [3.0, 4.0]


def test_dataframe_from_dict_columns_key_eq_mutation_uses_snapshot():
    d: dict = {}

    class _MutatingKey(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            if str.__eq__(self, other):
                d['a'] = [2.0]
                d[self] = [20.0]
                return True
            return False

    key = _MutatingKey('b')
    d['a'] = [1.0]
    d[key] = [10.0]
    df = DataFrame(d, columns=['a', 'b'])
    assert df.columns == ['a', 'b']
    assert df.to_numpy().tolist() == [[1.0, 10.0]]


def test_dataframe_from_dict_columns_key_eq_deletes_later_key_uses_snapshot():
    d: dict = {}

    class _DeletingKey(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            if str.__eq__(self, other):
                d.pop('b', None)
                return True
            return False

    d[_DeletingKey('a')] = [1.0]
    d['b'] = [10.0]
    df = DataFrame(d, columns=['a', 'b'])
    assert df.to_numpy().tolist() == [[1.0, 10.0]]


def test_dataframe_from_dict_columns_ignores_unselected_non_string_keys_and_values():
    class _Exploding:
        def __len__(self):
            raise AssertionError('unselected value must not be converted')

    d: dict = {1: _Exploding(), 'unused': _Exploding(), 'a': [1.0, 2.0], 'b': [3.0, 4.0]}
    df = DataFrame(d, columns=['b', 'a'])
    assert df.columns == ['b', 'a']
    assert df['b'].to_list() == [3.0, 4.0]
    assert df['a'].to_list() == [1.0, 2.0]
    with pytest.raises(KeyError, match='missing'):
        DataFrame(d, columns=['a', 'missing'])


def test_dataframe_from_dict_callback_mutates_and_mismatched_length_raises_value_error():
    d: dict = {}
    d['a'] = _MutatingSeq([1.0], lambda: d.__setitem__('zz', [9.0]))
    d['b'] = [3.0, 4.0]
    with pytest.raises(ValueError):
        DataFrame(d)


def test_append_dict_callback_mutates_unknown_column_raises_value_error_and_keeps_frame():
    df = DataFrame({'a': [1.0], 'b': [2.0]})
    row: dict = {}
    row['a'] = _MutatingFloat(3.0, lambda: row.__setitem__(f'new{len(row)}', 1.0))
    row['c'] = _MutatingFloat(4.0, lambda: row.__setitem__(f'new{len(row)}', 1.0))
    with pytest.raises(ValueError):
        df.append(row)
    assert df.columns == ['a', 'b']
    assert len(df) == 1
    assert df['a'].to_list() == [1.0]
    assert df['b'].to_list() == [2.0]


def test_append_dict_callback_swaps_keys_same_size_unknown_column_raises_value_error():
    df = DataFrame({'a': [1.0]})
    row: dict = {}

    def swap():
        if 'c' in row:
            del row['c']
            row['z'] = 9.0

    row['c'] = _MutatingFloat(3.0, swap)
    row['d'] = 4.0
    with pytest.raises(ValueError):
        df.append(row)
    assert df.columns == ['a']
    assert df['a'].to_list() == [1.0]


def test_append_dict_callback_adds_deletes_or_swaps_keys_uses_snapshot():
    df = DataFrame({'a': [1.0], 'b': [2.0]})

    row_add: dict = {}
    row_add['a'] = _MutatingFloat(3.0, lambda: row_add.__setitem__('extra', 9.0))
    row_add['b'] = 4.0
    df.append(row_add)

    row_del: dict = {}
    row_del['a'] = _MutatingFloat(5.0, lambda: row_del.pop('b', None))
    row_del['b'] = 6.0
    df.append(row_del)

    row_swap: dict = {}

    def swap():
        if 'b' in row_swap:
            del row_swap['b']
            row_swap['z'] = 9.0

    row_swap['a'] = _MutatingFloat(7.0, swap)
    row_swap['b'] = 8.0
    df.append(row_swap)

    assert df.columns == ['a', 'b']
    assert df['a'].to_list() == [1.0, 3.0, 5.0, 7.0]
    assert df['b'].to_list() == [2.0, 4.0, 6.0, 8.0]


def test_append_dict_labeled_index_callback_deletes_index_key_uses_snapshot():
    df = DataFrame({'t': [10], 'a': [1.0]}).set_index('t')
    row: dict = {}
    row['t'] = 20
    row['a'] = _MutatingFloat(3.0, lambda: row.pop('t', None))
    df.append(row)
    assert df.index.tolist() == [10, 20]
    assert df['a'].to_list() == [1.0, 3.0]


def test_append_dict_callback_raises_leaves_frame_unchanged():
    df = DataFrame({'a': [1.0], 'b': [2.0]})
    row: dict = {}

    def boom():
        row['extra'] = 9.0
        raise ZeroDivisionError('callback failed')

    row['a'] = _MutatingFloat(3.0, boom)
    row['b'] = 4.0
    with pytest.raises(ZeroDivisionError, match='callback failed'):
        df.append(row)
    assert df.columns == ['a', 'b']
    assert df['a'].to_list() == [1.0]
    assert df['b'].to_list() == [2.0]


def test_append_dict_index_name_same_as_data_column():
    df = DataFrame({'a': [10]}).set_index('a')
    df['a'] = [1.0]
    df.append({'a': 20})
    assert df.index.tolist() == [10, 20]
    assert df['a'].to_list() == [1.0, 20.0]


def test_rename_astype_and_cumulators_read_dict_snapshots():
    df = DataFrame({'open': [1.0, 2.0], 'close': [1.5, 2.5]})
    renamed = df.rename({'open': 'o'})
    assert renamed.columns == ['o', 'close']
    casted = df.astype({'open': 'float32'})
    assert casted.dtypes['open'] == 'float32'
    tf_df = DataFrame(
        {'close': [1.0, 2.0], 'volume': [10.0, 20.0]},
        index=volas.to_datetime(['2026-01-01T00:00:00', '2026-01-01T00:01:00']),
    ).cumulate('5m', cumulators={'volume': 'sum'})
    assert tf_df['volume'].to_list() == [30.0]
    with pytest.raises(TypeError):
        df.rename({1: 'x'})
    with pytest.raises(TypeError):
        df.astype({1: 'float64'})
    with pytest.raises(TypeError):
        DataFrame(
            {'close': [1.0]},
            index=volas.to_datetime(['2026-01-01T00:00:00']),
            time_frame='5m',
            cumulators={1: 'sum'},
        )

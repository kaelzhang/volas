"""An array-like declaring a NumPy byte-string or void dtype is refused by that kind.

A 1-D object that is not a NumPy array but declares a NumPy `dtype` materializes as
its declared kind decides. A byte-string (`S`) or void (`V`) kind holds bytes, which
have no volas dtype: the input is refused with the one bytes refusal before any of its
items is read, whatever its items are, on construction (inferred or with an explicit
`dtype='str'`) and on whole-column assignment, which leaves the frame unchanged.
"""

import numpy as np
import pytest

import volas

MESSAGE = 'NumPy byte-string and void values hold bytes, and bytes have no volas dtype'

DTYPES = [np.dtype((np.bytes_, 1)), np.dtype((np.void, 4))]
ITEMS = {
    'bytes': {'S': [b'a', b'b'], 'V': [b'abcd', b'efgh']},
    'float': {'S': [1.5, 2.5], 'V': [1.5, 2.5]},
}


class _Declared:
    """A readable 1-D sequence declaring a NumPy `dtype`, not a NumPy array."""

    ndim = 1

    def __init__(self, values, dtype):
        self.values, self.dtype = list(values), dtype
        self.shape = (len(self.values),)

    def __len__(self):
        return len(self.values)

    def __iter__(self):
        return iter(self.values)

    def __getitem__(self, i):
        return self.values[i]

    def tolist(self):
        return list(self.values)


class _Unread(_Declared):
    """A declared sequence whose items must never be read: every item accessor
    records the read and raises."""

    def __init__(self, values, dtype):
        super().__init__(values, dtype)
        self.reads = []

    def _read(self, how):
        self.reads.append(how)
        raise AssertionError(f'an item was read through {how}')

    def __iter__(self):
        self._read('__iter__')

    def __getitem__(self, i):
        self._read('__getitem__')

    def tolist(self):
        self._read('tolist')


def _cases():
    return [
        pytest.param(dtype, items, ITEMS[items][dtype.kind], id=f'{dtype.kind}{dtype.itemsize}-{items}')
        for dtype in DTYPES
        for items in ITEMS
    ]


def _construct(source):
    return volas.DataFrame({'a': source})


def _construct_str(source):
    return volas.DataFrame({'a': source}, dtype='str')


def _assign_new(source):
    frame = volas.DataFrame({'a': [1.0, 2.0]})
    try:
        frame['b'] = source
    finally:
        assert list(frame.columns) == ['a']
        assert frame['a'].to_list() == [1.0, 2.0]


def _assign_existing(source):
    frame = volas.DataFrame({'a': [1.0, 2.0], 'c': [3, 4]})
    try:
        frame['a'] = source
    finally:
        assert list(frame.columns) == ['a', 'c']
        assert frame['a'].dtype == 'float64'
        assert frame['a'].to_list() == [1.0, 2.0]
        assert frame['c'].to_list() == [3, 4]


ROUTES = [
    pytest.param(_construct, id='construct'),
    pytest.param(_construct_str, id='construct-dtype-str'),
    pytest.param(_assign_new, id='assign-new-column'),
    pytest.param(_assign_existing, id='assign-existing-column'),
]


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('dtype, items, values', _cases())
def test_a_declared_bytes_dtype_is_refused_whatever_its_items(route, dtype, items, values):
    with pytest.raises(TypeError) as refused:
        route(_Declared(values, dtype))
    assert str(refused.value) == MESSAGE


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('dtype, items, values', _cases())
def test_a_declared_bytes_dtype_is_refused_before_any_item_is_read(route, dtype, items, values):
    source = _Unread(values, dtype)
    with pytest.raises(TypeError) as refused:
        route(source)
    assert str(refused.value) == MESSAGE
    assert source.reads == []

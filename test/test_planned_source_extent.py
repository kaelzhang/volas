"""Every planned column and index input is read at the extent it was admitted at.

``DataFrame(dict)`` and ``DataFrame.from_pandas`` price every input from a plan before
any column is allocated, then build the columns one by one. Python code runs between
the two — another input's ``__len__``, a pandas conversion method — and a NumPy array's
length and dtype, a list's length and a pandas object's backing array can all change in
it. Each source is therefore checked against the rows (and, for a NumPy array read in
place, the element layout) it was admitted at, right before volas allocates from it: a
change is refused with a ``ValueError`` naming the kind of source, never built at a
size nobody admitted. Each probe runs in a child process and prints its outcome.
"""

import pytest

from test.test_frame_budget_bounds_built_bytes import TRIGGER, run_probe

N, GROW = 6, 1000

LATER = r'''
import collections, numpy as np, pandas as pd, pyarrow as pa, volas
n, N = {n}, {big}
{setup}

class Later:
    """An Arrow input of `rows` rows: planning it (its length or its Arrow array,
    whichever is read first) runs `change` after every earlier input was planned and
    before any column is built."""
    def __init__(self, rows):
        self.rows = rows
        self.planned = False
    def plan(self):
        if not self.planned:
            self.planned = True
            change()
    def __len__(self):
        self.plan()
        return self.rows
    def __arrow_c_array__(self, requested_schema=None):
        self.plan()
        return pa.array(list(range(self.rows)), pa.int64()).__arrow_c_array__(requested_schema)

try:
    df = {build}
except (TypeError, ValueError) as refused:
    print(type(refused).__name__ + ": " + str(refused))
else:
    print("built", len(df))
'''


def outcome(setup, build='volas.DataFrame({"a": col}, index=Later(N))'):
    return run_probe(LATER.format(n=N, big=N * GROW, setup=setup, build=build)).strip()


def grown(source):
    return f'ValueError: {source} changed from {N} to {N * GROW} rows after admission'


def retyped(source):
    return f'ValueError: {source} values changed dtype after admission'


# -- NumPy arrays: length and layout are both read in place -------------------------------

def test_a_masked_array_viewed_as_a_narrower_dtype_is_refused():
    # six int64 cells viewed as int8 are 48 cells: the plan charged six
    setup = ('col = np.ma.array(np.arange(n, dtype="int64"))\n'
             'def change(): col.dtype = np.int8')
    assert outcome(setup) == retyped('NumPy masked array')


def test_a_masked_array_viewed_as_text_names_the_numpy_source():
    setup = ('col = np.ma.array(np.arange(n, dtype="int64"), mask=[0, 0, 1, 0, 0, 0])\n'
             'def change(): col.dtype = "<U2"')
    assert outcome(setup, 'volas.DataFrame({"a": col, "b": Later(n)})') == retyped('NumPy masked array')


def test_a_masked_array_changed_while_its_mask_is_read_is_refused_before_reading():
    # the change runs inside NumPy's own `getmaskarray`, after the plan was checked and
    # before the values are admitted for the direct read
    setup = '''
class Tracked(np.ma.MaskedArray):
    armed = False
    @property
    def _mask(self):
        if Tracked.armed:
            Tracked.armed = False
            self.dtype = "<U2"
        return self.__dict__["_mask"]
    @_mask.setter
    def _mask(self, value):
        self.__dict__["_mask"] = value
col = np.ma.array(np.arange(n, dtype="int64"), mask=[0, 0, 1, 0, 0, 0]).view(Tracked)
def change(): Tracked.armed = True'''
    assert outcome(setup, 'volas.DataFrame({"a": col, "b": Later(n)})') == retyped('NumPy masked array')


def test_a_numpy_array_grown_in_place_is_refused():
    setup = 'col = np.arange(n, dtype="int64")\ndef change(): col.resize(N, refcheck=False)'
    assert outcome(setup) == grown('NumPy array')


def test_a_numpy_array_viewed_as_another_dtype_is_refused():
    setup = 'col = np.arange(n, dtype="int64")\ndef change(): col.dtype = np.int8'
    assert outcome(setup) == retyped('NumPy array')


def test_a_numpy_array_reshaped_to_two_dimensions_is_refused():
    setup = 'col = np.arange(n, dtype="int64")\ndef change(): col.shape = (2, 3)'
    assert outcome(setup, 'volas.DataFrame({"a": col, "b": Later(n)})') == \
        'TypeError: column values must be a 1-D array'


def test_an_index_array_grown_while_a_column_is_built_is_refused():
    # the index is planned with the columns and built after them: a column's own
    # conversion grows it in between
    setup = '''
labels = np.arange(n, dtype="int64")
class Values:
    """A six-cell object array-like whose conversion grows the index labels."""
    dtype = np.dtype(object)
    ndim = 1
    def __len__(self):
        return n
    def tolist(self):
        labels.resize(N, refcheck=False)
        return [str(i) for i in range(n)]
def change(): pass'''
    assert outcome(setup, 'volas.DataFrame({"a": Values()}, index=labels)') == grown('NumPy array')


# -- Python sequences and array-likes: their declared length --------------------------------

def test_a_list_grown_in_place_is_refused():
    setup = 'col = list(range(n))\ndef change(): col.extend(range(N - n))'
    assert outcome(setup) == grown('Python list')


def test_a_sequence_grown_in_place_after_it_was_read_is_built_from_the_items_read():
    # a sequence is read once, before any column is built: growing it afterwards (as a
    # column built before it converts) adds no row
    setup = TRIGGER + 'col = collections.UserList(range(n))\ndef change(): col.extend(range(N - n))'
    assert outcome(setup, 'volas.DataFrame({"t": Trigger(), "a": col})') == f'built {N}'


ARRAY_LIKE = '''
class Values:
    """An object array-like: its length and dtype are what it declares."""
    def __init__(self):
        self.cells = [str(i) for i in range(n)]
        self.dtype = np.dtype(object)
        self.ndim = 1
    def __len__(self):
        return len(self.cells)
    def tolist(self):
        return list(self.cells)
col = Values()
'''


def test_an_array_like_grown_in_place_is_refused():
    setup = ARRAY_LIKE + 'def change(): col.cells.extend(["x"] * (N - n))'
    assert outcome(setup) == grown('array-like')


def test_an_array_like_retyped_in_place_is_refused():
    setup = ARRAY_LIKE + 'def change(): col.dtype = np.dtype("U8")'
    assert outcome(setup, 'volas.DataFrame({"a": col, "b": Later(n)})') == retyped('array-like')


# -- pandas: the object's length, then what its conversion hands back ----------------------

# a pandas Index of a NumPy dtype is read like any array-like: by its length and dtype

def test_a_pandas_datetime_index_given_longer_values_is_refused():
    setup = ('col = pd.date_range("2024-01-01", periods=n)\n'
             'def change(): object.__setattr__(col, "_data", '
             'pd.array(np.arange(N).astype(str(col.dtype))))')
    assert outcome(setup) == grown('pandas Index')


def test_a_pandas_object_index_given_longer_values_is_refused():
    setup = ('col = pd.Index([str(i) for i in range(n)], dtype=object)\n'
             'def change(): object.__setattr__(col, "_data", np.array(["x"] * N, dtype=object))')
    assert outcome(setup) == grown('pandas Index')


def test_a_pandas_nullable_list_array_given_longer_values_is_refused():
    setup = ('col = pd.array([1, 2, None, 4, 5, 6], dtype="int64[pyarrow]")\n'
             'def change(): col._pa_array = pa.chunked_array([pa.array(range(N))])')
    assert outcome(setup) == grown('pandas array')


def test_a_pandas_sparse_array_whose_dense_values_outgrow_it_is_refused():
    # its length still reads six; `to_numpy()` hands back 6000 values
    setup = '''
class Sparse(pd.arrays.SparseArray):
    def to_numpy(self, *args, **kwargs):
        if self.grown:
            return np.ones(N, dtype=self.dtype.subtype)
        return super().to_numpy(*args, **kwargs)

col = Sparse([1.0, 0, 0, 2, 0, 3], fill_value=0.0)
col.grown = False
def change(): col.grown = True
'''
    assert outcome(setup) == grown('pandas array')
    mutated = ('col = pd.arrays.SparseArray([1.0, 0, 0, 2, 0, 3])\n'
               'def change(): col._sparse_values = np.ones(N)')
    assert outcome(mutated) == retyped('pandas array')


SERIES = '''
class Longer(pd.Series):
    """A six-row pandas Series whose conversion methods hand back 6000 cells."""
    @property
    def _constructor(self):
        return Longer
    @property
    def _constructor_expanddim(self):
        return LongerFrame
{methods}

class LongerFrame(pd.DataFrame):
    """A pandas frame whose columns are `Longer` Series."""
    @property
    def _constructor(self):
        return LongerFrame
    @property
    def _constructor_sliced(self):
        return Longer

col = Longer({values})
frame = LongerFrame({{"a": col}})
def change(): pass
'''

CONVERSIONS = [
    # a datetime Series is read through `.values`
    ('pd.date_range("2024-01-01", periods=n)',
     '    @property\n'
     '    def values(self):\n'
     '        return np.arange(N).astype("datetime64[ns]")'),
    # an object Series is read through `tolist()`
    ('[str(i) for i in range(n)], dtype=object',
     '    def tolist(self):\n'
     '        return ["x"] * N'),
    # a nullable string Series is read through `isna()` and `tolist()`
    ('pd.array([str(i) for i in range(n)], dtype="string[python]")',
     '    def isna(self):\n'
     '        return np.zeros(N, bool)\n'
     '    def tolist(self):\n'
     '        return ["x"] * N'),
]
CONVERSION_IDS = ['datetime', 'object', 'nullable-string']


@pytest.mark.parametrize('conversion', CONVERSIONS, ids=CONVERSION_IDS)
def test_a_pandas_series_column_whose_conversion_outgrows_it_is_refused(conversion):
    values, methods = conversion
    assert outcome(SERIES.format(values=values, methods=methods)) == grown('pandas Series')


@pytest.mark.parametrize('conversion', CONVERSIONS, ids=CONVERSION_IDS)
def test_a_pandas_frame_column_whose_conversion_outgrows_it_is_refused(conversion):
    values, methods = conversion
    setup = SERIES.format(values=values, methods=methods)
    assert outcome(setup, 'volas.DataFrame.from_pandas(frame)') == grown('pandas Series')


@pytest.mark.parametrize('setup', [
    'col = np.ma.array(np.arange(n, dtype="int64"), mask=[0, 0, 1, 0, 0, 0])',
    'col = np.arange(n, dtype="int64")',
    'col = list(range(n))',
    'col = collections.UserList(range(n))',
    ARRAY_LIKE,
    'col = pd.date_range("2024-01-01", periods=n)',
    'col = pd.Index([str(i) for i in range(n)], dtype=object)',
    'col = pd.array([1, 2, None, 4, 5, 6], dtype="int64[pyarrow]")',
    'col = pd.arrays.SparseArray([1.0, 0, 0, 2, 0, 3])',
    'col = pd.Series(pd.array(["a", None, "c", "d", "e", "f"], dtype="string[python]"))',
], ids=['masked', 'ndarray', 'list', 'sequence', 'array-like', 'datetime-index', 'object-index',
        'arrow-int', 'sparse', 'nullable-string'])
def test_an_unchanged_source_is_still_built(setup):
    assert outcome(setup + '\ndef change(): pass', 'volas.DataFrame({"a": col, "b": Later(n)})') == 'built 6'

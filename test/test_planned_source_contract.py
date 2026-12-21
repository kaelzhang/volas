"""A frame input's plan is a complete contract, and its build verifies it.

Planning an input makes one contract with its build: what the source is called, its
real type (when it is read in place), its rows, the element layout of the values its
route reads (the source's own, or what its conversion — ``to_numpy()``, ``.values``,
``numpy.asarray`` — hands back), the bytes it is priced at, and the bytes the plan
already holds. Before the build allocates anything from the source it checks the
source against the whole contract: any divergence is a ``ValueError`` naming the source.

What a plan holds counts in the frame's budget: a sequence (no list, tuple, array or
pandas object) is read into a list once every input of the frame was priced, each item
decided the moment it is read by the one owner of what a cell is — an object no column
holds refused then, any other held as the exact cell value its column is built from —
and that list, its slots and the cells, is refused before it holds what the frame's
budget cannot.

Each probe runs in a child process under an RSS watchdog (``run_probe``); none
allocates host-sized memory: a probe filler declares host-sized values it never holds
and is refused when its column is built, so a pricing regression fails by that refusal.
"""

from struct import calcsize

import pytest

from test.input_admission_fixtures import UNREADABLE
from test.test_frame_budget_bounds_built_bytes import N, assert_text_changed, outcome, run_probe
from test.test_frame_build_follows_plan import BYTES, COMPLEX, TIMEDELTA
from test.test_string_materialization_admission import _host_memory_bytes

GROWN = 7


def typed(source):
    return f'ValueError: {source} changed type after admission'


def grown(source):
    return f'ValueError: {source} changed from {N} to {GROWN} rows after admission'


def shrunk(source):
    return f'ValueError: {source} changed from {N} to {N - 1} rows after admission'


def converted(source, conversion, returned):
    return f'ValueError: {source} {conversion} returned a {returned}, not the {"Arrow" if conversion == "__arrow_array__()" else "NumPy"} array it was admitted as'


def retyped(source):
    return f'ValueError: {source} values changed dtype after admission'


SUBCLASS = 'class Sub(np.ndarray):\n    pass\n'
OTHER_SERIES = 'class Other(pd.Series):\n    pass\n'

ARRAY_LIKE = '''
class Values:
    """A six-row float64 array-like."""
    def __init__(self):
        self.cells = [float(i) for i in range(n)]
        self.dtype = np.dtype("float64")
        self.ndim = 1
    def __len__(self):
        return len(self.cells)
    def __getitem__(self, i):
        return self.cells[i]
class Another(Values):
    pass
col = Values()
'''

DATETIME_LIKE = '''
class Instants:
    """A six-row datetime64 array-like, read through `.values`."""
    dtype = np.dtype("M8[ns]")
    ndim = 1
    def __init__(self):
        self.values = np.arange(n).astype("M8[D]").astype("M8[ns]")
    def __len__(self):
        return len(self.values)
    def __getitem__(self, i):
        return self.values[i]
col = Instants()
'''

UNSIGNED_LIKE = '''
class Counts:
    """A six-row uint32 array-like, converted by `numpy.asarray`."""
    dtype = np.dtype("u4")
    ndim = 1
    def __init__(self):
        self.cells = np.arange(n, dtype="u4")
    def __len__(self):
        return n
    def __array__(self, dtype=None, copy=None):
        return self.cells
col = Counts()
'''


STAMPS_LIKE = '''
class Stamps:
    """A six-row datetime64 array-like without `.values`, converted by `numpy.asarray`."""
    dtype = np.dtype("M8[ns]")
    ndim = 1
    def __init__(self):
        self.cells = np.arange(n).astype("M8[ns]")
    def __len__(self):
        return n
    def __array__(self, dtype=None, copy=None):
        return self.cells
col = Stamps()
'''

CELLS = '''
class Cells:
    """A six-row sequence (no list or tuple): read once every input was priced."""
    def __init__(self):
        self.cells = list(range(n))
    def __len__(self):
        return len(self.cells)
    def __getitem__(self, i):
        return self.cells[i]
col = Cells()
'''

MASK = 'np.ma.array(col.cells, mask=[1] + [0] * (n - 1))'

# `CELLS` of `str` subclass instances and of instants: held as the exact cells they are
TAGGED_CELLS = 'class Tagged(str):\n    pass\n' + CELLS.replace('list(range(n))', '[Tagged("é" * i) for i in range(n)]')
INSTANT_CELLS = 'import datetime\n' + CELLS.replace('list(range(n))', '[datetime.datetime(2020, 1, i + 1) for i in range(n)]')

ARROW_STAMPS = 'col = pd.Series(pd.array(pd.date_range("2020-01-01", periods=n), dtype=pd.ArrowDtype(pa.timestamp("ns"))))\n'


def swapped(make, other):
    """A pandas object `make` whose backing manager becomes `other`'s once it was planned:
    the same object, of the same type."""
    return f'col = {make}\ndef change(): col._mgr = ({other})._mgr'


# Every planned source kind, every field of its contract, changed between its plan and
# its build: (setup, refusal).
CONTRACT_CHANGES = {
    # a NumPy array read in place
    'numpy-type': (SUBCLASS + 'class Another(Sub):\n    pass\n'
                   'col = np.arange(n, dtype=float).view(Sub)\ndef change(): col.__class__ = Another',
                   typed('NumPy array')),
    'numpy-rows': ('col = np.arange(n, dtype="int64")\ndef change(): col.resize(n + 1, refcheck=False)',
                   grown('NumPy array')),
    'numpy-dtype': ('col = np.arange(n, dtype="int64")\ndef change(): col.dtype = np.int32', retyped('NumPy array')),
    'numpy-text': ('col = np.array(["a"] * n, dtype=object)\ndef change(): col[:] = "bb"',
                   ('NumPy array', 1, 2)),
    # a masked array: its mask is part of its type
    'masked-type': (SUBCLASS + 'col = np.ma.array(np.arange(n, dtype=float))\ndef change(): col.__class__ = Sub',
                    typed('NumPy masked array')),
    'masked-dtype': ('col = np.ma.array(np.arange(n, dtype="int64"))\ndef change(): col.dtype = np.int32',
                     retyped('NumPy masked array')),
    # an array-like read by its declared dtype
    'array-like-type': (ARRAY_LIKE + 'def change(): col.__class__ = Another', typed('array-like')),
    'array-like-rows': (ARRAY_LIKE + 'def change(): col.cells.append(0.0)', grown('array-like')),
    'array-like-dtype': (ARRAY_LIKE + 'def change(): col.dtype = np.dtype("float32")', retyped('array-like')),
    # an array-like's conversion: its `.values`
    'array-like-values-dtype': (DATETIME_LIKE + 'def change(): col.values = np.arange(n).astype("m8[D]")',
                                retyped('array-like')),
    'array-like-values-mask': (DATETIME_LIKE + 'def change(): col.values = np.ma.array(col.values, mask=[1] + [0] * (n - 1))',
                               'ValueError: array-like .values returned a numpy.ma.MaskedArray, not the NumPy array '
                               'it was admitted as'),
    'array-like-values-rows': (DATETIME_LIKE + 'def change(): col.values = np.arange(n + 1).astype("M8[ns]")',
                               grown('array-like')),
    # an array-like's conversion: what `numpy.asarray` makes of it
    'array-like-converted-dtype': (UNSIGNED_LIKE + 'def change(): col.cells = np.arange(n, dtype="u8")',
                                   retyped('array-like')),
    'array-like-converted-mask': (UNSIGNED_LIKE + f'def change(): col.cells = {MASK}',
                                  converted('array-like', 'numpy.asarray()', 'numpy.ma.MaskedArray')),
    'array-like-datetime-converted-mask': (STAMPS_LIKE + f'def change(): col.cells = {MASK}',
                                           converted('array-like', 'numpy.asarray()', 'numpy.ma.MaskedArray')),
    # a sequence read into the list its plan holds: the rows it was priced at
    'sequence-rows-shrunk': (CELLS + 'def change(): col.cells.pop()', shrunk('sequence')),
    'sequence-rows-grown': (CELLS + 'def change(): col.cells.append(0)',
                            f'ValueError: sequence changed from {N} to more than {N} rows after admission'),
    'sequence-str-subclass-rows': (TAGGED_CELLS + 'def change(): col.cells.pop()', shrunk('sequence')),
    'sequence-instants-rows': (INSTANT_CELLS + 'def change(): col.cells.append(col.cells[0])',
                               f'ValueError: sequence changed from {N} to more than {N} rows after admission'),
    # a list, read in place
    'list-rows': ('col = list(range(n))\ndef change(): col.append(0)', grown('Python list')),
    'list-text': ('col = ["a"] * n\ndef change(): col[:] = ["bb"] * n',
                  ('Python list', 1, 2)),
    # a pandas object of a NumPy dtype is an array-like of that dtype
    'pandas-numpy-type': (OTHER_SERIES + 'col = pd.Series(np.arange(n, dtype=float))\ndef change(): col.__class__ = Other',
                          typed('pandas Series')),
    'pandas-numpy-dtype': (swapped('pd.Series(np.arange(n, dtype=float))', 'pd.Series(np.arange(n))'),
                           retyped('pandas Series')),
    'pandas-numpy-rows': (swapped('pd.Series(np.arange(n, dtype=float))', 'pd.Series(np.arange(n + 1, dtype=float))'),
                          grown('pandas Series')),
    # a pandas extension array read by `to_numpy()`
    'pandas-categorical-type': (OTHER_SERIES + 'col = pd.Series(pd.Categorical(["a"] * n))\n'
                                'def change(): col.__class__ = Other', typed('pandas Series')),
    'pandas-categorical-dtype': (swapped('pd.Series(pd.Categorical(["a"] * n))', 'pd.Series(np.arange(n, dtype=float))'),
                                 retyped('pandas Series')),
    'pandas-categorical-rows': (swapped('pd.Series(pd.Categorical(["a"] * n))',
                                        'pd.Series(pd.Categorical(["a"] * (n + 1)))'), grown('pandas Series')),
    'pandas-sparse-dtype': (swapped('pd.Series(pd.arrays.SparseArray(np.zeros(n, bool)))',
                                    'pd.Series(np.arange(n, dtype=np.float64))'), retyped('pandas Series')),
    'pandas-sparse-to-object': (swapped('pd.Series(pd.arrays.SparseArray(np.zeros(n, bool)))',
                                        'pd.Series(["x" * 1000] * n, dtype=object)'), retyped('pandas Series')),
    'pandas-sparse-rows': (swapped('pd.Series(pd.arrays.SparseArray(np.zeros(n, bool)))',
                                   'pd.Series(pd.arrays.SparseArray(np.zeros(n + 1, bool)))'), grown('pandas Series')),
    # a pandas datetime object read by `.values`
    'pandas-datetime-dtype': (swapped('pd.Series(pd.date_range("2020-01-01", periods=n, tz="UTC"))',
                                      'pd.Series(pd.to_timedelta(np.arange(n), "D"))'), retyped('pandas Series')),
    'pandas-datetime-rows': (swapped('pd.Series(pd.date_range("2020-01-01", periods=n, tz="UTC"))',
                                     'pd.Series(pd.date_range("2020-01-01", periods=n + 1, tz="UTC"))'),
                             grown('pandas Series')),
    'pandas-datetime-type': (OTHER_SERIES + 'col = pd.Series(pd.date_range("2020-01-01", periods=n, tz="UTC"))\n'
                             'def change(): col.__class__ = Other', typed('pandas Series')),
    # a pandas Arrow datetime object read by `__arrow_array__()`
    'pandas-arrow-datetime-dtype': (ARROW_STAMPS + 'def change(): col.array._pa_array = pa.chunked_array([pa.array(range(n))])',
                                    retyped('pandas Series')),
    'pandas-arrow-datetime-to-text': (ARROW_STAMPS + 'def change(): col.array._pa_array = pa.chunked_array([pa.array(["x" * 1000] * n)])',
                                      retyped('pandas Series')),
    'pandas-arrow-datetime-type': (ARROW_STAMPS + 'def change(): col.array._pa_array = col.array._pa_array.combine_chunks()',
                                   converted('pandas Series', '__arrow_array__()', 'pyarrow.lib.TimestampArray')),
    'pandas-arrow-datetime-rows': (ARROW_STAMPS + 'def change(): col.array._pa_array = pa.chunked_array([pa.array(range(n + 1), pa.timestamp("ns"))])',
                                   grown('pandas Series')),
    'pandas-arrow-text-bytes': (
        'col = pd.Series(pd.array(["a"] * n, dtype=pd.ArrowDtype(pa.string())))\n'
        'def change(): col.array._pa_array = pa.chunked_array([pa.array(["x" * 1000] * n)])',
        'ValueError: pandas Series Arrow values changed their memory use after admission',
    ),
    # a pandas masked array read as its (values, mask) pair
    'pandas-masked-dtype': (swapped('pd.Series(pd.array([True] * n, dtype="boolean"))',
                                    'pd.Series(pd.array(list(range(n)), dtype="Int64"))'), retyped('pandas Series')),
    'pandas-masked-rows': (swapped('pd.Series(pd.array([True] * n, dtype="boolean"))',
                                   'pd.Series(pd.array([True] * (n + 1), dtype="boolean"))'), grown('pandas Series')),
    # a pandas string array read by `tolist()`
    'pandas-string-dtype': (swapped('pd.Series(["a"] * n, dtype="string[pyarrow]")',
                                    'pd.Series(["a"] * n, dtype="string[python]")'), retyped('pandas Series')),
    'pandas-string-rows': (swapped('pd.Series(["a"] * n, dtype="string[pyarrow]")',
                                   'pd.Series(["a"] * (n + 1), dtype="string[pyarrow]")'), grown('pandas Series')),
}


@pytest.mark.parametrize('change', CONTRACT_CHANGES)
def test_a_contract_field_changed_between_plan_and_build_is_refused(change):
    """The property: for every planned source kind, changing any field of its contract
    between its plan and its build is refused before its column is allocated."""
    setup, refused = CONTRACT_CHANGES[change]
    if isinstance(refused, tuple):
        source, old_width, new_width = refused
        assert_text_changed(setup, source, old_width, new_width)
    else:
        assert outcome(setup) == refused


def test_nullable_pandas_text_is_priced_from_the_build_values():
    setup = 'col = pd.Series(["a"] * n, dtype="string[python]")\ndef change(): col.iloc[:] = "bb"'
    result = outcome(setup, after='print(df["a"].to_list())')
    assert result == "built 6 {'a': 'str'}\n['bb', 'bb', 'bb', 'bb', 'bb', 'bb']"


def test_an_unchanged_source_of_every_kind_is_built():
    # the contract admits every source that kept it
    for change, (setup, _) in CONTRACT_CHANGES.items():
        unchanged = setup.rsplit('def change():', 1)[0] + 'def change(): pass'
        assert outcome(unchanged).startswith('built 6 '), change


# -- conversion results of a data-dependent layout are within the contract --------------------

@pytest.mark.parametrize(('values', 'dtype', 'cells'), [
    ('pd.Categorical([1, None, 2, 3, 4, 5])', 'int64', '[1, <NA>, 2, 3, 4, 5]'),
    ('pd.Categorical(np.array([1, 2, 3, 4, 5, 6], np.int32), categories=np.array([1, 2, 3], np.int32))',
     'int32', '[1, 2, 3, <NA>, <NA>, <NA>]'),
    ('pd.Categorical([True, None, True, False, True, False])', 'bool', '[True, <NA>, True, False, True, False]'),
    ('pd.arrays.SparseArray(np.array([1, 0, 2, 0, 3, 0], np.int8))', 'int64', '[1, 0, 2, 0, 3, 0]'),
    ('pd.arrays.SparseArray(np.array([1, np.nan, 2, 0, 3, 0], np.float32))', 'float32',
     '[1.0, <NA>, 2.0, 0.0, 3.0, 0.0]'),
], ids=['int-categorical-missing', 'int32-categorical-missing', 'bool-categorical-missing', 'sparse-int8',
        'sparse-float32-missing'])
def test_a_to_numpy_layout_its_missing_cells_decide_is_built(values, dtype, cells):
    setup = f'col = pd.Series({values})\ndef change(): pass'
    assert outcome(setup, after='print(df["a"].to_list())') == f"built 6 {{'a': '{dtype}'}}\n{cells}"


# -- a sequence yields the rows it was priced at --------------------------------------------------

SHORT = '''
class Short:
    """A sequence declaring six rows whose iteration yields five."""
    def __len__(self):
        return n
    def __getitem__(self, i):
        return i
    def __iter__(self):
        return iter(range(n - 1))
def change(): pass
'''


@pytest.mark.parametrize('build', ['volas.DataFrame({"a": Short(), "b": list(range(n))})', 'volas.DataFrame({"a": volas.to_datetime(Short())})'],
                         ids=['frame', 'to_datetime'])
def test_a_sequence_yielding_fewer_rows_than_it_declared_is_refused(build):
    # refused when it is read, before any column is built
    assert outcome(SHORT, build) == shrunk('sequence')


# -- the input plan prices the physical buffers of each extension route ---------------------------

PRECISION_ROWS = 1000
PRECISION_EXTRA = 512
PRECISION = r'''
import numpy as np, pandas as pd, pyarrow as pa, volas
host, base_rows, extra = {host}, {rows}, {extra}
{unreadable}
def measure(n):
    col = pd.Series({values})
    def admitted(spare):
        try:
            volas.DataFrame({{"f": Unreadable((host - spare) // 8), "a": col}})
        except MemoryError:
            return False
        except TypeError:
            return True
        raise AssertionError("the filler is never built")
    low, high = 0, 1 << 20
    while high - low > 8:
        mid = (low + high) // 2 // 8 * 8
        low, high = (low, mid) if admitted(mid) else (mid, high)
    assert admitted(high) and not admitted(high - 8)
    return high, col.to_numpy().dtype
base_peak, dtype = measure(base_rows)
grown_peak, _ = measure(base_rows + extra)
print(base_peak, grown_peak, dtype)
'''

ARROW_PRECISION = r'''
import numpy as np, pandas as pd, pyarrow as pa, volas
host, n, k = {host}, {rows}, {extra}
{unreadable}
def measure(col):
    def admitted(spare):
        try:
            volas.DataFrame({{"f": Unreadable((host - spare) // 8), "a": col}})
        except MemoryError:
            return False
        except TypeError:
            return True
        raise AssertionError("the filler is never built")
    low, high = 0, 1 << 20
    while high - low > 8:
        mid = (low + high) // 2 // 8 * 8
        low, high = (low, mid) if admitted(mid) else (mid, high)
    assert admitted(high) and not admitted(high - 8)
    return high
dense = pd.Series(pd.array(np.arange(n, dtype=np.float32), dtype=pd.ArrowDtype(pa.float32())))
grown = pd.Series(pd.array(np.arange(n + k, dtype=np.float32), dtype=pd.ArrowDtype(pa.float32())))
nullable = pd.Series(pd.array(pa.array(np.arange(n, dtype=np.float32), mask=np.arange(n) == 0), dtype=pd.ArrowDtype(pa.float32())))
nullable_grown = pd.Series(pd.array(pa.array(np.arange(n + k, dtype=np.float32), mask=np.arange(n + k) == 0), dtype=pd.ArrowDtype(pa.float32())))
print(measure(dense), measure(grown), measure(nullable), measure(nullable_grown), dense.to_numpy().dtype)
'''

BITMAP = ((PRECISION_ROWS + 63) // 64) * 8
F32 = 4 * PRECISION_ROWS
EXTRA_BITMAP = PRECISION_EXTRA // 8
EXTRA_GATHER = PRECISION_EXTRA * 2 * calcsize('P')  # Option<usize> for each output row
EXTRA_F32 = 4 * PRECISION_EXTRA
EXTRA_I64 = 8 * PRECISION_EXTRA


@pytest.mark.parametrize(('values', 'delta', 'produced'), [
    # Present sparse fills price the dense conversion and the nullable output (owner headers cancel across sizes).
    ('pd.arrays.SparseArray(np.zeros(n, bool))', 2 * PRECISION_EXTRA + EXTRA_BITMAP, 'bool'),
    # A categorical keeps its three native category cells and gathers into a nullable column.
    ('pd.Categorical(np.arange(n, dtype=np.float32) % 3)', EXTRA_GATHER + EXTRA_F32 + EXTRA_BITMAP, 'float32'),
    # A dense Arrow backing shares its input; its fixed descriptor and validity owner headers are
    # internal, so the contract pins payload lower bounds and exact per-row/per-bitmap scaling.
    ('pd.array(np.arange(n, dtype=np.float32), dtype=pd.ArrowDtype(pa.float32()))', None, 'float32'),
    ('pd.arrays.SparseArray(np.zeros(n, np.int8))', 2 * EXTRA_I64 + EXTRA_BITMAP, 'int64'),
    ('pd.Categorical(np.arange(n, dtype=np.int8) % 3)', EXTRA_GATHER + EXTRA_I64 + EXTRA_BITMAP, 'int8'),
    # With a missing fill, the packed sparse values, their i32 indices, and the result
    # are priced alongside the gather positions. Here all zeros are explicitly stored.
    ('pd.arrays.SparseArray(np.zeros(n, np.float32))', EXTRA_GATHER + 3 * EXTRA_F32 + 2 * EXTRA_BITMAP, 'float32'),
], ids=['sparse-bool', 'categorical-float32', 'arrow-float32', 'sparse-int8', 'categorical-int8', 'sparse-float32'])
def test_an_extension_column_is_priced_at_the_widest_layout_pandas_may_produce_for_its_dtype(values, delta, produced):
    if delta is None:
        probe = ARROW_PRECISION.format(
            host=_host_memory_bytes(), rows=PRECISION_ROWS, extra=PRECISION_EXTRA, unreadable=UNREADABLE,
        )
        dense_peak, grown_peak, nullable_peak, nullable_grown_peak, dtype = run_probe(probe).split()
        dense_peak, grown_peak, nullable_peak, nullable_grown_peak = (
            int(dense_peak), int(grown_peak), int(nullable_peak), int(nullable_grown_peak),
        )
        assert dtype == produced
        assert dense_peak >= F32
        assert nullable_peak >= F32 + BITMAP
        assert grown_peak - dense_peak == PRECISION_EXTRA * 4
        assert nullable_grown_peak - nullable_peak == PRECISION_EXTRA * 4 + EXTRA_BITMAP
        assert (nullable_grown_peak - grown_peak) - (nullable_peak - dense_peak) == EXTRA_BITMAP
        return
    probe = PRECISION.format(
        host=_host_memory_bytes(), rows=PRECISION_ROWS, extra=PRECISION_EXTRA,
        values=values, unreadable=UNREADABLE,
    )
    base_peak, grown_peak, dtype = run_probe(probe).split()
    base_peak, grown_peak = int(base_peak), int(grown_peak)
    assert dtype == produced
    assert grown_peak - base_peak == delta


# -- a column assignment uses the same admitted array-like routes --------------------------------

@pytest.mark.parametrize(('values', 'refused'), [
    ('np.arange(n).astype("m8[D]")', retyped('array-like')),
    ('np.ma.array(np.arange(n).astype("M8[ns]"), mask=[1] + [0] * (n - 1))',
     converted('array-like', '.values', 'numpy.ma.MaskedArray')),
], ids=['timedelta', 'masked'])
def test_an_assigned_datetime_array_like_whose_values_are_no_datetime64_array_is_refused(values, refused):
    setup = DATETIME_LIKE + f'col.values = {values}\ndf = volas.DataFrame({{"a": list(range(n))}})\ndef change(): pass'
    assert outcome(setup, 'df.__setitem__("b", col) or df') == refused


@pytest.mark.parametrize('like', [STAMPS_LIKE, UNSIGNED_LIKE], ids=['datetime', 'unsigned'])
def test_an_assigned_array_like_whose_array_is_masked_is_refused(like):
    # NumPy's `asarray` would drop the mask: refused as a masked `.values` is
    setup = like + f'col.cells = {MASK}\ndf = volas.DataFrame({{"a": list(range(n))}})\ndef change(): pass'
    refused = converted('array-like', 'numpy.asarray()', 'numpy.ma.MaskedArray')
    assert outcome(setup, 'df.__setitem__("b", col) or df') == refused


def test_an_assigned_datetime_array_like_is_built():
    setup = DATETIME_LIKE + 'df = volas.DataFrame({"a": list(range(n))})\ndef change(): pass'
    assert outcome(setup, 'df.__setitem__("b", col) or df') == "built 6 {'a': 'int64', 'b': 'datetime64[ns]'}"


# -- what a plan holds counts in the frame's budget ----------------------------------------------

HELD = r'''
import decimal, tracemalloc, numpy as np, volas
host, rows, spare = {host}, {rows}, {spare}
made = {made!r}
{unreadable}
{setup}
class Seq:
    """A sequence of `rows` rows: `True`, or with `made` an object its iteration makes
    for each item; `Seq.read` counts the items read."""
    read = 0
    def __len__(self):
        return rows
    def __getitem__(self, i):
        if i >= rows:
            raise IndexError(i)
        Seq.read += 1
        return eval(made) if made else True
class Gen(Seq):
    """`Seq` whose iteration keeps the item it made in a local until it makes the next."""
    def __iter__(self):
        for i in range(rows):
            Seq.read += 1
            item = eval(made) if made else True
            yield item
filler = Unreadable((host - spare) // 8)
tracemalloc.start()
try:
    {build}
except (MemoryError, ValueError, TypeError) as refused:
    print(type(refused).__name__ + ":", str(refused)[:60])
else:
    print("built")
print("read", Seq.read)
print("peak", tracemalloc.get_traced_memory()[1])
'''


def held(build, rows, spare, made='', setup=''):
    """What building `build` beside a filler leaving the frame `spare` bytes does: its
    refusal (or `built`), the items its sequences read, and the Python heap's peak."""
    probe = HELD.format(host=_host_memory_bytes(), rows=rows, spare=spare, made=made, build=build,
                        unreadable=UNREADABLE, setup=setup)
    refused, read, peak = run_probe(probe).strip().splitlines()
    return refused, int(read.split()[1]), int(peak.split()[1])


MIB = 1 << 20

# A refusal as `held` prints it: what refusing a cell no column holds says, and what the
# filler says once its column is built (the frame was admitted).
COLUMN_VALUES = 'TypeError: ' + 'column values must be a 1-D numeric array, a list of numbers, or a list of strings'[:60]
DECIMAL = 'UnsupportedDTypeError: ' + 'Decimal has no exact volas dtype (no object dtype); convert explicitly'[:60]


@pytest.mark.parametrize('build', [
    'volas.DataFrame({**{f"s{k}": Seq() for k in range(20)}, "f": filler})',
    'volas.DataFrame({"f": filler, **{f"s{k}": Seq() for k in range(20)}})',
    'volas.DataFrame({"f": filler}, index=Seq())',
], ids=['columns-then-filler', 'filler-then-columns', 'index'])
def test_sequences_the_frame_cannot_hold_are_refused_before_they_are_read(build):
    # twenty two-million-row sequences would hold 320 MiB of list slots with the
    # frame leaving 1000 bytes: refused before the first is read
    refused, read, peak = held(build, rows=2_000_000, spare=1000)
    assert refused.startswith('MemoryError: cannot reserve '), refused
    assert read == 0
    assert peak < MIB, peak


@pytest.mark.parametrize('seq', ['Seq', 'Gen'], ids=['getitem', 'generator-local'])
def test_the_objects_a_sequence_makes_are_held_to_the_frame_budget(seq):
    # a million floats the iteration makes (24 bytes each) beside a million list slots:
    # the frame leaves room for half the floats, refused once they are made — whatever
    # else (a generator's local) still refers to each
    rows = 1_000_000
    refused, read, peak = held(f'volas.DataFrame({{"f": filler, "s": {seq}()}})', rows=rows,
                               spare=rows + 8 * rows + 12 * rows, made='float(i)')
    assert refused.startswith('MemoryError: cannot reserve '), refused
    assert read < rows
    assert peak < 24 * MIB, peak


@pytest.mark.parametrize('made', ['float(i)', '"é" + str(i)', '"中" + str(i)', '"😀" + str(i)', '10 ** 15 + i'],
                         ids=['float', 'latin', 'two-byte', 'four-byte', 'int'])
def test_sequences_the_frame_holds_are_built(made):
    refused, _, _ = held('volas.DataFrame({f"s{k}": Seq() for k in range(3)})', rows=1000, spare=0, made=made)
    assert refused == 'built'


# Objects each referring to ten kilobytes only they hold.
REFERRING = '''
class Tagged(str):
    pass
def tagged(i):
    cell = Tagged("s" + str(i))
    cell.payload = "x" * 10_000 + str(i)
    return cell
class Box:
    def __init__(self, i):
        self.payload = "x" * 10_000 + str(i)
'''
PAYLOAD = '"x" * 10_000 + str(i)'
SEQUENCES = pytest.mark.parametrize('seq', ['Seq', 'Gen'], ids=['getitem', 'generator-local'])


@SEQUENCES
@pytest.mark.parametrize(('made', 'refusal'), [
    (f'({PAYLOAD},)', COLUMN_VALUES), (f'[{PAYLOAD}]', COLUMN_VALUES), ('Box(i)', COLUMN_VALUES),
    ('decimal.Decimal("9" * 10_000 + str(i))', DECIMAL),
], ids=['tuple', 'list', 'object', 'decimal'])
def test_an_item_no_column_holds_is_refused_when_it_is_read(seq, made, refusal):
    # ten thousand such items would hold 100 MiB with the frame leaving 2 MiB: the first
    # is refused as its column's build refuses it, never held
    refused, read, peak = held(f'volas.DataFrame({{"f": filler, "s": {seq}()}})', rows=10_000,
                               spare=2 * MIB, made=made, setup=REFERRING)
    assert (refused, read) == (refusal, 1)
    assert peak < 2 * MIB, peak


@SEQUENCES
def test_a_str_subclass_item_is_held_as_the_exact_str_its_column_reads(seq):
    # its attributes (ten kilobytes an item) are never held: the frame leaving 2 MiB is
    # admitted holding the ten thousand short strings, and its filler refused when built
    refused, read, peak = held(f'volas.DataFrame({{"f": filler, "s": {seq}()}})', rows=10_000,
                               spare=2 * MIB, made='tagged(i)', setup=REFERRING)
    assert (refused, read) == (COLUMN_VALUES, 10_000)
    assert peak < 2 * MIB, peak


# -- a sequence's cells build the column they build as a list --------------------------------

SEQUENCE_OF = '''
import datetime, decimal, enum, fractions
class Tagged(str):
    pass
class Level(enum.IntEnum):
    HIGH = 3
class Real(float):
    pass
class Cells:
    """A sequence (no list or tuple) of `cells`."""
    def __init__(self, cells):
        self.cells = cells
    def __len__(self):
        return len(self.cells)
    def __getitem__(self, i):
        return self.cells[i]
cells = {cells}
col = {col}
def frame():
    try:
        return volas.DataFrame({{"a": col}}, index=Later(n))
    except OverflowError as refused:
        raise ValueError("OverflowError: " + str(refused)) from None
def change(): pass
'''

CELL_KINDS = {
    'ints': 'list(range(n))',
    'bools': '[True, False] * 3',
    'str-and-none': '["a", None] * 3',
    'str-subclass': '[Tagged("é" * i) for i in range(n)]',
    'numpy-str': '[np.str_("a" * i) for i in range(n)]',
    'numpy-numbers': '[np.float32(1.5), np.int64(2), np.float16(3), np.uint8(4), np.int32(5), np.float64(6.5)]',
    'numpy-ints': '[np.int64(i) for i in range(n)]',
    'numpy-bools': '[np.bool_(i % 2) for i in range(n)]',
    'int-subclass': '[Level.HIGH] * n',
    'float-subclass': '[Real(i / 2) for i in range(n)]',
    'fraction': '[fractions.Fraction(i, 2) for i in range(n)]',
    'zero-d-arrays': '[np.array(i) for i in range(n)]',
    'zero-d-object-arrays': '[np.array(i / 2, dtype=object) for i in range(n)]',
    'masked': '[np.ma.masked, 1.0, 2.0, 3.0, 4.0, 5.0]',
    'missing': '[None, pd.NA, volas.NA, float("nan"), 1.0, 2.0]',
    'instants': '[datetime.datetime(2020, 1, i + 1) for i in range(n)]',
    'aware-instants': '[pd.Timestamp("2020-01-01", tz="Asia/Tokyo")] * n',
    'dates': '[datetime.date(2020, 1, i + 1) for i in range(n)]',
    'mixed-instants': ('[datetime.datetime(2020, 1, 1), pd.Timestamp(1), np.datetime64(1, "s"), pd.NaT, '
                       'np.datetime64("NaT"), None]'),
    'volas-instants': '[volas.Timestamp("2020-01-01", tz="UTC")] * n',
    'numpy-instant-and-floats': '[np.datetime64(1, "ns"), 1.5, 2.5, 3.5, 4.5, 5.5]',
    'instant-and-text': '[datetime.datetime(2020, 1, 1), "a", "b", "c", "d", "e"]',
    'nat-and-floats': '[pd.NaT, 1.0, 2.0, 3.0, 4.0, 5.0]',
    'wide-int': '[2 ** 70] + [1] * (n - 1)',
    'wide-numpy-uint': '[np.uint64(2 ** 63)] * n',
    'bytes': '[b"a"] * n',
    'decimal': '[decimal.Decimal(1)] * n',
    'complex': '[1j] * n',
    'nested': '[[1.0]] * n',
}


@pytest.mark.parametrize('cells', CELL_KINDS)
def test_a_sequence_builds_the_column_its_cells_build_as_a_list(cells):
    """Each item of a sequence is decided a cell when it is read and held as the exact
    value its column reads: the column — or the refusal — is the one its cells make as a
    list (read in place)."""
    after = 'if "df" in globals(): print(df["a"].to_list())'
    as_read = outcome(SEQUENCE_OF.format(cells=CELL_KINDS[cells], col='Cells(cells)'), 'frame()', after)
    assert as_read == outcome(SEQUENCE_OF.format(cells=CELL_KINDS[cells], col='cells'), 'frame()', after)


# -- an Interval column is refused from its dtype -------------------------------------------------

INTERVALS = '''
cells = pd.arrays.IntervalArray.from_breaks(np.arange(n + 1, dtype="{subtype}"))
col = pd.Series(cells)
pdf = pd.DataFrame({{"a": col}})
def converted(*args, **kwargs):
    raise AssertionError("an Interval column was converted")
pd.arrays.IntervalArray.to_numpy = pd.arrays.IntervalArray.__array__ = converted
def change(): pass
'''


@pytest.mark.parametrize('subtype', ['int64', 'uint64', 'float64'])
@pytest.mark.parametrize('build', ['volas.DataFrame({"a": col})', 'volas.DataFrame({"a": cells})',
                                   'volas.DataFrame.from_pandas(pdf)'], ids=['series', 'array', 'from-pandas'])
def test_an_interval_column_is_refused_from_its_dtype_before_any_conversion(subtype, build):
    assert outcome(INTERVALS.format(subtype=subtype), build) == (
        'TypeError: column values must be a 1-D numeric array, a list of numbers, or a list of strings')


# -- a frame's dtype= cast is admitted with the frame, before its first column is built ---------

@pytest.mark.parametrize(('dtype', 'share'), [('str', 40), ('int64', 16)])
def test_a_frame_its_cast_cannot_hold_is_refused_before_its_first_column_is_built(dtype, share):
    # Both casts must fit beside the input. An f64 -> i64 cast reads the f64
    # buffer in place, so the two resident buffers alone need 16 bytes per row.
    setup = f'host = {_host_memory_bytes()}\n' + UNREADABLE + 'def change(): pass'
    refused = outcome(setup, f'volas.DataFrame({{"f": Unreadable(host // {share} + 1)}}, dtype="{dtype}")')
    assert refused.startswith('MemoryError: cannot reserve '), refused


def test_a_frame_its_cast_holds_is_built():
    assert outcome('def change(): pass', 'volas.DataFrame({"a": [0.1] * n, "b": list(range(n))}, dtype="str")') == (
        "built 6 {'a': 'str', 'b': 'str'}")


# -- a cell of an element kind volas has no dtype for: its array's refusal -------------------
# (a NumPy byte string is a `bytes`, refused as bytes are)

@pytest.mark.parametrize(('cells', 'refused'), [
    ('[np.zeros(1, np.dtype((np.void, 2)))[0]] * n', BYTES),
    ('[np.complex128(1)] * n', COMPLEX), ('[1j] * n', COMPLEX),
    ('[np.timedelta64(1, "s")] * n', TIMEDELTA), ('[pd.Timedelta(1)] * n', TIMEDELTA),
], ids=['void', 'numpy-complex', 'complex', 'numpy-timedelta', 'timedelta'])
def test_a_cell_of_an_unsupported_kind_is_refused_as_its_array_is(cells, refused):
    assert outcome(f'col = {cells}\ndef change(): pass') == refused


@pytest.mark.parametrize('call', ['s.fillna(v)', 'df.fillna(v)', 's.replace(1.0, v)', 'df.replace(1.0, v)'])
def test_a_void_scalar_is_refused_as_its_array_is(call):
    setup = ('v = np.zeros(1, np.dtype((np.void, 2)))[0]\ndf = volas.DataFrame({"a": [1.0, None, 3.0, 4.0, 5.0, 6.0]})\n'
             's = df["a"]\ndef change(): pass')
    assert outcome(setup, call) == BYTES


# -- unpickling prices strings without a UTF-8 copy of them ---------------------------------------

PICKLED = r'''
import sys, numpy as np, volas, volas_rs
def fresh(char, i):
    """A long non-ASCII string, made here: no UTF-8 copy of it is cached yet."""
    return "".join([char * 300, str(i)])
df = volas.DataFrame({"a": ["x", "y"], "b": [1.0, 2.0]}, index=["p", "q"])
st = dict(df.__reduce__()[1][0])
st["names"] = [fresh("é", 0), fresh("é", 1)]
st["index"] = dict(st["index"], name=fresh("中", 2), labels=[fresh("ä", 3), fresh("ä", 4)])
st["columns"] = [("str", [fresh("ü", 5), fresh("😀", 6)], None), ("no such dtype", np.zeros(2), None)]
strings = [*st["names"], st["index"]["name"], *st["index"]["labels"], *st["columns"][0][1]]
sizes = [sys.getsizeof(s) for s in strings]
try:
    volas_rs._unpickle(st)
except ValueError as refused:
    print("ValueError:", refused)
print("copied", [sys.getsizeof(s) - size for s, size in zip(strings, sizes)])
'''


def test_unpickling_prices_strings_without_a_utf8_copy_of_them():
    refused, copied = run_probe(PICKLED).strip().splitlines()
    assert refused.startswith('ValueError: '), refused
    assert copied == 'copied [0, 0, 0, 0, 0, 0, 0]'


def test_an_assigned_unsigned_array_like_is_built():
    setup = UNSIGNED_LIKE + 'df = volas.DataFrame({"a": list(range(n))})\ndef change(): pass'
    assert outcome(setup, 'df.__setitem__("b", col) or df') == "built 6 {'a': 'int64', 'b': 'int64'}"


def test_an_index_given_to_a_built_frame_is_built_within_its_budget():
    # a frame's `index=` is planned and built by the frame's budget, its build refusal
    # propagated: an array-like declaring int64 (a dtype that labels rows, so no dtype
    # refusal comes first) that holds no values
    setup = ('class Unreadable:\n    dtype = np.dtype("int64")\n    ndim = 1\n    def __len__(self):\n        return n\n'
             'df = volas.DataFrame({"a": list(range(n))})\ndef change(): pass')
    assert outcome(setup, 'volas.DataFrame(df, index=Unreadable())') == (
        'TypeError: column values must be a 1-D numeric array, a list of numbers, or a list of strings')

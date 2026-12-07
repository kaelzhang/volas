"""A frame input's plan is a complete contract, and its build verifies it.

Planning an input makes one contract with its build: what the source is called, its
real type (when it is read in place), its rows, the element layout of the values its
route reads (the source's own, or what its conversion — ``to_numpy()``, ``.values``,
``numpy.asarray`` — hands back), the bytes it is priced at, and the bytes the plan
already holds. Before the build allocates anything from the source it checks the
source against the whole contract: any divergence is a ``ValueError`` naming the source.

What a plan holds counts in the frame's budget: a sequence (no list, tuple, array or
pandas object) is read into a list once every input of the frame was priced, and that
list — its slots and the objects the iteration made — is refused before it holds what
the frame's budget cannot.

Each probe runs in a child process; none allocates host-sized memory.
"""

import subprocess
import sys

import pytest

from test.test_frame_budget_bounds_built_bytes import N, ROOT, outcome
from test.test_frame_build_follows_plan import BYTES, COMPLEX, TIMEDELTA
from test.test_string_materialization_admission import _host_memory_bytes

GROWN = 7


def typed(source):
    return f'ValueError: {source} changed type after admission'


def grown(source):
    return f'ValueError: {source} changed from {N} to {GROWN} rows after admission'


def retyped(source):
    return f'ValueError: {source} values changed dtype after admission'


def rewritten(source, planned, built):
    return f'ValueError: {source} values changed from {planned} to {built} bytes after admission'


def text_bytes(cell_bytes, rows=N):
    return (rows + 1) * 8 + rows * cell_bytes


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
                   rewritten('NumPy array', text_bytes(1), text_bytes(2))),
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
    # a list, read in place
    'list-rows': ('col = list(range(n))\ndef change(): col.append(0)', grown('Python list')),
    'list-text': ('col = ["a"] * n\ndef change(): col[:] = ["bb"] * n',
                  rewritten('Python list', text_bytes(1), text_bytes(2))),
    # a pandas object of a NumPy dtype is an array-like of that dtype
    'pandas-numpy-type': (OTHER_SERIES + 'col = pd.Series(np.arange(n, dtype=float))\ndef change(): col.__class__ = Other',
                          typed('array-like')),
    'pandas-numpy-dtype': (swapped('pd.Series(np.arange(n, dtype=float))', 'pd.Series(np.arange(n))'),
                           retyped('array-like')),
    'pandas-numpy-rows': (swapped('pd.Series(np.arange(n, dtype=float))', 'pd.Series(np.arange(n + 1, dtype=float))'),
                          grown('array-like')),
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
    'pandas-string-text': ('col = pd.Series(["a"] * n, dtype="string[python]")\ndef change(): col.iloc[:] = "bb"',
                           rewritten('pandas Series', text_bytes(1), text_bytes(2))),
}


@pytest.mark.parametrize('change', CONTRACT_CHANGES)
def test_a_contract_field_changed_between_plan_and_build_is_refused(change):
    """The property: for every planned source kind, changing any field of its contract
    between its plan and its build is refused before its column is allocated."""
    setup, refused = CONTRACT_CHANGES[change]
    assert outcome(setup) == refused


def test_an_unchanged_source_of_every_kind_is_built():
    # the contract admits every source that kept it
    for change, (setup, _) in CONTRACT_CHANGES.items():
        unchanged = setup.rsplit('def change():', 1)[0] + 'def change(): pass'
        assert outcome(unchanged).startswith('built 6 '), change


# -- conversion results of a data-dependent layout are within the contract --------------------

@pytest.mark.parametrize(('values', 'dtype'), [
    ('pd.Categorical([1, None, 2, 3, 4, 5])', 'float64'),
    ('pd.Categorical(np.array([1, 2, 3, 4, 5, 6], np.int32), categories=np.array([1, 2, 3], np.int32))', 'float64'),
    ('pd.Categorical([True, None, True, False, True, False])', 'bool'),
    ('pd.arrays.SparseArray(np.array([1, 0, 2, 0, 3, 0], np.int8))', 'int64'),
    ('pd.arrays.SparseArray(np.array([1, np.nan, 2, 0, 3, 0], np.float32))', 'float64'),
], ids=['int-categorical-missing', 'int32-categorical-missing', 'bool-categorical-missing', 'sparse-int8',
        'sparse-float32-missing'])
def test_a_to_numpy_layout_its_missing_cells_decide_is_built(values, dtype):
    setup = f'col = pd.Series({values})\ndef change(): pass'
    assert outcome(setup) == f"built 6 {{'a': '{dtype}'}}"


# -- an unplanned datetime array-like's values ---------------------------------------------------

@pytest.mark.parametrize(('values', 'returned'), [
    ('np.arange(n).astype("m8[D]")', 'a numpy.ndarray of dtype timedelta64[D]'),
    ('np.ma.array(np.arange(n).astype("M8[ns]"), mask=[1] + [0] * (n - 1))',
     'a numpy.ma.MaskedArray of dtype datetime64[ns]'),
], ids=['timedelta', 'masked'])
def test_an_assigned_datetime_array_like_whose_values_are_no_datetime64_array_is_refused(values, returned):
    setup = DATETIME_LIKE + f'col.values = {values}\ndf = volas.DataFrame({{"a": list(range(n))}})\ndef change(): pass'
    assert outcome(setup, 'df.__setitem__("b", col) or df') == (
        f"ValueError: a datetime64 array-like's .values returned {returned}, not a datetime64 NumPy array")


def test_an_assigned_datetime_array_like_is_built():
    setup = DATETIME_LIKE + 'df = volas.DataFrame({"a": list(range(n))})\ndef change(): pass'
    assert outcome(setup, 'df.__setitem__("b", col) or df') == "built 6 {'a': 'int64', 'b': 'datetime64[ns]'}"


# -- what a plan holds counts in the frame's budget ----------------------------------------------

HELD = r'''
import tracemalloc, numpy as np, volas
host, rows, spare = {host}, {rows}, {spare}
made = {made!r}
class Seq:
    """A sequence of `rows` rows: `True`, or with `made` an object its iteration makes
    for each item."""
    def __len__(self):
        return rows
    def __getitem__(self, i):
        if i >= rows:
            raise IndexError(i)
        return eval(made) if made else True
filler = np.broadcast_to(np.float64(0), ((host - spare) // 8,))
tracemalloc.start()
try:
    {build}
except (MemoryError, ValueError) as refused:
    print(type(refused).__name__ + ":", str(refused)[:60])
else:
    print("built")
print("peak", tracemalloc.get_traced_memory()[1])
'''


def held(build, rows, spare, made=''):
    probe = HELD.format(host=_host_memory_bytes(), rows=rows, spare=spare, made=made, build=build)
    done = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert done.returncode == 0, (done.returncode, done.stderr[-800:])
    refused, peak = done.stdout.strip().splitlines()
    return refused, int(peak.split()[1])


MIB = 1 << 20


@pytest.mark.parametrize('build', [
    'volas.DataFrame({**{f"s{k}": Seq() for k in range(20)}, "f": filler})',
    'volas.DataFrame({"f": filler, **{f"s{k}": Seq() for k in range(20)}})',
    'volas.DataFrame({"f": filler}, index=Seq())',
], ids=['columns-then-filler', 'filler-then-columns', 'index'])
def test_sequences_the_frame_cannot_hold_are_refused_before_they_are_read(build):
    # twenty two-million-row sequences would hold 320 MiB of list slots with the
    # frame leaving 1000 bytes: refused before the first is read
    refused, peak = held(build, rows=2_000_000, spare=1000)
    assert refused.startswith('MemoryError: cannot reserve '), refused
    assert peak < MIB, peak


def test_the_objects_a_sequence_makes_are_held_to_the_frame_budget():
    # a million floats the iteration makes (24 bytes each) beside a million list slots:
    # the frame leaves room for half the floats, refused once they are made
    rows = 1_000_000
    refused, peak = held('volas.DataFrame({"f": filler, "s": Seq()})', rows=rows, spare=rows + 8 * rows + 12 * rows,
                         made='float(i)')
    assert refused.startswith('MemoryError: cannot reserve '), refused
    assert peak < 24 * MIB, peak


@pytest.mark.parametrize('made', ['float(i)', '"é" + str(i)', '"中" + str(i)', '"😀" + str(i)', '10 ** 15 + i'],
                         ids=['float', 'latin', 'two-byte', 'four-byte', 'int'])
def test_sequences_the_frame_holds_are_built(made):
    refused, _ = held('volas.DataFrame({f"s{k}": Seq() for k in range(3)})', rows=1000, spare=0, made=made)
    assert refused == 'built'


# -- a cell of an element kind volas has no dtype for: its array's refusal -------------------
# (a NumPy byte string is a `bytes`, refused as bytes are)

@pytest.mark.parametrize(('cells', 'refused'), [
    ('[np.zeros(1, np.dtype((np.void, 2)))[0]] * n', BYTES),
    ('[np.complex128(1)] * n', COMPLEX), ('[1j] * n', COMPLEX),
    ('[np.timedelta64(1, "s")] * n', TIMEDELTA), ('[pd.Timedelta(1)] * n', TIMEDELTA),
], ids=['void', 'numpy-complex', 'complex', 'numpy-timedelta', 'timedelta'])
def test_a_cell_of_an_unsupported_kind_is_refused_as_its_array_is(cells, refused):
    assert outcome(f'col = {cells}\ndef change(): pass') == refused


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
    done = subprocess.run([sys.executable, '-c', PICKLED], capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert done.returncode == 0, (done.returncode, done.stderr[-800:])
    refused, copied = done.stdout.strip().splitlines()
    assert refused.startswith('ValueError: '), refused
    assert copied == 'copied [0, 0, 0, 0, 0, 0, 0]'


def test_an_assigned_unsigned_array_like_is_built():
    setup = UNSIGNED_LIKE + 'df = volas.DataFrame({"a": list(range(n))})\ndef change(): pass'
    assert outcome(setup, 'df.__setitem__("b", col) or df') == "built 6 {'a': 'int64', 'b': 'int64'}"

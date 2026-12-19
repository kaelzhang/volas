"""Frame inputs are admitted by what they declare, classified once and built once.

What every input declares — a NumPy dtype, a pandas dtype, an array-like's declared
dtype — refuses it before any value of any input is read. A list, a tuple or a sequence
has its cells classified once: the exact column they build is priced (its values, its
validity, its text) and built, each cell read by its own protocol once. A value its
column's declared dtype does not hold is refused naming that dtype and the column. The
one owner of a NumPy kind's meaning decides every dtype and refusal.
"""

from pathlib import Path

import pytest

from test.input_admission_fixtures import FILLER_READ, UNREADABLE
from test.test_frame_budget_bounds_built_bytes import BUDGET, SPARE, run_probe
from test.test_string_materialization_admission import _host_memory_bytes

ROOT = Path(__file__).resolve().parents[1]


def probe(body):
    """The lines a child process running `body` (after volas, NumPy and the fillers are
    imported) prints."""
    script = 'import collections, sys, tracemalloc, numpy as np, volas\n' + UNREADABLE + body
    return run_probe(script).strip().splitlines()


# -- the declared dtypes refuse before any sibling is read ------------------------------------

COUNTING = '''
reads = 0
class Counting(collections.abc.Sequence):
    """A sequence of `rows` integers counting every item read."""
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return self.rows
    def __getitem__(self, i):
        global reads
        if not 0 <= i < self.rows:
            raise IndexError(i)
        reads += 1
        return i
class CountingDeque(collections.deque):
    def __iter__(self):
        global reads
        for item in super().__iter__():
            reads += 1
            yield item
'''


@pytest.mark.parametrize('sibling', ['Counting(3)', 'CountingDeque(range(3))', 'Counting(10 ** 15)'],
                         ids=['sequence', 'deque', 'oversize'])
@pytest.mark.parametrize(('build', 'refused'), [
    ('volas.DataFrame({{"a": {sibling}}}, index=np.array([1.5, 2.5]))',
     'DTypeError: cannot use a float64 column as an index (only datetime / integer / string)'),
    ('volas.DataFrame({{"a": {sibling}}}, index=np.array([True, False]))',
     'DTypeError: cannot use a bool column as an index (only datetime / integer / string)'),
    ('volas.DataFrame({{"a": {sibling}, "t": np.array(["x", "y"])}}, dtype="bool")',
     'DTypeError: cannot cast a str column to bool'),
], ids=['float-index', 'bool-index', 'text-to-bool'])
def test_dtype_refusal_precedes_sibling_reads(sibling, build, refused):
    lines = probe(COUNTING + f'''
try:
    {build.format(sibling=sibling)}
except Exception as error:
    print(type(error).__name__ + ": " + str(error))
print("reads", reads)
''')
    assert lines == [refused, 'reads 0']


@pytest.mark.parametrize('sibling', ['Counting(2)', 'CountingDeque(range(2))'], ids=['sequence', 'deque'])
def test_a_valid_declared_dtype_reads_each_sibling_once(sibling):
    lines = probe(COUNTING + f'''
df = volas.DataFrame({{"a": {sibling}, "t": np.array(["x", "y"])}}, index=np.array([3, 4]))
print(df["a"].to_list(), list(map(int, df.index)))
print("reads", reads)
''')
    assert lines == ['[0, 1] [3, 4]', 'reads 2']


# -- a list's cells price the exact column they build ---------------------------------------------

ROWS = 8192
# int64 values and a validity bitmap of a word per 64 rows
FIXED_LIST = 8 * ROWS + ROWS // 64 * 8


@pytest.mark.parametrize('missing_at', [0, ROWS - 1], ids=['none-first', 'none-last'])
@pytest.mark.parametrize(('spare', 'admitted'), [(FIXED_LIST, True), (FIXED_LIST - 1, False)],
                         ids=['exact', 'one-byte-short'])
def test_fixed_list_price_includes_values_and_validity(missing_at, spare, admitted):
    # a one-byte-a-row filler leaves the list its exact payload, validity bitmap, and
    # O(1) A.0 header bytes: admitted at that exact threshold, refused one byte short
    # (and refused at FIXED_LIST - 1 before any output exists)
    host = _host_memory_bytes()
    lines = probe(f'''
dense = list(range({ROWS}))
cells = list(range({ROWS}))
cells[{missing_at}] = None
def try_spare(col, s):
    filler = UnreadableFlags({host} - s)
    try:
        volas.DataFrame({{"a": col, "f": filler}})
    except MemoryError as error:
        return "MemoryError " + str(error).split(":")[0]
    except TypeError:
        return "admitted"
def exact_spare(col, base):
    lo, hi = base, base + 2048
    while lo < hi:
        mid = (lo + hi) // 2
        if try_spare(col, mid) == "admitted":
            hi = mid
        else:
            lo = mid + 1
    return lo
_BUFFER_OWNER_BYTES = 152  # Buffer::<T>::VEC_OWNER_BYTES (crates/volas-core/src/buffer/shared.rs:110)
_VALIDITY_OWNER_BYTES = 296  # Validity::OWNER_BYTES = 152 + Bitmap::SHARED_BYTES 144 (crates/volas-core/src/validity.rs:396)
# 2 owned buffers live at peak in build_source: list Buffer<i64> (frame_input/budget.rs:26)
# + UnreadableFlags Buffer<bool> (array_like.rs:640)
_DENSE_LIST_OWNERS = 2 * _BUFFER_OWNER_BYTES
lo_min = exact_spare(list(range(64)), 8 * 64)
directory = lo_min - 8 * 64 - _DENSE_LIST_OWNERS
assert directory > 0, directory
lo_dense = exact_spare(dense, 8 * {ROWS})
lo_null = exact_spare(cells, {FIXED_LIST})
assert lo_dense == 8 * {ROWS} + _DENSE_LIST_OWNERS + directory, (lo_dense, directory)
assert lo_null == {FIXED_LIST} + _DENSE_LIST_OWNERS + _VALIDITY_OWNER_BYTES + directory, (lo_null, directory)
assert lo_null - lo_dense == {ROWS // 64 * 8} + _VALIDITY_OWNER_BYTES, (lo_null, lo_dense)
if not {admitted}:
    assert try_spare(cells, {spare}).startswith("MemoryError cannot reserve")
target = lo_null if {admitted} else lo_null - 1
print(try_spare(cells, target))
built = volas.DataFrame({{"a": cells}})["a"]
print(built.dtype, built.isna().to_list().index(True), built.to_list()[{missing_at} ^ 1])
''')
    first = 'admitted' if admitted else 'MemoryError cannot reserve'
    assert lines[0].startswith(first), lines
    assert lines[1] == f'int64 {missing_at} {missing_at ^ 1}'


def test_normalized_cells_do_not_materialize_intermediate_lists():
    # 0-d NumPy scalars, volas.NA and masked scalars among floats: each cell normalized once into
    # the compact hold, no normalized copy of the list and no row-sized flags
    rows = 200_000
    lines = probe(f'''
cells = [np.array(i + 0.5) for i in range({rows})]
cells[1] = volas.NA
cells[2] = np.ma.masked
cells[3] = None
tracemalloc.start()
col = volas.DataFrame({{"a": cells}})["a"]
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(col.dtype, col.isna().to_list()[:5], col.to_list()[4])
print("peak", peak)
''')
    assert lines[0] == 'float64 [False, True, True, True, False] 4.5'
    # a normalized copy of the list alone holds a pointer a row
    assert int(lines[1].split()[1]) < 8 * rows // 4, lines


BOTH = '''
calls = collections.Counter()
class Both:
    """A number with both an integer protocol (1) and a float protocol (2.5)."""
    def __index__(self):
        calls[id(self), "index"] += 1
        return 1
    def __float__(self):
        calls[id(self), "float"] += 1
        return 2.5
def per_object():
    totals = collections.Counter()
    for (key, _), count in calls.items():
        totals[key] += count
    return sorted(set(totals.values()))
'''


@pytest.mark.parametrize('container', ['list', 'tuple', 'collections.UserList'], ids=['list', 'tuple', 'held-sequence'])
def test_index_and_float_protocols_match_across_sequences(container):
    lines = probe(BOTH + f'''
values = {container}([Both(), 0.5])
print(volas.DataFrame({{"a": values}})["a"].to_list(), per_object())
calls.clear()
print(volas.to_datetime({container}([Both(), 0.5]), unit="ns").to_numpy().view("int64").tolist(), per_object())
''')
    assert lines == ['[1.0, 0.5] [1]', '[1, 0] [1]']


def test_a_raising_protocol_propagates_its_error():
    lines = probe('''
class Broken:
    def __index__(self):
        raise ArithmeticError("index callback")
try:
    volas.DataFrame({"a": [Broken(), 1]})
except ArithmeticError as error:
    print("ArithmeticError", error)
''')
    assert lines == ['ArithmeticError index callback']


# -- a str subclass is charged before its text is copied ------------------------------------------

SUBCLASS = '''
class Text(str):
    pass
'''


def test_string_subclass_is_charged_before_copy():
    # a 64 MiB non-ASCII subclass read from a held sequence beside a filler leaving the
    # frame 4096 bytes: refused before its exact copy is made
    lines = probe(SUBCLASS + f'''
big = Text("é" * (32 << 20))
filler = UnreadableFlags({_host_memory_bytes()} - 4096)
tracemalloc.start()
try:
    volas.DataFrame({{"a": collections.UserList([big]), "f": filler}})
except MemoryError as error:
    print("MemoryError")
print("peak", tracemalloc.get_traced_memory()[1])
''')
    assert lines[0] == 'MemoryError', lines
    assert int(lines[1].split()[1]) < 1 << 20, lines


@pytest.mark.parametrize('text', ['""', '"a"', '"é"', '"中"', '"😀"'], ids=['empty', 'one-byte', 'two-byte', 'three-byte', 'four-byte'])
def test_string_subclass_controls_are_built(text):
    lines = probe(SUBCLASS + f'''
cells = collections.UserList([Text({text}), "x"])
col = volas.DataFrame({{"a": cells}})["a"]
print(col.dtype, col.to_list() == [{text}, "x"], type(col.to_list()[0]) is str)
''')
    assert lines == ['str True True']


# -- the exact text a cast writes --------------------------------------------------------------------

READABLE = ['0.5', '-0.0', '5e-324', '2.2250738585072014e-308', 'float("nan")', '1e21', '1.0']


@pytest.mark.parametrize('values, dtype', [(READABLE, 'float64'), (READABLE, 'float32'), (['"a"', '"bc"'], 'str')],
                         ids=['float64', 'float32', 'identity'])
def test_readable_float_cast_fits_exact_peak(values, dtype):
    # a NumPy column cast to text beside an index filler whose own cast is the identity:
    # the frame is admitted with the filler leaving less than one filler row past the
    # cast's exact bytes, and refused one filler row further — where the widest text a
    # float can format to would refuse it at once
    host = _host_memory_bytes()
    lines = probe(f'''
_BUFFER_OWNER_BYTES = 152  # Buffer::<T>::VEC_OWNER_BYTES (crates/volas-core/src/buffer/shared.rs:110)
_VALIDITY_OWNER_BYTES = 296  # Validity::OWNER_BYTES = 152 + Bitmap::SHARED_BYTES 144 (crates/volas-core/src/validity.rs:396)
# Float cast peak (FrameBudget::cast_peak, frame_budget.rs:121-135): 1 float column Buffer (frame_input/budget.rs:25-27)
# + 2 cast UTF-8 Buffers (utf8_buffer_bytes, materialization/mod.rs:49-51)
# + 2 UnreadableText index Buffers (str_column_bytes, sequence/text.rs:27-37, array_like.rs:620-638)
_FLOAT_CAST_OWNERS = 5 * _BUFFER_OWNER_BYTES
# Identity Utf8->Utf8 peak (FrameBudget::admit, frame_budget.rs:111-135; cast_bytes == 0, no directory):
# 2 FixedText column Buffers + 2 UnreadableText index Buffers (str_column_bytes, sequence/text.rs:27-37)
_FIXED_TEXT_OWNERS = 4 * _BUFFER_OWNER_BYTES
values = np.array([{", ".join(values)}], dtype="{dtype if dtype != 'str' else 'U2'}")
n = len(values)
text = volas.DataFrame({{"a": values}}).astype({{"a": "str"}})["a"]
payload = sum(len(cell.encode()) for cell in text.to_list() if cell is not volas.NA)
missing = any(cell is volas.NA for cell in text.to_list())
width = values.dtype.itemsize
column = (n + 1) * 8 + n * width if values.dtype.kind == "U" else n * width
cast = 0 if values.dtype.kind == "U" else (n + 1) * 8 + payload + (8 + _VALIDITY_OWNER_BYTES if missing else 0)
need = column + cast
upper = ({host} - need - 8) // 12
def try_rows(r, arr=values):
    filler = UnreadableText(r)
    try:
        volas.DataFrame({{"a": arr}}, index=filler, dtype="str")
    except MemoryError:
        return "refused"
    except Exception:
        return "admitted"
def exact_rows(arr):
    arr_n = len(arr)
    arr_text = volas.DataFrame({{"a": arr}}).astype({{"a": "str"}})["a"]
    arr_payload = sum(len(c.encode()) for c in arr_text.to_list() if c is not volas.NA)
    arr_missing = any(c is volas.NA for c in arr_text.to_list())
    w = arr.dtype.itemsize
    col_b = (arr_n + 1) * 8 + arr_n * w if arr.dtype.kind == "U" else arr_n * w
    cast_b = 0 if arr.dtype.kind == "U" else (arr_n + 1) * 8 + arr_payload + (8 + _VALIDITY_OWNER_BYTES if arr_missing else 0)
    arr_need = col_b + cast_b
    up = ({host} - arr_need - 8) // 12
    lo_r, hi_r = up - 256, max(({host} - 8) // 12, up + 1)
    while lo_r < hi_r:
        mid = (lo_r + hi_r + 1) // 2
        if try_rows(mid, arr) == "refused":
            hi_r = mid - 1
        else:
            lo_r = mid
    assert try_rows(lo_r, arr) == "admitted", (lo_r, arr_need)
    assert try_rows(lo_r + 1, arr) == "refused", (lo_r, arr_need)
    return lo_r, arr_need, arr_payload

lo, main_need, _ = exact_rows(values)
if values.dtype.kind == "f":
    lo_1, need_1, _ = exact_rows(np.array([0.0], dtype=values.dtype))
    # UnreadableText steps by 12 bytes/row, pinning the A.0 directory vec_bytes::<(Column, MemoryReservation)>(2)
    # in FrameBudget::cast_peak (frame_budget.rs:133) to [dir_lo, dir_hi] of width 11.
    dir_hi = {host} - need_1 - _FLOAT_CAST_OWNERS - 8 - lo_1 * 12
    dir_lo = dir_hi - 11
    assert dir_hi > 0, dir_hi
    assert ({host} - main_need - _FLOAT_CAST_OWNERS - dir_hi - 8) // 12 <= lo <= ({host} - main_need - _FLOAT_CAST_OWNERS - dir_lo - 8) // 12, (lo, main_need, dir_lo, dir_hi)
    long_val = 2.2250738585072014e-308 if values.dtype == np.float64 else 1.17549435e-38
    lo_short, short_need, short_p = exact_rows(np.array([0.0] * 1000, dtype=values.dtype))
    lo_long, long_need, long_p = exact_rows(np.array([long_val] * 1000, dtype=values.dtype))
    assert ({host} - short_need - _FLOAT_CAST_OWNERS - dir_hi - 8) // 12 <= lo_short <= ({host} - short_need - _FLOAT_CAST_OWNERS - dir_lo - 8) // 12, (lo_short, short_need, dir_lo, dir_hi)
    assert ({host} - long_need - _FLOAT_CAST_OWNERS - dir_hi - 8) // 12 <= lo_long <= ({host} - long_need - _FLOAT_CAST_OWNERS - dir_lo - 8) // 12, (lo_long, long_need, dir_lo, dir_hi)
    assert abs((lo_short - lo_long) * 12 - (long_p - short_p)) <= 11, (lo_short, lo_long, short_p, long_p)
else:
    assert lo == ({host} - main_need - _FIXED_TEXT_OWNERS - 8) // 12, (lo, main_need)
    narrow = np.array(["a"] * 1000, dtype="U2")
    wide = np.array(["a"] * 1000, dtype="U16")
    lo_narrow, narrow_need, _ = exact_rows(narrow)
    lo_wide, wide_need, _ = exact_rows(wide)
    assert lo_narrow == ({host} - narrow_need - _FIXED_TEXT_OWNERS - 8) // 12, (lo_narrow, narrow_need)
    assert lo_wide == ({host} - wide_need - _FIXED_TEXT_OWNERS - 8) // 12, (lo_wide, wide_need)
    assert try_rows(lo_narrow, narrow) == "admitted" and try_rows(lo_narrow + 1, narrow) == "refused"
    assert try_rows(lo_wide, wide) == "admitted" and try_rows(lo_wide + 1, wide) == "refused"
for extra in (0, 1):
    print(try_rows(lo + extra))
''')
    assert lines == ['admitted', 'refused']


# -- the budget filler is never read ---------------------------------------------------------------

def test_budget_filler_cannot_be_read():
    filler_rows = (_host_memory_bytes() - SPARE) // 8
    setup = BUDGET.format(filler_rows=filler_rows, setup='col = None')
    lines = run_probe('import collections, numpy as np, volas\n' + setup + '''
for read in (lambda: list(filler), lambda: np.asarray(filler), lambda: filler.tolist(), lambda: next(iter(filler))):
    try:
        read()
    except FillerRead as error:
        print(type(error).__name__ + ": " + str(error))
try:
    volas.DataFrame({"b": filler})
except TypeError as error:
    print("TypeError")
''').strip().splitlines()
    assert lines == [FILLER_READ] * 4 + ['TypeError']


# -- one classification, one build ---------------------------------------------------------------

FLOATS = '''
reads = collections.Counter()
class Real:
    """A number with a float protocol only, counting its calls."""
    def __init__(self, x):
        self.x = x
    def __float__(self):
        reads[id(self)] += 1
        return self.x
class Held(collections.abc.Sequence):
    """A sequence counting how often it is iterated."""
    passes = 0
    def __init__(self, cells):
        self.cells = cells
    def __len__(self):
        return len(self.cells)
    def __getitem__(self, i):
        return self.cells[i]
    def __iter__(self):
        Held.passes += 1
        return iter(self.cells)
'''


@pytest.mark.parametrize('container', ['list', 'tuple', 'Held'], ids=['list', 'tuple', 'held-sequence'])
def test_float_list_selects_and_materializes_once(container):
    lines = probe(FLOATS + f'''
cells = [Real(0.25), 1.5, None, Real(2.0), 3]
col = volas.DataFrame({{"a": {container}(cells)}})["a"]
print(col.dtype, col.to_list()[:2], col.isna().to_list()[2])
print(sorted(set(reads.values())), Held.passes)
exact = [0.5] * 1000 + [None]
print(volas.DataFrame({{"a": {container}(exact)}})["a"].dtype)
print(volas.DataFrame({{"a": np.array([0.5] * 1000)}})["a"].dtype)
''')
    passes = 1 if container == 'Held' else 0
    assert lines == ['float64 [0.25, 1.5] True', f'[1] {passes}', 'float64', 'float64']


# -- declared items keep their dtype --------------------------------------------------------------

DECLARED = '''
class Declared(collections.abc.Sequence):
    """A sequence declaring a NumPy dtype."""
    ndim = 1
    def __init__(self, cells, dtype):
        self.cells, self.dtype = list(cells), np.dtype(dtype)
    def __len__(self):
        return len(self.cells)
    def __getitem__(self, i):
        return self.cells[i]
    def tolist(self):
        return list(self.cells)
def show(cells, dtype):
    try:
        col = volas.DataFrame({"a": Declared(cells, dtype)})["a"]
    except Exception as error:
        return type(error).__name__ + ": " + str(error)
    missing = lambda cell: cell is volas.NA or (isinstance(cell, float) and cell != cell)
    return f"{col.dtype} {['NA' if missing(cell) else cell for cell in col.to_list()]}"
'''


@pytest.mark.parametrize(('cells', 'dtype', 'want'), [
    ('[1.5, None, volas.NA]', 'f8', "float64 [1.5, 'NA', 'NA']"),
    ('[1, None, volas.NA]', 'i8', "int64 [1, 'NA', 'NA']"),
    ('[True, None]', '?', "bool [True, 'NA']"),
    ('["x", None]', 'U1', "str ['x', 'NA']"),
    ('[]', 'i8', 'int64 []'),
    ('[]', '?', 'bool []'),
    ('[2 ** 63]', 'i8', 'OutOfBoundsError: 9223372036854775808 is out of the int64 range'),
    ('[2.5]', 'i8', 'PrecisionLossError: 2.5 is not exactly representable as int64'),
    ('[1e20]', 'i8', 'OutOfBoundsError: 100000000000000000000 is out of the int64 range'),
    ('["x"]', 'f8', 'DTypeError: column "a": declared float64 values cannot hold text'),
    ('["x"]', 'i8', 'DTypeError: column "a": declared int64 values cannot hold text'),
    ('[1]', 'U1', 'DTypeError: column "a": declared str values cannot hold a number'),
], ids=['float', 'int', 'bool', 'text', 'empty-int', 'empty-bool', 'int-overflow', 'inexact', 'float-overflow',
        'text-in-float', 'text-in-int', 'number-in-text'])
def test_declared_items_keep_dtype_validity_and_errors(cells, dtype, want):
    assert probe(DECLARED + f'print(show({cells}, "{dtype}"))') == [want]


def test_declared_numeric_mismatch_names_the_column():
    lines = probe(DECLARED + '''
try:
    volas.DataFrame({"ok": [1.0, 2.0], "bad": Declared(["x", "y"], "f8")})
except TypeError as error:
    print("constructor", error)
df = volas.DataFrame({"ok": [1.0, 2.0]})
try:
    df["bad"] = Declared(["x", "y"], "f8")
except TypeError as error:
    print("assignment", error)
print(list(df.columns), df["ok"].to_list())
''')
    assert lines[0] == 'constructor column "bad": declared float64 values cannot hold text', lines
    assert lines[1].startswith('assignment ') and '"bad"' in lines[1] and 'float64' in lines[1], lines
    assert lines[2] == "['ok'] [1.0, 2.0]"


# -- byte strings and void values: one refusal, before anything is read --------------------------

BINARY = '''
reads = 0
class Binary(collections.abc.Sequence):
    """A sequence declaring a byte-string or void dtype, counting items read."""
    ndim = 1
    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)
    def __len__(self):
        return 2
    def __getitem__(self, i):
        global reads
        reads += 1
        return np.zeros(2, self.dtype)[i]
def refusal(make):
    try:
        make()
    except TypeError as error:
        return str(error)
    return "accepted"
'''


BYTES = 'NumPy byte-string and void values hold bytes, and bytes have no volas dtype'


@pytest.mark.parametrize('dtype', ['np.dtype((np.bytes_, 2))', 'np.dtype((np.void, 4))'])
@pytest.mark.parametrize(('value', 'scalar'), [
    ('np.zeros(2, {dtype})', False), ('np.ma.array(np.zeros(2, {dtype}), mask=[True, False])', False),
    ('np.zeros((), {dtype})', True), ('np.ma.array(np.zeros((), {dtype}), mask=True)', True),
    ('Binary({dtype})', False),
], ids=['array', 'masked-array', 'zero-dim', 'masked-zero-dim', 'array-like'])
def test_binary_refusal_is_identical_before_read(dtype, value, scalar):
    value = value.format(dtype=dtype)
    third = f'df["a"].fillna({value})' if scalar else f'df["a"].isin({value})'
    lines = probe(BINARY + f'''
df = volas.DataFrame({{"a": [1, 2]}})
print(refusal(lambda: volas.DataFrame({{"b": {value}}})))
print(refusal(lambda: df.__setitem__("b", {value})))
print(refusal(lambda: {third}))
print("reads", reads, list(df.columns))
''')
    assert lines == [BYTES, BYTES, BYTES, "reads 0 ['a']"], lines


# -- one classification of a kind --------------------------------------------------------------------

@pytest.mark.parametrize(('make', 'want'), [
    ('np.zeros(2, "?")', 'bool'), ('np.zeros(2, "i4")', 'int32'), ('np.zeros(2, "u8")', 'int64'),
    ('np.zeros(2, "f4")', 'float32'), ('np.zeros(2, "M8[s]")', 'datetime64[ns]'),
    ('np.array(["a", "b"], "U1")', 'str'), ('np.array(["a", "b"], np.dtypes.StringDType())', 'str'),
    ('np.array([1.5, None], object)', 'float64'),
    ('np.zeros(2, "c16")', 'TypeError'), ('np.zeros(2, "m8[s]")', 'TypeError'),
    ('np.zeros(2, np.dtype((np.bytes_, 1)))', 'TypeError'), ('np.zeros(2, np.dtype((np.void, 2)))', 'TypeError'),
], ids=['bool', 'int32', 'uint64', 'float32', 'datetime', 'unicode', 'string-dtype', 'object',
        'complex', 'timedelta', 'bytes', 'void'])
def test_every_kind_is_read_by_its_classification(make, want):
    for masked in (False, True):
        value = f'np.ma.array({make})' if masked else make
        lines = probe(f'''
try:
    print(volas.DataFrame({{"a": {value}}})["a"].dtype)
except TypeError:
    print("TypeError")
''')
        assert lines == [want], (value, lines)


def test_migration_records_the_previous_comparison_error():
    guide = (ROOT / 'docs' / 'migration-3-to-4.md').read_text()
    row = next(line for line in guide.splitlines()
               if line.startswith('| Masked zero-dimensional complex and `timedelta64` arrays'))
    before = row.split(' | ')[1]
    assert 'list construction and arithmetic used a missing value' in before, before
    assert 'comparisons raised the missing-value comparison `TypeError`' in before, before


# -- one route owner -----------------------------------------------------------------------------------

def test_plan_and_direct_read_share_the_route():
    lines = probe(DECLARED + '''
for cells, dtype in [([1, 2], "O"), ([1, 2], "i8"), ([1.5, 2], "f8"), (["x", "y"], "U1"), ([True, False], "?")]:
    planned = volas.DataFrame({"a": Declared(cells, dtype)})["a"]
    df = volas.DataFrame({"x": [0, 0]})
    df["a"] = Declared(cells, dtype)
    print(planned.dtype == df["a"].dtype, planned.to_list() == df["a"].to_list())
''')
    assert lines == ['True True'] * 5


# -- one classification of text kinds ------------------------------------------------------------

def test_fixed_and_variable_text_are_classified_once():
    # a fixed-width Unicode array is priced at its item size a cell; a StringDType one by
    # the length of the values read, within what the frame leaves it
    host = _host_memory_bytes()
    lines = probe(f'''
fixed = np.array(["ab"] * 6, "U8")
base = 7 * 8 + 6 * 32
def try_fixed(arr, s):
    filler = UnreadableFlags({host} - s)
    try:
        volas.DataFrame({{"a": arr, "f": filler}})
    except MemoryError:
        return "fixed refused"
    except TypeError:
        return "fixed admitted"
def exact_fixed(arr, upper):
    lo, hi = 0, upper
    while lo < hi:
        mid = (lo + hi) // 2
        if try_fixed(arr, mid) == "fixed admitted":
            hi = mid
        else:
            lo = mid + 1
    assert lo > 0, lo
    assert try_fixed(arr, lo - 1) == "fixed refused", lo
    assert try_fixed(arr, lo) == "fixed admitted", lo
    return lo
_BUFFER_OWNER_BYTES = 152  # Buffer::<T>::VEC_OWNER_BYTES (crates/volas-core/src/buffer/shared.rs:110)
# 3 owned buffers live at frame.peak() (frame_budget.rs:111-118, 241-251):
# FixedText offsets Buffer<i64> + non-empty payload Buffer<u8> (sequence/text.rs:27-37, array_like.rs:620-638)
# + UnreadableFlags filler Buffer<bool> (array_like.rs:640, frame_input/budget.rs:29)
_FIXED_TEXT_FRAME_OWNERS = 3 * _BUFFER_OWNER_BYTES
header = exact_fixed(np.array(["ab"], "U2"), 2 * 8 + 8 + _FIXED_TEXT_FRAME_OWNERS + 512) - 2 * 8
assert header > 0, header
lo = exact_fixed(fixed, base + _FIXED_TEXT_FRAME_OWNERS + 512)
assert lo == max(base + _FIXED_TEXT_FRAME_OWNERS, 7 * 8 + header), (lo, base, header)
for spare in (lo, lo - 1):
    print(try_fixed(fixed, spare))
u2 = np.array(["ab"] * 100, "U2")
u64 = np.array(["ab"] * 100, "U64")
u2_expected = 101 * 8 + 100 * 8 + _FIXED_TEXT_FRAME_OWNERS
u64_expected = 101 * 8 + 100 * 256 + _FIXED_TEXT_FRAME_OWNERS
lo_u2 = exact_fixed(u2, u2_expected + 512)
lo_u64 = exact_fixed(u64, u64_expected + 512)
assert lo_u2 == u2_expected, lo_u2
assert lo_u64 == u64_expected, lo_u64
assert try_fixed(u2, u2_expected - 1) == "fixed refused" and try_fixed(u2, u2_expected) == "fixed admitted"
assert try_fixed(u64, u64_expected - 1) == "fixed refused" and try_fixed(u64, u64_expected) == "fixed admitted"
assert lo_u64 - lo_u2 == 100 * (256 - 8), (lo_u64, lo_u2)
variable = np.array(["x" * 4096] * 6, np.dtypes.StringDType())
filler = UnreadableFlags({host} - (7 * 8) - 1000)
try:
    volas.DataFrame({{"a": variable, "f": filler}})
except MemoryError as error:
    print("variable", str(error).split(":")[0])
''')
    assert lines == ['fixed admitted', 'fixed refused', 'variable cannot reserve 6 str values'], lines

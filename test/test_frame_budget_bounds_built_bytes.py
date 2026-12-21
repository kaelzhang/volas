"""The cumulative frame budget bounds every byte a ``DataFrame`` build allocates.

``DataFrame(dict)`` and ``DataFrame.from_pandas`` price every input from a plan and admit
the frame's peak before any column is allocated. Three ways past that budget are closed:

- a string column is built within the bytes its plan priced it at. A plan that read the
  source's cells (a list, a tuple, a sequence, an ``object`` array, a pandas ``object`` or
  ``string[python]`` column) priced their text, and cells changed after admission are
  refused with a ``ValueError`` naming the source; a plan whose text exists only through
  a conversion leaves it what the frame's budget leaves it, past which is a
  ``MemoryError``;
- an input no plan can price is refused while the frame is planned: an array-like or
  sequence without a length, an element kind volas has no dtype for. An Arrow array is
  taken and priced while planning;
- a sequence (or array-like read by the sequence protocol) is read item by item, at most
  to the rows it was admitted at: the first item past them is refused before it is kept.
  A sequence is read once, before any column is built, and its column built from the items read.

Each probe runs in a child process and prints its outcome, under an RSS watchdog
([`run_probe`]); none allocates host-sized memory.
"""

import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

from test.input_admission_fixtures import UNREADABLE
from test.test_string_materialization_admission import _host_memory_bytes, _sample_child_rss_or_fail

ROOT = Path(__file__).resolve().parents[1]

# The most a probe may hold resident: past it the probe is killed and fails, so a pricing
# regression never makes the host hold what the probe's frame was refused.
RSS_CEILING = 4 << 30


def run_probe(script, timeout=300):
    """The output of the Python `script` run in a child process, watched: a child resident
    past [`RSS_CEILING`] or running past `timeout` seconds is killed, failing the probe."""
    child = subprocess.Popen([sys.executable, '-c', script], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, cwd=ROOT)
    deadline = time.monotonic() + timeout
    while True:
        try:
            out, err = child.communicate(timeout=0.05)
            break
        except subprocess.TimeoutExpired:
            rss = _sample_child_rss_or_fail(child)
            if rss is None:
                continue
            if rss > RSS_CEILING or time.monotonic() > deadline:
                child.kill()
                child.communicate()
                raise AssertionError(f'probe killed at {rss} bytes resident') from None
    assert child.returncode == 0, (child.returncode, err[-800:])
    return out

N = 6

PROBE = r'''
import collections, numpy as np, pandas as pd, pyarrow as pa, volas
n = {n}
{setup}

class Later:
    """A one-row-per-cell Arrow input: planning it (its length or its Arrow array,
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
except (TypeError, ValueError, MemoryError) as refused:
    print(type(refused).__name__ + ": " + str(refused))
else:
    print("built", len(df), dict(df.dtypes))
{after}
'''


def outcome(setup, build='volas.DataFrame({"a": col}, index=Later(n))', after='', rows=N):
    return run_probe(PROBE.format(n=rows, setup=setup, build=build, after=after)).strip()


def parse_changed(out, source):
    """Parse ``ValueError: <source> values changed from <planned> to <built> bytes after admission``
    and return ``(planned, built)``."""
    prefix = f'ValueError: {source} values changed from '
    suffix = ' bytes after admission'
    assert out.startswith(prefix) and out.endswith(suffix), out
    planned, built = out[len(prefix):-len(suffix)].split(' to ')
    return int(planned), int(built)


def assert_text_changed(setup, source, old_width, new_width,
                        build='volas.DataFrame({"a": col}, index=Later(n))'):
    """Assert exact payload deltas across two row counts so private owner headers cancel."""
    p1, b1 = parse_changed(outcome(setup, build, rows=N), source)
    p2, b2 = parse_changed(outcome(setup, build, rows=2 * N), source)
    assert b1 - p1 == N * (new_width - old_width), (p1, b1)
    assert b2 - p2 == 2 * N * (new_width - old_width), (p2, b2)
    assert p2 - p1 == N * (8 + old_width), (p1, p2)
    assert b2 - b1 == N * (8 + new_width), (b1, b2)


# -- cells the plan read: their text is what was admitted ------------------------------------

def test_a_list_given_longer_strings_after_admission_is_refused():
    setup = 'col = ["a"] * n\ndef change(): col[:] = ["bb"] * n'
    assert_text_changed(setup, 'Python list', 1, 2)


def test_a_list_of_numbers_given_strings_after_admission_is_refused():
    # six integers are priced at their Buffer<i64> footprint (8 bytes/cell + 1 owner header);
    # the rebuilt UTF-8 column holds offsets, data, and 2 owner headers
    setup = 'col = [1] * n\ndef change(): col[:] = ["b"] * n'
    p1, b1 = parse_changed(outcome(setup, rows=N), 'Python list')
    p2, b2 = parse_changed(outcome(setup, rows=2 * N), 'Python list')
    assert p2 - p1 == 8 * N, (p1, p2)
    assert b2 - b1 == N * (8 + 1), (b1, b2)
    assert b1 - ((N + 1) * 8 + N) == 2 * (p1 - 8 * N), (p1, b1)


TRIGGER = '''
class Trigger:
    """A six-row object array-like whose conversion, run as its column is built (after
    every input was planned and every sequence read), runs `change`."""
    dtype = np.dtype(object)
    ndim = 1
    def __len__(self):
        return n
    def tolist(self):
        change()
        return [str(i) for i in range(n)]
'''


def test_a_sequence_given_longer_strings_after_it_was_read_is_built_from_the_cells_read():
    # a sequence is read once, before any column is built: the column holds the cells
    # read, whatever a column built before it changes
    setup = TRIGGER + 'col = collections.UserList(["a"] * n)\ndef change(): col.data[:] = ["bb"] * n'
    assert outcome(setup, 'volas.DataFrame({"t": Trigger(), "a": col})', after='print(df["a"].to_list())') == \
        "built 6 {'t': 'str', 'a': 'str'}\n['a', 'a', 'a', 'a', 'a', 'a']"


def test_an_object_array_given_longer_strings_after_admission_is_refused():
    setup = 'col = np.array(["a"] * n, dtype=object)\ndef change(): col[:] = "bb"'
    assert_text_changed(setup, 'NumPy array', 1, 2)


def test_a_zero_stride_object_array_given_a_longer_string_after_admission_is_refused():
    setup = ('cell = np.array(["a"], dtype=object)\n'
             'col = np.broadcast_to(cell, (n,))\n'
             'def change(): cell[0] = "bb"')
    assert_text_changed(setup, 'NumPy array', 1, 2)


def test_a_masked_object_array_given_longer_strings_after_admission_is_refused():
    # a masked cell is built missing: the planned price holds a validity bitmap and owner
    # headers, while the unmasked rebuild at 52 bytes/cell exceeds it; stepping by 64 rows
    # adds one 8-byte validity word to the planned price and none to the unmasked build
    setup = 'col = np.ma.array(np.array(["a"] * n, dtype=object))\ndef change(): col.data[:] = "b" * 52'
    p1, b1 = parse_changed(outcome(setup, rows=N), 'NumPy masked array')
    p2, b2 = parse_changed(outcome(setup, rows=N + 64), 'NumPy masked array')
    assert p2 - p1 == 64 * (8 + 1) + 8, (p1, p2)
    assert b2 - b1 == 64 * (8 + 52), (b1, b2)
    assert (b2 - p2) - (b1 - p1) == 64 * (52 - 1) - 8, (p1, b1, p2, b2)


def test_a_pandas_object_series_given_longer_strings_after_admission_is_refused():
    # An object Series is planned through its pandas backing.
    setup = 'col = pd.Series(["a"] * n, dtype=object)\ndef change(): col.iloc[:] = "bb"'
    assert_text_changed(setup, 'pandas Series', 1, 2)


def test_a_pandas_python_string_series_is_read_from_its_backing_when_built():
    # a `string[python]` Series is planned from its dtype and length; its private cells
    # are read only when its column is built — the rows planned, the text they then hold
    # copied within what the frame leaves the column
    setup = 'col = pd.Series(["a"] * n, dtype="string[python]")\ndef change(): col.iloc[:] = "bb"'
    assert outcome(setup, after='print(df["a"].to_list())') == \
        "built 6 {'a': 'str'}\n['bb', 'bb', 'bb', 'bb', 'bb', 'bb']"
    import re
    host = _host_memory_bytes()
    filler_rows = (host - SPARE) // 8
    setup = BUDGET.format(filler_rows=filler_rows, setup='col = pd.Series(["x" * 20_000] * n, dtype="string[python]")')
    refused = outcome(setup, 'volas.DataFrame({"a": col, "b": filler})')
    match = re.fullmatch(
        rf"MemoryError: cannot reserve string bytes: (\d+) bytes requested \((\d+) additional reserved bytes needed, (\d+) available under the host's physical memory of {host} bytes\)",
        refused,
    )
    assert match is not None and int(match.group(1)) == N * 20_000 and int(match.group(2)) > int(match.group(3)), refused


LONGER = '''
class Longer(pd.Series):
    """A six-row pandas Series whose `tolist()` hands back longer strings."""
    @property
    def _constructor(self):
        return Longer
    @property
    def _constructor_expanddim(self):
        return LongerFrame
    def tolist(self):
        return ["bb"] * n

class LongerFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return LongerFrame
    @property
    def _constructor_sliced(self):
        return Longer

frame = LongerFrame({{"a": Longer(["a"] * n, dtype={dtype!r})}})
def change(): pass
'''


@pytest.mark.parametrize('dtype', ['object', 'string[python]'])
def test_a_pandas_frame_column_whose_strings_outgrow_their_cells_is_refused(dtype):
    setup = LONGER.format(dtype=dtype)
    if dtype == 'object':
        assert_text_changed(setup, 'pandas Series', 1, 2, 'volas.DataFrame.from_pandas(frame)')
    else:
        # The nullable string Series subclass supplies its values through its public conversion.
        assert outcome(setup, 'volas.DataFrame.from_pandas(frame)', after='print(df["a"].to_list())') == \
            "built 6 {'a': 'str'}\n['bb', 'bb', 'bb', 'bb', 'bb', 'bb']"


@pytest.mark.parametrize('setup', [
    'col = ["a", None, np.str_("dd"), np.array("e"), pd.NA, volas.NA]',
    'col = ("a", "bb", None, "d", "e", "f")',
    'col = collections.UserList(["a", None, "c", "d", "e", "ff"])',
    'col = np.array(["a", None, pd.NA, "d", "e", "f"], dtype=object)',
    'col = np.broadcast_to(np.array(["abc"], dtype=object), (n,))',
    'col = np.ma.array(np.array(["a", "b", "c", "d", "e", "f"], dtype=object), mask=[0, 1, 0, 0, 0, 0])',
    'col = np.array(["a", "bb", "c", "d", "e", "ffff"])',
    'col = pd.Series(["a", None, "c", "d", "e", "f"], dtype=object)',
    'col = pd.Series(["a", None, "c", "d", "e", "f"], dtype="string[python]")',
    'col = pd.Series(["a", None, "c", "d", "e", "f"], dtype="string[pyarrow]")',
    'col = pd.Series(pd.Categorical(["a", "bb", "a", "a", "a", "a"]))',
    'col = np.array(["x" * 100] * n, dtype=np.dtypes.StringDType())',
    'col = pa.array(["a", None, "c", "d", "e", "f"])',
    # 0-d array cells: an `object` one's text is read, a `StringDType` one's only built
    'col = ["a", np.array("bb", dtype=object), "c", "d", "e", "f"]',
    'col = ["a", np.array("b" * 100, dtype=np.dtypes.StringDType()), "c", "d", "e", "f"]',
], ids=['list', 'tuple', 'sequence', 'object-array', 'zero-stride', 'masked-object', 'unicode-array',
        'pandas-object', 'pandas-python-string', 'pandas-arrow-string', 'categorical', 'string-dtype', 'arrow',
        'object-cell', 'string-dtype-cell'])
def test_an_unchanged_string_source_is_built(setup):
    assert outcome(setup + '\ndef change(): pass') == "built 6 {'a': 'str'}"


def test_unchanged_pandas_string_columns_are_built_from_pandas():
    setup = ('frame = pd.DataFrame({"a": pd.Series(["a", None, float("nan"), "d", "e", "f"], dtype=object),\n'
             '                      "b": pd.Series(["a", None, "c", "d", "e", "f"], dtype="string[python]"),\n'
             '                      "c": ["a", None, "c", "d", "e", "f"]})\n'
             'def change(): pass')
    assert outcome(setup, 'volas.DataFrame.from_pandas(frame)') == \
        "built 6 {'a': 'str', 'b': 'str', 'c': 'str'}"


# -- text a conversion makes: within what the frame's budget leaves the column -------------

# A float64 filler declaring all but `SPARE` bytes of the host's memory is admitted (no
# memory backs it, and no read of it succeeds) and leaves the string column before it
# that much room; it is never built: the string column is refused first.
# 2048 bytes covers the O(1) frame directory, owner headers, 6-row offsets/validity, and
# DirectText slot table while staying well below the 6000-byte text payload each test refuses.
SPARE = 69_632

BUDGET = UNREADABLE + '''
filler = Unreadable({filler_rows})
{setup}
def change(): pass
'''

UNPRICED = {
    'array-like': '''
class Values:
    """An object array-like whose text exists only once `tolist()` makes it."""
    dtype = np.dtype(object)
    ndim = 1
    def __len__(self):
        return n
    def tolist(self):
        return ["x" * 20_000] * n
col = Values()''',
    'NumPy array': 'col = np.array(["x" * 20_000] * n, dtype=np.dtypes.StringDType())',
}


@pytest.mark.parametrize('source', UNPRICED)
def test_text_a_conversion_makes_past_the_frame_budget_is_refused_before_it_is_built(source):
    import re
    host = _host_memory_bytes()
    filler_rows = (host - SPARE) // 8
    setup = BUDGET.format(filler_rows=filler_rows, setup=UNPRICED[source])
    refused = outcome(setup, 'volas.DataFrame({"a": col, "b": filler})')
    match = re.fullmatch(
        rf"MemoryError: cannot reserve string bytes: (\d+) bytes requested \((\d+) additional reserved bytes needed, (\d+) available under the host's physical memory of {host} bytes\)",
        refused,
    )
    assert match is not None and int(match.group(1)) == N * 20_000 and int(match.group(2)) > int(match.group(3)), refused


def test_an_arrow_column_is_priced_with_the_frame():
    # the Arrow text is taken while planning and counted in the frame's admission
    import re
    host = _host_memory_bytes()
    filler_rows = (host - SPARE) // 8
    setup = BUDGET.format(filler_rows=filler_rows, setup='col = pa.array(["x" * 20_000] * n)')
    refused = outcome(setup, 'volas.DataFrame({"a": col, "b": filler})')
    match = re.fullmatch(
        rf"MemoryError: cannot reserve frame input bytes: (\d+) bytes requested \((\d+) additional reserved bytes needed, (\d+) available under the host's physical memory of {host} bytes\)",
        refused,
    )
    assert match is not None and int(match.group(1)) >= filler_rows * 8 and int(match.group(2)) > int(match.group(3)), refused


# -- inputs no plan can price: refused while the frame is planned ------------------------------

LENGTHLESS = {
    'datetime': '''
class Col:
    dtype = np.dtype("M8[ns]")
    ndim = 1
    @property
    def values(self):
        return np.arange(n).astype("M8[ns]")''',
    'unsigned': '''
class Col:
    dtype = np.dtype("u4")
    ndim = 1
    def __array__(self, dtype=None, copy=None):
        return np.arange(n, dtype="u4")''',
    'object': '''
class Col:
    dtype = np.dtype(object)
    ndim = 1
    def tolist(self):
        return ["a"] * n''',
    'sequence': '''
class Col:
    def __getitem__(self, i):
        if i >= n:
            raise IndexError(i)
        return i''',
}

NO_LENGTH = ('TypeError: column values must have a length: an array-like or sequence '
             'without len() cannot be admitted')


@pytest.mark.parametrize('kind', LENGTHLESS)
@pytest.mark.parametrize('build', [
    'volas.DataFrame({"a": Col()})',
    'volas.DataFrame({"a": range(n)}, index=Col())',
], ids=['column', 'index'])
def test_a_column_without_a_length_is_refused(kind, build):
    assert outcome(LENGTHLESS[kind] + '\ndef change(): pass', build) == NO_LENGTH


def test_to_datetime_refuses_values_without_a_length():
    setup = LENGTHLESS['datetime'] + '\ndef change(): pass'
    assert outcome(setup, 'volas.DataFrame({"a": volas.to_datetime(Col())})') == NO_LENGTH


@pytest.mark.parametrize(('setup', 'refused'), [
    ('col = b"ab"', 'UnsupportedDTypeError: bytes have no volas dtype; decode them to str, or pass a list of integers'),
    ('col = np.zeros((2, 3))', 'TypeError: column values must be a 1-D array'),
    ('col = "abc"', 'TypeError: column values must be a 1-D numeric array, a list of numbers, or a list of strings'),
    ('col = (i for i in range(n))',
     'TypeError: column values must be a 1-D numeric array, a list of numbers, or a list of strings'),
    ('col = np.zeros(n, complex)', 'UnsupportedDTypeError: complex values have no volas dtype; take .real / .imag / abs() explicitly'),
    ('col = np.zeros(n, "S2")', 'UnsupportedDTypeError: NumPy byte-string and void values hold bytes, and bytes have no volas dtype'),
    ('class Complex:\n    dtype = np.dtype(complex)\n    def __len__(self):\n        return n\ncol = Complex()',
     'UnsupportedDTypeError: complex values have no volas dtype; take .real / .imag / abs() explicitly'),
    ('col = pd.arrays.SparseArray(np.ones(n, complex))',
     'UnsupportedDTypeError: complex values have no volas dtype; take .real / .imag / abs() explicitly'),
    ('col = np.ma.array(np.zeros(n, "m8[s]"))', 'UnsupportedDTypeError: timedelta values have no volas dtype; convert them '
     "explicitly, e.g. arr / np.timedelta64(1, 's') for float seconds or arr.astype('int64') for integer counts "
     "of the array's unit"),
], ids=['bytes', 'two-dimensional', 'str', 'generator', 'complex', 'byte-string', 'complex-array-like',
        'complex-sparse', 'masked-timedelta'])
def test_values_no_column_holds_keep_their_refusal(setup, refused):
    assert outcome(setup + '\ndef change(): pass', 'volas.DataFrame({"a": col})') == refused


def test_a_pandas_frame_column_of_an_unsupported_kind_is_refused():
    setup = 'frame = pd.DataFrame({"a": np.ones(n, complex)})\ndef change(): pass'
    assert outcome(setup, 'volas.DataFrame.from_pandas(frame)') == \
        'UnsupportedDTypeError: complex values have no volas dtype; take .real / .imag / abs() explicitly'


@pytest.mark.parametrize(
    ('build', 'expected'),
    [
        (
            'df.__setitem__("b", bytearray(b"abcdef")) or df',
            'UnsupportedDTypeError: bytes have no volas dtype; decode them to str, or pass a list of integers',
        ),
        (
            'df.isin(b"ab")',
            'TypeError: only list-like objects and sets are allowed to be passed to isin(), got bytes',
        ),
    ],
    ids=['assigned', 'membership'],
)
def test_bytes_read_as_column_values_outside_a_plan_keep_their_refusal(build, expected):
    setup = 'df = volas.DataFrame({"a": list(range(n))})\ndef change(): pass'
    assert outcome(setup, build) == expected


def test_a_half_precision_array_is_built_from_its_listed_cells():
    setup = 'col = np.arange(n, dtype=np.float16)\ndef change(): pass'
    assert outcome(setup, 'volas.DataFrame({"a": col})') == "built 6 {'a': 'float64'}"


def test_an_unsupported_kind_is_refused_before_another_column_is_built():
    # planning refuses it: the column before it, which no build accepts either, is never built
    setup = 'col = np.zeros(n, complex)\ndef change(): pass'
    assert outcome(setup, 'volas.DataFrame({"a": [1, "a", 2, 3, 4, 5], "b": col})') == \
        'UnsupportedDTypeError: complex values have no volas dtype; take .real / .imag / abs() explicitly'


# -- reads past the admitted rows: refused at the first extra item ----------------------------

ENDLESS = '''
yielded = 0
class Endless(collections.UserList):
    """Declares six items and yields a thousand, counting what is read."""
    def __iter__(self):
        global yielded
        for i in range(1000):
            yielded += 1
            yield i
'''

UNSIGNED_ENDLESS = '''
yielded = 0
class Endless:
    """A uint32 array-like of six declared rows whose items run on, counting reads."""
    dtype = np.dtype("u4")
    def __len__(self):
        return n
    def __getitem__(self, i):
        global yielded
        if i >= 1000:
            raise IndexError(i)
        yielded += 1
        return np.uint32(i)
'''

DATETIME_ENDLESS = UNSIGNED_ENDLESS.replace('np.dtype("u4")', 'np.dtype("M8[ns]")').replace(
    'np.uint32(i)', 'np.datetime64(i, "ns")')


def more(source):
    return f'ValueError: {source} changed from {N} to more than {N} rows after admission'


@pytest.mark.parametrize(('setup', 'source', 'read'), [
    # planning reads the sequence once, up to the first extra item; building reads what
    # planning read
    (ENDLESS + 'col = Endless(range(n))', 'sequence', N + 1),
    # pricing reads every item, text, up to the first extra one
    (ENDLESS.replace('yield i', 'yield str(i)') + 'col = Endless(range(n))', 'sequence', N + 1),
    (UNSIGNED_ENDLESS + 'col = Endless()', 'array-like', N + 1),
    (DATETIME_ENDLESS + 'col = Endless()', 'array-like', N + 1),
], ids=['sequence', 'text-sequence', 'unsigned-array-like', 'datetime-array-like'])
def test_a_planned_source_yielding_past_its_rows_is_refused_at_the_first_extra_item(setup, source, read):
    assert outcome(setup + '\ndef change(): pass', 'volas.DataFrame({"a": col})', after='print("yielded", yielded)') == \
        f'{more(source)}\nyielded {read}'


def test_an_assigned_sequence_yielding_past_its_length_is_refused_at_the_first_extra_item():
    setup = ENDLESS + 'df = volas.DataFrame({"a": list(range(n))})\ndef change(): pass'
    build = 'df.__setitem__("b", Endless(range(n))) or df'
    assert outcome(setup, build, after='print("yielded", yielded)') == f'{more("sequence")}\nyielded {N + 1}'


def test_a_sequence_needs_a_length_before_a_single_column_is_built():
    setup = LENGTHLESS['sequence'] + '\ndf = volas.DataFrame({"a": list(range(n))})\ndef change(): pass'
    assert outcome(setup, 'df.__setitem__("b", Col()) or df', after='print(df.columns)') == f"{NO_LENGTH}\n['a']"
    setup += '\nclass Sized(Col):\n    def __len__(self): return n'
    assert outcome(setup, 'df.__setitem__("b", Sized()) or df', after='print(df["b"].to_list())') == (
        "built 6 {'a': 'int64', 'b': 'int64'}\n[0, 1, 2, 3, 4, 5]"
    )



@pytest.mark.parametrize("storage", ["numpy", "arrow"])
def test_bounded_construction_moves_the_admitted_column_to_its_final_holder(storage, host_cap_library):
    import os
    from test.host_cap import run_capped

    body = """
        import numpy as np
        from volas import DataFrame
        values = np.arange(128_000, dtype=np.float64)
        assert values.nbytes == 1_024_000
        assert values.nbytes < cap == 1_572_864 < 2 * values.nbytes
    """
    if storage == "arrow":
        body += """
        import pyarrow as pa
        values = pa.array(values)
        """
    body += """
        frame = DataFrame({"x": values}, window=64_000, max_lookback=64_000)
        assert frame.shape == (64_000, 1)
        assert frame.iat[0, 0] == 64_000
        assert frame.iat[-1, 0] == 127_999
        assert frame.iloc[50:53, [0]]["x"].to_list() == [64_050.0, 64_051.0, 64_052.0]
        assert frame.loc[64_050:64_052, ["x"]]["x"].to_list() == [64_050.0, 64_051.0, 64_052.0]
    """
    result = run_capped(body, host_cap_library, pages=1_572_864 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]


def test_label_and_position_lists_share_the_ledger_with_their_gather(host_cap_library):
    import os

    from test.host_cap import run_capped

    result = run_capped("""
        import numpy as np
        from volas import DataFrame

        assert cap == 1_572_864
        df = DataFrame({"close": np.arange(128_000, dtype=np.float64)})
        large = list(range(111_999, -1, -1))
        assert 896_000 < cap < 896_000 + 896_000
        for indexer, column in ((df.iloc, 0), (df.loc, "close")):
            for request in (large, range(111_999, -1, -1)):
                for selected in (slice(None), column):
                    try:
                        indexer[request, selected]
                    except MemoryError:
                        pass
                    else:
                        raise AssertionError("positions and output exceeded the peak cap")
            rows = [725, 1, 4095]
            assert indexer[rows, column].to_list() == [725.0, 1.0, 4095.0]
            assert indexer[rows, :]["close"].to_list() == [725.0, 1.0, 4095.0]
            assert indexer[725, column] == 725.0
        assert df.shape == (128_000, 1)
        assert df.iat[127_999, 0] == 127_999.0
    """, host_cap_library, pages=1_572_864 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]

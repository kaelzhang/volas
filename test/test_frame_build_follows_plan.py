"""A ``DataFrame`` build executes the route its plan decided for every input.

Planning an input decides how it is read — the conversion route (a NumPy array read in
place, an array-like's declared dtype, a list, a pandas route, an Arrow import), its rows
and the bytes it is priced at. Building the column only executes that route: it never
looks at the input again to pick another one (an Arrow array, a masked array, a pandas
object or ``to_numpy()`` result it has grown or turned into since). An input whose type
changed after it was planned, or a ``to_numpy()`` handing back something other than the
NumPy array the route reads, is refused with a ``ValueError`` before anything is
allocated from it.

Besides:

- pricing reads a string's UTF-8 length from its code points: no UTF-8 copy is made (and
  cached on the string) before the frame is admitted;
- a sequence is read once, before any column is built: the column is built from the items read;
- every element kind volas has no dtype for is refused with one text, whatever the entry.

Each probe runs in a child process; none allocates host-sized memory.
"""

import pytest

from test.test_frame_budget_bounds_built_bytes import BUDGET, N, SPARE, outcome, parse_changed
from test.test_string_materialization_admission import _host_memory_bytes


def budget(setup):
    """`setup` beside a zero-stride float64 column `filler` leaving the frame `SPARE` bytes."""
    rows = (_host_memory_bytes() - SPARE) // 8
    return BUDGET.format(filler_rows=rows, setup=setup).replace('def change(): pass\n', ''), \
        _host_memory_bytes() - 8 * rows


def assert_string_budget_refusal(refused, expected_bytes=N * 20_000):
    import re
    host = _host_memory_bytes()
    match = re.fullmatch(
        rf"MemoryError: cannot reserve string bytes: (\d+) bytes requested "
        rf"\((\d+) additional reserved bytes needed, (\d+) available under "
        rf"the host's physical memory of {host} bytes\)",
        refused,
    )
    assert (
        match is not None
        and int(match.group(1)) == expected_bytes
        and int(match.group(2)) > int(match.group(3))
    ), refused


# -- an input that grows another route after it was planned --------------------------------

GROWS_ARROW = '''
arrow_calls = 0
class Grows:
    """An array-like of dtype `dtype` (float64 by default) that grows an Arrow array of
    `arrow_rows` long strings once it was planned."""
    ndim = 1
    def __init__(self, items, arrow_rows, dtype="float64"):
        self.dtype = np.dtype(dtype)
        self.items = items
        self.arrow_rows = arrow_rows
        self.grown = False
    def __len__(self):
        return n
    def __getitem__(self, i):
        return self.items[i]
    def __getattr__(self, name):
        global arrow_calls
        if name == "__arrow_c_array__" and self.grown:
            arrow_calls += 1
            return pa.array(["x" * 10_000] * self.arrow_rows).__arrow_c_array__
        raise AttributeError(name)
'''


@pytest.mark.parametrize('arrow_rows', [N, 3 * N], ids=['same-rows', 'more-rows'])
def test_an_array_like_growing_an_arrow_array_is_built_as_it_was_planned(arrow_rows):
    setup = GROWS_ARROW + f'col = Grows([float(i) for i in range(n)], {arrow_rows})\ndef change(): col.grown = True'
    assert outcome(setup, after='print("arrow", arrow_calls)') == "built 6 {'a': 'float64'}\narrow 0"


def test_an_array_like_growing_an_arrow_array_stays_within_the_frame_budget():
    # the planned route reads the items: their text is held to what the frame leaves it.
    # The declared dtype decides the column, so the long strings are declared text (a
    # one-character width, which bounds nothing the items hold)
    setup, left = budget(GROWS_ARROW + 'col = Grows(["y" * 20_000] * n, n, "U1")')
    setup += 'def change(): col.grown = True\n'
    refused, arrow = outcome(setup, 'volas.DataFrame({"a": col, "b": filler}, index=Later(n))',
                             after='print("arrow", arrow_calls)').splitlines()
    assert N * 20_000 > left
    assert_string_budget_refusal(refused)
    assert arrow == 'arrow 0'


TURNS_PANDAS = '''
isna_calls = 0
class Turns:
    """A six-row pandas-string array-like that claims to be a `pandas.Series` once it was
    planned."""
    dtype = pd.StringDtype("python")
    ndim = 1
    turned = False
    def __len__(self):
        return n
    def __getitem__(self, i):
        if i >= n:
            raise IndexError(i)
        return "y" * 20_000
    def isna(self):
        global isna_calls
        isna_calls += 1
        return np.zeros(n, bool)
    def tolist(self):
        return ["y" * 20_000] * n
    @property
    def __class__(self):
        return pd.Series if self.turned else Turns
col = Turns()
'''


def test_an_array_like_turning_into_a_pandas_series_stays_within_the_frame_budget():
    setup, left = budget(TURNS_PANDAS)
    setup += 'def change(): Turns.turned = True\n'
    refused, isna = outcome(setup, 'volas.DataFrame({"a": col, "b": filler}, index=Later(n))',
                            after='print("isna", isna_calls)').splitlines()
    assert N * 20_000 > left
    assert_string_budget_refusal(refused)
    assert isna == 'isna 0'


SUBCLASS = 'class Sub(np.ndarray):\n    pass\n'


@pytest.mark.parametrize(('setup', 'source'), [
    (SUBCLASS + 'col = np.array(["a"] * n, dtype=object).view(Sub)\n'
     'def change():\n    col[:] = "bb"\n    col.__class__ = np.ma.MaskedArray', 'NumPy array'),
    (SUBCLASS + 'col = np.arange(n, dtype=float).view(Sub)\n'
     'def change(): col.__class__ = np.ma.MaskedArray', 'NumPy array'),
    (SUBCLASS + 'col = np.ma.array(np.array(["a"] * n, dtype=object))\n'
     'def change(): col.__class__ = Sub', 'NumPy masked array'),
], ids=['object-array-to-masked', 'float-array-to-masked', 'masked-to-array'])
def test_a_numpy_array_whose_type_changed_after_admission_is_refused(setup, source):
    assert outcome(setup) == f'ValueError: {source} changed type after admission'


def test_an_array_like_whose_type_changed_after_admission_is_refused():
    setup = ('class Values:\n'
             '    dtype = np.dtype("float64")\n'
             '    ndim = 1\n'
             '    def __len__(self):\n        return n\n'
             '    def __getitem__(self, i):\n        return ([0.0] * n)[i]\n'
             'class Other(Values):\n    pass\n'
             'col = Values()\n'
             'def change(): col.__class__ = Other')
    assert outcome(setup) == 'ValueError: array-like changed type after admission'


def test_a_pandas_series_whose_type_changed_after_admission_is_refused():
    setup = ('class Other(pd.Series):\n    pass\n'
             'col = pd.Series(["a"] * n, dtype="string[python]")\n'
             'def change(): col.__class__ = Other')
    assert outcome(setup) == 'ValueError: pandas Series changed type after admission'


TO_NUMPY = '''
class Hands(pd.Series):
    """A NumPy-backed Series whose `to_numpy()` hands back {result}."""
    @property
    def _constructor(self):
        return Hands
    def to_numpy(self, *args, **kwargs):
        return {result}
col = Hands(np.ones(n, dtype=np.float64))
def change(): pass
'''


@pytest.mark.parametrize(('result', 'returned'), [
    ('pa.array(["x" * 10_000] * n)', 'pyarrow.lib.StringArray'),
    ('np.ma.array(np.array(["x" * 10_000] * n, dtype=object))', 'numpy.ma.MaskedArray'),
    ('["x" * 10_000] * n', 'list'),
], ids=['arrow', 'masked', 'list'])
def test_a_to_numpy_result_other_than_a_numpy_array_is_refused(result, returned):
    setup = TO_NUMPY.format(result=result)
    assert outcome(setup, 'volas.DataFrame({"a": col})') == (
        f'ValueError: pandas Series to_numpy() returned a {returned}, not the NumPy array it was admitted as')


def test_a_two_dimensional_to_numpy_array_is_refused():
    setup = TO_NUMPY.format(result='np.zeros((n, 2))')
    assert outcome(setup, 'volas.DataFrame({"a": col})') == 'TypeError: column values must be a 1-D array'


def test_a_to_numpy_numpy_array_is_built():
    setup = TO_NUMPY.format(result='np.arange(n, dtype=np.float64)')
    assert outcome(setup, 'volas.DataFrame({"a": col})') == "built 6 {'a': 'float64'}"


def test_a_categorical_build_uses_codes_and_categories():
    setup = TO_NUMPY.format(result='1 / 0').replace('np.ones(n, dtype=np.float64)', 'pd.Categorical(["a"] * n)')
    assert outcome(setup, 'volas.DataFrame({"a": col})') == "built 6 {'a': 'str'}"


# -- pricing makes no UTF-8 copy of a string -------------------------------------------------

UTF8 = '''
import sys
cells = ["é" * 10_000 + str(i) for i in range(n - 2)] + ["中" * 10_000, "😀" * 10_000]
sizes = [sys.getsizeof(cell) for cell in cells]
'''


@pytest.mark.parametrize('source', [
    'cells', 'tuple(cells)', 'collections.UserList(cells)', 'np.array(cells, dtype=object)',
    'pd.Series(cells, dtype=object)', 'pd.Series(cells, dtype="string[python]")',
    'np.ma.array(np.array(cells, dtype=object))',
], ids=['list', 'tuple', 'sequence', 'object-array', 'pandas-object', 'pandas-python-string', 'masked-object'])
def test_pricing_strings_makes_no_utf8_copy_of_them(source):
    setup, _ = budget(UTF8 + f'col = {source}')
    setup += 'def change(): pass\n'
    refused = outcome(setup, 'volas.DataFrame({"a": col, "b": filler})',
                      after='print("copied", [sys.getsizeof(c) - s for c, s in zip(cells, sizes)])')
    first, copied = refused.splitlines()
    assert first.startswith('MemoryError: cannot reserve '), first
    assert copied == 'copied [0, 0, 0, 0, 0, 0]'


def test_strings_of_every_width_are_priced_at_their_utf8_bytes():
    # one-, two-, three- and four-byte characters, priced from their code points
    cells = ['a', 'é', '\x80', '中', '😀', 'aé中😀']
    data = sum(len(cell.encode()) for cell in cells)
    p_base, b_base = parse_changed(
        outcome('col = ["a"] * n\ndef change(): col[:] = [c + "z" for c in col]'), 'Python list',
    )
    setup = f'col = {cells!r}\ndef change(): col[:] = [c + "z" for c in col]'
    p_utf8, b_utf8 = parse_changed(outcome(setup), 'Python list')
    assert b_utf8 - p_utf8 == N, (p_utf8, b_utf8)
    assert p_utf8 - p_base == data - N, (p_utf8, p_base)
    assert b_utf8 - b_base == data - N, (b_utf8, b_base)


def test_a_long_string_held_many_times_is_priced_at_each_occurrence():
    # a long string is read once and counted at every occurrence; a long ASCII one by
    # its length
    p_base, b_base = parse_changed(
        outcome('col = ["a"] * n\ndef change(): col[:] = [c + "z" for c in col]'), 'Python list',
    )
    for cell in ('"é" * 1000', '"中" * 1000', '"x" * 1000'):
        setup = f'col = [{cell}] * n\ndef change(): col[:] = [c + "z" for c in col]'
        size = len(eval(cell).encode())
        p, b = parse_changed(outcome(setup), 'Python list')
        assert b - p == N, (p, b)
        assert p - p_base == N * (size - 1), (p, p_base)
        assert b - b_base == N * (size - 1), (b, b_base)


# -- a sequence is read once ---------------------------------------------------------------

ONE_SHOT = '''
class OneShot:
    """A sequence whose iteration runs once."""
    def __init__(self, items):
        self.items = items
        self.iterated = 0
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        return self.items[i]
    def __iter__(self):
        self.iterated += 1
        return iter(self.items if self.iterated == 1 else ())
'''


@pytest.mark.parametrize(('items', 'dtype'), [('["a", "b", "c", "d", "e", "f"]', 'str'), ('list(range(n))', 'int64')],
                         ids=['strings', 'numbers'])
def test_a_sequence_iterating_once_is_built(items, dtype):
    setup = ONE_SHOT + f'col = OneShot({items})\ndef change(): pass'
    assert outcome(setup, after='print("iterated", col.iterated)') == f"built 6 {{'a': '{dtype}'}}\niterated 1"


# -- one refusal for every element kind volas has no dtype for -----------------------------

COMPLEX = 'UnsupportedDTypeError: complex values have no volas dtype; take .real / .imag / abs() explicitly'
BYTES = 'UnsupportedDTypeError: NumPy byte-string and void values hold bytes, and bytes have no volas dtype'
TIMEDELTA = ("UnsupportedDTypeError: timedelta values have no volas dtype; convert them explicitly, e.g. "
             "arr / np.timedelta64(1, 's') for float seconds or arr.astype('int64') for integer counts "
             "of the array's unit")

ARRAY_LIKE = '''
class Values:
    """A six-row array-like of dtype {dtype!r}, read by the sequence protocol."""
    dtype = np.dtype({dtype!r})
    ndim = 1
    def __len__(self):
        return n
    def __getitem__(self, i):
        if i >= n:
            raise IndexError(i)
        return np.zeros(1, {dtype!r})[0]
col = Values()
df = volas.DataFrame({{"a": list(range(n))}})
def change(): pass
'''


@pytest.mark.parametrize(('dtype', 'refused'), [
    ('S2', BYTES), ('u1,u1', BYTES), ('c16', COMPLEX), ('m8[s]', TIMEDELTA),
])
@pytest.mark.parametrize('build', [
    'volas.DataFrame({"a": col})', 'df.__setitem__("b", col) or df', 'df.isin(col)',
], ids=['planned', 'assigned', 'membership'])
def test_an_array_like_of_an_unsupported_kind_is_refused_wherever_it_is_read(dtype, refused, build):
    assert outcome(ARRAY_LIKE.format(dtype=dtype), build) == refused


@pytest.mark.parametrize(('dtype', 'refused'), [
    ('S2', BYTES), ('c16', COMPLEX), ('m8[s]', TIMEDELTA),
])
@pytest.mark.parametrize('build', ['volas.DataFrame({"a": col})', 'df.isin(col)'], ids=['planned', 'membership'])
def test_a_masked_array_of_an_unsupported_kind_is_refused_wherever_it_is_read(dtype, refused, build):
    setup = f'col = np.ma.array(np.zeros(n, {dtype!r}))\ndf = volas.DataFrame({{"a": list(range(n))}})\ndef change(): pass'
    assert outcome(setup, build) == refused



def test_projection_admits_the_visible_copy_beside_the_staged_frame(host_cap_library):
    import os
    from test.host_cap import run_capped

    result = run_capped("""
        import numpy as np
        from volas import DataFrame
        assert cap == 917_504

        def max_fitting_window(raw_len, make_project):
            raw = np.arange(raw_len, dtype=np.float64)
            lo, hi = 1, raw_len - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                frame = DataFrame({"x": raw}, window=mid, max_lookback=raw_len - mid)
                try:
                    make_project(frame)()
                except MemoryError:
                    hi = mid - 1
                else:
                    lo = mid
            return lo

        raw = np.arange(40_960, dtype=np.float64)
        assert raw.nbytes == 327_680
        for make_project in (
            lambda f: (lambda: f[["x"]]),
            lambda f: (lambda: DataFrame(f, columns=["x"])),
        ):
            # Derive the exact O(1) bookkeeping headroom across two quantum-aligned
            # staged frame sizes (32,768 vs 40,960 rows): the fitting window shifts
            # by the exact 8,192-row (1-quantum) delta.
            w_40960 = max_fitting_window(40_960, make_project)
            w_32768 = max_fitting_window(32_768, make_project)
            assert w_32768 - w_40960 == 8_192, (w_40960, w_32768)
            for window, fits in ((w_40960, True), (w_40960 + 1, False), (32_768, False)):
                lookback = 40_960 - window
                frame = DataFrame({"x": raw}, window=window, max_lookback=lookback)
                project = make_project(frame)
                if fits:
                    out = project()
                    assert out.shape == (window, 1)
                    assert out.iat[0, 0] == 40_960 - window
                    assert out.iat[-1, 0] == 40_959
                else:
                    try:
                        project()
                    except MemoryError:
                        pass
                    else:
                        raise AssertionError("a live copy and its staged frame exceeded the cap")
                assert frame.shape == (window, 1)
                assert frame.iat[-1, 0] == 40_959
    """, host_cap_library, pages=917_504 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]


def test_known_overcommit_refuses_before_requesting_later_arrow_capsules(host_cap_library):
    import os
    from test.host_cap import run_capped

    result = run_capped("""
        import numpy as np
        from volas import DataFrame
        calls = []
        class Later:
            def __arrow_c_array__(self, schema=None):
                calls.append(schema)
                raise AssertionError("unreachable producer")
        values = np.arange(8_000, dtype=np.float64)
        assert values.nbytes == 64_000 and cap == 98_304
        try:
            DataFrame({"x": values, "y": values, "later": Later()})
        except MemoryError as error:
            assert "frame input bytes" in str(error)
        else:
            raise AssertionError("two independent owned columns exceeded the cap")
        assert calls == []
    """, host_cap_library, pages=98_304 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]



def test_label_uniqueness_uses_the_frame_build_ceiling_for_dict_and_pandas(host_cap_library):
    import os
    from test.host_cap import run_capped

    result = run_capped("""
        import numpy as np
        import pandas as pd
        from volas import DataFrame
        n = 30_000
        values = np.arange(n, dtype=np.int64)
        labels = values * 2
        assert values.nbytes + labels.nbytes == 480_000 < cap == 786_432
        for build in (lambda index: DataFrame({"x": values}, index=index),
                      lambda index: DataFrame.from_pandas(pd.DataFrame({"x": values}, index=index))):
            frame = build(labels)
            assert frame.at[2, "x"] == 1
            assert frame.at[59_998, "x"] == 29_999
            # Interior inversion forces a uniqueness table. Its hash table
            # exceeds the remaining budget beside the 480,000 live bytes.
            unordered = labels.copy()
            unordered[10:12] = unordered[10:12][::-1]
            assert 2 * values.nbytes + n * 8 < cap < 2 * values.nbytes + 65_536 * 9
            try:
                build(unordered)
            except MemoryError as error:
                assert str(cap) in str(error), error
            else:
                raise AssertionError("index construction escaped the admission ceiling")
    """, host_cap_library, pages=786_432 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]

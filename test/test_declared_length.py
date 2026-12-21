"""An input can declare a length no memory backs: a `range(2**50)`, a zero-stride
(broadcast) NumPy array, a class whose `__len__` claims more items than it holds, a
pickle state carrying any of them. volas reads such an input before it reserves for
it: items of another kind are refused as that kind, and storage past the host's
physical memory is refused with `MemoryError` naming its bytes — never an allocation
the host refuses (the process aborts) or grants and kills it touching (overcommit).
Every probe runs in a fresh interpreter killed past 2 GiB resident, so a regression
ends that child, never the host; the child must exit normally."""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import volas

_RSS_LIMIT = 2 << 30
N, Z = 2**50, 2**35  # as the prelude names them
_ROOT = Path(__file__).resolve().parent.parent

_PRELUDE = """
import tempfile
import numpy as np, volas, volas_rs
from numpy.lib.stride_tricks import as_strided
from volas import DataFrame
N = 2**50
R = range(N)
Z = 2**35
df = DataFrame({'a': [1., 2., 3.], 'b': [4., 5., 6.]})
s = df['a']
def zero_stride(dtype, n=2**45):
    return as_strided(np.zeros(1, dtype), (n,), (0,))
B, M, F = zero_stride('int64'), zero_stride('bool'), zero_stride('float64')
class Lying:
    '''A few items behind a claimed length (2**50 unless told).'''
    def __init__(self, *items, length=N):
        self.items, self.length = items, length
    def __len__(self):
        return self.length
    def __getitem__(self, i):
        return self.items[i]
with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False) as CSV:
    CSV.write('a,b\\n1,2\\n')
unpickle, (st,) = DataFrame({'a': [1., 2.]}, index=['x', 'y']).__reduce__()[:2]
def outcome(call):
    try:
        call()
    except BaseException as error:
        print(f"{type(error).__name__}: {error}")
    else:
        print("returned")
"""


def _rss(pid):
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
    text = out.strip()
    if not text.isdigit():
        raise RuntimeError(f"unexpected ps output: {out!r}")
    return int(text) * 1024


def _outcome(code, timeout=120):
    """What `code` (a `outcome(...)` call after the prelude) printed, run in a fresh
    interpreter killed once it holds more than 2 GiB resident or outlives `timeout`."""
    child = subprocess.Popen([sys.executable, "-c", _PRELUDE + code], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, cwd=_ROOT)
    deadline, peak = time.monotonic() + timeout, 0
    while child.poll() is None:
        try:
            rss = _rss(child.pid)
        except (subprocess.CalledProcessError, RuntimeError) as exc:
            if child.poll() is not None:
                break
            child.kill()
            child.communicate(timeout=5)
            pytest.fail(
                f"cannot measure child RSS (ps unavailable: {exc}): "
                "refusing to run an unbounded admission probe"
            )
        except OSError as exc:
            child.kill()
            child.communicate(timeout=5)
            pytest.fail(
                f"cannot measure child RSS (ps unavailable: {exc}): "
                "refusing to run an unbounded admission probe"
            )
        peak = max(peak, rss)
        if peak > _RSS_LIMIT or time.monotonic() > deadline:
            child.kill()
            child.communicate()
            pytest.fail(f"the input was materialized: killed at {peak} bytes resident")
        time.sleep(0.02)
    out, err = child.communicate()
    assert child.returncode == 0, (child.returncode, err[-2000:])
    return out.strip()


_HOST = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _refused(code, count, size, storage, held=0, *, used=0):
    """`code` raised `MemoryError` for `count` items of `size` bytes, plus `held` bytes
    the items read so far hold past their slots, past the host."""
    out = _outcome(code)
    charged = count * size + held
    assert charged > _HOST
    avail = _HOST - used
    expected = (
        f"MemoryError: cannot reserve {storage}: {charged} bytes requested "
        f"({charged} additional reserved bytes needed, {avail} available under "
        f"the host's physical memory of {_HOST} bytes)"
    )
    assert out == expected, out


def _parse_refused(line, storage):
    match = re.fullmatch(
        rf"MemoryError: cannot reserve {re.escape(storage)}: (\d+) bytes requested "
        rf"\((\d+) additional reserved bytes needed, (\d+) available under "
        rf"the host's physical memory of {_HOST} bytes\)",
        line,
    )
    assert match is not None, line
    charged, additional, available = map(int, match.groups())
    assert charged == additional > _HOST, line
    assert available == _HOST, line
    return charged


def _refused_scaled(code, count_1, count_2, size, storage, rescale, bitmap_1=0, bitmap_2=0):
    """`code` raised `MemoryError` at both `count_1` and `count_2` (after `rescale` in the
    same child): M20 excludes O(1) owner headers, leaving the exact payload delta."""
    lines = _outcome(f"{code}\n{rescale}\n{code}").splitlines()
    assert len(lines) == 2, lines
    charged_1 = _parse_refused(lines[0], storage)
    charged_2 = _parse_refused(lines[1], storage)
    payload_1 = count_1 * size + bitmap_1
    payload_2 = count_2 * size + bitmap_2
    assert charged_2 - charged_1 == payload_2 - payload_1, (charged_1, charged_2)
    header_1 = charged_1 - payload_1
    header_2 = charged_2 - payload_2
    assert header_1 == header_2, (header_1, header_2)
    assert header_1 == 0, header_1


# A sequence whose first item is of the kind read, declaring 2**50 items: refused by
# the bytes those items would take (a position or a row number is 8 bytes, a `String`
# 24 plus the text it holds), before anything is reserved.
@pytest.mark.parametrize(("code", "size", "storage", "held"), [
    ("outcome(lambda: df.iloc[R])", 8, "row positions", 0),
    ("outcome(lambda: df.iloc[R, 0])", 8, "row positions", 0),
    ("outcome(lambda: df.drop(R))", 8, "labels", 0),
    ("outcome(lambda: df.iloc.__setitem__((R, 0), 1.0))", 8, "row positions", 0),
    ("outcome(lambda: DataFrame({'a': [1.]}, columns=Lying('a')))", 24, "column labels", 1),
    ("outcome(lambda: df.to_string(columns=Lying('a')))", 24, "column labels", 1),
    ("outcome(lambda: df.to_csv(columns=Lying('a')))", 24, "column labels", 1),
    ("outcome(lambda: df.fill_into(np.zeros((3, 1)), columns=Lying('a')))", 24, "column labels", 1),
    ("outcome(lambda: df[Lying('a')])", 24, "column labels", 1),
    ("outcome(lambda: df.loc[:, Lying('a')])", 8, "column positions", 0),
    ("outcome(lambda: df.drop(Lying('a'), axis=1))", 24, "labels", 1),
    ("outcome(lambda: df.iloc[Lying(0)])", 8, "row positions", 0),
    ("outcome(lambda: df.iloc[Lying(True)])", 1, "mask values", 0),
    ("outcome(lambda: s[Lying(True)])", 1, "mask values", 0),
    ("outcome(lambda: volas.read_csv(CSV.name, parse_dates=Lying('a')))", 24, "column labels", 1),
    ("outcome(lambda: volas.read_csv(CSV.name, na_values=Lying('a')))", 24, "missing-value markers", 1),
    ("outcome(lambda: volas_rs._directive_facts('ma:3', columns=Lying('close')))", 24, "column labels", 5),
    ("outcome(lambda: DataFrame({'a': [1.]}, window=5, max_lookback=Lying('ma:3')))", 24, "lookback directives", 4),
    ("import pandas as pd\n"
     "class _M:\n"
     "    def to_numpy(self): return Lying(False)\n"
     "class _S:\n"
     "    dtype = pd.Int64Dtype()\n"
     "    def isna(self): return _M()\n"
     "class _P:\n"
     "    columns = ['a']; index = pd.RangeIndex(1)\n"
     "    def __getitem__(self, _): return _S()\n"
     "outcome(lambda: DataFrame.from_pandas(_P()))", 1, "missing-value flags", 0),
])
def test_a_declared_sequence_past_the_host_is_refused_before_any_reservation(code, size, storage, held):
    # `df.drop(..., axis=1)` allocates the 2-column flag vector (1 AR7 64 KiB quantum)
    # on the shared ledger before reading `labels`.
    used = 65_536 if "axis=1" in code else 0
    _refused(code, 2**50, size, storage, held, used=used)


def test_text_is_charged_with_the_bytes_it_holds():
    # the slots of these names fit the host by 8 bytes; the 16 bytes of text the first
    # name holds do not (only the slot was charged before: the names were then read)
    count = _HOST // 24
    assert count * 24 <= _HOST < count * 24 + 16
    _refused(f"outcome(lambda: df.to_csv(columns=Lying('z' * 16, length={count})))", count, 24, "column labels", 16)


# Positions and labels are converted one at a time: no Python object is kept per item,
# so what they hold is what was charged (8 bytes a position), not several times that.
@pytest.mark.parametrize("call", ["frame.iloc[items]", "frame.drop(items)"])
def test_positions_and_labels_hold_only_their_converted_values(call):
    code = f"""
import resource
n = 4_000_000
frame = DataFrame({{'a': np.arange(n, dtype=float)}})
items = range(n)
held = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
{call}
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - held) / n)
"""
    per_item = float(_outcome(code)) * (1 if sys.platform == "darwin" else 1024)  # Linux counts KiB
    assert per_item < 32, per_item


# A range of integers is no sequence of labels, flags or names: it is refused as that
# kind on its first item, whatever length it declares (it aborted the process before).
@pytest.mark.parametrize(("code", "error"), [
    ("outcome(lambda: df[R])", "KeyError"),
    ("outcome(lambda: df.drop(R, axis=1))", "TypeError"),
    ("outcome(lambda: DataFrame({'a': [1.]}, columns=R))", "TypeError"),
    ("outcome(lambda: df.to_string(columns=R))", "TypeError"),
    ("outcome(lambda: df.to_csv(columns=R))", "TypeError"),
    ("outcome(lambda: df.fill_into(np.zeros((3, 1)), columns=R))", "TypeError"),
    ("outcome(lambda: volas_rs._directive_facts('ma:3', columns=R))", "TypeError"),
    ("import pandas as pd\n"
     "class _M:\n"
     "    def to_numpy(self): return R\n"
     "class _S:\n"
     "    dtype = pd.Int64Dtype()\n"
     "    def isna(self): return _M()\n"
     "class _P:\n"
     "    columns = ['a']; index = pd.RangeIndex(1)\n"
     "    def __getitem__(self, _): return _S()\n"
     "outcome(lambda: DataFrame.from_pandas(_P()))", "TypeError"),
])
def test_a_range_of_another_kind_is_refused_on_its_first_item(code, error):
    assert _outcome(code).startswith(error)


def test_a_length_past_py_ssize_t_propagates_its_own_overflow():
    # `len(range(2**64))` overflows `Py_ssize_t`: no sequence of positions (the
    # selector's other forms are tried), and the error itself for labels
    assert _outcome("outcome(lambda: df.iloc[range(2**64)])").startswith("TypeError: iloc row selector")
    assert _outcome("outcome(lambda: df.drop(range(2**64)))").startswith("OverflowError")


def test_a_count_past_the_address_space_is_refused_like_any_other():
    # 2**62 eight-byte items overflowed the capacity computation (a PanicException)
    _refused("outcome(lambda: df.drop(range(2**62)))", 2**62, 8, "labels")
    _refused("outcome(lambda: df.fill_into(np.zeros((3, 1)), columns=Lying('a', length=2**62)))", 2**62, 24, "column labels", 1)


# A zero-stride array declares 2**45 cells over one element of memory: its values are
# admitted before they are read, wherever NumPy values enter.
@pytest.mark.parametrize(("code", "size"), [
    *[(f"outcome(lambda: DataFrame({{'a': zero_stride('{dt}')}}))", size)
      for dt, size in [("f8", 8), ("f4", 4), ("i8", 8), ("i4", 4), (">f8", 8), (">i8", 8), ("M8[ns]", 8)]],
    ("outcome(lambda: DataFrame({'a': zero_stride('u8')}))", 8),
    ("outcome(lambda: DataFrame({'a': zero_stride('u4')}))", 8),
    ("outcome(lambda: DataFrame({'a': zero_stride('u1')}))", 8),
    ("outcome(lambda: DataFrame({'a': zero_stride('bool')}))", 1),
    ("outcome(lambda: DataFrame({'a': [1.]}, index=B))", 8),
    ("outcome(lambda: DataFrame({'a': [1.]}, index=zero_stride('M8[ns]')))", 8),
    ("outcome(lambda: df[M])", 1),
    ("outcome(lambda: df.iloc.__setitem__((M, 0), 1.0))", 1),
    ("outcome(lambda: df.__setitem__('c', F))", 8),
    ("outcome(lambda: s.isin(F))", 8),
    ("outcome(lambda: df.append(DataFrame({'a': F, 'b': F})))", 8),
])
def test_a_zero_stride_array_past_the_host_is_refused_before_it_is_read(code, size):
    count_1, count_2 = 2**45, 2**46
    mask_only = "df[M]" in code or "(M, 0)" in code
    has_bitmap = "'M8[ns]'" in code
    storage = "isin values" if "s.isin(" in code else "NumPy values"
    if mask_only:
        _refused(code, count_1, size, storage)
        return
    rescale = (
        f"def zero_stride(dtype, n={count_2}):\n"
        "    return as_strided(np.zeros(1, dtype), (n,), (0,))\n"
        "B, M, F = zero_stride('int64'), zero_stride('bool'), zero_stride('float64')"
    )
    _refused_scaled(
        code, count_1, count_2, size, storage, rescale,
        bitmap_1=count_1 // 8 if has_bitmap else 0,
        bitmap_2=count_2 // 8 if has_bitmap else 0,
    )


# Int64 positions are read where the array holds them, straight into the positions they
# name: the one buffer admitted (and refused) is the positions' own.
@pytest.mark.parametrize("code", [
    "outcome(lambda: df.iloc[B])",
    "outcome(lambda: df.iloc.__setitem__((B, 0), 1.0))",
])
def test_zero_stride_positions_past_the_host_are_refused_before_they_are_read(code):
    _refused(code, 2**45, 8, "row positions")


# A non-integral float64 array holds no integer labels of `loc`, and an int64 array is no
# mask or label list of `s[]`: each is refused on its first item without reading the claimed
# length. Int64 and integral float64 zero-stride arrays passed to `df.loc[...]` are 1-D label
# sequences whose claimed length is refused by memory admission before allocation.
@pytest.mark.parametrize(("code", "error"), [
    ("outcome(lambda: df.loc[as_strided(np.array([0.5]), (2**45,), (0,))])", "KeyError"),
    ("outcome(lambda: s[B])", "KeyError"),
    ("outcome(lambda: s.__setitem__(B, 1.0))", "TypeError: Series assignment takes a boolean mask or an integer position"),
])
def test_a_zero_stride_array_of_another_kind_is_refused_on_its_first_item(code, error):
    assert _outcome(code).startswith(error)


def test_a_zero_stride_label_array_past_the_host_is_refused_before_allocation():
    _refused("outcome(lambda: df.loc[B])", 2**45, 8, "row labels")
    _refused("outcome(lambda: df.loc[F])", 2**45, 8, "row labels")
    _refused("outcome(lambda: df.loc.__setitem__((B, 'a'), 1.0))", 2**45, 8, "row labels")
    _refused("outcome(lambda: s.loc[B])", 2**45, 8, "row labels")


_SHAPED = '''
class Shaped:
    """An array-like (no NumPy array) of `dtype` declaring Z cells it never expands."""
    ndim = 1
    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)
    def __len__(self):
        return Z
    def __array__(self, dtype=None, copy=None):
        raise AssertionError("expanded")
    def astype(self, dtype):
        raise AssertionError("expanded")
    def tolist(self):
        raise AssertionError("expanded")
'''


# Inputs Python or NumPy itself would expand — a `range` or another sequence read as a
# list, an `object` array's `tolist()`, a masked array's mask and data, a datetime
# array in the other byte order, an array-like's own conversion — are admitted by their
# declared length before any of that runs: 2**35 cells of 8 bytes are past the 128 GiB
# host this suite runs on.
@pytest.mark.parametrize(("code", "count", "size", "storage"), [
    ("outcome(lambda: DataFrame({'a': range(Z)}))", Z, 8, "int64 values"),
    ("outcome(lambda: DataFrame({'a': R}))", N, 8, "int64 values"),
    ("outcome(lambda: df.__setitem__('c', range(Z)))", Z, 8, "int64 values"),
    ("outcome(lambda: s.isin(range(Z)))", Z, 8, "isin values"),
    ("outcome(lambda: s.isin(zero_stride('O', Z)))", Z, 8, "isin values"),
    ("outcome(lambda: DataFrame({'a': [1.]}, index=range(Z)))", Z, 8, "int64 values"),
    *[(f"outcome(lambda: {call})", Z, 8, "NumPy values") for call in [
        "DataFrame({'a': zero_stride('>M8[ns]', Z)})",
        "df.__setitem__('c', zero_stride('>M8[ns]', Z))",
        "DataFrame({'a': [1.]}, index=zero_stride('>M8[ns]', Z))",
        "DataFrame({'a': zero_stride('O', Z)})",
        "df.__setitem__('c', zero_stride('O', Z))",
        "s + zero_stride('O', Z)",
        "DataFrame({'a': zero_stride('i2', Z)})",
        "DataFrame({'a': zero_stride('U1', Z)})",
        "DataFrame({'a': Shaped('M8[ns]')})",
        "DataFrame({'a': Shaped('u2')})",
        "DataFrame({'a': Shaped('u8')})",
        "DataFrame({'a': Shaped('O')})",
        "volas.Timestamp('2020-01-01') < zero_stride('M8[s]', Z)",
        "volas.Timestamp('2020-01-01') == zero_stride('O', Z)",
    ]],
    ("import pandas as pd\n"
     "class _S:\n"
     "    dtype = pd.Int64Dtype()\n"
     "    def __len__(self): return Z\n"
     "    def isna(self): return pd.Series([True])\n"
     "    def tolist(self): raise AssertionError('expanded')\n"
     "class _P:\n"
     "    columns = ['a']; index = pd.RangeIndex(1)\n"
     "    def __getitem__(self, _): return _S()\n"
     "outcome(lambda: DataFrame.from_pandas(_P()))", Z, 8, "column values"),
    ("outcome(lambda: DataFrame({'a': np.ma.array(zero_stride('f8', Z))}))", Z, 9, "NumPy values"),
    ("outcome(lambda: DataFrame({'a': np.ma.array(zero_stride('f8', Z), mask=zero_stride('bool', Z))}))", Z, 9, "NumPy values"),
])
def test_what_python_or_numpy_would_expand_is_admitted_first(code, count, size, storage):
    has_bitmap = "'>M8[ns]'" in code or "np.ma.array" in code
    has_buffer = has_bitmap or "'i2'" in code
    if not has_buffer:
        _refused(_SHAPED + code, count, size, storage)
        return
    count_2 = count * 2
    _refused_scaled(
        _SHAPED + code, count, count_2, size, storage, f"Z = {count_2}",
        bitmap_1=count // 8 if has_bitmap else 0,
        bitmap_2=count_2 // 8 if has_bitmap else 0,
    )


def test_a_mask_of_another_length_is_refused_before_the_values_expand():
    code = """
import pandas as pd
class _S:
    dtype = pd.Int64Dtype()
    def __len__(self): return 2
    def isna(self): return pd.Series([True])
    def tolist(self): return [1, 2]
class _P:
    columns = ['a']
    index = pd.RangeIndex(2)
    def __getitem__(self, _): return _S()
outcome(lambda: DataFrame.from_pandas(_P()))
"""
    assert _outcome(code).startswith("ValueError")


def test_ordinary_inputs_keep_their_columns():
    big = 2**63 - 1
    assert volas.DataFrame({"a": range(3)})["a"].to_list() == [0, 1, 2]
    assert volas.DataFrame({"a": range(0)})["a"].dtype == "float64"
    with pytest.raises(OverflowError, match="does not fit int64"):
        volas.DataFrame({"a": range(big, big + 2)})
    swapped = volas.DataFrame({"a": np.array([1, 2], ">M8[s]")})["a"]
    assert swapped.to_list() == volas.DataFrame({"a": np.array([1, 2], "M8[s]")})["a"].to_list()
    masked = volas.DataFrame({"a": np.ma.array([1.0, 2.0], mask=[False, True])})["a"]
    assert masked.isna().to_list() == [False, True]
    assert volas.DataFrame({"a": np.array([1, 2], "i2")})["a"].to_list() == [1, 2]
    assert volas.DataFrame({"a": np.array([1.5, None], object)})["a"].isna().to_list() == [False, True]
    with pytest.raises(TypeError) as refused:
        volas.DataFrame({"a": np.ma.array(np.zeros(2, "f8,f8"))})
    assert str(refused.value) == "NumPy byte-string and void values hold bytes, and bytes have no volas dtype"


def test_a_zero_stride_array_past_the_host_is_never_materialized_by_overcommit():
    # 2**40 float64 cells: 8 TiB the allocator would grant, then the host would kill
    count_1, count_2 = 2**40, 2**41
    lines = _outcome(
        f"outcome(lambda: DataFrame({{'a': zero_stride('f8', {count_1})}}))\n"
        f"outcome(lambda: DataFrame({{'a': zero_stride('f8', {count_2})}}))"
    ).splitlines()
    assert len(lines) == 2, lines
    charged_1 = _parse_refused(lines[0], "NumPy values")
    charged_2 = _parse_refused(lines[1], "NumPy values")
    assert charged_2 - charged_1 == (count_2 - count_1) * 8, (charged_1, charged_2)
    assert charged_1 - count_1 * 8 == charged_2 - count_2 * 8


# A pickle state is input like any other: an untrusted one naming `range(2**50)` or a
# zero-stride array where labels, names or column data belong is refused, not aborted.
@pytest.mark.parametrize(("edit", "expected"), [
    ("st['index'] = dict(st['index'], labels=R)", "TypeError"),
    ("st['columns'] = R", "TypeError"),
    ("st['index'] = dict(st['index'], labels=Lying('x'))",
     f"MemoryError: cannot reserve index labels: {N * 8} bytes requested "
     f"({N * 8} additional reserved bytes needed, {_HOST} available under "
     f"the host's physical memory of {_HOST} bytes)"),
    ("st['columns'] = Lying(('a', ('float64', np.array([1., 2.]), None)))",
     f"MemoryError: cannot reserve column labels: {N * 8} bytes requested "
     f"({N * 8} additional reserved bytes needed, {_HOST} available under "
     f"the host's physical memory of {_HOST} bytes)"),
    ("st['columns'] = [('a', ('float64', F, None))]",
     f"MemoryError: cannot reserve NumPy values: {2**45 * 8} bytes requested "
     f"({2**45 * 8} additional reserved bytes needed, {_HOST - 65_536} available under "
     f"the host's physical memory of {_HOST} bytes)"),
    ("st['columns'] = [('a', ('int64', B, M))]",
     f"MemoryError: cannot reserve NumPy values: {2**45 * 8} bytes requested "
     f"({2**45 * 8} additional reserved bytes needed, {_HOST - 65_536} available under "
     f"the host's physical memory of {_HOST} bytes)"),
    ("st['columns'] = [('a', ('str', Lying('a'), None))]",
     f"MemoryError: cannot reserve pickle strings: {N * 8} bytes requested "
     f"({N * 8} additional reserved bytes needed, {_HOST} available under "
     f"the host's physical memory of {_HOST} bytes)"),
])
def test_a_pickle_state_declaring_lengths_without_memory_is_refused(edit, expected):
    code = f"{edit}\noutcome(lambda: unpickle(st))"
    assert _outcome(code).startswith(expected)


def test_the_pickle_stream_that_aborted_the_interpreter_is_refused():
    code = """
import pickle
f, (st,) = DataFrame({'a': [1., 2.]}, index=['x', 'y']).__reduce__()[:2]
st['index']['labels'] = range(2**50)
class Payload:
    def __reduce__(self):
        return (f, (st,))
outcome(lambda: pickle.loads(pickle.dumps(Payload())))
"""
    assert _outcome(code).startswith("TypeError")


def test_sequences_keep_their_reading():
    # a str is no sequence of names, a non-sequence is no sequence, an item's own
    # error propagates, and a length without `__len__` (TypeError) declares nothing
    frame = volas.DataFrame({"a": [1.0], "b": [2.0]})
    with pytest.raises(TypeError, match="Can't extract `str` to `Vec`") as raised:
        frame.to_string(columns="a")
    assert raised.value.__notes__ == ["while processing 'columns'"]
    with pytest.raises(TypeError, match="'int' object is not an instance of 'Sequence'") as raised:
        frame.to_csv(columns=3)
    assert raised.value.__notes__ == ["while processing 'columns'"]

    class Raising:
        def __len__(self):
            return 2

        def __getitem__(self, i):
            raise ValueError("item refused")

    with pytest.raises(ValueError, match="item refused"):
        frame.to_string(columns=Raising())

    class Lengthless:
        def __getitem__(self, i):
            if i < 2:
                return "ab"[i]
            raise IndexError(i)

    assert frame.to_csv(columns=Lengthless(), index=False) == "a,b\n1.0,2.0\n"
    assert frame.drop([], axis=1).columns == ["a", "b"]
    # past the first reservation the vector grows with the items read
    many = [f"c{i}" for i in range(5000)]
    wide = volas.DataFrame({name: [0.0] for name in many})
    assert wide.to_string(columns=many) == wide.to_string()
    assert wide.drop([*many[1:]], axis=1).columns == ["c0"]
    for dtype in ("u1", "u2", "u4", ">u2"):
        assert np.array_equal(volas.DataFrame({"a": np.arange(3, dtype=dtype)})["a"].to_numpy(), [0, 1, 2])

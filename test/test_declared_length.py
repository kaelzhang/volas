"""An input can declare a length no memory backs: a `range(2**50)`, a zero-stride
(broadcast) NumPy array, a class whose `__len__` claims more items than it holds, a
pickle state carrying any of them. volas reads such an input before it reserves for
it: items of another kind are refused as that kind, and storage past the host's
physical memory is refused with `MemoryError` naming its bytes — never an allocation
the host refuses (the process aborts) or grants and kills it touching (overcommit).
Every probe runs in a fresh interpreter killed past 2 GiB resident, so a regression
ends that child, never the host; the child must exit normally."""

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import volas

_RSS_LIMIT = 2 << 30
_ROOT = Path(__file__).resolve().parent.parent

_PRELUDE = """
import tempfile
import numpy as np, volas, volas_rs
from numpy.lib.stride_tricks import as_strided
from volas import DataFrame
N = 2**50
R = range(N)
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
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.split()
    return int(out[0]) * 1024 if out else 0


def _outcome(code, timeout=120):
    """What `code` (a `outcome(...)` call after the prelude) printed, run in a fresh
    interpreter killed once it holds more than 2 GiB resident or outlives `timeout`."""
    child = subprocess.Popen([sys.executable, "-c", _PRELUDE + code], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, cwd=_ROOT)
    deadline, peak = time.monotonic() + timeout, 0
    while child.poll() is None:
        peak = max(peak, _rss(child.pid))
        if peak > _RSS_LIMIT or time.monotonic() > deadline:
            child.kill()
            child.communicate()
            pytest.fail(f"the input was materialized: killed at {peak} bytes resident")
        time.sleep(0.02)
    out, err = child.communicate()
    assert child.returncode == 0, (child.returncode, err[-2000:])
    return out.strip()


def _refused(code, count, size, storage):
    """`code` raised `MemoryError` for `count` items of `size` bytes past the host."""
    out = _outcome(code)
    host = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    assert count * size > host
    expected = f"MemoryError: cannot reserve {count} {storage}: {count * size} bytes exceed the host's physical memory of {host} bytes"
    assert out == expected, out


# A sequence whose first item is of the kind read, declaring 2**50 items: refused by
# the bytes those items would take (a `Bound` / `Py` object pointer is 8 bytes, a
# `String` 24), before anything is reserved.
@pytest.mark.parametrize(("code", "size", "storage"), [
    ("outcome(lambda: df.iloc[R])", 8, "row positions"),
    ("outcome(lambda: df.iloc[R, 0])", 8, "row positions"),
    ("outcome(lambda: df.drop(R))", 8, "labels"),
    ("outcome(lambda: df.drop(R, axis=1))", 8, "labels"),
    ("outcome(lambda: df.iloc.__setitem__((R, 0), 1.0))", 8, "row positions"),
    ("outcome(lambda: DataFrame({'a': [1.]}, columns=Lying('a')))", 24, "column labels"),
    ("outcome(lambda: df.to_string(columns=Lying('a')))", 24, "column labels"),
    ("outcome(lambda: df.to_csv(columns=Lying('a')))", 24, "column labels"),
    ("outcome(lambda: df.fill_into(np.zeros((3, 1)), columns=Lying('a')))", 24, "column labels"),
    ("outcome(lambda: df[Lying('a')])", 24, "column labels"),
    ("outcome(lambda: df.loc[:, Lying('a')])", 24, "column labels"),
    ("outcome(lambda: df.iloc[Lying(0)])", 8, "row positions"),
    ("outcome(lambda: df.iloc[Lying(True)])", 1, "mask values"),
    ("outcome(lambda: s[Lying(True)])", 1, "mask values"),
    ("outcome(lambda: volas.read_csv(CSV.name, parse_dates=Lying('a')))", 24, "column labels"),
    ("outcome(lambda: volas.read_csv(CSV.name, na_values=Lying('a')))", 24, "missing-value markers"),
    ("outcome(lambda: volas_rs._directive_facts('ma:3', columns=Lying('close')))", 24, "column labels"),
    ("outcome(lambda: DataFrame({'a': [1.]}, window=5, max_lookback=Lying('ma:3')))", 24, "lookback directives"),
    ("outcome(lambda: DataFrame({'a': (R, [False], 'int64')}))", 8, "int64 values"),
    ("outcome(lambda: DataFrame({'a': ([1], Lying(False), 'int64')}))", 1, "missing-value flags"),
])
def test_a_declared_sequence_past_the_host_is_refused_before_any_reservation(code, size, storage):
    _refused(code, 2**50, size, storage)


# A range of integers is no sequence of labels, flags or names: it is refused as that
# kind on its first item, whatever length it declares (it aborted the process before).
@pytest.mark.parametrize(("code", "error"), [
    ("outcome(lambda: df[R])", "KeyError"),
    ("outcome(lambda: DataFrame({'a': [1.]}, columns=R))", "TypeError"),
    ("outcome(lambda: df.to_string(columns=R))", "TypeError"),
    ("outcome(lambda: df.to_csv(columns=R))", "TypeError"),
    ("outcome(lambda: df.fill_into(np.zeros((3, 1)), columns=R))", "TypeError"),
    ("outcome(lambda: volas_rs._directive_facts('ma:3', columns=R))", "TypeError"),
    ("outcome(lambda: DataFrame({'a': ([1.0], R, 'Int64')}))", "TypeError"),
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
    _refused("outcome(lambda: df.fill_into(np.zeros((3, 1)), columns=Lying('a', length=2**62)))", 2**62, 24, "column labels")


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
    ("outcome(lambda: df.iloc[B])", 8),
    ("outcome(lambda: df[M])", 1),
    ("outcome(lambda: df.iloc.__setitem__((B, 0), 1.0))", 8),
    ("outcome(lambda: df.iloc.__setitem__((M, 0), 1.0))", 1),
    ("outcome(lambda: df.__setitem__('c', F))", 8),
    ("outcome(lambda: s.isin(F))", 8),
    ("outcome(lambda: df.append(DataFrame({'a': F, 'b': F})))", 8),
])
def test_a_zero_stride_array_past_the_host_is_refused_before_it_is_read(code, size):
    _refused(code, 2**45, size, "NumPy values")


# An int64 array is no mask and no label list of `loc` / `s[]`: it was read as a mask
# at its declared length (aborting); now its first item settles that it is none.
@pytest.mark.parametrize(("code", "error"), [
    ("outcome(lambda: df.loc[B])", "KeyError"),
    ("outcome(lambda: s[B])", "KeyError"),
    ("outcome(lambda: s.__setitem__(B, 1.0))", "TypeError: Series assignment takes a boolean mask or an integer position"),
])
def test_a_zero_stride_array_of_another_kind_is_refused_on_its_first_item(code, error):
    assert _outcome(code).startswith(error)


def test_a_zero_stride_array_past_the_host_is_never_materialized_by_overcommit():
    # 2**40 float64 cells: 8 TiB the allocator would grant, then the host would kill
    _refused("outcome(lambda: DataFrame({'a': zero_stride('f8', 2**40)}))", 2**40, 8, "NumPy values")


# A pickle state is input like any other: an untrusted one naming `range(2**50)` or a
# zero-stride array where labels, names or column data belong is refused, not aborted.
@pytest.mark.parametrize(("edit", "expected"), [
    ("st['index'] = dict(st['index'], labels=R)", "TypeError"),
    ("st['names'] = R", "TypeError"),
    ("st['index'] = dict(st['index'], labels=Lying('x'))", "MemoryError: cannot reserve 1125899906842624 index labels"),
    ("st['names'] = Lying('a')", "MemoryError: cannot reserve 1125899906842624 column labels"),
    ("st['columns'] = [('float64', F, None)]", "MemoryError: cannot reserve 35184372088832 NumPy values"),
    ("st['columns'] = [('int64', B, M)]", "MemoryError: cannot reserve 35184372088832 NumPy values"),
    ("st['columns'] = [('str', Lying('a'), None)]", "MemoryError: cannot reserve 1125899906842624 str values"),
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

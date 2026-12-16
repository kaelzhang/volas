"""Admission of a pandas nullable array's private buffers.

A pandas ``Int64`` / ``boolean`` array keeps its values in ``_data`` and its missing
flags in ``_mask``; volas reads both buffers directly. Those attributes are plain,
writable NumPy arrays, so before a byte is read volas checks that both are 1-D, that
they hold one entry per declared row, and that ``_data`` has a fixed-width layout volas
reads directly. Every entry point — ``DataFrame(dict)``, ``df[name] = values`` and
``DataFrame.from_pandas`` — gives the same ``TypeError`` / ``ValueError``; none reads
past a buffer or panics. Each probe runs in a child process, so an unchecked read that
kills the process fails the test instead of the run.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PROBE = r'''
import numpy as np, pandas as pd, volas
INT64 = 'pd.array([1, 2, None, 4, 5, 6], dtype="Int64")'           # six rows, the third missing
BOOLEAN = 'pd.array([True, False, None, True, True, False], dtype="boolean")'

def tampered(arr):
    {tamper}
    return arr

def frame_dict():
    return volas.DataFrame({{"a": tampered(eval({made}))}})

def assign():
    df = volas.DataFrame({{"b": np.zeros({rows})}})
    df["a"] = tampered(eval({made}))
    return df

def from_pandas():
    # pandas refuses to build a frame around such buffers: swap them in afterwards
    pdf = pd.DataFrame({{"a": eval({made})}}, copy=False)
    tampered(pdf["a"].array)
    return volas.DataFrame.from_pandas(pdf)

try:
    df = {entry}()
except (TypeError, ValueError) as refused:
    print(type(refused).__name__ + ": " + str(refused))
else:
    print("read", df["a"].dtype, df["a"].to_list())
'''

ENTRIES = ['frame_dict', 'assign', 'from_pandas']
RANK = 'TypeError: column values must be a 1-D array'
LAYOUT = 'UnsupportedDTypeError: pandas masked array values must have a fixed-width numeric, bool or datetime64 dtype, not '


def outcome(tamper, entry, made='INT64', rows=6):
    probe = PROBE.format(tamper=tamper, made=made, rows=rows, entry=entry)
    done = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert done.returncode == 0, (done.returncode, done.stderr[-600:])
    return done.stdout.strip()


@pytest.mark.parametrize('entry', ENTRIES)
def test_two_dimensional_values_of_as_many_cells_are_refused_not_read_past(entry):
    # six cells as a (2, 3) block: read as six rows at the first axis's 24-byte stride,
    # rows four to six lie past the 48-byte buffer
    assert outcome('arr._data = np.arange(6, dtype="int64").reshape(2, 3)', entry) == RANK


@pytest.mark.parametrize('entry', ENTRIES)
def test_two_dimensional_values_beside_a_matching_flat_mask_are_refused(entry):
    # a (2, 65536) block beside a flat mask of all its cells: an unchecked read walks
    # 131072 rows at a 512 KiB stride, far outside the 1 MiB buffer
    tamper = 'arr._data = np.zeros((2, 1 << 16), "int64"); arr._mask = np.zeros(2 << 16, bool)'
    assert outcome(tamper, entry, rows=2 << 16) == RANK


@pytest.mark.parametrize(('entry', 'refusal'), [
    ('frame_dict', RANK),
    ('assign', RANK),
    # pandas itself cannot take such a column out of its frame (`len(arr)` fails)
    ('from_pandas', 'TypeError: len() of unsized object'),
])
def test_zero_dimensional_values_are_refused(entry, refusal):
    # a 0-D array has no first axis, so no stride to read rows at
    tamper = 'arr._data = np.array(7, dtype="int64"); arr._mask = np.zeros(1, bool)'
    assert outcome(tamper, entry, rows=1) == refusal


@pytest.mark.parametrize(('values', 'refusal'), [
    ('np.zeros(6, dtype=object)', LAYOUT + 'object'),
    ('np.zeros(6, dtype="U2")', LAYOUT + '<U2'),
    ('np.zeros(6, dtype="complex128")',
     'UnsupportedDTypeError: complex values have no volas dtype; take .real / .imag / abs() explicitly'),
    ('np.zeros(6, dtype="S3")', 'UnsupportedDTypeError: NumPy byte-string and void values hold bytes, and bytes have no volas dtype'),
])
@pytest.mark.parametrize('entry', ENTRIES)
def test_values_of_a_layout_not_read_directly_are_refused(values, refusal, entry):
    assert outcome(f'arr._data = {values}', entry, made='BOOLEAN') == refusal


@pytest.mark.parametrize('entry', ENTRIES)
def test_buffers_shorter_than_the_declared_rows_are_refused(entry):
    # the Series (or the pandas frame) declares six rows; the array's two buffers were
    # swapped for four entries each
    made = '"pd.Series(" + INT64 + ")"'
    tamper = ('held = getattr(arr, "array", arr); '
              'held._data = np.arange(4, dtype="int64"); held._mask = np.zeros(4, bool)')
    refusal = 'ValueError: pandas masked array has 4 values but declares 6 rows'
    assert outcome(tamper, entry, made=made) == refusal


@pytest.mark.parametrize('entry', ENTRIES)
def test_a_well_formed_nullable_array_still_reads_its_cells(entry):
    assert outcome('pass', entry) == 'read int64 [1, 2, <NA>, 4, 5, 6]'


LATER_COLUMN = r'''
import numpy as np, pandas as pd, pyarrow as pa, volas
arr = pd.array([1, 2, None, 4, 5, 6], dtype="Int64")

class Later:
    """A six-row Arrow column: planning it (its length or its Arrow array, whichever is
    read first) runs Python after `arr` was admitted and before `arr` is read."""
    planned = False
    def plan(self):
        if not self.planned:
            self.planned = True
            {change}
    def __len__(self):
        self.plan()
        return 6
    def __arrow_c_array__(self, requested_schema=None):
        self.plan()
        return pa.array([0.0] * 6).__arrow_c_array__(requested_schema)

try:
    df = volas.DataFrame({{"a": arr, "b": Later()}})
except (TypeError, ValueError) as refused:
    print(type(refused).__name__ + ": " + str(refused))
else:
    print("read", df["a"].to_list())
'''


@pytest.mark.parametrize(('change', 'refusal'), [
    # the six values become a (2, 3) block in place: read at the first axis's stride,
    # rows four to six lie past the buffer
    ('arr._data.resize((2, 3), refcheck=False)', RANK),
    # the 48-byte int64 buffer becomes six int32 values in 24 bytes
    ('arr._data.dtype = np.int32; arr._data.resize(6, refcheck=False)',
     'ValueError: pandas masked array values changed dtype after admission'),
])
def test_buffers_changed_after_admission_are_checked_again_before_reading(change, refusal):
    probe = LATER_COLUMN.format(change=change)
    done = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert done.returncode == 0, (done.returncode, done.stderr[-600:])
    assert done.stdout.strip() == refusal

"""How many rows a frame holds, and what happens past it.

A frame holds at most ``2**60 - 1`` rows: every row of its widest representation — an
8-byte value or label per row — then fits one allocation of at most ``isize::MAX``
bytes, the most NumPy and Rust can hold. Columns are backed by memory, so only a row
count that arrives without buffers can claim more: a zero-column Arrow batch, a
pickled range index, an empty frame's index. Each is refused with a ``ValueError``
before anything is sized by it. A frame at the limit exports and prints without a
crash: an allocation that cannot be made is a ``MemoryError``, never a
``PanicException`` (which is not an ``Exception``) or a dead process.

Every case runs in a fresh interpreter, so a regression is a failed assertion rather
than a crashed test session; no case allocates more than a few bytes.
"""

import os
import subprocess
import sys
import textwrap

import pytest

MAX_ROWS = (2**63 - 1) // 8

PRELUDE = '''
import faulthandler, pickle, struct
faulthandler.enable()
import numpy as np, pyarrow as pa, volas

def zero_column_table(*lengths):
    """A zero-column table of one batch per length: a zero-column batch has no buffers,
    so its declared length is any int64 — pyarrow validates it in full."""
    batches = []
    for n in lengths:
        b = pa.RecordBatch.from_struct_array(pa.array([{}] * 777, type=pa.struct([])))
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, b.schema) as w:
            w.write_batch(b)
        raw = sink.getvalue().to_pybytes()
        assert raw.count(struct.pack('<q', 777)) == 1
        t = pa.ipc.open_stream(raw.replace(struct.pack('<q', 777), struct.pack('<q', n))).read_all()
        t.validate(full=True)
        batches.extend(t.to_batches())
    return pa.Table.from_batches(batches, schema=pa.schema([]))

def outcome(thunk):
    try:
        return f'ok {thunk()!r}'[:200]
    except Exception as e:
        return f'{type(e).__name__}: {e}'
    except BaseException as e:
        return f'BASE {type(e).__name__}: {e}'
'''


def run(body):
    """Run `body` after the prelude in a fresh interpreter; its stdout lines."""
    code = PRELUDE + textwrap.dedent(body)
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, (done.returncode, done.stdout[-600:], done.stderr[-1200:])
    return done.stdout.splitlines()


def refusal(rows):
    return f'a frame holds at most {MAX_ROWS} rows, not {rows}'


@pytest.mark.parametrize('copy', [False, True])
@pytest.mark.parametrize('lengths', [(MAX_ROWS + 1,), (2**62,), (2**63 - 1,), (2**59, 2**59), (MAX_ROWS, 1)])
def test_a_zero_column_table_past_the_row_capacity_is_refused(lengths, copy):
    (line,) = run(f'''
        t = zero_column_table(*{lengths!r})
        print(outcome(lambda: volas.DataFrame.from_arrow(t, copy={copy}).shape))
    ''')
    assert line.startswith('ValueError: ') and line.endswith(refusal(sum(lengths))), line


@pytest.mark.parametrize('copy', [False, True])
def test_a_zero_column_table_at_the_row_capacity_is_admitted_and_never_crashes(copy):
    lines = run(f'''
        df = volas.DataFrame.from_arrow(zero_column_table({MAX_ROWS - 1}, 1), copy={copy})
        print(outcome(lambda: df.shape))
        print(outcome(lambda: df.to_numpy().shape))
        print(outcome(lambda: np.asarray(df).shape))
        print(outcome(lambda: df.to_numpy(dtype='float64').shape))
        print(outcome(lambda: df.copy().shape))
        print(outcome(lambda: df.tail(2).index[-1]))
        print(outcome(lambda: df.index))
        print(outcome(lambda: repr(df)))
        print(outcome(lambda: df.to_numpy(dtype='complex128')))
    ''')
    shape = f'ok ({MAX_ROWS}, 0)'
    assert lines[:5] == [shape] * 5, lines
    assert lines[5] == f'ok np.int64({MAX_ROWS - 1})', lines
    # Exporting all labels needs storage, past the host's memory: refused before any
    # reservation. The repr selects just the head and tail.
    host = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    assert lines[6] == (
        f"MemoryError: cannot reserve integer index labels: {MAX_ROWS * 8} bytes requested "
        f"({MAX_ROWS * 8} additional reserved bytes needed, {host} available under "
        f"the host's physical memory of {host} bytes)"
    ), lines
    assert lines[7].startswith("ok 'Empty DataFrame\\nColumns: []\\nIndex: [0, 1, 2, 3, 4, ...,"), lines
    # a 16-byte cell per row is more than NumPy shapes: NumPy's own refusal
    assert lines[8].startswith('ValueError: array is too big'), lines


def test_appended_rows_past_the_row_capacity_are_refused_without_mutation():
    lines = run(f'''
        full = volas.DataFrame.from_arrow(zero_column_table({MAX_ROWS}))
        print(outcome(lambda: full.append(volas.DataFrame.from_arrow(zero_column_table(1)))))
        print(outcome(lambda: full.shape))
        labelled = volas.DataFrame({{}}, index=[5, 6, 7])
        print(outcome(lambda: labelled.append(volas.DataFrame.from_arrow(zero_column_table({MAX_ROWS - 2})))))
        print(outcome(lambda: labelled.shape))
    ''')
    assert lines == [f'ValueError: {refusal(MAX_ROWS + 1)}', f'ok ({MAX_ROWS}, 0)',
                     f'ValueError: {refusal(MAX_ROWS + 1)}', 'ok (3, 0)'], lines


def test_a_pandas_range_index_past_the_row_capacity_is_refused():
    pytest.importorskip('pandas')
    lines = run(f'''
        import pandas as pd
        for n in ({MAX_ROWS}, {MAX_ROWS + 1}, {2**62}):
            print(outcome(lambda: volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(n))).shape))
    ''')
    assert lines == [f'ok ({MAX_ROWS}, 0)', f'ValueError: {refusal(MAX_ROWS + 1)}', f'ValueError: {refusal(2**62)}'], lines


def test_a_pickled_range_index_past_the_row_capacity_is_refused():
    lines = run(f'''
        df = volas.DataFrame.from_arrow(zero_column_table(3))
        unpickle, (state,) = df.__reduce__()
        for n in ({MAX_ROWS + 1}, {2**62}):
            print(outcome(lambda: unpickle({{**state, 'index': {{**state['index'], 'len': n}}}}).shape))
    ''')
    assert lines == [f'ValueError: {refusal(n)}' for n in (MAX_ROWS + 1, 2**62)], lines

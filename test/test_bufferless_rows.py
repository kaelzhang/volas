"""Row geometry can be much larger than any of its materialized outputs."""

import subprocess
import sys
import textwrap

import pytest


MAX_ROWS = (1 << 60) - 1


@pytest.mark.parametrize('height', [1 << 50, MAX_ROWS])
@pytest.mark.parametrize(('operation', 'expected'), [
    ('df.reset_index()', MemoryError),
    ("df.exec('42')", MemoryError),
    ("df.exec('1.5')", MemoryError),
    ("df.__setitem__('x', 1.0)", MemoryError),
    ("df.__setitem__('x', 'one')", MemoryError),
    ("df.__setitem__('x', None)", MemoryError),
    ('df.sort_index().shape == df.shape', True),
    ('df.sort_index(ascending=False).head(2).index.tolist() == [n - 1, n - 2]', True),
    ('df.equals(df.copy()) and not df.equals(df.tail(-1))', True),
    ('df.duplicated()', MemoryError),
    ("df.duplicated(keep='last')", MemoryError),
    ("df.duplicated(keep='invalid')", ValueError),
    ('df.drop_duplicates().index.tolist() == [0]', True),
    ("df.drop_duplicates(keep='last').index.tolist() == [n - 1]", True),
    ('df.iloc[::2].shape == ((n + 1) // 2, 0) and df.iloc[::2].tail(1).index[0] == (n - 1) // 2 * 2', True),
    ('df.loc[::-2].head(2).index.tolist() == [n - 1, n - 3]', True),
    ("volas.DataFrame({}, index=[-2]).append(df.tail(-1))", MemoryError),
    ('df.drop([n + 1])', KeyError),
    ('df.drop([0, n - 1]).shape == (n - 2, 0)', True),
    ('df.drop([1])', MemoryError),
    ('df.dropna().shape == df.shape', True),
    ("df.dropna(how='all').shape == df.shape", True),
    ('df.to_csv()', MemoryError),
    ('df.to_string()', MemoryError),
    ("repr(df).endswith(f'[{n} rows x 0 columns]')", True),
    ("df.to_string(max_rows=10, show_dimensions=True).endswith(f'[{n} rows x 0 columns]')", True),
    ('isinstance(df.to_pandas().index, pd.RangeIndex)', True),
    ('volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(1, 2*n, 2))).shape == (n, 0)', True),
])
def test_bufferless_operations_reserve_or_use_the_range(height, operation, expected):
    # Bound the baseline's incremental allocations before executing any operation.
    # Larger direct reservations are outside the address space, or are denied by
    # the tighter Linux limit. The virtual timer counts CPU time, including Rust.
    expected_name = expected.__name__ if isinstance(expected, type) else None
    if height == MAX_ROWS and operation == "df.__setitem__('x', 'one')":
        expected_name = "OutOfBoundsError"
    script = textwrap.dedent(f'''
        import os
        import signal
        import pandas as pd
        import volas

        n = {height}
        df = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(n)))
        if os.name == 'posix':
            import resource
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if os.path.exists('/proc/self/statm'):
            with open('/proc/self/statm') as stats:
                occupied = int(stats.read().split()[0]) * os.sysconf('SC_PAGE_SIZE')
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            limit = occupied + 32 * 1024 ** 2
            if hard != resource.RLIM_INFINITY:
                limit = min(limit, hard)
            resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
        expected = {expected_name!r}
        timer = getattr(signal, 'setitimer', None)
        if timer is not None:
            timer(signal.ITIMER_VIRTUAL, 0.02)
        try:
            result = {operation}
        except Exception as error:
            if timer is not None:
                timer(signal.ITIMER_VIRTUAL, 0)
            assert type(error).__name__ == expected, repr(error)
            if isinstance(error, MemoryError):
                assert 'cannot ' in str(error) and 'reserve' in str(error), str(error)
            if type(error).__name__ == 'OutOfBoundsError':
                assert str(error) == 'cannot reserve string bytes: capacity overflow'
            assert df.shape == (n, 0)
        else:
            if timer is not None:
                timer(signal.ITIMER_VIRTUAL, 0)
            assert expected is None and bool(result), repr(result)
    ''')
    done = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, (done.returncode, done.stdout, done.stderr)


def test_strided_index_survives_label_selection_pandas_and_pickle():
    import pickle

    import pandas as pd
    import volas

    df = volas.DataFrame.from_pandas(pd.DataFrame({'x': list(range(8))}, index=pd.RangeIndex(3, 19, 2, name='i')))
    stride = df.iloc[::-2]
    assert list(stride.index) == [17, 13, 9, 5]
    assert list(stride.loc[16:6].index) == [13, 9]
    assert stride.loc[9]['x'] == 3
    assert stride.idxmax().to_list() == [17]
    assert stride.to_pandas().index.equals(pd.RangeIndex(17, 1, -4, name='i'))
    assert stride.equals(pickle.loads(pickle.dumps(stride)))
    assert stride.equals(volas.DataFrame({'x': [7, 5, 3, 1]}, index=[17, 13, 9, 5]))


def test_strided_labels_and_row_drops_at_ordinary_heights():
    import pandas as pd
    import volas

    df = volas.DataFrame.from_pandas(pd.DataFrame({'x': list(range(8))}, index=pd.RangeIndex(3, 19, 2)))
    column = df.iloc[::-2]['x']
    assert column.idxmax() == 17
    assert column.to_dict() == {17: 7, 13: 5, 9: 3, 5: 1}

    frame = volas.DataFrame({'x': [0, 1, 2, 3, 4]})
    assert list(frame.drop([3, 1, 9], errors='ignore').index) == [0, 2, 4]
    assert len(frame.drop([4, 0, 2, 1, 3])) == 0
    blank = frame.drop(['x'], axis=1)
    assert blank.duplicated().to_list() == [False, True, True, True, True]
    assert blank.duplicated(keep='last').to_list() == [True, True, True, True, False]
    assert blank.iloc[0:0].duplicated(keep='last').to_list() == []


def test_strided_append_preserves_explicit_zero_and_overlap_order():
    import volas

    source = volas.DataFrame({'x': [0, 1, 2, 3, 4]}).iloc[::2]
    target = volas.DataFrame({'x': [7]}, index=[7])
    target.append(source)
    assert list(target.index) == [7, 0, 2, 4]

    target = volas.DataFrame({'x': [4, 0, 7]}, index=[4, 0, 7])
    with pytest.raises(ValueError, match='append a row labelled 0:'):
        target.append(source)
    assert list(target.index) == [4, 0, 7]


def test_zero_column_repr_budget_matches_populated_frames():
    import volas

    df = volas.DataFrame({'x': list(range(61))})
    assert '...' not in repr(df.head(60).drop(['x'], axis=1))
    blank = df.drop(['x'], axis=1)
    assert repr(blank) == (
        'Empty DataFrame\nColumns: []\nIndex: [0, 1, 2, 3, 4, ..., 56, 57, 58, 59, 60]'
        '\n\n[61 rows x 0 columns]'
    )
    assert blank.to_string(max_rows=4) == 'Empty DataFrame\nColumns: []\nIndex: [0, 1, ..., 59, 60]'

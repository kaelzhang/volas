"""A pandas input is planned from what pandas publishes and read by one plan.

A `Series` or `Index` of a NumPy dtype keeps its NumPy width wherever volas reads it — a
dict column, an assignment, an `index=`, `from_pandas` — as a NumPy array of that dtype
does. A nullable or string column is planned from its public dtype and length; its
private backing is read only by the build, after the frame was admitted. An interval
dtype, pandas' or Arrow's, is refused from its type before any predicate or conversion
runs on it. A masked layout's dtype is the dtype of a NumPy array of its values.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import volas
from test.input_admission_fixtures import UNREADABLE
from test.test_frame_budget_bounds_built_bytes import run_probe
from test.test_string_materialization_admission import _host_memory_bytes

SOURCE = Path(__file__).resolve().parents[1] / 'crates' / 'volas-python' / 'src'


def _read(build):
    try:
        frame = build()
    except Exception as error:  # the refusal is the outcome compared
        return type(error).__name__, str(error)
    return frame


def _entries(values):
    """The column `values` makes through a dict, an assignment and `from_pandas`."""
    def assigned():
        frame = volas.DataFrame({'x': list(range(len(values)))})
        frame['a'] = values
        return frame
    return {
        'dict': lambda: volas.DataFrame({'a': values}),
        'assignment': assigned,
        'from_pandas': lambda: volas.DataFrame.from_pandas(pd.DataFrame({'a': values})),
    }


@pytest.mark.parametrize('dtype', ['int32', 'int64', 'float32', 'float64', 'uint16', 'bool'])
@pytest.mark.parametrize('rows', [0, 2])
@pytest.mark.parametrize('container', ['series', 'index'])
def test_native_dtype_agrees_across_entries(dtype, rows, container):
    data = np.array([1, 0][:rows], dtype=dtype)
    values = pd.Series(data) if container == 'series' else pd.Index(data)
    want = volas.DataFrame({'a': data})['a']
    for entry, build in _entries(values).items():
        if container == 'index' and entry == 'from_pandas':
            continue
        frame = build()
        assert frame['a'].dtype == want.dtype, (entry, frame['a'].dtype)
        assert frame['a'].to_list() == want.to_list(), entry
    # the same epoch refusal as a NumPy array of the dtype
    numpy_cast = _read(lambda: volas.DataFrame({'a': data}, dtype='datetime64[s]'))
    pandas_cast = _read(lambda: volas.DataFrame({'a': values}, dtype='datetime64[s]'))
    if isinstance(numpy_cast, tuple):
        assert pandas_cast == numpy_cast
    else:
        assert pandas_cast['a'].to_list() == numpy_cast['a'].to_list()


@pytest.mark.parametrize(('labels', 'want'), [
    (lambda: [], 'int64'), (lambda: range(0), 'int64'), (lambda: (), 'int64'),
    (lambda: pd.Index([], dtype='int64'), 'int64'), (lambda: pd.Index([], dtype='int32'), 'int64'),
    (lambda: pd.RangeIndex(0), 'int64'),
], ids=['list', 'range', 'tuple', 'pandas-int64', 'pandas-int32', 'pandas-range'])
def test_untyped_and_integer_empty_labels_index_no_row(labels, want):
    frame = volas.DataFrame({'x': []}, index=labels())
    assert len(frame) == 0
    assert list(frame.index) == []


@pytest.mark.parametrize('labels', [lambda: np.array([], float), lambda: np.array([], bool),
                                    lambda: pd.Index([], dtype='float64')], ids=['float', 'bool', 'pandas-float'])
def test_explicitly_float_or_bool_empty_labels_are_refused(labels):
    with pytest.raises(TypeError, match='as an index'):
        volas.DataFrame({'x': []}, index=labels())


PRIVATE = UNREADABLE + '''
import sys, pandas as pd
reads = []
def counted(cls):
    """`cls` reporting each read of a private backing attribute made outside pandas."""
    class Counted(cls):
        def __getattribute__(self, name):
            if name in ("_data", "_mask", "_ndarray"):
                caller = sys._getframe(1).f_globals.get("__name__", "")
                if not caller.startswith("pandas"):
                    reads.append(name)
            return super().__getattribute__(name)
    return Counted
def make(kind):
    if kind == "Int32":
        base = pd.array([1, None, 3], dtype="Int32")
        return counted(type(base))(base._data, base._mask)
    if kind == "Float32":
        base = pd.array([1.5, None, 3.0], dtype="Float32")
        return counted(type(base))(base._data, base._mask)
    if kind == "boolean":
        base = pd.array([True, None, False], dtype="boolean")
        return counted(type(base))(base._data, base._mask)
    base = pd.array(["a", None, "c"], dtype="string[python]")
    return counted(type(base))(base._ndarray)
'''


@pytest.mark.parametrize('kind', ['Int32', 'Float32', 'boolean', 'string'])
def test_private_buffers_are_build_only(kind):
    host = _host_memory_bytes()
    lines = run_probe('import numpy as np, volas\n' + PRIVATE + f'''
series = pd.Series(make("{kind}"))
for build in (lambda: volas.DataFrame({{"a": series}}, index=np.array([1.5, 2.5, 3.5])),
              lambda: volas.DataFrame({{"a": series, "f": UnreadableFlags({host})}})):
    try:
        build()
    except (TypeError, MemoryError) as error:
        print(type(error).__name__, len(reads))
col = volas.DataFrame({{"a": series}})["a"]
plain = volas.DataFrame({{"a": pd.Series(pd.array(series.array.tolist(), dtype=series.dtype))}})["a"]
print(col.dtype, col.isna().to_list(), col.dtype == plain.dtype)
''').strip().splitlines()
    want = {'Int32': 'int32', 'Float32': 'float32', 'boolean': 'bool', 'string': 'str'}[kind]
    assert lines[0] == 'TypeError 0', lines
    assert lines[1] == 'MemoryError 0', lines
    assert lines[2] == f'{want} [False, True, False] True', lines


INTERVAL_CALLS = '''
import pandas as pd, pyarrow as pa
calls = []
for cls in (pd.arrays.ArrowExtensionArray, pd.arrays.IntervalArray):
    for name in ("to_numpy", "tolist", "__arrow_array__", "isna", "__array__"):
        if hasattr(cls, name):
            def spy(self, *args, __name=name, __orig=getattr(cls, name), **kwargs):
                calls.append(__name)
                return __orig(self, *args, **kwargs)
            setattr(cls, name, spy)
def interval(rows, arrow):
    if arrow:
        return pd.Series(pd.array([pa.scalar((1, 2, 3), pa.month_day_nano_interval()).as_py()] * rows,
                                  dtype=pd.ArrowDtype(pa.month_day_nano_interval())))
    return pd.Series(pd.arrays.IntervalArray.from_breaks(list(range(rows + 1))))
'''


@pytest.mark.parametrize('arrow', [True, False], ids=['arrow', 'pandas'])
@pytest.mark.parametrize('rows', [0, 2])
@pytest.mark.parametrize('entry', ['dict', 'assignment', 'index', 'from_pandas'])
def test_arrow_interval_refuses_by_dtype(arrow, rows, entry):
    build = {
        'dict': 'volas.DataFrame({"a": values})',
        'assignment': 'frame.__setitem__("a", values)',
        'index': 'volas.DataFrame({"x": list(range(len(values)))}, index=values)',
        'from_pandas': 'volas.DataFrame.from_pandas(pdf)',
    }[entry]
    lines = run_probe('import numpy as np, volas\n' + INTERVAL_CALLS + f'''
values = interval({rows}, {arrow})
frame = volas.DataFrame({{"x": list(range({rows}))}})
pdf = pd.DataFrame({{"a": values}})
calls.clear()
try:
    {build}
except TypeError as error:
    print("TypeError", error)
print("calls", calls)
''').strip().splitlines()
    assert lines == ['TypeError column values must be a 1-D numeric array, a list of numbers, or a list of strings',
                     'calls []'], lines


@pytest.mark.parametrize('values', [
    lambda: pd.Series(pd.array([1, 2], dtype=pd.ArrowDtype(pa.timestamp('ns')))),
    lambda: pd.Series(pd.array([1, 2], dtype=pd.ArrowDtype(pa.int64()))),
    lambda: pd.Series([1.5, 2.5]),
], ids=['arrow-datetime', 'arrow-int', 'numeric'])
def test_supported_arrow_and_numeric_controls_are_built(values):
    assert len(volas.DataFrame({'a': values()})) == 2


def test_masked_layout_has_one_dtype_owner():
    source = (SOURCE / 'masked_array.rs').read_text()
    direct = source.split('pub(crate) enum DirectLayout')[1].split('impl MaskedLayout')[0]
    assert 'fn output_dtype' not in direct and 'DType::' not in direct.split('fn masked_column_bytes')[0], direct
    assert len(re.findall(r'\bfn output_dtype\b', source)) == 1  # the pair's, read from its dtype
    for dtype, nullable in [('i1', 'Int8'), ('i2', 'Int16'), ('i4', 'Int32'), ('i8', 'Int64'), ('u1', 'UInt8'),
                            ('u2', 'UInt16'), ('u4', 'UInt32'), ('u8', 'UInt64'), ('f4', 'Float32'),
                            ('f8', 'Float64'), ('?', 'boolean')]:
        data = np.array([1, 0], dtype=dtype)
        want = volas.DataFrame({'a': data})['a'].dtype
        for missing in ([False, False], [False, True]):
            masked = np.ma.array(data, mask=missing)
            assert volas.DataFrame({'a': masked})['a'].dtype == want, (dtype, missing)
            pandas = pd.Series(pd.array([None if m else v for v, m in zip(data.tolist(), missing)], dtype=nullable))
            assert volas.DataFrame({'a': pandas})['a'].dtype == want, (nullable, missing)
            assert volas.DataFrame.from_pandas(pd.DataFrame({'a': pandas}))['a'].dtype == want, (nullable, missing)

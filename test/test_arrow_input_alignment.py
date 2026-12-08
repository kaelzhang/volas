"""Arrow defines what an import admits: a buffer aligned to the width of its items, at
most 8 bytes, is valid wherever it lies. An IPC reader can leave `string_view`,
`decimal128` and `decimal256` buffers 8 bytes past a 16-byte boundary; such a column
imports through capsules and streams alike, with the values a validating Arrow reader
reads, borrowing or copying. A buffer below Arrow's alignment stays malformed.
"""

from decimal import Decimal

import numpy as np
import pytest

import volas

pa = pytest.importorskip("pyarrow")
ipc = pytest.importorskip("pyarrow.ipc")
if not hasattr(pa, "string_view"):
    pytest.skip("this pyarrow has no string_view", allow_module_level=True)

_TEXT = ["a string well past twelve bytes", None, "ab", "", "another string past twelve bytes"]
_DECIMALS = [Decimal("1.50"), None, Decimal("-2.25"), Decimal("0.05"), Decimal("12345.67")]


def _columns():
    return {
        "text": pa.array(_TEXT, type=pa.string_view()),
        "d128": pa.array(_DECIMALS, type=pa.decimal128(12, 2)),
        "d256": pa.array(_DECIMALS, type=pa.decimal256(40, 2)),
    }


def _placed(data, at):
    """`data` copied to an address `at` bytes past a 16-byte boundary."""
    raw = np.zeros(len(data) + 32, dtype=np.uint8)
    start = (at - raw.ctypes.data) % 16
    raw[start:start + len(data)] = np.frombuffer(data, dtype=np.uint8)
    buffer = pa.py_buffer(raw[start:start + len(data)])
    assert buffer.address % 16 == at
    return buffer


def _moved(array, at):
    """`array` with its views or decimal values `at` bytes past a 16-byte boundary."""
    validity, values, *data = array.buffers()
    return pa.Array.from_buffers(array.type, len(array), [validity, _placed(values.to_pybytes(), at), *data],
                                 offset=array.offset)


def _expected(column):
    """A validated Arrow column's values as volas reads them: decimals as floats."""
    column.validate(full=True)
    return [float(v) if isinstance(v, Decimal) else v for v in column.to_pylist()]


def _read(values):
    return [None if v is volas.NA or (isinstance(v, float) and v != v) else v for v in values]


def _ipc(table):
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table, max_chunksize=3)
    return sink.getvalue().to_pybytes()


@pytest.mark.parametrize("copy", [False, True])
def test_arrow_valid_c_data_and_ipc_align_for_rust(copy):
    # columns whose views / values lie on Arrow's 8 bytes and off Rust's 16, sliced
    moved = {name: _moved(array.slice(1), 8) for name, array in _columns().items()}
    for name, array in moved.items():
        assert array.buffers()[1].address % 16 == 8, name
        assert _read(volas.Series.from_arrow(array, copy=copy).to_list()) == _expected(array), name
        keyed = pa.DictionaryArray.from_arrays(pa.array([3, None, 0, 1, 3], type=pa.int32()), array)
        assert _read(volas.Series.from_arrow(keyed, copy=copy).to_list()) == _expected(keyed), name
    # a stream of two such batches
    batches = [pa.record_batch(list(moved.values()), names=list(moved)),
               pa.record_batch([_moved(array, 8) for array in _columns().values()], names=list(moved))]
    table = pa.Table.from_batches(batches)
    frame = volas.DataFrame.from_arrow(table, copy=copy)
    for name in moved:
        assert _read(frame[name].to_list()) == _expected(table.column(name)), name

    # an IPC stream read in place, its body placed on either side of a 16-byte boundary
    payload = _ipc(pa.table(_columns()))
    eight = set()
    for at in (0, 8):
        read = ipc.open_stream(_placed(payload, at)).read_all()
        for name in read.column_names:
            column = read.column(name)
            eight.update(name for chunk in column.chunks if chunk.buffers()[1].address % 16 == 8)
            from_chunks = [v for chunk in column.chunks
                           for v in _read(volas.Series.from_arrow(chunk, copy=copy).to_list())]
            assert from_chunks == _expected(column), (at, name)
        frame = volas.DataFrame.from_arrow(read, copy=copy)
        for name in read.column_names:
            assert _read(frame[name].to_list()) == _expected(read.column(name)), (at, name)
    # an IPC body is 8-byte padded: moving it 8 bytes moves every buffer across a
    # 16-byte boundary, unless the reader copied them
    assert eight == set(moved) or not eight, eight

    # a buffer below Arrow's alignment is malformed, named by the Arrow rule
    rule = r"not aligned to 8 bytes \(Arrow aligns a buffer to the width of its items, at most 8 bytes\)"
    for name, array in _columns().items():
        what = "views" if name == "text" else "values"
        with pytest.raises(ValueError, match=f"the {what} buffer is {rule}"):
            volas.Series.from_arrow(_moved(array, 4), copy=copy)

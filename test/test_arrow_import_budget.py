"""An Arrow import counts the bytes it would materialize — every column, every batch,
expanded dictionaries and buffer-less `null` columns — before it allocates any of them,
and refuses with `ValueError` naming that size when it exceeds its budget: the host's
physical memory, or a tighter `max_bytes`. A few kilobytes of valid Arrow can declare
terabytes of cells; an allocator that overcommits never refuses them, so the budget is
the only guard. Probes that could materialize run in a child process killed past 2 GiB
resident."""

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import volas

_RSS_LIMIT = 2 << 30


def _rss(pid):
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.split()
    return int(out[0]) * 1024 if out else 0


def _guarded(code, timeout=120):
    """Run `code` in a fresh interpreter, killed once it holds more than 2 GiB resident
    or outlives `timeout` seconds — a regression ends that process, never the host."""
    root = Path(__file__).resolve().parent.parent
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, cwd=root)
    deadline, peak = time.monotonic() + timeout, 0
    while child.poll() is None:
        peak = max(peak, _rss(child.pid))
        if peak > _RSS_LIMIT or time.monotonic() > deadline:
            child.kill()
            child.communicate()
            pytest.fail(f"the import kept allocating: killed at {peak} bytes resident")
        time.sleep(0.02)
    out, err = child.communicate()
    assert child.returncode == 0, (child.returncode, err[-2000:])
    return out


def _host_memory():
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


_PRELUDE = """
import io, numpy as np, pyarrow as pa, volas
def refused(call):
    try:
        call()
    except ValueError as e:
        print("refused:", e)
    else:
        print("imported")
"""

# 2**40 `null` cells in 513 IPC batches (the IPC writer caps a batch at 2**31 - 1 rows):
# ~49 KB of messages that pass validation, with 8 TiB of floats and a validity bitmap.
_NULL_BYTES = (8 << 40) + (1 << 37)
_IPC_NULLS = """
schema = pa.schema([("n", pa.null())])
sink = io.BytesIO()
with pa.ipc.new_stream(sink, schema) as writer:
    big = pa.record_batch([pa.nulls(2**31 - 1)], schema=schema)
    for _ in range(512):
        writer.write_batch(big)
    writer.write_batch(pa.record_batch([pa.nulls(512)], schema=schema))
ipc = sink.getvalue()
table = pa.ipc.open_stream(ipc).read_all()
table.validate(full=True)
assert table.num_rows == 2**40 and len(ipc) < 64 * 1024
"""


# The 64-bit C descriptor layout is pinned against the independent Rust
# constituent-layout oracle in arrow_stream_working_set.rs.
_STREAM_ENTRY_BYTES = 176
_VECTOR_HEADER_BYTES = 3 * np.dtype(np.intp).itemsize


def _schema_and_build_bytes(width, name_bytes, nested_type_bytes=0):
    word = np.dtype(np.intp).itemsize
    field_object = 112  # String, Arrow DataType, metadata map, ID, and flags.
    column = 96
    builder = 112  # C tag plus the union of Column and the writer with validity.
    holders = 2 * word + width * (field_object + 3 * word)
    return holders + width * (3 * word + column + builder) + 2 * name_bytes + nested_type_bytes


def _stream_directory_bytes(width, batches=1, *, name_bytes=None, nested_type_bytes=0):
    slots = 0 if batches == 0 else 1 << (batches - 1).bit_length()
    entries = max(1, batches) * width * _STREAM_ENTRY_BYTES
    return (slots * _VECTOR_HEADER_BYTES + entries
            + _schema_and_build_bytes(width, width if name_bytes is None else name_bytes, nested_type_bytes))


def test_a_single_borrowed_stream_column_prices_its_directory():
    source = pa.table({"one": [1.0]})
    lower = _stream_directory_bytes(1, 0, name_bytes=len("one"))
    peak = _stream_directory_bytes(1, name_bytes=len("one"))
    with pytest.raises(ValueError, match=f"would materialize {lower} bytes, over max_bytes=0"):
        volas.DataFrame.from_arrow(source, max_bytes=0)
    assert volas.DataFrame.from_arrow(source, max_bytes=peak)["one"].to_list() == [1.0]


@pytest.mark.parametrize("name", ["x", "long" * 1024])
@pytest.mark.parametrize("with_rows", [False, True])
def test_stream_accounts_for_owned_schema_and_excludes_borrowed_values(name, with_rows):
    schema = pa.schema([(name, pa.float64())])
    rows = 4000 if with_rows else 0
    batch = pa.RecordBatch.from_arrays([pa.array([3.25] * rows, type=pa.float64())], schema=schema)
    pulls = []

    def source():
        def batches():
            pulls.append("pull")
            yield batch

        return pa.RecordBatchReader.from_batches(schema, batches())

    empty_peak = _stream_directory_bytes(1, 0, name_bytes=len(name))
    with pytest.raises(ValueError, match=f"would materialize {empty_peak} bytes, over max_bytes=200"):
        volas.DataFrame.from_arrow(source(), max_bytes=200)
    assert pulls == []
    peak = _stream_directory_bytes(1, int(with_rows), name_bytes=len(name))
    with pytest.raises(ValueError, match=f"would materialize {peak} bytes, over max_bytes={peak - 1}"):
        volas.DataFrame.from_arrow(source(), max_bytes=peak - 1)
    result = volas.DataFrame.from_arrow(source(), max_bytes=peak)
    assert result.columns == [name]
    assert result[name].to_list() == [3.25] * rows


def _check_early_null_stream_refusal(output):
    for pulls in range(1, 514):
        rows = min(pulls * (2**31 - 1), 2**40)
        peak = 8 * rows + 8 * ((rows + 63) // 64) + _stream_directory_bytes(1, pulls)
        if peak > _host_memory():
            assert "refused:" in output and _over_host(peak) in output, output
            return
    pytest.fail("expected the complete stream to exceed physical memory")


def _over_host(size):
    return f"would materialize {size} bytes, over the host's physical memory of {_host_memory()} bytes"


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("source", ["table", "reader"])
def test_an_ipc_null_table_of_2_40_rows_is_refused(copy, source):
    data = "table" if source == "table" else "pa.ipc.open_stream(ipc)"
    out = _guarded(_PRELUDE + _IPC_NULLS + f"refused(lambda: volas.DataFrame.from_arrow({data}, copy={copy}))")
    _check_early_null_stream_refusal(out)


@pytest.mark.parametrize("copy", [False, True])
def test_a_raised_max_bytes_never_lifts_the_host_budget(copy):
    out = _guarded(_PRELUDE + _IPC_NULLS + f"refused(lambda: volas.DataFrame.from_arrow(table, copy={copy}, max_bytes=2**64 - 1))")
    _check_early_null_stream_refusal(out)


@pytest.mark.parametrize("copy", [False, True])
def test_a_buffer_less_null_array_of_2_40_cells_is_refused(copy):
    out = _guarded(_PRELUDE + f"""
from test.test_arrow_foreign_buffers import _BufferlessNulls
refused(lambda: volas.Series.from_arrow(_BufferlessNulls(2**40), copy={copy}))
""")
    assert "refused:" in out and _over_host(_NULL_BYTES) in out, out


# 2**20 int8 keys over one 1 MiB string: 1 TiB of text once every key copies its value,
# plus 8 bytes of offset per cell and one more. A missing key instead needs a
# mask and leaves one payload uncopied.
_EXPANDED = (1 << 40) + 8 * ((1 << 20) + 1)
_DICTIONARY = """
keys = pa.array(np.zeros(2**20, np.int8), mask=mask)
d = pa.DictionaryArray.from_arrays(keys, pa.array(["x" * 2**20]))
d.validate(full=True)
"""


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("call", ["volas.Series.from_arrow(d, copy={copy})",
                                  "volas.DataFrame.from_arrow(pa.table({{'d': d}}), copy={copy})"])
def test_a_small_dictionary_expanding_past_the_host_is_refused(copy, call, missing):
    mask = 'np.arange(2**20) == 0' if missing else 'None'
    out = _guarded(_PRELUDE + f"\nmask = {mask}\n" + _DICTIONARY + f"refused(lambda: {call.format(copy=copy)})")
    expected = _EXPANDED - (1 << 20) + (1 << 17) if missing else _EXPANDED
    if call.startswith("volas.DataFrame"):
        expected += _stream_directory_bytes(1, nested_type_bytes=2 * 24)
    assert "refused:" in out and _over_host(expected) in out, out


# --- under the budget, and `max_bytes` tightening it -----------------------------------


@pytest.mark.parametrize("copy", [False, True])
def test_an_ordinary_table_under_the_budget_imports(copy):
    table = pa.table({
        "f": pa.array([1.5, None, 3.0]),
        "i": pa.array([1, None, 3]),
        "s": pa.array(["a", None, "ccc"]),
        "d": pa.DictionaryArray.from_arrays(pa.array([0, 1, 0], pa.int8()), pa.array(["x", "yy"])),
        "n": pa.nulls(3),
    })
    df = volas.DataFrame.from_arrow(table, copy=copy)
    assert df["s"].to_list() == ["a", volas.NA, "ccc"] and df["d"].to_list() == ["x", "yy", "x"]
    assert df["i"].to_list() == [1, volas.NA, 3] and len(df["n"].dropna()) == 0


def test_max_bytes_counts_stream_directories_values_and_masks():
    floats = pa.table({"x": pa.array(np.arange(1000, dtype=np.float64))})
    directory = _stream_directory_bytes(1)
    wide_directory = _stream_directory_bytes(2)
    two = floats.append_column("i", pa.array([None] + list(range(999))))
    batches = pa.Table.from_batches(floats.to_batches(max_chunksize=500))
    for table, copy, peak in [
        (floats, True, directory + 8000),
        (floats, False, directory),
        (two, False, wide_directory + 128),
        (two, True, wide_directory + 16128),
        (batches, False, _stream_directory_bytes(1, 2) + 8000),
    ]:
        with pytest.raises(ValueError, match=f"would materialize {peak} bytes, over max_bytes={peak - 1}"):
            volas.DataFrame.from_arrow(table, copy=copy, max_bytes=peak - 1)
        frame = volas.DataFrame.from_arrow(table, copy=copy, max_bytes=peak)
        assert len(frame) == 1000
        assert (frame.iat[0, 0], frame.iat[-1, 0]) == (0., 999.)


def test_series_max_bytes_counts_offsets_text_and_mask():
    strings = pa.array(["ab", None, "cde"])  # 4 offsets, 5 bytes of text, one mask word
    with pytest.raises(ValueError, match="would materialize 45 bytes, over max_bytes=44"):
        volas.Series.from_arrow(strings, max_bytes=44)
    assert volas.Series.from_arrow(strings, max_bytes=45).to_list() == ["ab", volas.NA, "cde"]


class _Bytes:
    """A byte count by Python's integer protocol alone."""

    def __init__(self, n):
        self.n = n

    def __index__(self):
        return self.n


class _Boom(Exception):
    pass


class _Raising:
    def __index__(self):
        raise _Boom


_IMPORTS = {
    "series": lambda max_bytes: volas.Series.from_arrow(pa.array([1.0, 2.0]), copy=True, max_bytes=max_bytes),
    "frame": lambda max_bytes: volas.DataFrame.from_arrow(pa.table({"x": [1.0, 2.0]}), copy=True, max_bytes=max_bytes),
}


@pytest.mark.parametrize("entry", sorted(_IMPORTS))
@pytest.mark.parametrize("count", [15, np.int64(15), np.uint8(15), np.array(15), _Bytes(15)],
                         ids=["int", "int64", "uint8", "0-d", "__index__"])
def test_max_bytes_is_read_by_the_integer_protocol(entry, count):
    peak = 16 + (_stream_directory_bytes(1) if entry == "frame" else 0)
    rejected = _stream_directory_bytes(1, 0) if entry == "frame" else peak
    with pytest.raises(ValueError, match=f"would materialize {rejected} bytes, over max_bytes=15"):
        _IMPORTS[entry](count)
    assert len(_IMPORTS[entry](peak)) == 2


@pytest.mark.parametrize("entry", sorted(_IMPORTS))
@pytest.mark.parametrize("count", [False, True, np.bool_(False), np.ma.array(100, mask=True), np.ma.masked,
                                   1.5, np.float64(16.0), np.array(16.0), "16", object()],
                         ids=["False", "True", "bool_", "masked", "ma.masked", "float", "float64", "0-d float",
                              "str", "object"])
def test_max_bytes_is_no_bool_masked_value_or_non_integer(entry, count):
    with pytest.raises(TypeError, match="max_bytes must be an integer"):
        _IMPORTS[entry](count)


@pytest.mark.parametrize("entry", sorted(_IMPORTS))
def test_max_bytes_is_a_byte_count(entry):
    for negative in (-1, np.int64(-1), -(2**70), _Bytes(-1)):
        with pytest.raises(ValueError, match="max_bytes must be at least 0"):
            _IMPORTS[entry](negative)
    with pytest.raises(_Boom):
        _IMPORTS[entry](_Raising())
    # past what a byte count can name is past the host's memory: it lowers nothing
    for huge in (2**64 - 1, 2**64, 2**100, np.uint64(2**64 - 1)):
        assert len(_IMPORTS[entry](huge)) == 2



def test_arrow_null_dictionary_promotions_and_temporal_values():
    from decimal import Decimal

    table = pa.table({
        "null": pa.nulls(3),
        "dict": pa.DictionaryArray.from_arrays(pa.array([1, None, 0], pa.int8()), pa.array([7, 12], pa.uint16())),
        "unsigned": pa.array([0, 255, 11], pa.uint8()),
        "decimal": pa.array([Decimal("1.25"), None, Decimal("-2.50")], pa.decimal128(8, 2)),
        "time": pa.array([1, None, -2], pa.timestamp("ms")),
    })
    for copy in (False, True):
        frame = volas.DataFrame.from_arrow(table, copy=copy)
        assert frame.dtypes == {
            "null": "float64", "dict": "int64", "unsigned": "int64",
            "decimal": "float64", "time": "datetime64[ns]",
        }
        assert frame["null"].to_list() == [volas.NA] * 3
        assert frame["dict"].to_list() == [12, volas.NA, 7]
        assert frame["unsigned"].to_list() == [0, 255, 11]
        assert frame["decimal"].to_list() == [1.25, volas.NA, -2.5]
        times = frame["time"].to_numpy().view("int64")
        np.testing.assert_array_equal(times, [1_000_000, -(1 << 63), -2_000_000])


def test_chunked_constructor_pulls_each_validated_input_only_once(monkeypatch):
    class CapturedChunk:
        def __init__(self, value):
            self.values = pa.array([value], type=pa.float64())
            self.exports = 0

        def __arrow_c_array__(self):
            self.exports += 1
            assert self.exports == 1
            return self.values.__arrow_c_array__()

    class ChunkedArray:
        def __init__(self, values):
            self.chunks = [CapturedChunk(v) for v in values]
            self.num_chunks = len(values)
            self.type = pa.float64()
            self.pulls = []

        def __len__(self):
            return self.num_chunks

        def chunk(self, position):
            self.pulls.append(position)
            return self.chunks[position]

    values = [3.25, -7.5, 0.125] * 12
    source = ChunkedArray(values)
    monkeypatch.setattr(pa, "ChunkedArray", ChunkedArray)
    frame = volas.DataFrame({"value": source})
    assert frame["value"].to_list() == values
    assert source.pulls == list(range(len(values)))
    assert [chunk.exports for chunk in source.chunks] == [1] * len(values)


def test_pandas_arrow_requote_reports_proven_change_before_exhausted_capacity(host_cap_library):
    from test.host_cap import run_capped

    status, _, stderr, _, killed = run_capped("""
        import numpy as np
        import pandas as pd
        import pyarrow as pa
        import pytest
        from unittest.mock import patch

        class Source:
            def __init__(self, chunks):
                self.chunks = chunks
                self.type = pa.bool_()
                self.num_chunks = len(chunks)
                self.pulls = []

            def __len__(self):
                return sum(map(len, self.chunks))

            def chunk(self, i):
                self.pulls.append(i)
                return self.chunks[i]

        def fixture(rows):
            values = np.arange(rows)
            bools = values % 2 == 0
            pdf = pd.DataFrame({"a": values.astype("float64"), "b": pd.array(bools, dtype="bool[pyarrow]")})
            return pdf, bools, Source([pa.array(bools, type=pa.bool_())])

        rows, changed_chunks = 800, 64
        pdf, bools, original = fixture(rows)
        changed = Source([pa.array(piece, type=pa.bool_()) for piece in np.array_split(bools, changed_chunks)])
        assert rows * 8 + changed_chunks * 192 > cap
        calls = []

        def convert(self, type=None):
            calls.append(self)
            return original if len(calls) == 1 else changed

        with patch.object(pd.arrays.ArrowExtensionArray, "__arrow_array__", convert):
            with pytest.raises(ValueError, match="Arrow values changed their memory use"):
                volas.DataFrame.from_pandas(pdf)
        assert len(calls) == 2
        assert original.pulls == [0] and changed.pulls == []
        assert pdf["a"].iloc[-1] == rows - 1

        original.pulls.clear()
        with patch.object(pd.arrays.ArrowExtensionArray, "__arrow_array__", lambda self: original):
            restored = volas.DataFrame.from_pandas(pdf)
        assert original.pulls == [0]
        assert restored["b"].to_numpy().tolist() == bools.tolist()
        assert restored["a"].to_numpy().tolist() == list(map(float, range(rows)))

        too_large, _, unchanged = fixture(1950)
        with patch.object(pd.arrays.ArrowExtensionArray, "__arrow_array__", lambda self: unchanged):
            with pytest.raises(MemoryError):
                volas.DataFrame.from_pandas(too_large)
        assert too_large["a"].iloc[-1] == 1949
    """, host_cap_library, pages=16_384 // os.sysconf("SC_PAGE_SIZE"))
    assert status == 0 and not killed, stderr


def test_null_membership_refunds_released_chunks_but_uint64_probes_need_their_directory(host_cap_library):
    from test.host_cap import run_capped

    status, _, stderr, _, killed = run_capped("""
        import numpy as np
        import pyarrow as pa
        import pytest

        # The 49 descriptors use 9408 bytes. Their largest growth keeps old
        # and new directories alive, which fits before probes are built.
        chunks, rows = 49, 20
        frame = volas.DataFrame({"x": np.zeros(7000, dtype=np.bool_)})
        null = pa.chunked_array([pa.nulls(rows)] * chunks)
        uint = pa.chunked_array([pa.array([0] * rows, type=pa.uint64())] * chunks)
        assert chunks * 192 + chunks * rows * 8 > cap
        for probe in (pa.nulls(chunks * rows), null):
            for result in (frame["x"].isin(probe), frame.isin(probe)["x"]):
                assert len(result) == 7000
                endpoints = (result.iat[0], result.iat[-1])
                assert all(isinstance(value, np.bool_) and value.item() is False for value in endpoints)
                assert not result.any()
        small = volas.DataFrame({"x": [0, 1, None]})
        assert small["x"].isin(uint.combine_chunks()).to_list() == [True, False, False]
        with pytest.raises(MemoryError, match="isin values"):
            small["x"].isin(uint)
        with pytest.raises(MemoryError, match="isin values"):
            small.isin(uint)
    """, host_cap_library, pages=16_384 // os.sysconf("SC_PAGE_SIZE"))
    assert status == 0 and not killed, stderr


def test_frame_from_multi_chunk_table():
    chunked = pa.table({"v": pa.chunked_array([[1, 2], [3, 4]])})
    assert volas.DataFrame.from_arrow(chunked)["v"].to_list() == [1, 2, 3, 4]


def test_frame_arrow_nullable_roundtrip():
    df = volas.DataFrame({"a": [1, None, 3], "b": ["x", None, "z"]})
    back = volas.DataFrame.from_arrow(pa.table(df))
    assert back["a"].to_list() == [1, volas.NA, 3]
    assert back["b"].to_list() == ["x", volas.NA, "z"]

def test_arrow_standalone_cap_and_caller_budget_its_copy_differently(host_cap_library):
    from test.host_cap import run_capped

    status, _, errors, _, killed = run_capped("""
        import numpy as np
        import pyarrow as pa
        import pytest

        values = np.arange(cap // 8 + 1, dtype=np.int64)
        assert values.nbytes > cap
        arrow = pa.array(values)
        with pytest.raises(ValueError, match="over the host's physical memory"):
            volas.Series.from_arrow(arrow, copy=True)
        with pytest.raises(MemoryError):
            volas.DataFrame({"x": arrow})
        borrowed = volas.Series.from_arrow(arrow, copy=False)
        assert len(borrowed) == len(values)
        assert (borrowed.iat[0], borrowed.iat[-1]) == (0, len(values) - 1)
    """, host_cap_library, pages=1)
    assert status == 0 and not killed, errors

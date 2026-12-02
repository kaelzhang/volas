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
# ~49 KB of messages that pass `validate(full=True)`, 8 TiB of missing floats.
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


def _over_host(size):
    return f"would materialize {size} bytes, over the host's physical memory of {_host_memory()} bytes"


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("source", ["table", "reader"])
def test_an_ipc_null_table_of_2_40_rows_is_refused(copy, source):
    data = "table" if source == "table" else "pa.ipc.open_stream(ipc)"
    out = _guarded(_PRELUDE + _IPC_NULLS + f"refused(lambda: volas.DataFrame.from_arrow({data}, copy={copy}))")
    assert "refused:" in out and _over_host(8 << 40) in out, out


@pytest.mark.parametrize("copy", [False, True])
def test_a_raised_max_bytes_never_lifts_the_host_budget(copy):
    out = _guarded(_PRELUDE + _IPC_NULLS + f"refused(lambda: volas.DataFrame.from_arrow(table, copy={copy}, max_bytes=2**64 - 1))")
    assert "refused:" in out and _over_host(8 << 40) in out, out


@pytest.mark.parametrize("copy", [False, True])
def test_a_buffer_less_null_array_of_2_40_cells_is_refused(copy):
    out = _guarded(_PRELUDE + f"""
from test.test_arrow_foreign_buffers import _BufferlessNulls
refused(lambda: volas.Series.from_arrow(_BufferlessNulls(2**40), copy={copy}))
""")
    assert "refused:" in out and _over_host(8 << 40) in out, out


# 2**20 int8 keys over one 1 MiB string: 1 TiB of text once every key copies its value,
# plus 8 bytes of offset per cell (and one more) and one mask bit per cell.
_EXPANDED = (1 << 40) + 8 * ((1 << 20) + 1) + (1 << 20) // 8
_DICTIONARY = """
keys = pa.array(np.zeros(2**20, np.int8))
d = pa.DictionaryArray.from_arrays(keys, pa.array(["x" * 2**20]))
d.validate(full=True)
"""


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("call", ["volas.Series.from_arrow(d, copy={copy})",
                                  "volas.DataFrame.from_arrow(pa.table({{'d': d}}), copy={copy})"])
def test_a_small_dictionary_expanding_past_the_host_is_refused(copy, call):
    out = _guarded(_PRELUDE + _DICTIONARY + f"refused(lambda: {call.format(copy=copy)})")
    assert "refused:" in out and _over_host(_EXPANDED) in out, out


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


def test_max_bytes_counts_every_materialized_byte():
    floats = pa.table({"x": pa.array(np.arange(1000, dtype=np.float64))})
    # an owned snapshot holds 8 bytes per float; borrowing materializes nothing
    with pytest.raises(ValueError, match="would materialize 8000 bytes, over max_bytes=7999"):
        volas.DataFrame.from_arrow(floats, copy=True, max_bytes=7999)
    assert len(volas.DataFrame.from_arrow(floats, copy=True, max_bytes=8000)) == 1000
    assert len(volas.DataFrame.from_arrow(floats, max_bytes=0)) == 1000
    # all columns count together: a borrowed int column with nulls still builds its
    # mask (one bit per cell, in 8-byte words)
    two = floats.append_column("i", pa.array([None] + list(range(999))))
    with pytest.raises(ValueError, match="would materialize 128 bytes, over max_bytes=127"):
        volas.DataFrame.from_arrow(two, max_bytes=127)
    with pytest.raises(ValueError, match="would materialize 16128 bytes, over max_bytes=16127"):
        volas.DataFrame.from_arrow(two, copy=True, max_bytes=16127)
    # many batches share no buffer to borrow: each column is materialized
    batches = pa.Table.from_batches(floats.to_batches(max_chunksize=500))
    with pytest.raises(ValueError, match="would materialize 8000 bytes, over max_bytes=7999"):
        volas.DataFrame.from_arrow(batches, max_bytes=7999)


def test_series_max_bytes_counts_offsets_text_and_mask():
    strings = pa.array(["ab", None, "cde"])  # 4 offsets, 5 bytes of text, one mask word
    with pytest.raises(ValueError, match="would materialize 45 bytes, over max_bytes=44"):
        volas.Series.from_arrow(strings, max_bytes=44)
    assert volas.Series.from_arrow(strings, max_bytes=45).to_list() == ["ab", volas.NA, "cde"]


def test_max_bytes_is_a_byte_count():
    with pytest.raises(OverflowError):
        volas.Series.from_arrow(pa.array([1.0]), max_bytes=-1)
    with pytest.raises(TypeError):
        volas.DataFrame.from_arrow(pa.table({"x": [1.0]}), max_bytes=1.5)

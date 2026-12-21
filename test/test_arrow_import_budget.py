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
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
    text = out.strip()
    if not text.isdigit():
        raise RuntimeError(f"unexpected ps output: {out!r}")
    return int(text) * 1024


def _guarded(code, timeout=120):
    """Run `code` in a fresh interpreter, killed once it holds more than 2 GiB resident
    or outlives `timeout` seconds — a regression ends that process, never the host."""
    root = Path(__file__).resolve().parent.parent
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, cwd=root)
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


def _find_exact_cap(call, hi):
    """Binary-search the exact minimum `max_bytes` that succeeds (and `peak - 1` refuses)."""
    lo = 0
    while lo < hi:
        mid = (lo + hi) // 2
        try:
            call(mid)
        except ValueError:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _assert_over_max_bytes(call, cap, *, preflight=False):
    """Assert `call()` raises a standalone Arrow `max_bytes=cap` ValueError and return reported bytes."""
    import re

    with pytest.raises(ValueError) as exc:
        call()
    msg = str(exc.value)
    if preflight:
        match = re.fullmatch(rf"the Arrow import would materialize (\d+) bytes, over max_bytes={cap}", msg)
        assert match is not None, msg
        reported = int(match.group(1))
    else:
        match = re.fullmatch(
            rf"the Arrow import (?:would materialize (\d+) bytes, over max_bytes={cap}"
            rf"|exceeds max_bytes={cap}: cannot reserve .+: (\d+) bytes exceed the memory budget of {cap} bytes)",
            msg,
        )
        assert match is not None, msg
        reported = int(match.group(1) or match.group(2))
    assert reported > cap, (reported, cap, msg)
    return reported


def test_a_single_borrowed_stream_column_prices_its_directory():
    source = pa.table({"one": [1.0]})
    reported = _assert_over_max_bytes(
        lambda: volas.DataFrame.from_arrow(source, max_bytes=0), 0, preflight=True
    )
    peak = _find_exact_cap(lambda cap: volas.DataFrame.from_arrow(source, max_bytes=cap), 4096)
    assert 0 < reported <= peak, (reported, peak)
    assert _assert_over_max_bytes(
        lambda: volas.DataFrame.from_arrow(source, max_bytes=peak - 1), peak - 1
    ) >= peak
    assert volas.DataFrame.from_arrow(source, max_bytes=peak)["one"].to_list() == [1.0]
    # Borrowed values are excluded: 1000 rows price identically to 1 row.
    many_rows = pa.table({"one": [1.0] * 1000})
    peak_many = _find_exact_cap(lambda cap: volas.DataFrame.from_arrow(many_rows, max_bytes=cap), 4096)
    assert peak_many == peak, (peak_many, peak)
    # Schema preflight scales linearly with column count (equal-length names).
    two = pa.table({"one": [1.0], "two": [2.0]})
    three = pa.table({"one": [1.0], "two": [2.0], "thr": [3.0]})
    reported_two = _assert_over_max_bytes(
        lambda: volas.DataFrame.from_arrow(two, max_bytes=0), 0, preflight=True
    )
    reported_three = _assert_over_max_bytes(
        lambda: volas.DataFrame.from_arrow(three, max_bytes=0), 0, preflight=True
    )
    assert reported_two > reported and reported_three - reported_two == reported_two - reported, (
        reported, reported_two, reported_three,
    )
    peak_two = _find_exact_cap(lambda cap: volas.DataFrame.from_arrow(two, max_bytes=cap), 4096)
    assert peak_two > peak, (peak_two, peak)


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

    _assert_over_max_bytes(
        lambda: volas.DataFrame.from_arrow(source(), max_bytes=200), 200, preflight=True
    )
    assert pulls == []
    if len(name) > 200:
        _assert_over_max_bytes(
            lambda: volas.DataFrame.from_arrow(source(), max_bytes=len(name) - 1),
            len(name) - 1,
            preflight=True,
        )
        assert pulls == []
    # Measure the exact linear name-byte rate from two minimal 1-column schemas ("x" and "xx").
    def _minimal_peak(col_name, n_rows):
        s = pa.schema([(col_name, pa.float64())])
        b = pa.RecordBatch.from_arrays([pa.array([3.25] * n_rows, type=pa.float64())], schema=s)
        return _find_exact_cap(
            lambda cap: volas.DataFrame.from_arrow(pa.RecordBatchReader.from_batches(s, iter([b])), max_bytes=cap),
            len(col_name) * 4 + 4096,
        )

    short_peak = _minimal_peak("x", rows)
    two_byte_peak = _minimal_peak("xx", rows)
    per_name_byte = two_byte_peak - short_peak
    assert per_name_byte >= 1, (short_peak, two_byte_peak)
    expected_peak = short_peak + per_name_byte * (len(name) - 1)
    # Borrowed values (32 KB for 4000 f64s) are excluded; cap equals the exact linear schema formula.
    peak = _find_exact_cap(lambda cap: volas.DataFrame.from_arrow(source(), max_bytes=cap), expected_peak + 1024)
    assert peak == expected_peak and peak < 32_000, (name, with_rows, peak, expected_peak)
    assert _assert_over_max_bytes(
        lambda: volas.DataFrame.from_arrow(source(), max_bytes=peak - 1), peak - 1
    ) >= peak
    if with_rows:
        empty_peak = _minimal_peak(name, 0)
        assert peak == empty_peak, (peak, empty_peak)
    result = volas.DataFrame.from_arrow(source(), max_bytes=peak)
    assert result.columns == [name]
    assert result[name].to_list() == [3.25] * rows


def _check_early_null_stream_refusal(output):
    import re
    host = _host_memory()
    for pulls in range(1, 514):
        rows = min(pulls * (2**31 - 1), 2**40)
        payload = 8 * rows + 8 * ((rows + 63) // 64)
        if payload > host:
            match = re.search(
                rf"refused: the Arrow import would materialize (\d+) bytes, over the host's physical memory of {host} bytes",
                output,
            )
            assert match is not None, output
            reported = int(match.group(1))
            # Measure the exact overhead for `pulls` batches on a minimal stream of the same shape.
            per_batch = max(1024, pulls * 128)
            schema = pa.schema([("n", pa.null())])
            sample_batch = pa.RecordBatch.from_arrays([pa.array([None] * per_batch, type=pa.null())], schema=schema)
            sample_rows = pulls * per_batch
            sample_payload = 8 * sample_rows + 8 * ((sample_rows + 63) // 64)
            seen = []

            def _sample_batches():
                for _ in range(pulls):
                    seen.append(1)
                    yield sample_batch

            sample_reported = _assert_over_max_bytes(
                lambda: volas.DataFrame.from_arrow(
                    pa.RecordBatchReader.from_batches(schema, _sample_batches()),
                    max_bytes=sample_payload,
                ),
                sample_payload,
                preflight=True,
            )
            assert len(seen) == pulls, (len(seen), pulls)
            overhead = sample_reported - sample_payload
            assert overhead > 0, overhead
            assert reported == payload + overhead, (reported, payload, overhead, pulls)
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
    import re

    out = _guarded(_PRELUDE + f"""
from test.test_arrow_foreign_buffers import _BufferlessNulls
refused(lambda: volas.Series.from_arrow(_BufferlessNulls(2**40), copy={copy}))
""")
    host = _host_memory()
    match = re.search(
        rf"refused: the Arrow import would materialize (\d+) bytes, over the host's physical memory of {host} bytes",
        out,
    )
    assert match is not None, out
    reported = int(match.group(1))
    overheads = []
    for sample_n in (64, 128):
        sample_payload = 8 * sample_n + 8 * ((sample_n + 63) // 64)
        sample_reported = _assert_over_max_bytes(
            lambda n=sample_n, cap=sample_payload: volas.Series.from_arrow(
                pa.nulls(n), copy=copy, max_bytes=cap
            ),
            sample_payload,
            preflight=True,
        )
        overheads.append(sample_reported - sample_payload)
    assert overheads[0] == overheads[1] > 0, overheads
    assert reported == _NULL_BYTES + overheads[0], (reported, _NULL_BYTES, overheads)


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
    import re
    mask = 'np.arange(2**20) == 0' if missing else 'None'
    out = _guarded(_PRELUDE + f"\nmask = {mask}\n" + _DICTIONARY + f"refused(lambda: {call.format(copy=copy)})")
    expected = _EXPANDED - (1 << 20) + (1 << 17) if missing else _EXPANDED
    host = _host_memory()
    match = re.search(
        rf"refused: the Arrow import would materialize (\d+) bytes, over the host's physical memory of {host} bytes",
        out,
    )
    assert match is not None, out
    reported = int(match.group(1))
    is_frame = call.startswith("volas.DataFrame")
    overheads = []
    for sample_n in (1000, 2000):
        sample_keys = pa.array(np.zeros(sample_n, np.int8), mask=(np.arange(sample_n) == 0) if missing else None)
        sample_dict = pa.DictionaryArray.from_arrays(sample_keys, pa.array(["x" * 10]))
        sample_payload = (
            ((sample_n - 1) * 10 + (sample_n + 1) * 8 + ((sample_n + 63) // 64) * 8)
            if missing
            else (sample_n * 10 + (sample_n + 1) * 8)
        )
        sample_reported = _assert_over_max_bytes(
            (
                lambda d=sample_dict, cap=sample_payload: volas.DataFrame.from_arrow(
                    pa.table({"d": d}), copy=copy, max_bytes=cap
                )
            )
            if is_frame
            else (
                lambda d=sample_dict, cap=sample_payload: volas.Series.from_arrow(
                    d, copy=copy, max_bytes=cap
                )
            ),
            sample_payload,
            preflight=True,
        )
        overheads.append(sample_reported - sample_payload)
    assert overheads[0] == overheads[1] > 0, overheads
    assert reported == expected + overheads[0], (reported, expected, overheads)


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
    # Measure the exact constant O(1) directory/header overhead on minimal 2-row tables of each shape.
    min_floats = pa.table({"x": pa.array(np.arange(2, dtype=np.float64))})
    min_two_dense = min_floats.append_column("i", pa.array([0, 1], type=pa.int64()))
    min_two = min_floats.append_column("i", pa.array([0, None], type=pa.int64()))
    min_batches = pa.Table.from_batches(min_floats.to_batches(max_chunksize=1))

    base_floats_borrow = _find_exact_cap(
        lambda cap: volas.DataFrame.from_arrow(min_floats, copy=False, max_bytes=cap), 4096
    )
    base_floats_copy = _find_exact_cap(
        lambda cap: volas.DataFrame.from_arrow(min_floats, copy=True, max_bytes=cap), 4096
    )
    base_two_dense_borrow = _find_exact_cap(
        lambda cap: volas.DataFrame.from_arrow(min_two_dense, copy=False, max_bytes=cap), 4096
    )
    base_two_borrow = _find_exact_cap(
        lambda cap: volas.DataFrame.from_arrow(min_two, copy=False, max_bytes=cap), 4096
    )
    base_two_copy = _find_exact_cap(
        lambda cap: volas.DataFrame.from_arrow(min_two, copy=True, max_bytes=cap), 4096
    )
    base_batches_borrow = _find_exact_cap(
        lambda cap: volas.DataFrame.from_arrow(min_batches, copy=False, max_bytes=cap), 4096
    )

    floats = pa.table({"x": pa.array(np.arange(1000, dtype=np.float64))})
    two_dense = floats.append_column("i", pa.array(list(range(1000)), type=pa.int64()))
    two = floats.append_column("i", pa.array([0, None] + list(range(2, 1000)), type=pa.int64()))
    batches = pa.Table.from_batches(floats.to_batches(max_chunksize=500))
    peaks = {}
    for label, table, copy, expected_peak in [
        ("floats_borrow", floats, False, base_floats_borrow),
        ("floats_copy", floats, True, base_floats_copy + 998 * 8),
        ("two_dense_borrow", two_dense, False, base_two_dense_borrow),
        ("two_borrow", two, False, base_two_borrow + (128 - 8)),
        ("two_copy", two, True, base_two_copy + 998 * 16 + (128 - 8)),
        ("batches_borrow", batches, False, base_batches_borrow + 998 * 8),
    ]:
        peak = _find_exact_cap(
            lambda cap, t=table, c=copy: volas.DataFrame.from_arrow(t, copy=c, max_bytes=cap),
            expected_peak + 1024,
        )
        assert peak == expected_peak, (label, peak, expected_peak)
        assert _assert_over_max_bytes(
            lambda t=table, c=copy, p=peak: volas.DataFrame.from_arrow(t, copy=c, max_bytes=p - 1),
            peak - 1,
        ) >= peak
        frame = volas.DataFrame.from_arrow(table, copy=copy, max_bytes=peak)
        assert len(frame) == 1000
        assert (frame.iat[0, 0], frame.iat[-1, 0]) == (0., 999.)
        peaks[label] = peak
    assert peaks["floats_borrow"] > 0
    assert peaks["two_dense_borrow"] > peaks["floats_borrow"], peaks
    assert peaks["two_borrow"] - peaks["two_dense_borrow"] > 128, peaks
    assert peaks["floats_copy"] - (base_floats_copy - 16) == 8000, peaks
    assert peaks["floats_copy"] - base_floats_copy == 998 * 8, peaks
    assert peaks["two_copy"] - base_two_copy == 998 * 16 + (128 - 8), peaks
    assert peaks["batches_borrow"] - base_batches_borrow == 998 * 8, peaks


def test_series_max_bytes_counts_offsets_text_and_mask():
    # Measure exact O(1) owner/bitmap header overheads on minimal 2-row string arrays.
    min_null = pa.array(["a", None], type=pa.string())  # 3 offsets (24) + 1 text + 1 mask word (8) = 33
    min_dense = pa.array(["a", ""], type=pa.string())   # 3 offsets (24) + 1 text = 25
    null_overhead = _find_exact_cap(lambda cap: volas.Series.from_arrow(min_null, max_bytes=cap), 2048) - 33
    dense_overhead = _find_exact_cap(lambda cap: volas.Series.from_arrow(min_dense, max_bytes=cap), 2048) - 25
    assert null_overhead > dense_overhead > 0, (null_overhead, dense_overhead)

    # Under M16(b), a budget below the metadata-only offsets floor is refused before scanning text/mask.
    empty_2 = pa.array(["", ""], type=pa.string())
    empty_3 = pa.array(["", "", ""], type=pa.string())
    offsets_floor_2 = _find_exact_cap(lambda cap: volas.Series.from_arrow(empty_2, max_bytes=cap), 2048)
    offsets_floor_3 = _find_exact_cap(lambda cap: volas.Series.from_arrow(empty_3, max_bytes=cap), 2048)
    assert offsets_floor_3 - offsets_floor_2 == 8, (offsets_floor_2, offsets_floor_3)

    strings = pa.array(["ab", None, "cde"])  # 4 offsets, 5 bytes of text, one mask word + A.0 owner headers
    assert _assert_over_max_bytes(
        lambda: volas.Series.from_arrow(strings, max_bytes=44), 44, preflight=True
    ) == offsets_floor_3
    assert _assert_over_max_bytes(
        lambda: volas.Series.from_arrow(strings, max_bytes=offsets_floor_3),
        offsets_floor_3,
        preflight=True,
    ) == 45 + null_overhead
    peak = _find_exact_cap(lambda cap: volas.Series.from_arrow(strings, max_bytes=cap), 45 + null_overhead + 512)
    assert peak == 45 + null_overhead, (peak, null_overhead)
    assert _assert_over_max_bytes(
        lambda: volas.Series.from_arrow(strings, max_bytes=peak - 1), peak - 1
    ) >= peak
    assert volas.Series.from_arrow(strings, max_bytes=peak).to_list() == ["ab", volas.NA, "cde"]

    baseline = pa.array(["ab", "", "cde"])
    baseline_peak = _find_exact_cap(
        lambda cap: volas.Series.from_arrow(baseline, max_bytes=cap), 37 + dense_overhead + 512
    )
    assert baseline_peak == 37 + dense_overhead, (baseline_peak, dense_overhead)
    # Adding 1000 bytes of text charges exactly 1000 bytes.
    more_text = pa.array(["ab", "", "cde" + "z" * 1000])
    text_peak = _find_exact_cap(lambda cap: volas.Series.from_arrow(more_text, max_bytes=cap), baseline_peak + 1512)
    assert text_peak == baseline_peak + 1000, (text_peak, baseline_peak)
    # Adding 100 empty rows charges exactly 100 * 8 = 800 bytes of offsets.
    more_rows = pa.array(["ab", "", "cde"] + [""] * 100)
    rows_peak = _find_exact_cap(lambda cap: volas.Series.from_arrow(more_rows, max_bytes=cap), baseline_peak + 1312)
    assert rows_peak == baseline_peak + 800, (rows_peak, baseline_peak)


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
    assert _assert_over_max_bytes(lambda: _IMPORTS[entry](count), 15, preflight=True) >= 16
    one_call = (
        (lambda c: volas.Series.from_arrow(pa.array([1.0]), copy=True, max_bytes=c))
        if entry == "series"
        else (lambda c: volas.DataFrame.from_arrow(pa.table({"x": [1.0]}), copy=True, max_bytes=c))
    )
    overhead = _find_exact_cap(one_call, 4096) - 8
    assert overhead > 0, (entry, overhead)
    peak = _find_exact_cap(_IMPORTS[entry], 16 + overhead + 512)
    assert peak == 16 + overhead, (entry, peak, overhead)
    assert _assert_over_max_bytes(lambda: _IMPORTS[entry](peak - 1), peak - 1) >= peak
    assert len(_IMPORTS[entry](peak)) == 2
    if type(count) is int:
        big_call = (
            (lambda c: volas.Series.from_arrow(pa.array([1.0] * 1000), copy=True, max_bytes=c))
            if entry == "series"
            else (lambda c: volas.DataFrame.from_arrow(pa.table({"x": [1.0] * 1000}), copy=True, max_bytes=c))
        )
        big_peak = _find_exact_cap(big_call, 1000 * 8 + overhead + 512)
        assert big_peak == 1000 * 8 + overhead, (entry, big_peak, peak, overhead)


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

        # The 42 descriptors (216 B each under V-08/V-11) grow 32 -> 43 at
        # peak 75 * 216 = 16200 <= 16384, keeping old and new directories alive
        # before probes are built, while 43 * 216 + 7000 > 16384 proves null
        # chunks refund before result allocation.
        chunks, rows = 42, 25
        frame = volas.DataFrame({"x": np.zeros(7000, dtype=np.bool_)})
        null = pa.chunked_array([pa.nulls(rows)] * chunks)
        uint = pa.chunked_array([pa.array([0] * rows, type=pa.uint64())] * chunks)
        assert chunks * 216 + chunks * rows * 8 > cap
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

"""Foreign Arrow buffers are admitted once, against the C-Data specification, before
any arrow-rs constructor reads them: legal inputs import bit-exactly on every path
(borrowing or copying, one batch or many), malformed ones raise `ValueError` —
never a `PanicException`, which is not an `Exception`."""

import ctypes
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pytest

import volas


def _frame(table, copy):
    df = volas.DataFrame.from_arrow(table, copy=copy)
    return {name: df[name].to_list() for name in df.columns}


# --- many batches: each batch's dictionary is read through its own keys ---------------


def _two_batches(first, second):
    return pa.Table.from_batches([pa.record_batch({"x": first}), pa.record_batch({"x": second})])


def _dictionary(keys, values, key_type=pa.int8()):
    return pa.DictionaryArray.from_arrays(pa.array(keys, type=key_type), values)


@pytest.mark.parametrize("copy", [False, True])
def test_multi_batch_dictionaries_merging_past_their_key_type_import(copy):
    # each batch holds 64 dictionary entries under int8 keys: two batches' entries
    # together (128) overflow an int8 key, which concatenating the batches first hit
    views = [f"a{i}" for i in range(64)], [f"b{i}" for i in range(64)]
    table = _two_batches(_dictionary([0, 63, None], pa.array(views[0], type=pa.string_view())),
                         _dictionary([1, 0], pa.array(views[1], type=pa.string_view())))
    table.validate(full=True)
    assert _frame(table, copy) == {"x": ["a0", "a63", volas.NA, "b1", "b0"]}
    flags = [i % 2 == 0 for i in range(64)]
    table = _two_batches(_dictionary([0, 1], pa.array(flags)), _dictionary([1, None, 2], pa.array(flags)))
    table.validate(full=True)
    assert _frame(table, copy) == {"x": [True, False, False, volas.NA, True]}


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("values_type", [pa.string(), pa.large_string()])
def test_multi_batch_string_dictionaries_with_non_utf8_null_entries_import(copy, values_type):
    # Arrow leaves a null dictionary entry's bytes unspecified: they are never decoded
    offsets = pa.py_buffer(pa.array([0, 2, 3], type=pa.int32() if values_type == pa.string() else pa.int64())
                           .buffers()[1])
    garbage = pa.Array.from_buffers(values_type, 2, [pa.py_buffer(bytes([0b10])), offsets,
                                                     pa.py_buffer(b"\xff\xfea")])
    garbage.validate(full=True)
    table = _two_batches(_dictionary([1, 0, None], garbage), _dictionary([0, 1], pa.array(["c", "d"], type=values_type)))
    table.validate(full=True)
    assert _frame(table, copy) == {"x": ["a", volas.NA, volas.NA, "c", "d"]}


@pytest.mark.parametrize("copy", [False, True])
def test_multi_batch_tables_import_like_one_batch(copy):
    one = pa.table({
        "f": pa.array([1.5, None, -0.0, 4.25]),
        "i": pa.array([1, None, 3, 4], type=pa.int64()),
        "t": pa.array([0, 1, None, 3], type=pa.timestamp("ns")),
        "s": pa.array(["a", None, "ccc", ""]),
        "n": pa.array([None] * 4, type=pa.null()),
    })
    many = pa.Table.from_batches(one.to_batches(max_chunksize=1))
    assert many.column("f").num_chunks == 4
    assert volas.DataFrame.from_arrow(many, copy=copy).equals(volas.DataFrame.from_arrow(one, copy=True))


# --- a zero-length slice of a string dictionary ---------------------------------------


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("values_type", [pa.string(), pa.large_string()])
def test_a_dictionary_over_a_zero_length_string_slice_imports(copy, values_type):
    # the empty slice keeps its parent's first offset (5) over no value bytes
    values = pa.array(["hello", "world"], type=values_type).slice(1, 0)
    d = _dictionary([None, None], values, key_type=pa.int32())
    d.validate(full=True)
    assert volas.Series.from_arrow(d, copy=copy).to_list() == [volas.NA, volas.NA]
    assert _frame(pa.table({"x": d}), copy) == {"x": [volas.NA, volas.NA]}


# --- hand-built C-Data: a struct batch's window and a buffer-less null array -----------


class _CArray(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_int64), ("null_count", ctypes.c_int64), ("offset", ctypes.c_int64),
        ("n_buffers", ctypes.c_int64), ("n_children", ctypes.c_int64), ("buffers", ctypes.c_void_p),
        ("children", ctypes.c_void_p), ("dictionary", ctypes.c_void_p), ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


class _Stream(ctypes.Structure):
    pass


_GET = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(_Stream), ctypes.c_void_p)
_LAST_ERROR = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(_Stream))
_RELEASE = ctypes.CFUNCTYPE(None, ctypes.POINTER(_Stream))
_Stream._fields_ = [("get_schema", _GET), ("get_next", _GET), ("get_last_error", _LAST_ERROR),
                    ("release", _RELEASE), ("private_data", ctypes.c_void_p)]


def _capsule(address, name):
    new = ctypes.pythonapi.PyCapsule_New
    new.restype, new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return new(address, name, None)


class _OneBatchStream:
    """A C-Stream over `batch`, whose exported struct array `tamper` edits in place."""

    def __init__(self, batch, tamper):
        sent = []

        @_GET
        def get_schema(_, out):
            batch.schema._export_to_c(out)
            return 0

        @_GET
        def get_next(_, out):
            if sent:
                ctypes.memset(out, 0, ctypes.sizeof(_CArray))  # released: the end
                return 0
            sent.append(1)
            batch._export_to_c(out)
            tamper(_CArray.from_address(out))
            return 0

        @_LAST_ERROR
        def get_last_error(_):
            return None

        @_RELEASE
        def release(s):
            s.contents.release = _RELEASE()

        self._callbacks = (get_schema, get_next, get_last_error, release)
        self._stream = _Stream(get_schema, get_next, get_last_error, release, None)

    def __arrow_c_stream__(self, requested_schema=None):
        return _capsule(ctypes.addressof(self._stream), b"arrow_array_stream")


def _window(offset, length):
    def tamper(struct):
        struct.offset, struct.length = offset, length
    return tamper


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("offset, length", [(1, 1), (0, 2), (1 << 62, 1)])
def test_a_struct_batch_window_past_its_columns_is_refused(copy, offset, length):
    # the batch's columns hold one row: the window [offset, offset + length) must lie
    # inside every one of them, or slicing a column by it asserts in arrow-rs
    batch = pa.record_batch({"x": pa.array([1.0]), "s": pa.array(["a"])})
    with pytest.raises(ValueError, match="malformed Arrow array"):
        volas.DataFrame.from_arrow(_OneBatchStream(batch, _window(offset, length)), copy=copy)


@pytest.mark.parametrize("copy", [False, True])
def test_a_struct_batch_window_inside_its_columns_is_honoured(copy):
    batch = pa.record_batch({"x": pa.array([1.0, 2.0, 3.0]), "s": pa.array(["a", None, "c"])})
    got = _frame(_OneBatchStream(batch, _window(1, 2)), copy)
    assert got == {"x": [2.0, 3.0], "s": [volas.NA, "c"]}


class _BufferlessNulls:
    """A `null` (`n`) array: no buffers at all, so any length is representable."""

    def __init__(self, length):
        self._schema = pa.null()
        self._array = _CArray(length, length, 0, 0, 0, None, None, None, None, None)
        self._release = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda _: None)
        self._array.release = ctypes.cast(self._release, ctypes.c_void_p)

    def __arrow_c_array__(self, requested_schema=None):
        schema = pa.null().__arrow_c_schema__()
        return schema, _capsule(ctypes.addressof(self._array), b"arrow_array")


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("length", [1 << 60, (1 << 63) - 2])
def test_a_null_array_too_long_to_hold_is_refused(copy, length):
    # Count the float payload and one validity bit per row, packed into words.
    size = 8 * length + 8 * ((length + 63) // 64)
    with pytest.raises(ValueError, match=f"would materialize {size} bytes, over the host's physical memory"):
        volas.Series.from_arrow(_BufferlessNulls(length), copy=copy)


@pytest.mark.parametrize("copy", [False, True])
def test_a_stream_of_null_columns_too_long_to_hold_is_refused(copy):
    import re
    from test.test_arrow_import_budget import _find_exact_cap

    # Verify a minimal 1-batch null stream of the same shape charges directory overhead
    # on top of `sample_payload` and refuses under AR7 §6.6 at `max_bytes=sample_payload`.
    sample_rows = 100
    sample_batch = pa.record_batch({"n": pa.array([None] * sample_rows, type=pa.null())})
    sample_payload = 8 * sample_rows + 8 * ((sample_rows + 63) // 64)
    with pytest.raises(
        ValueError,
        match=rf"the Arrow import requested {sample_payload} bytes "
              rf"\(requiring {sample_payload} additional reserved bytes, only 0 available "
              rf"under max_bytes={sample_payload}\)",
    ):
        volas.DataFrame.from_arrow(_OneBatchStream(sample_batch, lambda _: None), copy=copy, max_bytes=sample_payload)
    overhead = _find_exact_cap(
        lambda cap: volas.DataFrame.from_arrow(_OneBatchStream(sample_batch, lambda _: None), copy=copy, max_bytes=cap),
        sample_payload + 4096,
    ) - sample_payload
    assert overhead > 0, overhead

    # as many rows as a frame holds (2**60 - 1): more missing values than memory holds
    def huge(struct):
        struct.length = (1 << 60) - 1
        child = ctypes.cast(struct.children, ctypes.POINTER(ctypes.POINTER(_CArray)))[0].contents
        child.length = child.null_count = (1 << 60) - 1
    batch = pa.record_batch({"n": pa.array([None], type=pa.null())})
    payload = 8 * ((1 << 60) - 1) + (1 << 57)
    with pytest.raises(ValueError, match=r"the Arrow import would materialize (\d+) bytes, over the host's physical memory") as exc:
        volas.DataFrame.from_arrow(_OneBatchStream(batch, huge), copy=copy)
    reported = int(re.search(r"would materialize (\d+) bytes", str(exc.value)).group(1))
    assert reported == payload, (reported, payload)


def test_a_short_null_array_still_imports():
    values = volas.Series.from_arrow(_BufferlessNulls(3)).to_list()
    assert len(values) == 3 and all(v is volas.NA for v in values)


@pytest.mark.parametrize("copy", [False, True])
def test_a_stream_without_rows_imports_its_columns_empty(copy):
    table = pa.table({"x": pa.array([], type=pa.float64()), "s": pa.array([], type=pa.string())})
    df = volas.DataFrame.from_arrow(table, copy=copy)
    assert list(df.columns) == ["x", "s"] and len(df) == 0
    assert df.dtypes == {"x": "float64", "s": "str"}


# --- the payload pointers and the counts the producer declares ---------------------------


class _Pair:
    """An `__arrow_c_array__` pair of capsules over the given struct addresses."""

    def __init__(self, schema, array, keep=()):
        self._addresses, self._keep = (schema, array), keep

    def __arrow_c_array__(self, requested_schema=None):
        schema, array = self._addresses
        return _capsule(schema, b"arrow_schema"), _capsule(array, b"arrow_array")


def _exported(array):
    """`array` exported into fresh, aligned C structs (leaked with their capsules)."""
    c_array, c_schema = _CArray(), ctypes.create_string_buffer(72)
    array._export_to_c(ctypes.addressof(c_array), ctypes.addressof(c_schema))
    return c_array, c_schema


def _isolated(code):
    """Run `code` in a fresh interpreter: a crash ends that process, not the suite."""
    root = Path(__file__).resolve().parent.parent
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=root)


_ISOLATED_PRELUDE = """
import ctypes, pyarrow as pa, volas
from test.test_arrow_foreign_buffers import _CArray, _Pair, _exported
"""


@pytest.mark.parametrize("layout", ["same", "inside"])
def test_an_array_and_schema_sharing_memory_are_refused(layout):
    # marking the array consumed would erase the schema the import still reads
    done = _isolated(_ISOLATED_PRELUDE + f"""
block = (ctypes.c_uint64 * 32)()
base = ctypes.addressof(block)
pa.float64()._export_to_c(base + 64)
pair = _Pair(base + 64, base + 64) if {layout!r} == "same" else _Pair(base + 64, base, keep=block)
try:
    volas.Series.from_arrow(pair)
except ValueError as e:
    print("refused:", e)
""")
    assert done.returncode == 0, done.stderr[-2000:]
    assert "refused:" in done.stdout and "overlap" in done.stdout, done.stdout


@pytest.mark.parametrize("which", ["array", "schema"])
def test_a_misaligned_payload_is_refused(which):
    done = _isolated(_ISOLATED_PRELUDE + f"""
array, schema = _exported(pa.array([1.0, 2.0]))
block = (ctypes.c_uint64 * 16)()
shifted = ctypes.addressof(block) + 1
source = array if {which!r} == "array" else schema
ctypes.memmove(shifted, ctypes.addressof(source), ctypes.sizeof(source))
pair = (_Pair(ctypes.addressof(schema), shifted) if {which!r} == "array"
        else _Pair(shifted, ctypes.addressof(array)))
try:
    volas.Series.from_arrow(pair)
except ValueError as e:
    print("refused:", e)
""")
    assert done.returncode == 0, done.stderr[-2000:]
    assert "refused:" in done.stdout and "not aligned" in done.stdout, done.stdout


@pytest.mark.parametrize("copy", [False, True])
def test_a_null_count_of_zero_over_null_cells_is_refused(copy):
    # arrow-rs drops a validity bitmap declared to hold no null: the nulls would import
    # as the values under them
    array, schema = _exported(pa.array([42.0, None, 99.0]))
    array.null_count = 0
    with pytest.raises(ValueError, match="null count of 0"):
        volas.Series.from_arrow(_Pair(ctypes.addressof(schema), ctypes.addressof(array), (array, schema)), copy=copy)
    # a bitmap whose window holds only valid cells agrees with a count of 0
    array, schema = _exported(pa.array([None, 1.0, 2.0]).slice(1))
    array.null_count = 0
    got = volas.Series.from_arrow(_Pair(ctypes.addressof(schema), ctypes.addressof(array), (array, schema)), copy=copy)
    assert got.to_list() == [1.0, 2.0]


class _Rows:
    """A top-level struct array (with its null rows) as a stream's one batch."""

    def __init__(self, rows):
        self.schema, self._rows = rows.type, rows

    def _export_to_c(self, out):
        self._rows._export_to_c(out)


@pytest.mark.parametrize("copy", [False, True])
def test_a_stream_batch_declaring_no_null_rows_over_null_rows_is_refused(copy):
    rows = pa.StructArray.from_arrays([pa.array([1.0, 2.0])], names=["a"], mask=pa.array([True, False]))

    def zero(struct):
        struct.null_count = 0

    with pytest.raises(ValueError, match="null count of 0"):
        volas.DataFrame.from_arrow(_OneBatchStream(_Rows(rows), zero), copy=copy)


class _MetadataSchema:
    """`schema` exported with `metadata` (raw bytes) on its top node or its first child."""

    def __init__(self, schema, metadata, node):
        self._schema, self._metadata, self._node = schema, ctypes.create_string_buffer(metadata, 8), node

    def _export_to_c(self, out):
        self._schema._export_to_c(out)
        fields = ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))  # format, name, metadata, ...
        if self._node == "child":
            children = ctypes.cast(fields[5], ctypes.POINTER(ctypes.c_void_p))
            fields = ctypes.cast(children[0], ctypes.POINTER(ctypes.c_void_p))
        fields[2] = ctypes.addressof(self._metadata)


class _MetadataBatch:
    def __init__(self, batch, metadata, node):
        self._batch, self.schema = batch, _MetadataSchema(batch.schema, metadata, node)

    def _export_to_c(self, out):
        self._batch._export_to_c(out)


@pytest.mark.parametrize("node", ["top", "child"])
def test_stream_schema_metadata_is_never_parsed(node):
    # volas reads names and types only: a metadata block it never uses (here one
    # declaring -1 entries; as cheaply, 2^31 - 1 entries, reserved up front) is ignored
    batch = pa.record_batch({"x": pa.array([1.0, 2.0])})
    source = _MetadataBatch(batch, (-1).to_bytes(4, "little", signed=True), node)
    assert _frame(_OneBatchStream(source, lambda _: None), False) == {"x": [1.0, 2.0]}


# --- a `null` array declares no buffer: a counted one is refused before it is read ------

_ONE_STRAY_BUFFER = """
stray = (ctypes.c_uint8 * 8)(*[0xff] * 8)  # 8 bytes, far short of a 2**30-cell bitmap
slots = (ctypes.c_void_p * 1)(ctypes.addressof(stray))
"""


@pytest.mark.parametrize("copy", [False, True])
def test_a_null_array_with_a_buffer_is_refused_before_the_buffer_is_read(copy):
    # format `n` has no buffers, so its length is backed by none: a declared buffer is
    # no validity bitmap, and reading it as one for 2**30 cells reads past its 8 bytes
    done = _isolated(_ISOLATED_PRELUDE + _ONE_STRAY_BUFFER + f"""
from test.test_arrow_foreign_buffers import _BufferlessNulls
nulls = _BufferlessNulls(1 << 30)
nulls._array.null_count, nulls._array.n_buffers, nulls._array.buffers = 0, 1, ctypes.addressof(slots)
try:
    volas.Series.from_arrow(nulls, copy={copy})
except ValueError as e:
    print("refused:", e)
""")
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    assert "refused:" in done.stdout and "a 'n' array has 0 buffers, got 1" in done.stdout, done.stdout


@pytest.mark.parametrize("copy", [False, True])
def test_a_stream_null_column_with_a_buffer_is_refused_before_the_buffer_is_read(copy):
    done = _isolated(_ISOLATED_PRELUDE + _ONE_STRAY_BUFFER + f"""
from test.test_arrow_foreign_buffers import _OneBatchStream
def stray_buffer(struct):
    child = ctypes.cast(struct.children, ctypes.POINTER(ctypes.POINTER(_CArray)))[0].contents
    child.n_buffers, child.buffers, child.null_count = 1, ctypes.addressof(slots), 0
    struct.length = child.length = 1 << 30
batch = pa.record_batch({{"n": pa.nulls(2)}})
try:
    volas.DataFrame.from_arrow(_OneBatchStream(batch, stray_buffer), copy={copy})
except ValueError as e:
    print("refused:", e)
""")
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    assert "refused:" in done.stdout and "a 'n' array has 0 buffers, got 1" in done.stdout, done.stdout

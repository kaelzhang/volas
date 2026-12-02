"""Foreign Arrow buffers are admitted once, against the C-Data specification, before
any arrow-rs constructor reads them: legal inputs import bit-exactly on every path
(borrowing or copying, one batch or many), malformed ones raise `ValueError` —
never a `PanicException`, which is not an `Exception`."""

import ctypes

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
    with pytest.raises(ValueError, match="cannot hold"):
        volas.Series.from_arrow(_BufferlessNulls(length), copy=copy)


@pytest.mark.parametrize("copy", [False, True])
def test_a_stream_of_null_columns_too_long_to_hold_is_refused(copy):
    # as many rows as a frame holds (2**60 - 1): more missing values than memory holds
    def huge(struct):
        struct.length = (1 << 60) - 1
        child = ctypes.cast(struct.children, ctypes.POINTER(ctypes.POINTER(_CArray)))[0].contents
        child.length = child.null_count = (1 << 60) - 1
    batch = pa.record_batch({"n": pa.array([None], type=pa.null())})
    with pytest.raises(ValueError, match="cannot hold"):
        volas.DataFrame.from_arrow(_OneBatchStream(batch, huge), copy=copy)


def test_a_short_null_array_still_imports():
    values = volas.Series.from_arrow(_BufferlessNulls(3)).to_list()
    assert len(values) == 3 and all(v is volas.NA or v != v for v in values)


@pytest.mark.parametrize("copy", [False, True])
def test_a_stream_without_rows_imports_its_columns_empty(copy):
    table = pa.table({"x": pa.array([], type=pa.float64()), "s": pa.array([], type=pa.string())})
    df = volas.DataFrame.from_arrow(table, copy=copy)
    assert list(df.columns) == ["x", "s"] and len(df) == 0
    assert df.dtypes == {"x": "float64", "s": "str"}

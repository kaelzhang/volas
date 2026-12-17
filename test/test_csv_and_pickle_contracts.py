"""CSV missing markers, pickle state validation, and NumPy interchange."""

import os
import pickle
import threading
import tracemalloc

import numpy as np
import pytest

import volas
import volas_rs
from volas.errors import UnsupportedDTypeError


def test_boxed_export_succeeds_under_tracemalloc():
    df = volas.DataFrame({"a": [1, 2, 3], "s": ["alpha", "beta", "gamma"]})
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        arr = df.to_numpy(dtype="object")
        assert arr.shape == (3, 2)
        assert df["s"].to_list() == ["alpha", "beta", "gamma"]
        assert df["a"].to_dict() == {0: 1, 1: 2, 2: 3}
    finally:
        if not was_tracing:
            tracemalloc.stop()


def test_boxed_export_does_not_swallow_concurrent_stderr():
    """Analytical heap pricing never redirects process-global fd 2."""
    df = volas.DataFrame({"s": [f"row-{i}" for i in range(64)]})
    r_fd, w_fd = os.pipe()
    saved_stderr = os.dup(2)
    stop = threading.Event()
    expected = b"concurrent-stderr-line\n"
    writes = 0

    def writer():
        nonlocal writes
        while not stop.is_set() and writes < 50:
            os.write(2, expected)
            writes += 1

    try:
        os.dup2(w_fd, 2)
        os.close(w_fd)
        w_fd = -1
        t = threading.Thread(target=writer)
        t.start()
        for _ in range(10):
            _ = df.to_numpy(dtype="object")
        stop.set()
        t.join()
    finally:
        os.dup2(saved_stderr, 2)
        os.close(saved_stderr)
        if w_fd != -1:
            os.close(w_fd)

    chunks = []
    while True:
        data = os.read(r_fd, 4096)
        if not data:
            break
        chunks.append(data)
    os.close(r_fd)
    captured = b"".join(chunks)
    assert captured == expected * writes


def test_labels_zone_propagates_non_attribute_error():
    """A failing `.tz` property must propagate instead of being swallowed."""

    class BrokenTzLabels(list):
        @property
        def tz(self):
            raise RuntimeError("boom-from-tz")

    with pytest.raises(RuntimeError, match="boom-from-tz"):
        volas.DataFrame({"a": [1, 2]}, index=BrokenTzLabels(["2024-01-01", "2024-01-02"]))


def test_out_of_bounds_index_raises_index_error():
    df = volas.DataFrame({"a": [10, 20]})
    with pytest.raises(IndexError):
        _ = df.iloc[5]
    with pytest.raises(IndexError):
        _ = df["a"].iloc[5]


def test_pickle_rejects_extra_keys_in_window_and_index_records():
    df = volas.DataFrame({"close": [1.0, 2.0, 3.0]}, window=2, max_lookback=1)
    _, (state,) = df.__reduce__()
    assert state["version"] == 9
    assert isinstance(state["continuation"], bytes)

    bad_state = dict(state, extra_key=123)
    with pytest.raises(ValueError, match="invalid record fields"):
        volas_rs._unpickle(bad_state)

    bad_index = dict(state)
    bad_index["index"] = dict(state["index"], extra_key=456)
    with pytest.raises(ValueError, match="invalid record fields"):
        volas_rs._unpickle(bad_index)


def test_pickle_rejects_dict_subclass_for_window_and_index():
    class SubDict(dict):
        pass

    class SubBytes(bytes):
        pass

    df = volas.DataFrame({"close": [1.0, 2.0, 3.0]}, window=2, max_lookback=1)
    _, (state,) = df.__reduce__()

    with pytest.raises(TypeError):
        volas_rs._unpickle(SubDict(state))

    sub_continuation = dict(state)
    sub_continuation["continuation"] = SubBytes(state["continuation"])
    with pytest.raises(TypeError):
        volas_rs._unpickle(sub_continuation)

    sub_index = dict(state)
    sub_index["index"] = SubDict(state["index"])
    with pytest.raises(TypeError):
        volas_rs._unpickle(sub_index)


def test_pickle_distinguishes_wrong_field_type_from_invalid_schema_version():
    restore, (state,) = volas.DataFrame({"close": [4, 7]}).__reduce__()
    with pytest.raises(TypeError) as wrong_type:
        restore(dict(state, continuation="bad"))
    assert type(wrong_type.value) is TypeError

    with pytest.raises(ValueError, match="format or schema version does not match") as wrong_version:
        restore(dict(state, version=0))
    assert type(wrong_version.value) is ValueError


def test_requested_descr_error_uses_repr():
    df = volas.DataFrame({"a": [1.0, 2.0]})
    bad_spec = "not_a_real_numpy_dtype_xyz"
    with pytest.raises(UnsupportedDTypeError) as exc_info:
        df.to_numpy(dtype=bad_spec)
    assert repr(bad_spec) in str(exc_info.value)


def test_masked_array_float16_and_byteswapped_strided_read():
    raw_f16 = np.array([1.5, -0.0, np.inf, 0.0, 2.25], dtype=np.float16)
    ma_f16 = np.ma.array(raw_f16, mask=[False, False, False, True, False])
    df = volas.DataFrame({"x": ma_f16})
    out = df["x"].to_list()
    assert out[0] == 1.5
    assert out[1] == 0.0 and np.signbit(out[1])
    assert np.isinf(out[2])
    assert out[3] is volas.NA
    assert out[4] == 2.25

    swapped = np.array([10.0, 20.0, 30.0, 40.0], dtype=">f8")[::-2]
    ma_swapped = np.ma.array(swapped, mask=[False, True])
    df_swapped = volas.DataFrame({"y": ma_swapped})
    assert df_swapped["y"].to_list() == [40.0, volas.NA]


def test_pickle_roundtrip_windowed_frame():
    df = volas.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, window=3, max_lookback=1)
    restored = pickle.loads(pickle.dumps(df))
    assert restored["close"].to_list() == [2.0, 3.0, 4.0]


def test_csv_custom_missing_marker_must_be_configured_on_read(tmp_path):
    marker = "MISSING_CUSTOM"
    path = tmp_path / "custom.csv"
    frame = volas.DataFrame({"a": [1, None, 3], "s": ["x", None, marker]})
    frame.to_csv(path, index=False, na_rep=marker)
    assert path.read_bytes() == b"a,s\n1,x\nMISSING_CUSTOM,MISSING_CUSTOM\n3,MISSING_CUSTOM\n"

    untreated = volas.read_csv(path)
    assert untreated["a"].to_list() == ["1", marker, "3"]
    assert untreated["s"].to_list() == ["x", marker, marker]

    decoded = volas.read_csv(path, keep_default_na=False, na_values=[marker])
    assert decoded["a"].dtype == "int64"
    assert decoded["a"].to_list() == [1, volas.NA, 3]
    assert decoded["s"].to_list() == ["x", volas.NA, volas.NA]


def test_csv_string_index_labels_follow_read_missing_markers(tmp_path):
    path = tmp_path / "labels.csv"
    for label, wire, default_missing in [
        ("", b",x\n,4\nok,7\n", True),
        ("NA", b",x\nNA,4\nok,7\n", True),
        ("MISSING_CUSTOM", b",x\nMISSING_CUSTOM,4\nok,7\n", False),
    ]:
        frame = volas.DataFrame({"x": [4, 7]}, index=[label, "ok"])
        frame.to_csv(path)
        assert path.read_bytes() == wire
        if default_missing:
            with pytest.raises(ValueError, match="missing"):
                volas.read_csv(path, index_col=0)
        else:
            assert volas.read_csv(path, index_col=0).index.tolist() == [label, "ok"]

        if not label:
            with pytest.raises(ValueError, match="missing"):
                volas.read_csv(path, index_col=0, keep_default_na=False)
        else:
            recovered = volas.read_csv(path, index_col=0, keep_default_na=False)
            assert recovered.index.tolist() == [label, "ok"]
            assert recovered["x"].to_list() == [4, 7]
            with pytest.raises(ValueError, match="missing"):
                volas.read_csv(path, index_col=0, keep_default_na=False, na_values=[label])

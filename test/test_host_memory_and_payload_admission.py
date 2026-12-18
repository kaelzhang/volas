"""Host-memory admission and payload-sanitization regressions across pandas import,
period folding, row/series pickling, NumPy masked arrays, widening dtype
construction, and datetime conversion.

Every over-host case uses declared, zero-stride, or Arc-shared buffers (never real
huge allocations) and runs inside an isolated child process killed past a tight RSS
cap so a regression terminates only that child.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import volas

_ROOT = Path(__file__).resolve().parent.parent
_HOST = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")

_CHILD_HEADER = """
import os, pickle, resource
import numpy as np, pandas as pd, pyarrow as pa, volas
from pandas._libs.sparse import IntIndex
H = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
def run(fn):
    try:
        res = fn()
    except BaseException as exc:
        print(f"RAISED {type(exc).__name__}: {exc}", flush=True)
    else:
        print(f"OK {res!r}", flush=True)
"""


def _rss_bytes(pid: int) -> int:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
    text = out.strip()
    if not text.isdigit():
        raise RuntimeError(f"unexpected ps output: {out!r}")
    return int(text) * 1024


def _run_guarded(body: str, *, rss_limit_mib: int = 512, timeout: float = 60.0) -> tuple[str, int]:
    """Run `body` in a fresh child process capped at `rss_limit_mib` MiB RSS."""
    limit = rss_limit_mib << 20
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD_HEADER + body],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=_ROOT,
    )
    deadline = time.monotonic() + timeout
    peak = 0
    while child.poll() is None:
        try:
            rss = _rss_bytes(child.pid)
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
        if peak > limit or time.monotonic() > deadline:
            child.kill()
            child.communicate()
            pytest.fail(
                f"child exceeded RSS/time guard before refusing: peak={peak / (1 << 20):.1f} MiB "
                f"(cap={rss_limit_mib} MiB)"
            )
        time.sleep(0.02)
    out, err = child.communicate()
    assert child.returncode == 0, (child.returncode, out[-1000:], err[-1000:])
    return out.strip(), peak


# ---------------------------------------------------------------------------
# 1. DataFrame.from_pandas: single-input, extension dtypes, index, Sparse int
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,setup_code",
    [
        (
            "single_nullable_int64",
            "n = H // 8 + 1000\n"
            "arr = pd.arrays.IntegerArray(np.broadcast_to(np.int64(1), (n,)), np.broadcast_to(False, (n,)))\n"
            "pdf = pd.DataFrame({'a': arr}, copy=False)\n",
        ),
        (
            "single_nullable_bool",
            "n = H + 1000\n"
            "arr = pd.arrays.BooleanArray(np.broadcast_to(True, (n,)), np.broadcast_to(False, (n,)))\n"
            "pdf = pd.DataFrame({'a': arr}, copy=False)\n",
        ),
        (
            "single_nullable_float64",
            "n = H // 8 + 1000\n"
            "arr = pd.arrays.FloatingArray(np.broadcast_to(np.float64(1.0), (n,)), np.broadcast_to(True, (n,)))\n"
            "pdf = pd.DataFrame({'a': arr}, copy=False)\n",
        ),
        (
            "single_sparse_float64",
            "n = H // 8 + 1000\n"
            "sa = pd.arrays.SparseArray(np.empty(0, dtype=np.float64), sparse_index=IntIndex(n, np.empty(0, dtype=np.int32)), fill_value=0.0)\n"
            "pdf = pd.DataFrame({'a': sa}, copy=False)\n",
        ),
        (
            "single_sparse_int8_widens_to_int64",
            "n = H // 8 + 1000\n"
            "sa = pd.arrays.SparseArray(np.empty(0, dtype=np.int8), sparse_index=IntIndex(n, np.empty(0, dtype=np.int32)), fill_value=0)\n"
            "pdf = pd.DataFrame({'a': sa}, copy=False)\n",
        ),
        (
            "two_sparse_float64_columns",
            "n = int(H * 0.08)\n"
            "sa = pd.arrays.SparseArray(np.empty(0, dtype=np.float64), sparse_index=IntIndex(n, np.empty(0, dtype=np.int32)), fill_value=0.0)\n"
            "pdf = pd.DataFrame({'a': sa, 'b': sa}, copy=False)\n",
        ),
        (
            "categorical_int64_to_numpy",
            "n = int(H * 0.08)\n"
            "cat = pd.Categorical._simple_new(np.broadcast_to(np.int8(0), (n,)), pd.CategoricalDtype([1]))\n"
            "pdf = pd.DataFrame({'a': cat, 'b': cat}, copy=False)\n",
        ),
        (
            "single_arrow_int64",
            "chunk = pa.array(np.zeros(1_000_000, dtype=np.int64))\n"
            "k = (H // 8) // 1_000_000 + 2\n"
            "arr = pd.arrays.ArrowExtensionArray(pa.chunked_array([chunk] * k))\n"
            "pdf = pd.DataFrame({'a': arr}, copy=False)\n",
        ),
        (
            "sparse_float64_index_only",
            "n = H // 8 + 1000\n"
            "sa = pd.arrays.SparseArray(np.empty(0, dtype=np.float64), sparse_index=IntIndex(n, np.empty(0, dtype=np.int32)), fill_value=0.0)\n"
            "pdf = pd.DataFrame(index=pd.Index(sa))\n",
        ),
        (
            "floating_array_index_only",
            "n = H // 8 + 1000\n"
            "fa = pd.arrays.FloatingArray(np.broadcast_to(np.float64(1.0), (n,)), np.broadcast_to(False, (n,)))\n"
            "pdf = pd.DataFrame(index=pd.Index(fa, copy=False))\n",
        ),
        (
            "sparse_int64_index_only",
            "n = H // 8 + 1000\n"
            "sa = pd.arrays.SparseArray(np.empty(0, dtype=np.int64), sparse_index=IntIndex(n, np.empty(0, dtype=np.int32)), fill_value=0)\n"
            "pdf = pd.DataFrame(index=pd.Index(sa))\n",
        ),
        (
            "integer_array_index_only",
            "n = H // 8 + 1000\n"
            "ia = pd.arrays.IntegerArray(np.broadcast_to(np.int64(1), (n,)), np.broadcast_to(False, (n,)))\n"
            "pdf = pd.DataFrame(index=pd.Index(ia, copy=False))\n",
        ),
        (
            "sparse_column_plus_broadcast_index",
            "n = int(H * 0.08)\n"
            "sa = pd.arrays.SparseArray(np.empty(0, dtype=np.float64), sparse_index=IntIndex(n, np.empty(0, dtype=np.int32)), fill_value=0.0)\n"
            "idx = pd.Index(np.broadcast_to(np.int64(1), (n,)), copy=False)\n"
            "pdf = pd.DataFrame({'a': sa}, index=idx, copy=False)\n",
        ),
    ],
)
def test_from_pandas_extension_and_index_over_host_refused_before_allocating(case_name, setup_code):
    out, _ = _run_guarded(
        setup_code + "run(lambda: volas.DataFrame.from_pandas(pdf))\n",
        rss_limit_mib=512,
    )
    # a float64 index is refused by its dtype before any admission or value
    float_index = case_name in ("sparse_float64_index_only", "floating_array_index_only")
    refusal = "RAISED DTypeError: cannot use a float64 column as an index" if float_index else "RAISED MemoryError:"
    assert out.startswith(refusal), f"{case_name}: {out}"


# An index that can label rows but alone exceeds the host is refused by admission before
# it is read, on both frame paths.
_LABEL_INDEX_OVER_HOST = {
    "sparse_int64": "sa = pd.arrays.SparseArray(np.empty(0, dtype=np.int64), "
    "sparse_index=IntIndex(H // 8 + 1000, np.empty(0, dtype=np.int32)), fill_value=0)\n"
    "idx = pd.Index(sa)\n",
    "integer_array": "n = H // 8 + 1000\n"
    "idx = pd.Index(pd.arrays.IntegerArray(np.broadcast_to(np.int64(1), (n,)), np.broadcast_to(False, (n,))), copy=False)\n",
}


@pytest.mark.parametrize("case_name", sorted(_LABEL_INDEX_OVER_HOST))
@pytest.mark.parametrize("call", [
    "volas.DataFrame.from_pandas(pd.DataFrame(index=idx))",
    "volas.DataFrame({}, index=idx)",
])
def test_a_label_index_alone_over_host_is_refused_before_allocating(case_name, call):
    out, _ = _run_guarded(_LABEL_INDEX_OVER_HOST[case_name] + f"run(lambda: {call})\n", rss_limit_mib=512)
    assert out.startswith("RAISED MemoryError:"), f"{case_name}: {out}"


# A column no volas dtype holds is refused from its dtype before the columns ahead of it
# are read: none of the 1 GiB first column is ever written.
@pytest.mark.parametrize("refused", ["np.zeros(2, 'c16')", "np.zeros(2, 'm8[s]')", "np.zeros(2, 'S1')", "np.zeros(2, 'V4')"])
def test_a_column_with_no_volas_dtype_is_refused_before_earlier_columns_are_read(refused):
    body = (
        "first = np.broadcast_to(np.float64(1.0), (2**27,))\n"
        f"run(lambda: volas.DataFrame({{'a': first, 'b': {refused}}}))\n"
    )
    out, peak = _run_guarded(body, rss_limit_mib=512)
    assert out.startswith("RAISED UnsupportedDTypeError:"), out
    assert peak < 512 << 20


def test_from_pandas_sparse_integer_and_other_extension_columns_roundtrip():
    pdf = pd.DataFrame(
        {
            "si64": pd.arrays.SparseArray([1, 0, 2], dtype="Sparse[int64]"),
            "si32": pd.arrays.SparseArray([3, 0, 4], dtype="Sparse[int32]"),
            "si8": pd.arrays.SparseArray([5, 0, 6], dtype="Sparse[int8]"),
            "su8": pd.arrays.SparseArray([7, 0, 8], dtype="Sparse[uint8]"),
            "sf64": pd.arrays.SparseArray([1.5, 0.0, 2.5], dtype="Sparse[float64]"),
            "sbool": pd.arrays.SparseArray([True, False, True], dtype="Sparse[bool]"),
            "ni64": pd.array([10, pd.NA, 30], dtype="Int64"),
            "ni32": pd.array([11, pd.NA, 31], dtype="Int32"),
            "nu32": pd.array([12, pd.NA, 32], dtype="UInt32"),
            "nf64": pd.array([1.25, pd.NA, 3.25], dtype="Float64"),
            "nf32": pd.array([1.5, pd.NA, 3.5], dtype="Float32"),
            "nb": pd.array([True, pd.NA, False], dtype="boolean"),
            "cat_str": pd.Categorical(["x", "y", "x"]),
            "cat_obj": pd.Categorical(pd.Index(["p", "q", "p"], dtype=object)),
        },
        index=pd.Index(pd.arrays.SparseArray([100, 200, 300], dtype="Sparse[int64]")),
    )
    df = volas.DataFrame.from_pandas(pdf)
    assert df.index.tolist() == [100, 200, 300]
    assert df["si64"].dtype == "int64" and df["si64"].to_list() == [1, 0, 2]
    assert df["si32"].dtype == "int64" and df["si32"].to_list() == [3, 0, 4]
    assert df["si8"].dtype == "int64" and df["si8"].to_list() == [5, 0, 6]
    assert df["su8"].dtype == "int64" and df["su8"].to_list() == [7, 0, 8]
    assert df["sf64"].dtype == "float64" and df["sf64"].to_list() == [1.5, 0.0, 2.5]
    assert df["sbool"].dtype == "bool" and df["sbool"].to_list() == [True, False, True]
    assert df["ni64"].dtype == "int64" and df["ni64"].to_list() == [10, volas.NA, 30]
    assert df["ni32"].dtype == "int32" and df["ni32"].to_list() == [11, volas.NA, 31]
    assert df["nu32"].dtype == "int64" and df["nu32"].to_list() == [12, volas.NA, 32]
    assert df["nf64"].dtype == "float64" and df["nf64"].to_list() == [1.25, volas.NA, 3.25]
    assert df["nf32"].dtype == "float32" and df["nf32"].to_list() == [1.5, volas.NA, 3.5]
    assert df["nb"].dtype == "bool" and df["nb"].to_list() == [True, volas.NA, False]
    assert df["cat_str"].dtype == "str" and df["cat_str"].to_list() == ["x", "y", "x"]
    assert df["cat_obj"].dtype == "str" and df["cat_obj"].to_list() == ["p", "q", "p"]

    # Empty object column and malformed BaseMaskedArray masks
    empty_obj = volas.DataFrame.from_pandas(pd.DataFrame({"o": pd.Series([], dtype=object)}))
    assert len(empty_obj) == 0 and empty_obj["o"].dtype == "float64"
    bad_mask_type = pd.arrays.IntegerArray(np.array([1, 2], dtype=np.int64), np.array([False, False]))
    bad_mask_type._mask = np.array([0, 1], dtype=np.int64)
    with pytest.raises(TypeError, match="mask"):
        volas.DataFrame.from_pandas(pd.DataFrame({"a": bad_mask_type}, copy=False))
    bad_mask_len = pd.arrays.IntegerArray(np.array([1, 2], dtype=np.int64), np.array([False, False]))
    bad_mask_len._mask = np.array([False], dtype=np.bool_)
    with pytest.raises(ValueError, match="missing mask"):
        volas.DataFrame.from_pandas(pd.DataFrame({"a": bad_mask_len}, copy=False))


# ---------------------------------------------------------------------------
# 2. Period folding & cumulate: <NA> string payload, joint admission, rollover
# ---------------------------------------------------------------------------


def test_cumulate_missing_string_period_does_not_leak_first_payload():
    ts3 = [
        pd.Timestamp("2025-01-01 00:00", tz="UTC"),
        pd.Timestamp("2025-01-01 00:01", tz="UTC"),
        pd.Timestamp("2025-01-02 00:00", tz="UTC"),
    ]
    # The default selects the valid text. An explicit strict fold suppresses
    # its bytes when the aggregate is invalid.
    for agg in ("last", "first"):
        base = volas.DataFrame({"s": ["TOP_SECRET_PAYLOAD", None, "ok"]}, index=ts3)
        assert base.cumulate("1d", cumulators={"s": agg})["s"].to_list() == ["TOP_SECRET_PAYLOAD", "ok"]
        c = base.cumulate("1d", cumulators={"s": agg}, skipna=False)
        assert c["s"].to_list() == [volas.NA, "ok"]
        pickled_col = c.__reduce__()[1][0]["columns"][0]
        assert "TOP_SECRET_PAYLOAD" not in repr(pickled_col)
        assert b"TOP_SECRET_PAYLOAD" not in bytes(pa.array(c["s"]).buffers()[2])
        assert bytes(pa.array(c["s"]).buffers()[2]) == b"ok"

    # Single-period (open period only has [secret, None])
    c1 = volas.DataFrame({"s": ["TOP_SECRET_PAYLOAD", None]}, index=ts3[:2]).cumulate(
        "1d", cumulators={"s": "last"}, skipna=False
    )
    assert c1["s"].to_list() == [volas.NA]
    assert "TOP_SECRET_PAYLOAD" not in repr(c1.__reduce__()[1][0]["columns"][0])
    assert bytes(pa.array(c1["s"]).buffers()[2]) == b""

    # Live time-frame fold turning a forming string cell missing
    tf = volas.DataFrame(
        {"s": ["TOP_SECRET_PAYLOAD"]}, index=ts3[:1], time_frame="1d", cumulators={"s": "last"}, skipna=False
    )
    tf.append(volas.DataFrame({"s": [None]}, index=ts3[1:2], dtype="str"))
    assert tf["s"].to_list() == [volas.NA]
    assert "TOP_SECRET_PAYLOAD" not in repr(tf.__reduce__()[1][0]["columns"][0])
    assert bytes(pa.array(tf["s"]).buffers()[2]) == b""


def test_cumulate_closed_last_trailing_missing_string_succeeds_without_copying_payload():
    body = """
c80 = "a" * (80 << 20)
w = int(H * 1.20) // (80 << 20)
ts3 = [
    pd.Timestamp("2025-01-01 00:00", tz="UTC"),
    pd.Timestamp("2025-01-01 00:01", tz="UTC"),
    pd.Timestamp("2025-01-02 00:00", tz="UTC"),
]
col = volas.DataFrame({"s": [c80, None, "z"]}, index=ts3)["s"]
df = volas.DataFrame({f"c{i}": col for i in range(w)}, index=col.index)
def go():
    cumulators = {f"c{i}": "last" for i in range(w)}
    try:
        df.cumulate("1d", cumulators=cumulators)
    except MemoryError:
        pass
    else:
        raise AssertionError("a selected payload must be charged")
    out = df.cumulate("1d", cumulators=cumulators, skipna=False)
    assert out["c0"].to_list() == [volas.NA, "z"]
    assert bytes(pa.array(out["c0"]).buffers()[2]) == b"z"
    return len(out)
run(go)
"""
    out, _ = _run_guarded(body, rss_limit_mib=560)
    assert out == "OK 2", out


def test_cumulate_multi_period_jointly_admits_closing_open_and_period_aggregate():
    body = """
c40 = "a" * (40 << 20)
w = int(H * 0.30) // (40 << 20)
ts3 = [
    pd.Timestamp("2025-01-01 00:00", tz="UTC"),
    pd.Timestamp("2025-01-02 00:00", tz="UTC"),
    pd.Timestamp("2025-01-02 00:01", tz="UTC"),
]
col = volas.DataFrame({"s": ["x", c40, c40]}, index=ts3)["s"]
df = volas.DataFrame({f"c{i}": col for i in range(w)}, index=col.index)
run(lambda: df.cumulate("1d", cumulators={f"c{i}": "last" for i in range(w)}))
"""
    out, _ = _run_guarded(body, rss_limit_mib=560)
    assert out.startswith("RAISED MemoryError:"), out


def test_cumulate_single_period_propagates_period_aggregate_memory_error():
    body = """
c80 = "a" * (80 << 20)
w = int(H * 1.10) // (80 << 20)
ts2 = [
    pd.Timestamp("2025-01-01 00:00", tz="UTC"),
    pd.Timestamp("2025-01-01 00:01", tz="UTC"),
]
col = volas.DataFrame({"s": [c80, "b"]}, index=ts2)["s"]
df = volas.DataFrame({f"c{i}": col for i in range(w)}, index=col.index)
run(lambda: df.cumulate("1d", cumulators={f"c{i}": "last" for i in range(w)}))
"""
    out, _ = _run_guarded(body, rss_limit_mib=560)
    assert out.startswith("RAISED MemoryError:"), out


def test_tf_append_rollover_admits_admitted_bar_reduced_before_allocating():
    body = """
c80 = "a" * (80 << 20)
w = int(H * 1.20) // (80 << 20)
ts1 = [pd.Timestamp("2025-01-01 00:00", tz="UTC")]
ts2 = [pd.Timestamp("2025-01-02 00:00", tz="UTC")]
seed_col = volas.DataFrame({"s": [""]}, index=ts1)["s"]
tf = volas.DataFrame(
    {f"c{i}": seed_col for i in range(w)},
    index=seed_col.index,
    time_frame="1d",
    cumulators={f"c{i}": "last" for i in range(w)},
)
bar_col = volas.DataFrame({"s": [c80]}, index=ts2)["s"]
bar = volas.DataFrame({f"c{i}": bar_col for i in range(w)}, index=bar_col.index)
run(lambda: tf.append(bar))
"""
    out, _ = _run_guarded(body, rss_limit_mib=560)
    assert out.startswith("RAISED MemoryError:"), out


def test_tf_seed_admits_forming_bar_shared_strings_before_allocating():
    body = """
c80 = "a" * (80 << 20)
w = int(H * 1.20) // (80 << 20)
ts1 = [pd.Timestamp("2025-01-01 00:00", tz="UTC")]
seed_col = volas.DataFrame({"s": [c80]}, index=ts1)["s"]
run(lambda: volas.DataFrame(
    {f"c{i}": seed_col for i in range(w)},
    index=seed_col.index,
    time_frame="1d",
    cumulators={f"c{i}": "last" for i in range(w)},
))
"""
    out, _ = _run_guarded(body, rss_limit_mib=560)
    assert out.startswith("RAISED MemoryError:"), out


# ---------------------------------------------------------------------------
# 3. PyRow::__reduce__ & PySeries::__reduce__
# ---------------------------------------------------------------------------


def test_row_pickle_refuses_shared_strings_over_host_memory():
    body = """
c80 = "a" * (80 << 20)
w = int(H * 1.20) // (80 << 20)
col = volas.DataFrame({"s": [c80]})["s"]
df = volas.DataFrame({f"c{i}": col for i in range(w)})
row = df.iloc[0]
run(lambda: pickle.dumps(row))
"""
    out, _ = _run_guarded(body, rss_limit_mib=560)
    assert out.startswith("RAISED MemoryError:"), out


def test_row_and_series_pickle_roundtrip_normal_values():
    import pickle

    df = volas.DataFrame({"a": [1, None], "s": ["hi", None]}, index=["r0", "r1"])
    row0 = pickle.loads(pickle.dumps(df.iloc[0]))
    assert row0.to_dict() == {"a": 1, "s": "hi"}
    row1 = pickle.loads(pickle.dumps(df.iloc[1]))
    assert row1.to_dict() == {"a": volas.NA, "s": volas.NA}
    ser = pickle.loads(pickle.dumps(df["s"]))
    assert ser.name == "s" and ser.to_list() == ["hi", volas.NA]
    pser = df["s"].to_pandas(dtype_backend="numpy_nullable")
    assert pser.name == "s" and pser.iloc[0] == "hi" and pd.isna(pser.iloc[1])


# ---------------------------------------------------------------------------
# 4. MaskedArray: widening, simultaneous peak, and direct Rust reader
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,code",
    [
        (
            "uint8_setitem",
            "n = H // 4\n"
            "df = volas.DataFrame({'a': [1.0]})\n"
            "ma = np.ma.array(np.broadcast_to(np.uint8(1), (n,)), mask=np.broadcast_to(True, (n,)))\n"
            "run(lambda: df.__setitem__('b', ma))\n",
        ),
        (
            "int8_setitem",
            "n = H // 4\n"
            "df = volas.DataFrame({'a': [1.0]})\n"
            "ma = np.ma.array(np.broadcast_to(np.int8(1), (n,)), mask=np.broadcast_to(True, (n,)))\n"
            "run(lambda: df.__setitem__('b', ma))\n",
        ),
        (
            "float16_setitem",
            "n = int(H * 0.20)\n"
            "df = volas.DataFrame({'a': [1.0]})\n"
            "ma = np.ma.array(np.broadcast_to(np.float16(1.0), (n,)), mask=np.broadcast_to(True, (n,)))\n"
            "run(lambda: df.__setitem__('b', ma))\n",
        ),
        (
            "bool_dataframe",
            "n = int(H * 0.48)\n"
            "ma = np.ma.array(np.broadcast_to(np.bool_(True), (n,)), mask=np.broadcast_to(True, (n,)))\n"
            "run(lambda: volas.DataFrame({'a': ma}))\n",
        ),
        (
            "object_dataframe",
            "n = int(H * 0.08)\n"
            "ma = np.ma.array(np.broadcast_to(np.array([None], dtype=object), (n,)), mask=np.broadcast_to(True, (n,)))\n"
            "run(lambda: volas.DataFrame({'a': ma}))\n",
        ),
    ],
)
def test_masked_array_over_host_refused_before_allocating(case_name, code):
    out, _ = _run_guarded(code, rss_limit_mib=420)
    assert out.startswith("RAISED MemoryError:"), f"{case_name}: {out}"


def test_masked_array_f64_avoids_data_copy_peak():
    body = """
n = 25_000_000  # 200 MiB output; old code held missing + copy + col + with_missing_mask (~625 MiB)
ma = np.ma.array(np.broadcast_to(np.float64(1.0), (n,)), mask=np.broadcast_to(True, (n,)), copy=False)
def go():
    df = volas.DataFrame({"a": ma})
    return (len(df), df["a"].dtype, int(df["a"].count()))
run(go)
"""
    out, peak = _run_guarded(body, rss_limit_mib=380)
    assert out == "OK (25000000, 'float64', 0)", (out, peak)


def test_masked_array_direct_reader_correctness_across_dtypes():
    # Signed & unsigned integers (including masked u64 overflow, byte-swapped, strided)
    for dt in ("i1", "i2", "i4", "i8", ">i2", ">i4", ">i8", "u1", "u2", "u4", "u8", ">u2", ">u4", ">u8"):
        arr = np.array([10, 20, 30, 40], dtype=dt)[::-1]
        ma = np.ma.array(arr, mask=[False, True, False, False])
        col = volas.DataFrame({"x": ma})["x"]
        expected_dtype = "int32" if dt.endswith("i4") else "int64"
        assert col.dtype == expected_dtype
        assert col.to_list() == [40, volas.NA, 20, 10]

    # Masked u64 > i64::MAX must be ignored; unmasked must raise OverflowError
    big_u64 = np.ma.array(np.array([5, 2**63], dtype="u8"), mask=[False, True])
    assert volas.DataFrame({"x": big_u64})["x"].to_list() == [5, volas.NA]
    with pytest.raises(OverflowError):
        volas.DataFrame({"x": np.ma.array(np.array([5, 2**63], dtype="u8"), mask=[False, False])})

    # Floats: f16, f32, f64 (native & byte-swapped, nomask, scalar mask=True/False)
    for dt, want_dt in (("f2", "float64"), (">f2", "float64"), ("f4", "float32"), (">f4", "float32"), ("f8", "float64"), (">f8", "float64")):
        ma = np.ma.array(np.array([1.5, -0.0, np.inf, 2.5], dtype=dt), mask=[False, False, True, False])
        col = volas.DataFrame({"x": ma})["x"]
        assert col.dtype == want_dt
        vals = col.to_list()
        assert vals[0] == 1.5 and vals[1] == 0.0 and vals[2] is volas.NA and vals[3] == 2.5
        assert np.signbit(vals[1])

    # Subnormal, infinity, NaN float16 and scalar masks
    special_f16 = np.ma.array(
        np.array([np.float16(2**-24), np.float16(-65504.0), np.float16(np.inf), np.float16(np.nan)], dtype="f2"),
        mask=False,
    )
    vals_f16 = volas.DataFrame({"x": special_f16})["x"].to_list()
    assert vals_f16[0] == float(np.float16(2**-24)) and vals_f16[1] == -65504.0
    assert np.isinf(vals_f16[2]) and np.isnan(vals_f16[3])
    all_masked = np.ma.array(np.array([1.0, 2.0], dtype="f8"), mask=True)
    assert volas.DataFrame({"x": all_masked})["x"].isna().to_list() == [True, True]

    # Unsupported complex / timedelta masked arrays raise TypeError without allocating
    with pytest.raises(TypeError, match="complex"):
        volas.DataFrame({"x": np.ma.array(np.array([1 + 2j], dtype=np.complex128))})
    with pytest.raises(TypeError, match="timedelta"):
        volas.DataFrame({"x": np.ma.array(np.array([1], dtype="m8[ns]"))})

    # Bool including non-0/1 raw bytes in backing buffer
    raw_b = np.array([0, 2, 255], dtype=np.uint8).view(np.bool_)
    col_b = volas.DataFrame({"x": np.ma.array(raw_b, mask=[False, False, True])})["x"]
    assert col_b.dtype == "bool" and col_b.to_list() == [False, True, volas.NA]

    # Datetime64 including masked out-of-range year and byte-swapped
    dt_ma = np.ma.array(np.array(["2025-01-01", "9999-01-01"], dtype="M8[D]"), mask=[False, True])
    col_dt = volas.DataFrame({"x": dt_ma})["x"]
    assert col_dt.dtype == "datetime64[ns]"
    assert col_dt.isna().to_list() == [False, True]
    dt_swap = np.ma.array(np.array([1, 2], dtype=">M8[s]"), mask=[True, False])
    col_dt_s = volas.DataFrame({"x": dt_swap})["x"]
    assert col_dt_s.isna().to_list() == [True, False]
    assert col_dt_s.to_list()[1] == volas.Timestamp(2_000_000_000, tz="UTC")


# ---------------------------------------------------------------------------
# 5. DataFrame(dict, dtype=...) & cumulative index + cast admission
# ---------------------------------------------------------------------------


def test_dataframe_dict_with_widening_dtype_refused_before_materializing_columns():
    body = """
n = 10_000_000
w = int(H * 0.65) // (n * 4)  # source f32 = 0.65*H, target f64 = 1.30*H
b = np.broadcast_to(np.float32(1.0), (n,))
run(lambda: volas.DataFrame({f"c{i}": b for i in range(w)}, dtype="float64"))
"""
    out, _ = _run_guarded(body, rss_limit_mib=420)
    assert out.startswith("RAISED MemoryError:"), out


def test_dataframe_dict_with_index_and_widening_dtype_admits_cumulatively():
    body = """
n = int(H * 0.08)  # f32 col = 0.32*H, i64 index = 0.64*H (sum 0.96*H), cast f64 = +0.64*H (1.60*H)
b = np.broadcast_to(np.float32(1.0), (n,))
idx = np.broadcast_to(np.int64(1), (n,))
run(lambda: volas.DataFrame({"a": b}, index=idx, dtype="float64"))
"""
    out, _ = _run_guarded(body, rss_limit_mib=420)
    assert out.startswith("RAISED MemoryError:"), out

    # Borrowed Series widened via dtype=, same-dtype ndarray cast, plus array-like bool and generic sequence guards
    base = volas.DataFrame({"a": np.array([1.0, 2.0], dtype=np.float32)})
    widened = volas.DataFrame({"a": base["a"]}, dtype="float64")
    assert widened["a"].dtype == "float64" and widened["a"].to_list() == [1.0, 2.0]
    same_dt = volas.DataFrame({"a": np.array([1.0, 2.0], dtype=np.float64)}, dtype="float64")
    assert same_dt["a"].dtype == "float64" and same_dt["a"].to_list() == [1.0, 2.0]

    body_edges = """
class BoolArrayLike:
    ndim = 1
    dtype = np.dtype("bool")
    def __len__(self): return H + 1000
class HugeSeq:
    def __len__(self): return H + 1000
    def __getitem__(self, i): return 1
run(lambda: volas.DataFrame({"a": BoolArrayLike()}))
run(lambda: volas.DataFrame({"a": HugeSeq()}))
"""
    out_edges, _ = _run_guarded(body_edges, rss_limit_mib=420)
    lines = out_edges.splitlines()
    assert len(lines) == 2 and all(line.startswith("RAISED MemoryError:") for line in lines), out_edges


# ---------------------------------------------------------------------------
# 6. Sibling sweep: to_datetime conversion peak admission
# ---------------------------------------------------------------------------


def test_to_datetime_over_host_conversion_peak_refused_before_allocating():
    body = """
n = int(H * 0.08)  # i64 input column = 0.64*H + Datetime output = 0.64*H = 1.28*H
b = np.broadcast_to(np.int64(1), (n,))
run(lambda: volas.to_datetime(b))
b_over = np.broadcast_to(np.int64(1), (H // 8 + 1000,))
run(lambda: volas.to_datetime(b_over))
"""
    out, _ = _run_guarded(body, rss_limit_mib=420)
    lines = out.splitlines()
    assert len(lines) == 2 and all(line.startswith("RAISED MemoryError:") for line in lines), out

    parsed = volas.to_datetime(["2025-01-01", None], format="%Y-%m-%d")
    assert parsed.dtype == "datetime64[ns]" and parsed.isna().to_list() == [False, True]


def test_to_datetime_prices_an_input_by_the_core_plan_at_any_size():
    # volas-core plans the conversion from the input's dtype and rows before the
    # input column is built: a dtype no conversion reads is the same TypeError
    # small and past the host, and a readable one past the host is refused.
    body = """
for rows in (2, H // 9 + 1000):
    run(lambda: volas.to_datetime(np.broadcast_to(np.True_, (rows,))))
run(lambda: volas.to_datetime(np.broadcast_to(np.float32(1), (H // 12 + 1000,)), unit="s"))
"""
    out, _ = _run_guarded(body, rss_limit_mib=420)
    lines = out.splitlines()
    assert len(lines) == 3, out
    assert all(line.startswith("RAISED DTypeError: cannot read a bool column") for line in lines[:2]), out
    assert lines[2].startswith("RAISED MemoryError:"), out

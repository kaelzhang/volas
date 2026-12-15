"""Host-memory admission for variable-width strftime, row/HTML render and shared-column frames."""

from __future__ import annotations

import pytest

from test.test_string_materialization_admission import RSS_LIMIT_BYTES, _run_guarded
import volas


@pytest.mark.parametrize(("operation", "extreme", "other"), [("cummin", "a", "z"), ("cummax", "z", "a")])
def test_frame_cumulative_extremes_admit_non_default_outputs_together(host_cap_library, operation, extreme, other):
    from test.host_cap import run_capped

    rc, stdout, stderr, peak, killed = run_capped(f"""
        extreme = {extreme!r} * (cap // 8)
        one = volas.DataFrame({{'value': [extreme, {other!r}]}})
        assert one.{operation}(min_count=2)['value'].to_list() == [volas.NA, extreme]
        frame = volas.DataFrame({{f'c{{i}}': one['value'] for i in range(9)}})
        try:
            frame.{operation}(min_count=2)
        except MemoryError as exc:
            assert 'cumulative frame values' in str(exc), str(exc)
        else:
            raise AssertionError('expected the combined cumulative output to be refused')
    """, host_cap_library)
    assert rc == 0 and not killed, (rc, stdout, stderr, peak)


@pytest.mark.parametrize(
    ("case_name", "body"),
    [
        pytest.param(
            "frame_duplicated_shared_stays_bounded",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "b"]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            dup = df.duplicated()
            assert dup.to_list() == [False, False]
            """,
            id="frame_duplicated_shared",
        ),
        pytest.param(
            "frame_duplicated_equal_rows_shared_stays_bounded",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "a" * CELL_LEN]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            assert df.duplicated(keep="first").to_list() == [False, True]
            assert df.duplicated(keep="last").to_list() == [True, False]
            """,
            id="frame_duplicated_equal_rows_shared",
        ),
        pytest.param(
            "frame_mode_shared_stays_bounded",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "z"]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            m = df.mode()
            assert len(m) == 1
            assert len(m.columns) == ROWS
            assert m["c0"].iloc[0] == "a" * CELL_LEN
            assert m[f"c{ROWS - 1}"].iloc[0] == "a" * CELL_LEN
            """,
            id="frame_mode_shared",
        ),
    ],
)
def test_shared_column_read_ops_stay_bounded_when_output_fits_memory(case_name, body):
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"{case_name} exceeded RSS limit ({peak} bytes): {stderr}"
    assert rc == 0, f"{case_name} failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"{case_name} peak RSS {peak} >= {RSS_LIMIT_BYTES}"


@pytest.mark.parametrize(
    ("case_name", "body"),
    [
        pytest.param(
            "dt_strftime_dot_f_refused",
            """
            repeats = 1_000_000
            n = HOST_BYTES // (repeats * 10) + 2
            dt = volas.to_datetime(["2024-01-01 00:00:00.123456789"] * n)
            try:
                dt.dt.strftime("%.f" * repeats)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="dt_strftime_dot_f",
        ),
        pytest.param(
            "dt_strftime_pct_z_refused",
            """
            repeats = 1_000_000
            n = HOST_BYTES // (repeats * 5) + 2
            dt = volas.to_datetime(["2024-01-01"] * n)
            try:
                dt.dt.strftime("%z" * repeats)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="dt_strftime_pct_z",
        ),
        pytest.param(
            "dt_strftime_pct_Z_refused",
            """
            repeats = 1_000_000
            n = HOST_BYTES // (repeats * 3) + 2
            dt = volas.to_datetime(["2024-01-01"] * n)
            try:
                dt.dt.strftime("%Z" * repeats)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="dt_strftime_pct_Z",
        ),
        pytest.param(
            "dt_strftime_pct_B_september_refused",
            """
            # Lower bound for %B is 3 bytes ("May"), while "September" is 9 bytes.
            repeats = 1_000_000
            n = HOST_BYTES // (repeats * 6) + 2
            dt = volas.to_datetime(["2024-09-01"] * n)
            try:
                dt.dt.strftime("%B" * repeats)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="dt_strftime_pct_B",
        ),
        pytest.param(
            "row_repr_shared_columns_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            row = df.iloc[0]
            try:
                repr(row)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="row_repr_shared",
        ),
        pytest.param(
            "row_to_string_shared_columns_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            row = df.iloc[0]
            try:
                row.to_string()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="row_to_string_shared",
        ),
        pytest.param(
            "row_to_dict_shared_columns_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            row = df.iloc[0]
            try:
                row.to_dict()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="row_to_dict_shared",
        ),
        pytest.param(
            "frame_repr_html_shared_columns_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df._repr_html_()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_repr_html_shared",
        ),
        pytest.param(
            "frame_repr_html_quote_escape_expansion_refused",
            """
            # Raw cells fit in half of physical memory; 6x quote escaping exceeds it.
            ncols = HOST_BYTES // (CELL_LEN * 3) + 2
            s = volas.DataFrame({"c": ['"' * CELL_LEN]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ncols)})
            try:
                df._repr_html_()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_repr_html_quotes",
        ),
        pytest.param(
            "frame_copied_rows_f64_slab_refused",
            """
            nrows = 1_000_000
            ncols = HOST_BYTES // ((nrows - 1) * 8) + 2
            s = volas.DataFrame({"c": np.zeros(nrows, dtype=np.float64)})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ncols)})
            try:
                df.head(nrows - 1)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_copied_rows_f64_slab",
        ),
        pytest.param(
            "frame_head_strbuf_slice_shared_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "b"]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df.head(1)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_head_strbuf_slice_shared",
        ),
        pytest.param(
            "frame_shift_shared_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "b"]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df.shift(1)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_shift_shared",
        ),
        pytest.param(
            "frame_drop_duplicates_shared_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "b"]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df.drop_duplicates()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_drop_duplicates_shared",
        ),
        pytest.param(
            "frame_drop_row_shared_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "b"]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df.drop([1])
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_drop_row_shared",
        ),
        pytest.param(
            "frame_ffill_shared_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, None]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df.ffill()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_ffill_shared",
        ),
        pytest.param(
            "frame_fillna_shared_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, None]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df.fillna("z")
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_fillna_shared",
        ),
        pytest.param(
            "frame_replace_shared_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "b"]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df.replace("b", "z")
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_replace_shared",
        ),
        pytest.param(
            "frame_cummax_shared_refused",
            """
            s = volas.DataFrame({"c": ["z" * CELL_LEN, "a"]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df.cummax()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_cummax_shared",
        ),
        pytest.param(
            "frame_sort_index_shared_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "b"]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df.sort_index(ascending=False)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_sort_index_shared",
        ),
        pytest.param(
            "frame_iloc_mask_assign_shared_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "b"]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df.iloc[1, [True] * ROWS] = "z"
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
                assert df["c0"].iloc[1] == "b"
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_iloc_mask_assign_shared",
        ),
        pytest.param(
            "frame_row_mask_assign_big_scalar_refused",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({f"c{i}": ["x", "y"] for i in range(ROWS)})
            try:
                df[[True, False]] = big
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
                assert df["c0"].iloc[0] == "x"
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_row_mask_assign_big_scalar",
        ),
        pytest.param(
            "frame_iloc_row_from_two_row_shared_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "b"]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            try:
                df.iloc[0]
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_iloc_row_two_row_shared",
        ),
        pytest.param(
            "frame_where_shared_refused",
            """
            s = volas.DataFrame({"c": ["a" * CELL_LEN, "b"]})["c"]
            m = volas.DataFrame({"c": [True, False]})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ROWS)})
            cond = volas.DataFrame({f"c{i}": m for i in range(ROWS)})
            try:
                df.where(cond, "z")
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_where_shared",
        ),
        pytest.param(
            "frame_astype_shared_refused",
            """
            nrows = 1_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            s = volas.DataFrame({"c": np.zeros(nrows, dtype=np.float64)})["c"]
            df = volas.DataFrame({f"c{i}": s for i in range(ncols)})
            try:
                df.astype({f"c{i}": "int64" for i in range(ncols)})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_astype_shared",
        ),
    ],
)
def test_oversized_frame_and_format_materialization_refused(case_name, body):
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"{case_name} exceeded RSS limit ({peak} bytes) before raising MemoryError: {stderr}"
    assert rc == 0, f"{case_name} failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"{case_name} peak RSS {peak} >= {RSS_LIMIT_BYTES}"


def test_variable_strftime_html_and_row_dedup_exact_outputs():
    dt = volas.to_datetime(
        [
            "2024-09-04 03:05:07.123456789",
            "2024-05-01 00:00:00.500",
            "2024-01-01 00:00:00",
            None,
        ]
    )
    assert dt.dt.strftime("%B|%A|%.f|%z|%Z").to_list() == [
        "September|Wednesday|.123456789|+0000|UTC",
        "May|Wednesday|.500|+0000|UTC",
        "January|Monday||+0000|UTC",
        volas.NA,
    ]
    df = volas.DataFrame(
        {"s": ['<&>"\'', None, "  lead"], "x": [1.5, float("nan"), -2.25]},
        index=["i<0>", "i&1", "i'2"],
    )
    html = df._repr_html_()
    assert "<td>&lt;&amp;&gt;&quot;&#x27;</td>" in html
    assert "<td>&lt;NA&gt;</td>" in html
    assert "<td>  lead</td>" in html
    assert "<th>i&lt;0&gt;</th>" in html
    assert "<th>i&amp;1</th>" in html
    assert "<th>i&#x27;2</th>" in html
    assert df.iloc[0].to_dict() == {"s": '<&>"\'', "x": 1.5}
    assert df.duplicated().to_list() == [False, False, False]


def test_materialization_admission_edges_and_mixed_dtypes():
    # Truncated HTML table (>60 rows) with string column and named index.
    long_df = volas.DataFrame(
        {
            "row_key": [f"k{i}" for i in range(65)],
            "s": [f"v{i}" if i % 2 == 0 else None for i in range(65)],
            "x": list(range(65)),
        }
    ).set_index("row_key")
    html = long_df._repr_html_()
    assert "row_key" in html
    assert "<td>...</td>" in html
    assert "65 rows" in html

    # Windowed frame into_owned via rolling and compaction on first-column write.
    wf = volas.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}, window=2, max_lookback=1)
    assert len(wf.rolling(2).mean()) == 2
    empty_wf = volas.DataFrame({}, window=2, max_lookback=1)
    empty_wf["a"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert len(empty_wf) == 2

    # Multi-column scalar assignment across all 7 dtypes + 1-col bool mask assign.
    ts = volas.to_datetime(volas.DataFrame({"t": ["2024-01-01", "2024-01-02"]})["t"])
    mixed = volas.DataFrame(
        {
            "f64": [1.0, 2.0],
            "f32": [1.0, 2.0],
            "i64": [1, 2],
            "i32": [1, 2],
            "b": [True, False],
            "s": ["a", "b"],
            "dt": ts,
        }
    ).astype({"f32": "float32", "i32": "int32"})
    mixed.iloc[[0], [True, False, False, False, False, False, False]] = [9.0]
    assert mixed["f64"].iloc[0] == 9.0
    mixed.iloc[[0], [True] * 7] = volas.NA
    assert mixed["f32"].isna().iloc[0]
    assert mixed["i32"].isna().iloc[0]
    assert mixed["b"].isna().iloc[0]
    assert mixed["dt"].isna().iloc[0]

    # Mode with one all-NA column and one present column.
    mode_df = volas.DataFrame({"a": [1, 1, 2], "b": [None, None, None]})
    m = mode_df.mode()
    assert m["a"].iloc[0] == 1 and m["b"].isna().iloc[0]

    # Dict astype including a string column.
    cast_df = volas.DataFrame({"a": [1, 2], "s": ["x", "y"]}).astype({"a": "float64", "s": "str"})
    assert cast_df["s"].iloc[0] == "x"

    # DataFrame.replace across NA, Datetime, numeric, and Utf8->NA.
    rep_df = volas.DataFrame(
        {
            "s": ["a", None],
            "n": [1, 2],
            "dt": ts,
        }
    )
    assert rep_df.replace(volas.NA, "z")["s"].iloc[1] == "z"
    assert rep_df.replace("a", volas.NA)["s"].isna().iloc[0]
    assert rep_df.replace(1, 10)["n"].iloc[0] == 10
    assert rep_df.replace("not-a-date", "x")["s"].iloc[0] == "a"
    t0 = volas.Timestamp("2024-01-01", tz="UTC")
    t1 = volas.Timestamp("2024-01-03", tz="UTC")
    assert rep_df.replace(t0, t1)["dt"].iloc[0] == t1

    # Numeric-only transforms still raise TypeError on string columns.
    str_df = volas.DataFrame({"s": ["a", "b"]})
    for op in (
        lambda d: d.interpolate(),
        lambda d: d.cumsum(),
        lambda d: d.cumprod(),
        lambda d: d.abs(),
        lambda d: d.clip(0.0, 1.0),
        lambda d: d.diff(),
    ):
        with pytest.raises(TypeError):
            op(str_df)

    # DataFrame.fillna typed scalar branches (Bool, I32, Datetime, numeric+bool).
    bool_na = volas.DataFrame({"b": [True, None]})
    assert list(bool_na.fillna(False)["b"]) == [True, False]
    with pytest.raises(volas.DTypeError):
        bool_na.fillna(0)
    with pytest.raises(TypeError):
        bool_na.fillna(2)
    i32_na = volas.DataFrame({"i": [1, None]}).astype({"i": "int32"})
    assert i32_na.fillna(2.0)["i"].iloc[1] == 2
    assert i32_na.fillna(2.5)["i"].iloc[1] == 2.5
    assert i32_na.fillna(True)["i"].iloc[1] == 1
    dt_na = volas.DataFrame(
        {"dt": volas.to_datetime(volas.DataFrame({"t": ["2024-01-01", None]})["t"])}
    )
    with pytest.raises(TypeError):
        dt_na.fillna(1)

    # Series.mode / Series.unique / DataFrame.nunique across all 7 dtypes.
    ts4 = volas.to_datetime(
        volas.DataFrame({"t": ["2024-01-02", "2024-01-01", "2024-01-02", "2024-01-01"]})["t"]
    )
    all7 = volas.DataFrame(
        {
            "f64": [2.0, 1.0, 2.0, 1.0],
            "f32": [2.0, 1.0, 2.0, 1.0],
            "i64": [2, 1, 2, 1],
            "i32": [2, 1, 2, 1],
            "b": [True, False, True, False],
            "s": ["b", "a", "b", "a"],
            "dt": ts4,
        }
    ).astype({"f32": "float32", "i32": "int32"})
    assert list(all7.nunique()) == [2, 2, 2, 2, 2, 2, 2]
    all7_mode = all7.mode()
    assert len(all7_mode) == 1
    for name in all7.columns:
        assert len(all7[name].mode()) == 2
        assert len(all7[name].unique()) == 2


@pytest.mark.parametrize("irregular", [False, True], ids=["range", "irregular"])
def test_scalar_window_reads_do_not_consume_the_bulk_copy_refusal(tmp_path, host_cap_library, irregular):
    import os
    import platform
    import shlex
    import subprocess
    import sys

    from test.host_cap import run_capped

    source = tmp_path / "refuse_window.c"
    source.write_text(r"""
#include <errno.h>
#include <stddef.h>
#include <stdlib.h>

static _Thread_local size_t rejected_size;
static _Thread_local size_t hits;

void refuse_size(size_t bytes) {
    rejected_size = bytes;
    hits = 0;
}

size_t armed_refusal_size(void) {
    return rejected_size;
}

size_t refusal_hits(void) {
    rejected_size = 0;
    return hits;
}

#ifdef __APPLE__
static void *probe_malloc(size_t size);
__attribute__((used, section("__DATA,__interpose")))
static const struct { void *(*replacement)(size_t); void *(*original)(size_t); }
    interpose_malloc = {probe_malloc, malloc};
#define PROBE probe_malloc
#define ALLOC malloc
#else
extern void *__libc_malloc(size_t);
#define PROBE malloc
#define ALLOC __libc_malloc
#endif

void *PROBE(size_t size) {
    if (rejected_size && size == rejected_size) {
        hits++;
        rejected_size = 0;
        errno = ENOMEM;
        return NULL;
    }
    return ALLOC(size);
}
""")
    if sys.platform == "darwin":
        flags = ["-dynamiclib", "-arch", platform.machine()]
        library = tmp_path / "refuse_window.dylib"
    elif platform.libc_ver()[0] == "glibc":
        flags = ["-shared", "-fPIC"]
        library = tmp_path / "refuse_window.so"
    else:
        pytest.skip("allocation interposition requires macOS or glibc")
    compiler = shlex.split(os.environ.get("CC") or "cc")
    subprocess.run([*compiler, *flags, str(source), "-o", str(library)], check=True)

    preload = "DYLD_INSERT_LIBRARIES" if sys.platform == "darwin" else "LD_PRELOAD"
    from pytest import MonkeyPatch

    with MonkeyPatch.context() as patch:
        prior = os.environ.get(preload)
        patch.setenv(preload, os.pathsep.join(filter(None, [str(library), prior])))
        result = run_capped(f"""
            import ctypes
            import numpy as np
            import pandas
            import pickle

            fault = ctypes.CDLL({str(library)!r})
            fault.refuse_size.argtypes = [ctypes.c_size_t]
            fault.armed_refusal_size.restype = ctypes.c_size_t
            fault.refusal_hits.restype = ctypes.c_size_t
            irregular = {irregular!r}
            index_options = (
                {{"index": 100 + 4 * np.arange(8000) + np.arange(8000) % 3}}
                if irregular else {{}}
            )
            first, hidden = (15784, 100) if irregular else (3921, 0)
            frame = volas.DataFrame(
                {{"close": np.arange(8000, dtype=np.float64)}},
                window=4079, max_lookback=3921, **index_options,
            )
            import pytest
            assert frame.iat[0, 0] == frame.at[first, "close"] == 3921.0
            before = pickle.dumps(frame)
            fault.refuse_size(32_632)
            assert frame.iat[0, 0] == 3921.0
            assert frame.at[first, "close"] == 3921.0
            assert fault.armed_refusal_size() == 32_632
            with pytest.raises(IndexError):
                frame.iat[4079, 0]
            with pytest.raises(IndexError):
                frame.iat[0, 1]
            with pytest.raises(KeyError):
                frame.at[hidden, "close"]
            with pytest.raises(MemoryError, match="frame slice bytes"):
                frame.to_numpy()
            assert fault.refusal_hits() == 1
            assert pickle.dumps(frame) == before
            if irregular:
                for labels, expected in (
                    ([15784], [3922.0, 3923.0]),
                    ([15789], [3921.0, 3923.0]),
                    (frame.index.tolist() + [frame.index[0]], []),
                ):
                    fault.refuse_size(32_632)
                    selected = frame.drop(labels)
                    assert fault.refusal_hits() == 0
                    assert selected["close"].to_list()[:2] == expected
            readers = {{
                "csv": frame.to_csv,
                "arrow": frame.__arrow_c_stream__,
                "pandas": frame.to_pandas,
                "numpy": frame.to_numpy,
                "rolling": lambda: frame.rolling(2),
            }}
            for reader, read in readers.items():
                fault.refuse_size(32_632)
                try:
                    read()
                except MemoryError as error:
                    assert "frame slice bytes" in str(error), (reader, error)
                else:
                    raise AssertionError(reader)
                finally:
                    assert fault.refusal_hits() == 1, reader
                assert pickle.dumps(frame) == before, reader
                assert frame.iat[0, 0] == 3921.0, reader
                assert frame.at[first, "close"] == 3921.0, reader
        """, host_cap_library, pages=1_048_576 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]

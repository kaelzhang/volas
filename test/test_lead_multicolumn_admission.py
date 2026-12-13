"""Host-memory admission for lead-history and multi-column materialization paths."""

from __future__ import annotations

import pytest

from test.test_string_materialization_admission import RSS_LIMIT_BYTES, _run_guarded
import volas


@pytest.mark.parametrize(
    ("case_name", "body"),
    [
        pytest.param(
            "lead_before_shared_strings_refused",
            """
            cell = "a" * 4_000_000
            nrows = 10
            lead_rows = 3
            ncols = HOST_BYTES // (lead_rows * len(cell)) + 2
            s = volas.DataFrame({"txt": [cell] * (nrows - 1) + [""]})["txt"]
            cols = {"close": [float(i + 1) for i in range(nrows)]}
            for i in range(ncols):
                cols[f"str_{i}"] = s
            df = volas.DataFrame(cols)
            _ = df["ma:4"]
            try:
                df.iloc[-1:]
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="lead_before_shared_strings",
        ),
        pytest.param(
            "copied_rows_combined_slice_and_lead_refused",
            """
            cell = "a" * 4_000_000
            nrows = 10
            vis_rows = 4
            ncols = int(HOST_BYTES * 0.65) // (vis_rows * len(cell))
            s = volas.DataFrame({"txt": [cell] * nrows})["txt"]
            cols = {"close": [float(i + 1) for i in range(nrows)]}
            for i in range(ncols):
                cols[f"str_{i}"] = s
            df = volas.DataFrame(cols)
            _ = df["ma:4"]
            # Visible 4-row slice (~0.65x RAM) and 3-row lead (~0.49x RAM) each fit alone;
            # together (~1.14x RAM) they exceed physical memory.
            try:
                df.iloc[4:8]
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="copied_rows_slice_plus_lead",
        ),
        pytest.param(
            "lead_trimmed_drop_column_refused",
            """
            cell = "a" * 4_000_000
            nrows = 10
            trim_rows = 3
            ncols = HOST_BYTES // (trim_rows * len(cell)) + 2
            s = volas.DataFrame({"txt": [cell] * (nrows - 1) + [""]})["txt"]
            cols = {"close": [float(i + 1) for i in range(nrows)]}
            for i in range(ncols):
                cols[f"str_{i}"] = s
            df = volas.DataFrame(cols)
            _ = df["ma:4"]
            _ = df["ma:7"]
            # ma:7 needs 6 lead rows (2 * 6 >= 10), so the tail slice shares lead zero-copy.
            sub = df.iloc[-1:]
            try:
                sub.drop(["ma:7"], axis=1)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="lead_trimmed_drop",
        ),
        pytest.param(
            "lead_trimmed_set_column_and_cell_write_atomic",
            """
            cell = "a" * 4_000_000
            nrows = 10
            trim_rows = 3
            ncols = HOST_BYTES // (trim_rows * len(cell)) + 2
            s = volas.DataFrame({"txt": [cell] * (nrows - 1) + [""]})["txt"]
            cols = {"close": [float(i + 1) for i in range(nrows)]}
            for i in range(ncols):
                cols[f"str_{i}"] = s
            df = volas.DataFrame(cols)
            _ = df["ma:4"]
            _ = df["ma:7"]
            sub = df.iloc[-1:]
            before = float(sub["ma:7"].iloc[0])
            ma_pos = sub.columns.index("ma:7")
            try:
                sub["ma:7"] = [0.0]
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError on column replace")
            assert float(sub["ma:7"].iloc[0]) == before
            try:
                sub.iloc[0, ma_pos] = 0.0
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError on cell write")
            assert float(sub["ma:7"].iloc[0]) == before
            """,
            id="lead_trimmed_write_atomic",
        ),
        pytest.param(
            "lead_rows_of_pickle_refused",
            """
            import pickle
            cell = "a" * 4_000_000
            nrows = 10
            lead_rows = 6
            ncols = HOST_BYTES // (lead_rows * len(cell)) + 2
            s = volas.DataFrame({"txt": [cell] * (nrows - 1) + [""]})["txt"]
            cols = {"close": [float(i + 1) for i in range(nrows)]}
            for i in range(ncols):
                cols[f"str_{i}"] = s
            df = volas.DataFrame(cols)
            _ = df["ma:7"]
            sub = df.iloc[-1:]
            try:
                pickle.dumps(sub)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="lead_rows_of_pickle",
        ),
        pytest.param(
            "lead_joined_refresh_refused",
            """
            cell = "a" * 4_000_000
            nrows = 10
            lead_rows = 6
            ncols = HOST_BYTES // (lead_rows * len(cell)) + 2
            s = volas.DataFrame({"txt": [cell] * (nrows - 1) + [""]})["txt"]
            cols = {"close": [float(i + 1) for i in range(nrows)]}
            for i in range(ncols):
                cols[f"str_{i}"] = s
            df = volas.DataFrame(cols)
            _ = df["ma:7"]
            sub = df.iloc[-1:]
            sub.iloc[0, 0] = 99.0
            try:
                _ = sub["ma:7"]
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="lead_joined_refresh",
        ),
        pytest.param(
            "cumulate_shared_strings_refused",
            """
            cell = "a" * 4_000_000
            nrows = 10
            closed = nrows - 1
            ncols = HOST_BYTES // (closed * len(cell)) + 2
            s = volas.DataFrame({"txt": [cell] * nrows})["txt"]
            idx = np.arange(nrows, dtype="int64").view("datetime64[s]").astype("datetime64[ns]")
            df = volas.DataFrame({f"str_{i}": s for i in range(ncols)}, index=idx)
            try:
                df.cumulate("1s")
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="cumulate_shared_strings",
        ),
        pytest.param(
            "cumulate_materializing_spare_doubling_refused",
            """
            cell = "a" * 4_000_000
            nrows = 10
            closed = nrows - 1
            # 1x closed output (~0.65x RAM) fits alone, but materializing doubles string capacity (~1.30x RAM).
            ncols = int(HOST_BYTES * 0.65) // (closed * len(cell))
            s = volas.DataFrame({"txt": [cell] * nrows})["txt"]
            idx = np.arange(nrows, dtype="int64").view("datetime64[s]").astype("datetime64[ns]")
            df = volas.DataFrame({f"str_{i}": s for i in range(ncols)}, index=idx)
            try:
                df.cumulate("1s")
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="cumulate_materializing_spare",
        ),
        pytest.param(
            "cumulate_single_period_shared_strings_refused",
            """
            cell = "a" * 16_000_000
            ncols = HOST_BYTES // len(cell) + 2
            s = volas.DataFrame({"txt": [cell, cell]})["txt"]
            idx = np.array([0, 500_000_000], dtype="datetime64[ns]")
            df = volas.DataFrame({f"str_{i}": s for i in range(ncols)}, index=idx)
            try:
                df.cumulate("1s")
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="cumulate_single_period",
        ),
        pytest.param(
            "frame_window_rolling_ewm_expanding_refused",
            """
            nrows = 5_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            s = volas.DataFrame({"x": np.zeros(nrows, dtype=np.float64)})["x"]
            df = volas.DataFrame({f"col_{i}": s for i in range(ncols)})
            for label, fn in [
                ("rolling.mean", lambda: df.rolling(5).mean()),
                ("rolling.count", lambda: df.rolling(5).count()),
                ("rolling.first", lambda: df.rolling(5).first()),
                ("ewm.mean", lambda: df.ewm(span=5).mean()),
                ("expanding.mean", lambda: df.expanding().mean()),
            ]:
                try:
                    fn()
                except MemoryError as exc:
                    assert "physical memory" in str(exc), f"{label}: {exc}"
                else:
                    raise AssertionError(f"expected MemoryError for {label}")
            """,
            id="frame_window_all_families",
        ),
        pytest.param(
            "dataframe_constructor_dtype_refused",
            """
            nrows = 5_000_000
            ncols = HOST_BYTES // (nrows * 4) + 2
            s = volas.DataFrame({"x": np.zeros(nrows, dtype=np.float64)})["x"]
            df = volas.DataFrame({f"col_{i}": s for i in range(ncols)})
            try:
                volas.DataFrame(df, dtype="float32")
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            # Same-dtype construction stays zero-copy and succeeds.
            same = volas.DataFrame(df, dtype="float64")
            assert same.shape == (nrows, ncols)
            """,
            id="dataframe_constructor_dtype",
        ),
        pytest.param(
            "dataframe_dict_broadcast_arrays_refused",
            """
            nrows = 5_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            base = np.broadcast_to(np.float64(1.0), (nrows,))
            mapping = {f"col_{i}": base for i in range(ncols)}
            names = list(mapping.keys())
            for label, fn in [
                ("dict", lambda: volas.DataFrame(mapping)),
                ("dict_columns", lambda: volas.DataFrame(mapping, columns=names)),
                ("dict_range", lambda: volas.DataFrame({f"col_{i}": range(nrows) for i in range(ncols)})),
            ]:
                try:
                    fn()
                except MemoryError as exc:
                    assert "physical memory" in str(exc), f"{label}: {exc}"
                else:
                    raise AssertionError(f"expected MemoryError for {label}")
            # Shared volas.Series inputs stay zero-copy and succeed.
            shared = volas.DataFrame({"x": np.zeros(nrows, dtype=np.float64)})["x"]
            ok = volas.DataFrame({f"col_{i}": shared for i in range(ncols)})
            assert ok.shape == (nrows, ncols)
            """,
            id="dataframe_dict_broadcast",
        ),
        pytest.param(
            "from_pandas_shared_columns_refused",
            """
            import pandas as pd
            nrows = 5_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            base = np.broadcast_to(np.float64(1.0), (nrows,))
            pdf = pd.DataFrame({f"col_{i}": base for i in range(ncols)}, copy=False)
            try:
                volas.DataFrame.from_pandas(pdf)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="from_pandas_shared",
        ),
        pytest.param(
            "frame_axis_none_concat_refused",
            """
            nrows = 5_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            s = volas.DataFrame({"x": np.ones(nrows, dtype=np.float64)})["x"]
            df = volas.DataFrame({f"col_{i}": s for i in range(ncols)})
            try:
                df.sum(axis=None)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_axis_none_concat",
        ),
        pytest.param(
            "frame_to_pandas_shared_refused",
            """
            nrows = 5_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            s = volas.DataFrame({"x": np.zeros(nrows, dtype=np.float64)})["x"]
            df = volas.DataFrame({f"col_{i}": s for i in range(ncols)})
            try:
                df.to_pandas()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_to_pandas_shared",
        ),
        pytest.param(
            "frame_pickle_shared_refused",
            """
            import pickle
            nrows = 5_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            s = volas.DataFrame({"x": np.zeros(nrows, dtype=np.float64)})["x"]
            df = volas.DataFrame({f"col_{i}": s for i in range(ncols)})
            try:
                pickle.dumps(df)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_pickle_shared",
        ),
        pytest.param(
            "frame_append_convert_shared_refused",
            """
            nrows = 5_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            names = [f"col_{i}" for i in range(ncols)]
            empty = volas.DataFrame({"x": np.zeros(0, dtype=np.float64)})["x"]
            target = volas.DataFrame({name: empty for name in names})
            src_col = volas.DataFrame({"x": np.zeros(nrows, dtype=np.float32)})["x"]
            incoming = volas.DataFrame({name: src_col for name in names})
            try:
                target.append(incoming)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_append_convert_shared",
        ),
    ],
)
def test_lead_and_multicolumn_materialization_refused(case_name, body):
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"{case_name} exceeded RSS limit ({peak} bytes): {stderr}"
    assert rc == 0, f"{case_name} failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"{case_name} peak RSS {peak} >= {RSS_LIMIT_BYTES}"


def test_frame_window_error_precedence_and_edge_dtypes():
    mixed = volas.DataFrame({"num": [1.0, 2.0, 3.0], "txt": ["a", "b", "c"]})
    with pytest.raises(TypeError):
        mixed.rolling(2).mean()
    with pytest.raises(TypeError):
        mixed.expanding().mean()
    with pytest.raises(TypeError):
        mixed.ewm(span=2).mean()
    first_out = mixed.expanding().first()
    assert first_out.dtypes == {"num": "float64", "txt": "str"}
    assert first_out["txt"].to_list() == ["a", "a", "a"]

    flags = volas.DataFrame({"flag": [True, False, True], "narrow": [1.0, 2.0, 3.0]}, dtype=None)
    narrow = flags.astype({"narrow": "float32"})
    out = narrow.rolling(2).first()
    assert out.dtypes == {"flag": "bool", "narrow": "float32"}
    assert out["flag"].to_list() == [volas.NA, True, False]
    assert out["narrow"].to_list()[1:] == [1.0, 2.0]

    # Exercise all frame rolling / expanding / ewm aggregators on a small numeric frame.
    vals = volas.DataFrame({"a": [1.0, 2.0, 4.0, 8.0], "b": [2.0, 4.0, 6.0, 8.0]})
    assert vals.rolling(2).quantile(0.5).shape == (4, 2)
    assert vals.rolling(2).rank().shape == (4, 2)
    exp = vals.expanding(min_periods=1)
    assert exp.count()["a"].to_list() == [1, 2, 3, 4]
    assert exp.nunique()["a"].to_list() == [1, 2, 3, 4]
    assert exp.sum()["a"].to_list() == [1.0, 3.0, 7.0, 15.0]
    assert exp.min()["a"].to_list() == [1.0, 1.0, 1.0, 1.0]
    assert exp.max()["a"].to_list() == [1.0, 2.0, 4.0, 8.0]
    assert exp.var().shape == (4, 2)
    assert exp.std().shape == (4, 2)
    assert exp.sem().shape == (4, 2)
    assert exp.skew().shape == (4, 2)
    assert exp.kurt().shape == (4, 2)
    assert exp.quantile(0.5).shape == (4, 2)
    assert exp.rank().shape == (4, 2)
    assert exp.last()["a"].to_list() == [1.0, 2.0, 4.0, 8.0]


def test_frame_input_and_pandas_export_nullable_paths():
    pd = pytest.importorskip("pandas")
    # Non-sequence container with __len__ (set) is rejected as TypeError.
    with pytest.raises(TypeError):
        volas.DataFrame({"a": {1, 2}})

    pdf = pd.DataFrame(
        {
            "i64": pd.Series([1, pd.NA, 3], dtype="Int64"),
            "i32": pd.Series([4, pd.NA, 6], dtype="Int32"),
            "dense_i64": [10, 20, 30],
            "flag": pd.Series([True, pd.NA, False], dtype="boolean"),
            "txt": pd.Series(["x", pd.NA, "z"], dtype="string"),
            "ts": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"], utc=True),
        },
        index=pd.Index(["row_a", "row_b", "row_c"]),
    )
    vf = volas.DataFrame.from_pandas(pdf)
    assert vf.dtypes == {
        "i64": "int64",
        "i32": "int32",
        "dense_i64": "int64",
        "flag": "bool",
        "txt": "str",
        "ts": "datetime64[ns]",
    }
    back_np = vf.to_pandas(dtype_backend="numpy")
    assert back_np["i64"].isna().iloc[1]
    assert list(back_np["dense_i64"]) == [10, 20, 30]
    back_null = vf.to_pandas(dtype_backend="numpy_nullable")
    assert str(back_null["i64"].dtype) == "Int64"
    assert str(back_null["flag"].dtype) == "boolean"


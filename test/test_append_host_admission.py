"""Host-memory and index-preparation admission tests for append and forming-row fold paths."""

from __future__ import annotations

import pytest

from test.test_string_materialization_admission import RSS_LIMIT_BYTES, _run_guarded


@pytest.mark.parametrize(
    ("case_name", "body"),
    [
        pytest.param(
            "append_shared_tail_same_dtype_refused",
            """
            nrows = 2_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            names = [f"col_{i}" for i in range(ncols)]
            empty = volas.DataFrame({"x": np.zeros(0, dtype=np.float64)})["x"]
            target = volas.DataFrame({name: empty for name in names})
            src = volas.DataFrame({"x": np.ones(nrows, dtype=np.float64)})["x"]
            tail = volas.DataFrame({name: src for name in names})
            try:
                target.append(tail)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            assert target.shape == (0, ncols)
            """,
            id="append_shared_tail_same_dtype",
        ),
        pytest.param(
            "append_shared_frame_cow_refused",
            """
            nrows = 2_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            names = [f"col_{i}" for i in range(ncols)]
            src = volas.DataFrame({"x": np.ones(nrows, dtype=np.float64)})["x"]
            target = volas.DataFrame({name: src for name in names})
            one = volas.DataFrame({name: [2.0] for name in names})
            try:
                target.append(one)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            assert target.shape == (nrows, ncols)
            assert float(target["col_0"].iloc[-1]) == 1.0
            """,
            id="append_shared_frame_cow",
        ),
        pytest.param(
            "append_shared_frame_same_label_replace_refused",
            """
            nrows = 2_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            names = [f"col_{i}" for i in range(ncols)]
            src = volas.DataFrame({"x": np.ones(nrows, dtype=np.float64)})["x"]
            target = volas.DataFrame({name: src for name in names})
            one = volas.DataFrame({name: [9.0] for name in names}, index=[nrows - 1])
            try:
                target.append(one)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            assert target.shape == (nrows, ncols)
            assert float(target["col_0"].iloc[-1]) == 1.0
            """,
            id="append_shared_frame_same_label_replace",
        ),
        pytest.param(
            "append_single_column_huge_zero_col_tail_refused",
            """
            import pandas as pd
            nrows = HOST_BYTES // 8 + 2
            target = volas.DataFrame({"x": [1.0]})
            empty_cols = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(nrows)))
            try:
                target.append(empty_cols)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            assert target.shape == (1, 1)
            assert float(target["x"].iloc[0]) == 1.0
            """,
            id="append_single_column_huge_zero_col_tail",
        ),
        pytest.param(
            "append_int64_index_huge_range_tail_refused",
            """
            import pandas as pd
            nrows = HOST_BYTES // 8 + 2
            target = volas.DataFrame({}, index=[0])
            tail = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(nrows)))
            try:
                target.append(tail)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            assert target.shape == (1, 0)
            assert list(target.index) == [0]
            """,
            id="append_int64_index_huge_range_tail",
        ),
        pytest.param(
            "append_range_index_materialization_refused",
            """
            import pandas as pd
            nrows = HOST_BYTES // 8 + 2
            target = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(nrows)))
            explicit = volas.DataFrame({}, index=[-1])
            try:
                target.append(explicit)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            assert target.shape == (nrows, 0)
            assert int(target.head(1).index[0]) == 0
            """,
            id="append_range_index_materialization",
        ),
        pytest.param(
            "append_combined_columns_and_index_exceeds_host_refused",
            """
            import pandas as pd
            nrows = int(HOST_BYTES * 0.60) // 8
            target = volas.DataFrame({"x": [1.0]}, index=[0])
            tail = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(nrows)))
            try:
                target.append(tail)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            assert target.shape == (1, 1)
            assert list(target.index) == [0]
            assert float(target["x"].iloc[0]) == 1.0
            """,
            id="append_combined_columns_and_index",
        ),
        pytest.param(
            "tf_same_period_fold_shared_frame_cow_refused",
            """
            nrows = 2_000_000
            ncols = HOST_BYTES // (nrows * 8) + 2
            names = [f"col_{i}" for i in range(ncols)]
            src = volas.DataFrame({"x": np.ones(nrows, dtype=np.float64)})["x"]
            idx = (np.arange(nrows, dtype="int64") * 3_600_000_000_000).view("datetime64[ns]")
            target = volas.DataFrame(
                {name: src for name in names},
                index=idx,
                time_frame="1h",
            )
            same_period = volas.DataFrame(
                {name: [2.0] for name in names},
                index=np.array([(nrows - 1) * 3_600_000_000_000 + 60_000_000_000], dtype="datetime64[ns]"),
            )
            try:
                target.append(same_period)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError on same-period fold")
            assert target.shape == (nrows, ncols)
            assert float(target["col_0"].iloc[-1]) == 1.0

            resent = volas.DataFrame(
                {name: [3.0] for name in names},
                index=np.array([(nrows - 1) * 3_600_000_000_000], dtype="datetime64[ns]"),
            )
            try:
                target.append(resent)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError on re-sent fold")
            assert target.shape == (nrows, ncols)
            assert float(target["col_0"].iloc[-1]) == 1.0
            """,
            id="tf_same_period_fold_shared_frame_cow",
        ),
    ],
)
def test_append_and_fold_host_admission_refused(case_name, body):
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"{case_name} exceeded RSS limit ({peak} bytes): {stderr}"
    assert rc == 0, f"{case_name} failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"{case_name} peak RSS {peak} >= {RSS_LIMIT_BYTES}"

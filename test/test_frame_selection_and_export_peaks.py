"""Selection and presentation charge buffers for their simultaneous lifetimes."""

import os

import pytest

from test.host_cap import run_capped


def run_at_selection_cap(script, host_cap_library, cap_bytes=3_145_728):
    pages = cap_bytes // os.sysconf("SC_PAGE_SIZE")
    status, _, stderr, _, killed = run_capped(script, host_cap_library, pages=pages)
    assert status == 0 and not killed, stderr


@pytest.mark.parametrize("accessor", ["iloc", "loc"])
def test_fancy_series_reads_price_positions_index_and_values_together(host_cap_library, accessor):
    run_at_selection_cap(f"""
        import numpy as np
        import pytest

        source = np.arange(140_001, dtype=np.int64)
        labels = 100_003 + source * 7 + source % 3
        series = volas.DataFrame({{"value": source + 5}}, index=labels)["value"]
        order = np.arange(135_001, dtype=np.int64)[::-1].copy()
        requested = order if {accessor!r} == "iloc" else labels[order]
        assert 2 * order.nbytes < cap < 3 * order.nbytes
        with pytest.raises(MemoryError):
            getattr(series, {accessor!r})[requested]
        small = getattr(series, {accessor!r})[requested[:3]]
        assert small.to_list() == [135_005, 135_004, 135_003]
        assert small.index.tolist() == [1_045_003, 1_044_998, 1_044_990]
        assert series.iat[-1] == 140_005
    """, host_cap_library)


def test_column_projection_rejects_duplicates_before_building_the_result(host_cap_library):
    run_at_selection_cap("""
        import pytest

        name = "c" * 1200
        frame = volas.DataFrame({name: [2, 3, 5, 7]}, index=[19, 23, 29, 31])
        repeated = [0] * 3000
        for rows in (0, [0, 1], slice(1, 3)):
            with pytest.raises(ValueError, match="duplicate column"):
                frame.iloc[rows, repeated]
        with pytest.raises(ValueError, match="duplicate column"):
            frame.loc[[19, 23], [name] * 2800]
        result = frame.iloc[[3, 1], [0]]
        assert result.index.tolist() == [31, 23]
        assert result[name].to_list() == [7, 3]
        assert frame[name].to_list() == [2, 3, 5, 7]
    """, host_cap_library)


def test_eval_and_copying_numpy_export_share_one_peak(host_cap_library):
    run_at_selection_cap("""
        import numpy as np
        import pytest

        values = np.arange(150_000, dtype=np.float64)
        frame = volas.DataFrame({"close": values})
        assert 2 * values.nbytes < cap < 3 * values.nbytes
        moved = frame.exec("ma:5")
        assert np.isnan(moved[:4]).all()
        np.testing.assert_allclose(moved[[4, -1]], [2., 149_997.])
        for target in ({}, {"dtype": "float64"}, {"dtype": "object"}):
            with pytest.raises(MemoryError, match="NumPy"):
                frame.exec("ma:5", na_value=0.0, **target)
        small = volas.DataFrame({"close": [2., 3., 5., 7., 11., 13.]})
        expected = [0., 0., 0., 0., 5.6, 7.8]
        for target in ({}, {"dtype": "float64"}):
            np.testing.assert_allclose(small.exec("ma:5", na_value=0.0, **target), expected)
        converted = small.exec("ma:5", dtype="object", na_value=0.0)
        assert converted.dtype == np.dtype("object")
        np.testing.assert_allclose(np.asarray(converted, dtype=float), expected)
        assert frame.iat[-1, 0] == 149_999.0
        assert "ma:5" not in frame.columns

        # exec(..., na_value=0.0) writes fill directly into the 8-byte output,
        # whereas exec(..., dtype="float64", na_value=0.0) also admits a 1-byte mask (9 bytes/row).
        import pyarrow as pa
        n8 = (cap - 262_144) // 8
        na_arr = pa.array(np.arange(n8, dtype=np.float64), mask=np.arange(n8) % 7 == 3)
        f8 = volas.DataFrame.from_arrow(pa.table({"x": na_arr}), copy=False)
        out8 = f8.exec("x", na_value=0.0)
        assert len(out8) == n8 and out8[3] == 0.0
        with pytest.raises(MemoryError, match="physical memory"):
            f8.exec("x", dtype="float64", na_value=0.0)
        n9 = (cap - 393_216) // 9
        f9 = volas.DataFrame.from_arrow(pa.table({"x": na_arr.slice(0, n9)}), copy=False)
        out9 = f9.exec("x", dtype="float64", na_value=0.0)
        assert len(out9) == n9 and out9[3] == 0.0
    """, host_cap_library)


def test_invalid_inferred_bytes_fill_precedes_visible_reads(host_cap_library):
    run_at_selection_cap("""
        import numpy as np
        import pytest

        frame = volas.DataFrame({"close": np.arange(200_000, dtype=np.float64)})
        with pytest.raises(ValueError, match=r"non-ASCII.*[|]S0"):
            frame.exec("ma:5", dtype="S", na_value="é")
        bounded = volas.DataFrame({"close": np.arange(256_000, dtype=np.float64)},
                                  window=140_000, max_lookback=116_000)
        with pytest.raises(ValueError, match=r"non-ASCII.*[|]S0"):
            bounded.to_numpy(dtype="S", na_value="é")
        with pytest.raises(ValueError, match=r"non-ASCII.*[|]S0"):
            volas.DataFrame({"value": ["ok"]})["value"].to_numpy(dtype="S", na_value="é")
        assert frame.iat[0, 0] == 0.0
    """, host_cap_library)


def test_bounded_cast_prices_the_visible_source_with_its_text_result(host_cap_library):
    run_at_selection_cap("""
        import numpy as np
        import pytest

        frame = volas.DataFrame({"x": np.arange(200_000, dtype=np.float64)},
                                window=160_000, max_lookback=40_000)
        # Every result needs at least four digits plus an eight-byte offset per row.
        assert 160_000 * (8 + 4 + 8) > cap
        with pytest.raises(MemoryError):
            frame.astype({"x": "str"})
        unchanged = frame.astype({})
        assert unchanged.index.tolist()[:2] == [40_000, 40_001]
        assert unchanged.iat[0, 0] == 40_000.0
        assert unchanged.iat[-1, 0] == 199_999.0
    """, host_cap_library)


@pytest.mark.parametrize("accessor", ["iloc", "loc"])
def test_two_axis_writes_keep_selector_budgets_and_leave_failed_targets_unchanged(host_cap_library, accessor):
    run_at_selection_cap(f"""
        import numpy as np
        import pytest

        def exceeds_cap(size):
            probe = volas.DataFrame({{"a": np.zeros(size, dtype=np.int64), "b": np.ones(size, dtype=np.int64), "c": np.zeros(size, dtype=np.int64)}})
            try:
                getattr(probe, {accessor!r})[np.ones(size, dtype=bool), [True, True, False]] = 9
            except MemoryError:
                return True
            assert probe.iat[0, 0] == 9 and probe.iat[size - 1, 1] == 9 and probe.iat[0, 2] == 0
            return False

        lo, hi = 1, cap // 64 + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if exceeds_cap(mid):
                hi = mid
            else:
                lo = mid + 1
        n = lo
        # True peak is 72n + O(1) quantized headers (<= 1 MiB): pin n so dropping an 8n selector charge fails.
        assert 64 * n + 1_048_576 < cap < 72 * n + 1_048_576, (n, cap)
        assert not exceeds_cap(n - 1), (n - 1, cap)
        frame = volas.DataFrame({{"a": np.zeros(n, dtype=np.int64), "b": np.ones(n, dtype=np.int64), "c": np.zeros(n, dtype=np.int64)}})
        rows = np.ones(n, dtype=bool)
        with pytest.raises(MemoryError):
            getattr(frame, {accessor!r})[rows, [True, True, False]] = 9
        assert frame.iat[0, 0] == 0
        assert frame.iat[n - 1, 1] == 1
        mask = np.zeros(n, dtype=bool)
        mask[:2] = True
        getattr(frame, {accessor!r})[mask, [True, True, False]] = 9
        assert frame.iloc[:3, 0].to_list() == [9, 9, 0]
        assert frame.iloc[:3, 1].to_list() == [9, 9, 1]
    """, host_cap_library, cap_bytes=12_582_912)


def test_matrix_explicit_masked_and_nullable_exports_share_visible_slice_admission(host_cap_library):
    run_at_selection_cap("""
        import numpy as np
        import pandas as pd
        import pytest

        source = np.arange(520_000, dtype=np.float64)
        frame = volas.DataFrame({"close": source}, window=499_712, max_lookback=20_288)
        visible_bytes = 499_712 * source.itemsize
        assert 2 * visible_bytes <= cap < 2 * visible_bytes + 499_712
        np.testing.assert_array_equal(frame.to_numpy()[:, 0], source[20_288:])
        np.testing.assert_array_equal(frame.to_numpy(dtype="float64")[:, 0], source[20_288:])
        with pytest.raises(MemoryError, match="masked array cells"):
            frame.to_masked_array()
        with pytest.raises(MemoryError, match="pandas export cells"):
            frame.to_pandas(dtype_backend="numpy_nullable")
        small = volas.DataFrame({"close": [2., None, 5.]})
        result = small.to_masked_array()
        assert result.mask[:, 0].tolist() == [False, True, False]
        assert result.data[[0, 2], 0].tolist() == [2., 5.]
        assert str(small.to_pandas().dtypes["close"]) == "Float64"
        assert small.to_pandas()["close"].tolist() == [2., pd.NA, 5.]
    """, host_cap_library, cap_bytes=8_388_608)


@pytest.mark.parametrize("accessor", ["iloc", "loc"])
def test_scatter_copies_are_refused_while_held_views_and_repeated_positions_are_live(host_cap_library, accessor):
    run_at_selection_cap(f"""
        import numpy as np
        import pytest

        values = np.arange(90_000, dtype=np.float64)
        frame = volas.DataFrame({{"a": values, "b": values + 7.0}})
        frozen = [frame["a"], frame["b"]]
        count = 30_000
        positions_bytes = 2 * count * np.dtype(np.intp).itemsize
        assert 4 * values.nbytes < cap < 4 * values.nbytes + positions_bytes
        with pytest.raises(MemoryError):
            getattr(frame, {accessor!r})[[0] * count, [True, True]] = 19.
        assert [frame.iat[0, j] for j in range(2)] == [0., 7.]
        assert [series.iat[0] for series in frozen] == [0., 7.]
        assert [series.iat[-1] for series in frozen] == [89_999., 90_006.]
    """, host_cap_library)


def test_datetime_index_query_and_getter_admit_the_same_two_buffers(host_cap_library):
    script = """
        import numpy as np
        import pytest

        rows = 229_376
        labels = np.arange(rows + 1, dtype=np.int64).view("datetime64[ns]")
        frame = volas.DataFrame({}, index=labels, window=rows, max_lookback=1)
        assert 2 * rows * 8 == 3_670_016
        if cap < 3_670_016:
            with pytest.raises(MemoryError):
                _ = frame.index
        else:
            actual = frame.index
            assert actual.dtype == np.dtype("datetime64[ns]")
            np.testing.assert_array_equal(actual.view(np.int64), np.arange(1, rows + 1))
    """
    run_at_selection_cap(script, host_cap_library)
    page = os.sysconf("SC_PAGE_SIZE")
    status, _, stderr, _, killed = run_capped(script, host_cap_library, pages=(4_063_232 + page - 1) // page)
    assert status == 0 and not killed, stderr


def test_exec_allows_a_python_thread_to_run_before_numpy_result_construction(monkeypatch):
    import sys
    from threading import Event, Thread
    import numpy as np
    import volas

    rows = 240_000
    frame = volas.DataFrame({"close": np.arange(rows, dtype=np.float64)})
    ready, start, ran = Event(), Event(), Event()

    def worker():
        ready.set()
        start.wait()
        ran.set()

    thread = Thread(target=worker)
    thread.start()
    ready.wait()
    original_empty = np.empty
    observations = []

    def empty(*args, **kwargs):
        observations.append(ran.is_set())
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(np, "empty", empty)
    interval = sys.getswitchinterval()
    try:
        sys.setswitchinterval(60)
        start.set()
        output = frame.exec("ma:5", dtype="U", na_value="warmup")
    finally:
        sys.setswitchinterval(interval)
        start.set()
        thread.join()
    assert observations and observations[0]
    assert output.dtype.kind == "U"
    assert output[:4].tolist() == ["warmup"] * 4
    assert output[[4, -1]].tolist() == ["2.0", "239997.0"]

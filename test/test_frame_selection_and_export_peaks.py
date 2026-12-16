"""Selection and presentation charge buffers for their simultaneous lifetimes."""

import os

import pytest

from test.host_cap import run_capped


def run_at_selection_cap(script, host_cap_library):
    pages = 98_304 // os.sysconf("SC_PAGE_SIZE")
    status, _, stderr, _, killed = run_capped(script, host_cap_library, pages=pages)
    assert status == 0 and not killed, stderr


@pytest.mark.parametrize("accessor", ["iloc", "loc"])
def test_fancy_series_reads_price_positions_index_and_values_together(host_cap_library, accessor):
    run_at_selection_cap(f"""
        import numpy as np
        import pytest

        source = np.arange(4401, dtype=np.int64)
        labels = 100_003 + source * 7 + source % 3
        series = volas.DataFrame({{"value": source + 5}}, index=labels)["value"]
        order = np.arange(4221, dtype=np.int64)[::-1].copy()
        requested = order if {accessor!r} == "iloc" else labels[order]
        assert 2 * order.nbytes < cap < 3 * order.nbytes
        with pytest.raises(MemoryError):
            getattr(series, {accessor!r})[requested]
        small = getattr(series, {accessor!r})[requested[:3]]
        assert small.to_list() == [4225, 4224, 4223]
        assert small.index.tolist() == [129_545, 129_537, 129_529]
        assert series.iat[-1] == 4405
    """, host_cap_library)


def test_column_projection_rejects_duplicates_before_building_the_result(host_cap_library):
    run_at_selection_cap("""
        import pytest

        name = "c" * 40
        frame = volas.DataFrame({name: [2, 3, 5, 7]}, index=[19, 23, 29, 31])
        repeated = [0] * 3000
        for rows in (0, [0, 1], slice(1, 3)):
            with pytest.raises(ValueError, match="duplicate column"):
                frame.iloc[rows, repeated]
        with pytest.raises(ValueError, match="duplicate column"):
            frame.loc[[19, 23], [name] * 1400]
        result = frame.iloc[[3, 1], [0]]
        assert result.index.tolist() == [31, 23]
        assert result[name].to_list() == [7, 3]
        assert frame[name].to_list() == [2, 3, 5, 7]
    """, host_cap_library)


def test_eval_and_copying_numpy_export_share_one_peak(host_cap_library):
    run_at_selection_cap("""
        import numpy as np
        import pytest

        values = np.arange(6000, dtype=np.float64)
        frame = volas.DataFrame({"close": values})
        assert 2 * values.nbytes < cap < 3 * values.nbytes
        moved = frame.exec("ma:5")
        assert np.isnan(moved[:4]).all()
        np.testing.assert_allclose(moved[[4, -1]], [2., 5997.])
        assert frame._export_plan("exec", directive="ma:5") == 0
        for kind, target in (("exec", {}), ("exec_dtype", {"dtype": "float64"}),
                             ("exec_object", {"dtype": "object"})):
            with pytest.raises(MemoryError, match="NumPy"):
                frame.exec("ma:5", na_value=0.0, **target)
            plan_args = target if kind == "exec_dtype" else {}
            with pytest.raises(MemoryError, match="NumPy"):
                frame._export_plan(kind, directive="ma:5", na_value=0.0, **plan_args)
        small = volas.DataFrame({"close": [2., 3., 5., 7., 11., 13.]})
        expected = [0., 0., 0., 0., 5.6, 7.8]
        for target in ({}, {"dtype": "float64"}):
            np.testing.assert_allclose(small.exec("ma:5", na_value=0.0, **target), expected)
        assert small._export_plan("exec", directive="ma:5", na_value=0.) == 6 * 8
        assert small._export_plan("exec_dtype", directive="ma:5", dtype="float64", na_value=0.) == 6 * 9
        assert small._export_plan("exec_object", directive="ma:5", na_value=0.) > 0
        converted = small.exec("ma:5", dtype="object", na_value=0.0)
        assert converted.dtype == np.dtype("object")
        np.testing.assert_allclose(np.asarray(converted, dtype=float), expected)
        assert frame.iat[-1, 0] == 5999.0
        assert "ma:5" not in frame.columns
    """, host_cap_library)


def test_invalid_inferred_bytes_fill_precedes_visible_reads(host_cap_library):
    run_at_selection_cap("""
        import numpy as np
        import pytest

        frame = volas.DataFrame({"close": np.arange(6200, dtype=np.float64)})
        with pytest.raises(ValueError, match=r"non-ASCII.*[|]S0"):
            frame.exec("ma:5", dtype="S", na_value="é")
        bounded = volas.DataFrame({"close": np.arange(8000, dtype=np.float64)},
                                  window=4079, max_lookback=3921)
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

        frame = volas.DataFrame({"x": np.arange(8000, dtype=np.float64)},
                                window=5200, max_lookback=2800)
        # Every result needs four digits plus an eight-byte offset per row.
        assert 5200 * (8 + 4 + 8) > cap
        with pytest.raises(MemoryError):
            frame.astype({"x": "str"})
        unchanged = frame.astype({})
        assert unchanged.index.tolist()[:2] == [2800, 2801]
        assert unchanged.iat[0, 0] == 2800.0
        assert unchanged.iat[-1, 0] == 7999.0
    """, host_cap_library)


@pytest.mark.parametrize("accessor", ["iloc", "loc"])
def test_two_axis_writes_keep_selector_budgets_and_leave_failed_targets_unchanged(host_cap_library, accessor):
    run_at_selection_cap(f"""
        import numpy as np
        import pytest

        n = 850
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
    """, host_cap_library)


def test_matrix_explicit_masked_and_nullable_exports_share_visible_slice_admission(host_cap_library):
    run_at_selection_cap("""
        import numpy as np
        import pandas as pd
        import pytest

        source = np.arange(8000, dtype=np.float64)
        frame = volas.DataFrame({"close": source}, window=6000, max_lookback=2000)
        visible_bytes = 6000 * source.itemsize
        assert 2 * visible_bytes <= cap < 2 * visible_bytes + 6000
        np.testing.assert_array_equal(frame.to_numpy()[:, 0], source[2000:])
        np.testing.assert_array_equal(frame.to_numpy(dtype="float64")[:, 0], source[2000:])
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
    """, host_cap_library)


@pytest.mark.parametrize("accessor", ["iloc", "loc"])
def test_scatter_copies_are_refused_while_held_views_and_repeated_positions_are_live(host_cap_library, accessor):
    run_at_selection_cap(f"""
        import numpy as np
        import pytest

        values = np.arange(3000, dtype=np.float64)
        frame = volas.DataFrame({{"a": values, "b": values + 7.0}})
        frozen = [frame["a"], frame["b"]]
        count = 3800
        positions_bytes = 2 * count * np.dtype(np.intp).itemsize
        assert 4 * values.nbytes < cap < 4 * values.nbytes + positions_bytes
        with pytest.raises(MemoryError):
            getattr(frame, {accessor!r})[[0] * count, [True, True]] = 19.
        assert [frame.iat[0, j] for j in range(2)] == [0., 7.]
        assert [series.iat[0] for series in frozen] == [0., 7.]
        assert [series.iat[-1] for series in frozen] == [2999., 3006.]
    """, host_cap_library)


def test_datetime_index_query_and_getter_admit_the_same_two_buffers(host_cap_library):
    script = """
        import numpy as np
        import pytest

        rows = 7000
        labels = np.arange(rows + 1, dtype=np.int64).view("datetime64[ns]")
        frame = volas.DataFrame({}, index=labels, window=rows, max_lookback=1)
        assert 2 * rows * 8 == 112000
        if cap < 112000:
            for get in (lambda: frame.index, lambda: frame._export_plan("index")):
                with pytest.raises(MemoryError):
                    get()
        else:
            assert frame._export_plan("index") == 112000
            actual = frame.index
            assert actual.dtype == np.dtype("datetime64[ns]")
            np.testing.assert_array_equal(actual.view(np.int64), np.arange(1, rows + 1))
    """
    run_at_selection_cap(script, host_cap_library)
    page = os.sysconf("SC_PAGE_SIZE")
    status, _, stderr, _, killed = run_capped(script, host_cap_library, pages=(112000 + page - 1) // page)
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

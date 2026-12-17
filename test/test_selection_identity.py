"""Identity fills preserve the frame's admitted buffers."""

import pytest

from test.host_cap import run_capped


def test_frame_missing_fill_shares_columns_under_the_cap(host_cap_library):
    pytest.importorskip("pyarrow")
    code, stdout, stderr, peak, killed = run_capped(
        """
        import tracemalloc

        import numpy as np
        import pyarrow as pa
        from test.test_arrow_import_budget import _find_exact_cap, _stream_directory_bytes

        n = cap // 10
        floats = np.arange(n, dtype=np.float64)
        floats[1] = np.nan
        ints = np.arange(n, dtype=np.int32)
        float_mask = np.zeros(n, dtype=np.bool_)
        float_mask[1] = True
        mask = np.zeros(n, dtype=np.bool_)
        mask[n // 2] = True
        assert floats.nbytes + ints.nbytes > cap
        batch = pa.record_batch({"f": pa.array(floats, mask=float_mask), "i": pa.array(ints, mask=mask)})
        source_reader = pa.RecordBatchReader.from_batches(batch.schema, [batch])
        bitmap_bytes = ((n + 63) // 64) * 8
        probe_mask = np.array([True, False], dtype=np.bool_)
        probe_batch = pa.record_batch({
            "f": pa.array(np.array([np.nan, 1.0], dtype=np.float64), mask=probe_mask),
            "i": pa.array(np.array([0, 1], dtype=np.int32), mask=probe_mask),
        })
        overhead = _find_exact_cap(
            lambda limit: volas.DataFrame.from_arrow(
                pa.RecordBatchReader.from_batches(probe_batch.schema, [probe_batch]),
                copy=False,
                max_bytes=limit,
            ),
            16 + _stream_directory_bytes(2) + 2048,
        ) - 16
        assert _stream_directory_bytes(2) <= overhead <= _stream_directory_bytes(2) + 2 * 1024, overhead
        frame = volas.DataFrame.from_arrow(source_reader, copy=False, max_bytes=2 * bitmap_bytes + overhead)
        source = frame.to_arrow()

        tracemalloc.start()
        try:
            before_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            filled = frame.fillna(volas.NA)
            rss_growth = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before_rss
            python_peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        rss_units = 1 if sys.platform == "darwin" else 1024
        assert rss_growth * rss_units < n, rss_growth
        assert python_peak < n, python_peak
        assert filled.equals(frame)
        assert filled.columns == ["f", "i"]
        assert filled["f"].dtype == "float64"
        assert filled["i"].dtype == "int32"
        result = filled.to_arrow()
        for name in filled.columns:
            before = source[name].chunk(0)
            after = result[name].chunk(0)
            assert after.equals(before)
            assert after.buffers()[1].address == before.buffers()[1].address

        try:
            frame.fillna(0)
        except MemoryError as exc:
            assert "filled frame bytes" in str(exc), exc
        else:
            raise AssertionError("a real fill must admit its output")

        try:
            frame.fillna(volas.NA, limit=-1)
        except ValueError as exc:
            assert "limit" in str(exc), exc
        else:
            raise AssertionError("an identity fill must validate the limit")
        """,
        host_cap_library,
        pages=1024,
    )
    assert code == 0 and not killed, (code, stdout, stderr, peak)

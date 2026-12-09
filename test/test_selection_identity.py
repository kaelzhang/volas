"""Identity fills preserve the frame's admitted buffers."""

from pathlib import Path

import pytest

from test.host_cap import run_capped


def test_frame_missing_fill_shares_columns_under_the_cap(host_cap_library):
    pytest.importorskip("pyarrow")
    code, stdout, stderr, peak, killed = run_capped(
        """
        import tracemalloc

        import numpy as np
        import pyarrow as pa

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
        frame = volas.DataFrame.from_arrow(source_reader, copy=False, max_bytes=2 * bitmap_bytes)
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

    root = Path(__file__).resolve().parents[1]
    source = (root / "crates/volas-python/src/frame_transform.rs").read_text(encoding="utf-8")
    fillna = source.split("pub(crate) fn fillna(", 1)[1].split("pub(crate) fn ffill(", 1)[0]
    assert "select_output_bytes(c, fill.as_ref()," not in fillna, (
        "missing fills must return before pricing selected rows"
    )

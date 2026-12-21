"""Frame and Series windows share value semantics and host admission."""

import pytest

from test.host_cap import run_capped


def test_frame_and_series_windows_use_the_same_admission(host_cap_library):
    pytest.importorskip("pyarrow")
    code, stdout, stderr, peak, killed = run_capped("""
        import numpy as np
        import pyarrow as pa
        from test.test_arrow_import_budget import _find_exact_cap, _stream_directory_bytes

        table = pa.table({"narrow": pa.array([None, 2, 5, None, 9], type=pa.int32()),
                          "wide": pa.array([1.0, None, 4.0, 8.0, 16.0])})
        frame = volas.DataFrame.from_arrow(table)
        for name in ("narrow", "wide"):
            series = frame[name]
            for result, expected in (
                (frame.rolling(4, min_periods=1, center=True).first()[name],
                 series.rolling(4, min_periods=1, center=True).first()),
                (frame.rolling(4, min_periods=1, center=True).mean()[name],
                 series.rolling(4, min_periods=1, center=True).mean()),
                (frame.expanding(2).sum()[name], series.expanding(2).sum()),
            ):
                assert result.dtype == expected.dtype
                np.testing.assert_equal(result.to_numpy(), expected.to_numpy())
        assert frame.rolling(4, min_periods=1, center=True).first()["narrow"].dtype == frame["narrow"].dtype
        assert frame["narrow"].to_list() == [volas.NA, 2, 5, volas.NA, 9]

        n = cap // 16
        values = np.arange(n, dtype=np.float64)
        probe_small = pa.table({"x": np.array([0.0], dtype=np.float64)})
        probe_wide = pa.table({"x": np.arange(1024, dtype=np.float64)})
        overhead = _find_exact_cap(
            lambda limit: volas.DataFrame.from_arrow(probe_small, copy=False, max_bytes=limit),
            _stream_directory_bytes(1) + 2048,
        )
        overhead_wide = _find_exact_cap(
            lambda limit: volas.DataFrame.from_arrow(probe_wide, copy=False, max_bytes=limit),
            _stream_directory_bytes(1) + 2048,
        )
        assert overhead == overhead_wide >= _stream_directory_bytes(1), (overhead, overhead_wide)
        full_table = pa.table({"x": values})
        try:
            volas.DataFrame.from_arrow(full_table, copy=False, max_bytes=overhead - 1)
        except ValueError:
            pass
        else:
            raise AssertionError("borrowed frame succeeded below its exact O(1) cap")
        large = volas.DataFrame.from_arrow(full_table, copy=False, max_bytes=overhead)
        for owner in (large, large["x"]):
            for operation in (owner.rolling(n, min_periods=1, center=True).mean,
                              owner.expanding().median):
                try:
                    operation()
                except MemoryError as error:
                    assert "physical memory" in str(error), error
                    print("REFUSED WINDOW")
                else:
                    raise AssertionError("window exceeded the host budget")
        assert large["x"].iloc[-1] == n - 1
    """, host_cap_library)
    assert code == 0 and not killed, (code, stdout, stderr, peak)
    assert peak < 256 * 1024 * 1024, peak
    assert stdout.splitlines().count("REFUSED WINDOW") == 4, stdout

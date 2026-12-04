"""Host-memory admission and failure atomicity for live tail compaction."""

from __future__ import annotations

import pytest

from test.test_string_materialization_admission import RSS_LIMIT_BYTES, _run_guarded


@pytest.mark.parametrize(
    ("case_name", "body"),
    [
        pytest.param(
            "compact_tail_2x_spare_f64_refused",
            """
            kept = 1_000_000
            one_col_1x = kept * 8
            # Choose ncols so 1x kept fits (~70% of host RAM) while 2x spare exceeds (~140%).
            ncols = (HOST_BYTES * 7) // (one_col_1x * 10) + 2
            assert ncols * one_col_1x < HOST_BYTES
            assert ncols * one_col_1x * 2 > HOST_BYTES
            base = volas.DataFrame(
                {
                    "f": np.zeros(kept * 2 + 10, dtype=np.float64),
                    "i": np.zeros(kept * 2 + 10, dtype=np.int64),
                }
            )
            fcol = base["f"]
            cols = {f"c{i}": fcol for i in range(ncols)}
            cols["i"] = base["i"]
            df = volas.DataFrame(cols)
            try:
                volas.DataFrame(df, window=kept, max_lookback=0)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="compact_tail_2x_spare_f64",
        ),
        pytest.param(
            "compact_tail_2x_spare_f32_refused",
            """
            kept = 2_000_000
            one_col_1x = kept * 4
            ncols = (HOST_BYTES * 7) // (one_col_1x * 10) + 2
            assert ncols * one_col_1x < HOST_BYTES
            assert ncols * one_col_1x * 2 > HOST_BYTES
            base = volas.DataFrame(
                {
                    "f": np.zeros(kept * 2 + 10, dtype=np.float32),
                    "i": np.zeros(kept * 2 + 10, dtype=np.int64),
                }
            )
            fcol = base["f"]
            cols = {f"c{i}": fcol for i in range(ncols)}
            cols["i"] = base["i"]
            df = volas.DataFrame(cols)
            try:
                volas.DataFrame(df, window=kept, max_lookback=0)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="compact_tail_2x_spare_f32",
        ),
        pytest.param(
            "compact_tail_2x_spare_carried_directive_refused",
            """
            kept = 1_000_000
            one_col_1x = kept * 8
            ncols = (HOST_BYTES * 7) // (one_col_1x * 10) + 2
            assert ncols * one_col_1x < HOST_BYTES
            assert ncols * one_col_1x * 2 > HOST_BYTES
            base = volas.DataFrame({"f": np.ones(kept * 2 + 10, dtype=np.float64)})
            fcol = base["f"]
            df = volas.DataFrame({f"c{i}": fcol for i in range(ncols)})
            try:
                volas.DataFrame(df, window=kept, max_lookback=["ema:3@c0"])
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="compact_tail_2x_spare_carried",
        ),
        pytest.param(
            "compact_tail_lead_before_bytes_refused",
            """
            # Kept tail rows [6..12] hold empty strings (~1 MiB), while the 5-row lead
            # [1..6] for ma:5@close includes row 5's 16 MB string shared across ROWS columns.
            big = "a" * CELL_LEN
            s = volas.DataFrame({"s": [""] * 5 + [big] + [""] * 6})["s"]
            cols = {"close": [float(i) for i in range(1, 13)]}
            for i in range(ROWS):
                cols[f"s{i}"] = s
            df = volas.DataFrame(cols)
            _ = df["ma:5@close"]
            try:
                volas.DataFrame(df, window=2, max_lookback=4)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="compact_tail_lead_before_bytes",
        ),
        pytest.param(
            "rows_lead_before_bytes_refused",
            """
            # Visible 1-row slice [11..12] holds empty strings, while its 5-row lead
            # [6..11] for ma:5@close includes row 10's 16 MB string shared across ROWS columns.
            big = "a" * CELL_LEN
            s = volas.DataFrame({"s": [""] * 10 + [big, ""]})["s"]
            cols = {"close": [float(i) for i in range(1, 13)]}
            for i in range(ROWS):
                cols[f"s{i}"] = s
            df = volas.DataFrame(cols)
            _ = df["ma:5@close"]
            try:
                df.iloc[-1:]
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="rows_lead_before_bytes",
        ),
    ],
)
def test_compact_tail_and_lead_admission_refused_before_allocation(case_name, body):
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"{case_name} exceeded RSS limit ({peak} bytes) before raising MemoryError: {stderr}"
    assert rc == 0, f"{case_name} failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"{case_name} peak RSS {peak} >= {RSS_LIMIT_BYTES}"


def test_windowed_compaction_preserves_exact_indicators_and_mixed_dtypes():
    import numpy as np
    import volas

    closes = [10.0, 12.0, 11.0, 14.0, 13.0, 15.0, 16.0, 15.0, 18.0, 17.0, 19.0, 20.0]
    seed = {
        "close": np.array(closes[:6], dtype=np.float64),
        "narrow": np.array(closes[:6], dtype=np.float32),
        "vol": np.array(list(range(100, 106)), dtype=np.int64),
        "sym": [f"s{i}" for i in range(6)],
    }
    wf = volas.DataFrame(seed, window=3, max_lookback=["ema:3@close", "ma:3@close"])
    full = volas.DataFrame(seed)
    _ = full["ema:3@close"]
    _ = full["ma:3@close"]

    for i in range(6, len(closes)):
        bar = {"close": closes[i], "narrow": np.float32(closes[i]), "vol": 100 + i, "sym": f"s{i}"}
        wf.append(bar)
        full.append(bar)
        wf.fulfill()
        full.fulfill()
        assert wf["ema:3@close"].to_list() == full["ema:3@close"].iloc[-3:].to_list()
        assert wf["ma:3@close"].to_list() == full["ma:3@close"].iloc[-3:].to_list()
        assert wf["narrow"].to_list() == full["narrow"].iloc[-3:].to_list()
        assert wf["vol"].to_list() == full["vol"].iloc[-3:].to_list()
        assert wf["sym"].to_list() == full["sym"].iloc[-3:].to_list()


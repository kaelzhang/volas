"""Host-memory admission for string broadcast, copy, reorder, strftime and aligned text."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time

import pytest

import volas

RSS_LIMIT_BYTES = 256 * 1024 * 1024


def _host_memory_bytes() -> int:
    if hasattr(os, "sysconf"):
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGESIZE")
        if pages > 0 and size > 0:
            return pages * size
    return 16 * 1024 * 1024 * 1024


def _child_rss_bytes(pid: int) -> int:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
    text = out.strip()
    if not text.isdigit():
        raise RuntimeError(f"unexpected ps output: {out!r}")
    return int(text) * 1024


def _sample_child_rss_or_fail(proc: subprocess.Popen[str]) -> int | None:
    """Measure a watched child's RSS, or fail closed if ``ps`` cannot measure it.

    Returns ``None`` only when ``ps`` failed because the child already exited.
    """
    try:
        return _child_rss_bytes(proc.pid)
    except (subprocess.CalledProcessError, RuntimeError) as exc:
        if proc.poll() is not None:
            return None
        proc.kill()
        proc.communicate(timeout=5)
        pytest.fail(
            f"cannot measure child RSS (ps unavailable: {exc}): "
            "refusing to run an unbounded admission probe"
        )
    except OSError as exc:
        proc.kill()
        proc.communicate(timeout=5)
        pytest.fail(
            f"cannot measure child RSS (ps unavailable: {exc}): "
            "refusing to run an unbounded admission probe"
        )


def _run_guarded(body: str) -> tuple[int, str, str, int, bool]:
    """Run ``body`` in an isolated child under an RSS ceiling so unguarded allocations fail fast."""
    cell_len = 16_000_000
    host = _host_memory_bytes()
    rows = host // cell_len + 2
    script = textwrap.dedent(
        f"""
        import os, resource, sys
        import numpy as np
        import volas

        CELL_LEN = {cell_len}
        ROWS = {rows}
        HOST_BYTES = {host}
        if os.name == "posix":
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        """
    ) + textwrap.dedent(body) + textwrap.dedent(
        """
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
        print(f"PEAK_RSS={peak}")
        """
    )
    proc = subprocess.Popen(
        [sys.executable, "-B", "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    killed_for_rss = False
    max_observed = 0
    deadline = time.monotonic() + 30.0
    while proc.poll() is None:
        rss = _sample_child_rss_or_fail(proc)
        if rss is None:
            break
        if rss > max_observed:
            max_observed = rss
        if rss > RSS_LIMIT_BYTES:
            killed_for_rss = True
            proc.kill()
            break
        if time.monotonic() > deadline:
            proc.kill()
            break
        time.sleep(0.01)
    stdout, stderr = proc.communicate(timeout=5)
    for line in stdout.splitlines():
        if line.startswith("PEAK_RSS="):
            max_observed = max(max_observed, int(line.split("=", 1)[1]))
    return proc.returncode, stdout, stderr, max_observed, killed_for_rss


@pytest.mark.parametrize(
    ("case_name", "body"),
    [
        pytest.param(
            "series_eq_scalar_str_avoids_broadcast",
            """
            big = "a" * CELL_LEN
            s = volas.DataFrame({"s": [big] + [""] * (ROWS - 1)})["s"]
            mask = (s == big)
            assert bool(mask.iloc[0]) is True and bool(mask.iloc[1]) is False and mask.sum() == 1
            """,
            id="series_eq_scalar_str",
        ),
        pytest.param(
            "frame_eq_scalar_str_avoids_broadcast",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"s": [big] + [""] * (ROWS - 1)})
            mask = (df == big)
            assert bool(mask["s"].iloc[0]) is True and bool(mask["s"].iloc[1]) is False and mask["s"].sum() == 1
            """,
            id="frame_eq_scalar_str",
        ),
        pytest.param(
            "series_fillna_limit_one_materializes_only_replaced_cell",
            """
            big = "a" * CELL_LEN
            s = volas.DataFrame({"s": ["x"] + [None] * (ROWS - 1)})["s"]
            out = s.fillna(big, limit=1)
            assert out.iloc[0] == "x" and out.iloc[1] == big and out.iloc[2] is volas.NA
            """,
            id="series_fillna_limit1",
        ),
        pytest.param(
            "frame_fillna_limit_one_materializes_only_replaced_cell",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"s": ["x"] + [None] * (ROWS - 1)})
            out = df.fillna(big, limit=1)
            assert out["s"].iloc[0] == "x" and out["s"].iloc[1] == big and out["s"].iloc[2] is volas.NA
            """,
            id="frame_fillna_limit1",
        ),
    ],
)
def test_scalar_string_operations_stay_bounded_when_output_fits_memory(case_name, body):
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"{case_name} exceeded RSS limit ({peak} bytes): {stderr}"
    assert rc == 0, f"{case_name} failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"{case_name} peak RSS {peak} >= {RSS_LIMIT_BYTES}"


@pytest.mark.parametrize(
    ("case_name", "expected_exc", "body"),
    [
        pytest.param(
            "series_fillna_all_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            s = volas.DataFrame({"s": ["x"] + [None] * ROWS})["s"]
            try:
                s.fillna(big)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="series_fillna_all",
        ),
        pytest.param(
            "series_where_all_false_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"s": [""] * ROWS, "keep": [False] * ROWS})
            try:
                df["s"].where(df["keep"], big)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="series_where_all_false",
        ),
        pytest.param(
            "frame_where_all_false_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"s": [""] * ROWS})
            cond = volas.DataFrame({"s": [False] * ROWS})
            try:
                df.where(cond, big)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_where_all_false",
        ),
        pytest.param(
            "series_setitem_mask_refused_atomically",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"s": [""] * ROWS, "m": [True] * ROWS})
            s = df["s"]
            try:
                s[df["m"]] = big
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
                assert s.iloc[0] == ""
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="series_setitem_mask",
        ),
        pytest.param(
            "series_replace_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            s = volas.DataFrame({"s": [""] * ROWS})["s"]
            try:
                s.replace("", big)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="series_replace",
        ),
        pytest.param(
            "frame_iloc_setitem_refused_atomically",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"s": [""] * ROWS})
            try:
                df.iloc[:, 0] = big
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
                assert df["s"].iloc[0] == ""
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_iloc_setitem",
        ),
        pytest.param(
            "frame_loc_setitem_refused_atomically",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"s": [""] * ROWS})
            try:
                df.loc[:, "s"] = big
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
                assert df["s"].iloc[0] == ""
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_loc_setitem",
        ),
        pytest.param(
            "frame_mask_setitem_refused_atomically_across_columns",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"a": [""] * ROWS, "b": [""] * ROWS})
            mask = volas.DataFrame({"a": [True] + [False] * (ROWS - 1), "b": [True] * ROWS})
            try:
                df[mask] = big
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
                assert df["a"].iloc[0] == "" and df["b"].iloc[0] == ""
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_mask_setitem_atomic",
        ),
        pytest.param(
            "frame_replace_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"s": [""] * ROWS})
            try:
                df.replace("", big)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_replace",
        ),
        pytest.param(
            "series_ffill_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            s = volas.DataFrame({"s": [big] + [None] * (ROWS - 1)})["s"]
            try:
                s.ffill()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="series_ffill",
        ),
        pytest.param(
            "series_bfill_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            s = volas.DataFrame({"s": [None] * (ROWS - 1) + [big]})["s"]
            try:
                s.bfill()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="series_bfill",
        ),
        pytest.param(
            "frame_ffill_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"s": [big] + [None] * (ROWS - 1)})
            try:
                df.ffill()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_ffill",
        ),
        pytest.param(
            "series_cummax_refused",
            "MemoryError",
            """
            big = "z" * CELL_LEN
            s = volas.DataFrame({"s": [big] + ["a"] * (ROWS - 1)})["s"]
            try:
                s.cummax()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="series_cummax",
        ),
        pytest.param(
            "series_cummin_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            s = volas.DataFrame({"s": [big] + ["z"] * (ROWS - 1)})["s"]
            try:
                s.cummin()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="series_cummin",
        ),
        pytest.param(
            "index_take_duplicate_str_rejected_before_allocation",
            "ValueError",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"x": [1.0]}, index=[big])
            try:
                df.iloc[[0] * ROWS]
            except ValueError as exc:
                assert "duplicate" in str(exc), str(exc)
            else:
                raise AssertionError("expected ValueError")
            """,
            id="index_take_duplicate_str",
        ),
        pytest.param(
            "dt_strftime_literal_expansion_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            dt = volas.to_datetime(["2024-01-01"] * ROWS)
            try:
                dt.dt.strftime(big)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="dt_strftime_literal",
        ),
        pytest.param(
            "dt_strftime_spec_expansion_refused",
            "MemoryError",
            """
            # Each "%+" (2 bytes) formats to at least 25 bytes ("2024-01-01T00:00:00+00:00").
            repeats = 1_000_000
            fmt = "%+" * repeats
            n = HOST_BYTES // (repeats * 25) + 2
            dt = volas.to_datetime(["2024-01-01"] * n)
            try:
                dt.dt.strftime(fmt)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="dt_strftime_spec",
        ),
        pytest.param(
            "frame_to_string_na_rep_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"x": [float("nan")] * ROWS}, nan_to_na=True)
            try:
                df.to_string(na_rep=big)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_to_string_na_rep",
        ),
        pytest.param(
            "series_to_string_na_rep_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            s = volas.DataFrame({"x": [float("nan")] * ROWS}, nan_to_na=True)["x"]
            try:
                s.to_string(na_rep=big)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="series_to_string_na_rep",
        ),
        pytest.param(
            "frame_to_string_padding_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            df = volas.DataFrame({"s": [big] + [""] * ROWS})
            try:
                df.to_string()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_to_string_padding",
        ),
        pytest.param(
            "series_to_string_padding_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            s = volas.DataFrame({"s": [big] + [""] * ROWS})["s"]
            try:
                s.to_string()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="series_to_string_padding",
        ),
        pytest.param(
            "row_to_string_padding_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            cols = {"c0": [big]}
            for i in range(1, ROWS):
                cols[f"c{i}"] = [""]
            row = volas.DataFrame(cols).iloc[0]
            try:
                row.to_string()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="row_to_string_padding",
        ),
        pytest.param(
            "frame_idxmax_repeated_str_index_refused",
            "MemoryError",
            """
            big = "a" * CELL_LEN
            cols = {f"c{i}": [1.0] for i in range(ROWS)}
            df = volas.DataFrame(cols, index=[big])
            try:
                df.idxmax()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="frame_idxmax_str_index",
        ),
    ],
)
def test_oversized_string_materialization_refused_before_allocation(case_name, expected_exc, body):
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"{case_name} exceeded RSS limit ({peak} bytes) before raising {expected_exc}: {stderr}"
    assert rc == 0, f"{case_name} failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"{case_name} peak RSS {peak} >= {RSS_LIMIT_BYTES}"


def test_ordinary_string_operations_and_rendering_unchanged():
    df = volas.DataFrame(
        {"s": ["b", None, "a", "中"], "n": [1, 2, 3, 4]},
        index=["r0", "r1", "r2", "r3"],
    )
    s = df["s"]
    assert (s == "a").to_list() == [False, volas.NA, True, False]
    assert (s != "a").to_list() == [True, volas.NA, False, True]
    assert (s < "b").to_list() == [False, volas.NA, True, False]
    assert (df[["s"]] == "中")["s"].to_list() == [False, volas.NA, False, True]

    assert s.fillna("fill", limit=1).to_list() == ["b", "fill", "a", "中"]
    assert s.fillna("fill", limit=0).to_list() == ["b", volas.NA, "a", "中"]
    assert s.ffill().to_list() == ["b", "b", "a", "中"]
    assert s.bfill().to_list() == ["b", "a", "a", "中"]
    assert s.cummax().to_list() == ["b", volas.NA, "b", "中"]
    assert s.cummin().to_list() == ["b", volas.NA, "a", "a"]
    assert s.replace("a", "z").to_list() == ["b", volas.NA, "z", "中"]

    keep = volas.DataFrame({"k": [True, False, True, False]}, index=df.index)["k"]
    assert s.where(keep, "alt").to_list() == ["b", "alt", "a", "alt"]
    assert s.mask(keep, "alt").to_list() == ["alt", volas.NA, "alt", "中"]

    reordered = df.iloc[[3, 1, 0, 2]]
    assert list(reordered.index) == ["r3", "r1", "r0", "r2"]
    assert reordered["s"].to_list() == ["中", volas.NA, "b", "a"]

    dt = volas.to_datetime(["2024-01-02", None, "2024-03-04"])
    assert dt.dt.strftime("%Y/%m/%d").to_list() == ["2024/01/02", volas.NA, "2024/03/04"]
    all_nat = volas.to_datetime([None, None])
    assert all_nat.dt.strftime("%not-checked-on-all-nat").to_list() == [volas.NA, volas.NA]

    text = df.to_string(na_rep="-")
    assert "r0" in text and " -" in text and " 中" in text
    series_text = s.to_string(na_rep="-")
    assert "r1" in series_text and "-" in series_text
    row_text = df.iloc[0].to_string()
    assert "s" in row_text and "b" in row_text
    assert df[["n"]].idxmax().to_list() == ["r3"]

    # Wide-column padding (> 64 spaces) and narrow truncated Series ellipsis.
    wide_df = volas.DataFrame({"s": ["x" * 70, "y"]})
    wide_text = wide_df.to_string()
    assert (" " * 69 + "y") in wide_text
    narrow_s = volas.DataFrame({"s": [""] * 61})["s"]
    assert ".." in repr(narrow_s)

    # Ordinary Series/DataFrame paths sharing take, broadcast and array comparison.
    assert (s == ["b", "", "a", "中"]).to_list() == [True, volas.NA, True, True]
    assert (df["n"] + (1 << 64)).iloc[0] == float(1 << 64)
    assert s.value_counts().sum() == 3
    assert s.sort_index(ascending=False).iloc[0] == "中"
    assert df.mode().shape == (1, 2)
    assert volas.DataFrame({"x": [float("nan"), float("nan")]}, nan_to_na=True).mode().shape == (0, 1)

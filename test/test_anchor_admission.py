"""Host-memory admission for cached directive anchor and state-word captures."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time

import numpy as np

import volas

RSS_LIMIT_BYTES = 384 * 1024 * 1024


def _host_memory_bytes() -> int:
    if hasattr(os, "sysconf"):
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGESIZE")
        if pages > 0 and size > 0:
            return pages * size
    return 16 * 1024 * 1024 * 1024


def _child_rss_bytes(pid: int) -> int:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
    except (OSError, subprocess.CalledProcessError):
        return 0
    text = out.strip()
    return int(text) * 1024 if text.isdigit() else 0


def _run_guarded(body: str) -> tuple[int, str, str, int, bool]:
    """Run ``body`` in an isolated child with a strict RSS ceiling and no core dump."""
    host = _host_memory_bytes()
    script = (
        textwrap.dedent(
            f"""
            import math, os, resource, sys
            import numpy as np
            import pandas as pd
            import volas

            HOST_BYTES = {host}
            if os.name == "posix":
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            """
        )
        + textwrap.dedent(body)
        + textwrap.dedent(
            """
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                peak *= 1024
            print(f"PEAK_RSS={peak}")
            """
        )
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
        rss = _child_rss_bytes(proc.pid)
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


def test_cached_wide_kernel_recursive_directives_raise_memory_error() -> None:
    body = """
        rows_5m = 5_000_000
        marks_5m = rows_5m // 512
        t3_p = max(410_000, HOST_BYTES // (48 * marks_5m) + 50_000)
        ema_p = max(2_400_000, HOST_BYTES // (8 * marks_5m) + 100_000)

        df_5m = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(rows_5m)))
        for expr in (
            f"apo:2,{t3_p},8@(1)",
            f"ppo:2,{t3_p},8@(1)",
            f"macdext:2,1,{t3_p},8@(1)",
            f"apo:2,{ema_p},1@(1)",
            f"stochrsi.k:2,{ema_p}@(1)",
            f"stoch.k:2,{t3_p},8,2,0@(1),(1),(1)",
        ):
            try:
                _ = df_5m[expr]
            except MemoryError as exc:
                msg = str(exc)
                assert "cannot reserve" in msg and "physical memory" in msg, f"{expr}: {msg}"
            else:
                raise AssertionError(f"expected MemoryError for {expr}")
            assert df_5m.shape == (rows_5m, 0)

        rows_3m = 3_000_000
        marks_3m = rows_3m // 512
        smi_p = max(700_000, HOST_BYTES // (32 * marks_3m) + 50_000)
        df_3m = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(rows_3m)))
        smi_expr = f"stoch_momentum:1,{smi_p}@(1),(1),(1)"
        try:
            _ = df_3m[smi_expr]
        except MemoryError as exc:
            msg = str(exc)
            assert "cannot reserve" in msg and "physical memory" in msg, f"{smi_expr}: {msg}"
        else:
            raise AssertionError(f"expected MemoryError for {smi_expr}")
        assert df_3m.shape == (rows_3m, 0)
    """
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"wide kernel anchors exceeded RSS ceiling ({peak} bytes): {stderr}"
    assert rc == 0, f"failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"peak RSS {peak} >= {RSS_LIMIT_BYTES}"


def test_cached_unseeded_warmup_fallback_and_chain_anchors_raise_memory_error() -> None:
    body = """
        ema_p = max(3_000_000, math.ceil(math.sqrt(HOST_BYTES * 64)) + 50_000)
        df_ema = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(2 * ema_p + 5)))
        ema_expr = f"ema:{ema_p}@(1)"
        try:
            _ = df_ema[ema_expr]
        except MemoryError as exc:
            msg = str(exc)
            assert "cannot reserve" in msg and "physical memory" in msg, f"{ema_expr}: {msg}"
        else:
            raise AssertionError(f"expected MemoryError for {ema_expr}")
        assert df_ema.shape == (2 * ema_p + 5, 0)

        adx_p = max(1_000_000, math.ceil(math.sqrt(HOST_BYTES * 64 / 12)) + 50_000)
        df_adx = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(4 * adx_p + 5)))
        adx_expr = f"adx:{adx_p}@(1),(1),(1)"
        try:
            _ = df_adx[adx_expr]
        except MemoryError as exc:
            msg = str(exc)
            assert "cannot reserve" in msg and "physical memory" in msg, f"{adx_expr}: {msg}"
        else:
            raise AssertionError(f"expected MemoryError for {adx_expr}")
        assert df_adx.shape == (4 * adx_p + 5, 0)

        rows_5m = 5_000_000
        marks_5m = rows_5m // 512
        chain_p = max(1_000_000, HOST_BYTES // (16 * marks_5m) + 100_000)
        df_chain = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(rows_5m)))
        chain_expr = f"ema:{chain_p}@(1) + 1"
        try:
            _ = df_chain[chain_expr]
        except MemoryError as exc:
            msg = str(exc)
            assert "cannot reserve" in msg and "physical memory" in msg, f"{chain_expr}: {msg}"
        else:
            raise AssertionError(f"expected MemoryError for {chain_expr}")
        assert df_chain.shape == (rows_5m, 0)

        stall_rows = 10_000_000
        stall_marks = stall_rows // 512
        stall_p = min(stall_rows // 4, max(1_000_000, HOST_BYTES // (16 * stall_marks) + 100_000))
        arr = np.full(stall_rows, np.nan, dtype=np.float64)
        arr[: stall_p - 1] = 100.0
        arr[-16:] = 101.0
        df_stall = volas.DataFrame({"close": arr})
        del arr
        stall_expr = f"ema:{stall_p}"
        try:
            _ = df_stall[stall_expr]
        except MemoryError as exc:
            msg = str(exc)
            assert "cannot reserve" in msg and "physical memory" in msg, f"{stall_expr}: {msg}"
        else:
            raise AssertionError(f"expected MemoryError for {stall_expr}")
        assert list(df_stall.columns) == ["close"]
    """
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"unseeded/fallback/chain anchors exceeded RSS ceiling ({peak} bytes): {stderr}"
    assert rc == 0, f"failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"peak RSS {peak} >= {RSS_LIMIT_BYTES}"


def test_real_column_exec_control_and_small_recursive_cache_stay_exact() -> None:
    body = """
        rows = 5_000_000
        marks = rows // 512
        t3_p = max(410_000, HOST_BYTES // (48 * marks) + 50_000)
        close = np.linspace(100.0, 200.0, rows, dtype=np.float64)
        df = volas.DataFrame({"close": close})
        del close

        # Non-anchored exec carries no anchor plan charge and completes cleanly.
        plain = df.exec(f"apo:2,{t3_p},8")
        assert plain.shape == (rows,)
        assert np.isfinite(plain[-1])
        del plain

        # Cached indexing requires the anchor plan and rejects over-host capture before allocating.
        expr = f"apo:2,{t3_p},8"
        try:
            _ = df[expr]
        except MemoryError as exc:
            msg = str(exc)
            assert "cannot reserve" in msg and "physical memory" in msg, f"{expr}: {msg}"
        else:
            raise AssertionError(f"expected MemoryError for {expr}")
        assert list(df.columns) == ["close"]
    """
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"real-column control exceeded RSS ceiling ({peak} bytes): {stderr}"
    assert rc == 0, f"failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"peak RSS {peak} >= {RSS_LIMIT_BYTES}"

    # Small frames keep exact values and cached continuation across all affected paths.
    n = 1600
    x = np.array([100.0 + np.sin(i * 0.13) * 5.0 for i in range(n)], dtype=np.float64)
    small = volas.DataFrame({"high": x + 1.5, "low": x - 1.5, "close": x})
    for expr in ("ema:600", "adx:300", "apo:2,100,8", "stochrsi.k:2,600", "stoch_momentum:2,100", "ema:600 + 1"):
        expected = small.exec(expr)
        actual = small[expr].to_numpy()
        np.testing.assert_array_equal(actual, expected)

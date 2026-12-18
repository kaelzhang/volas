"""Host-memory admission for cached directive anchor and state-word captures."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
import time

import numpy as np
import pytest

import volas
from test.export_peak_measurement import measuring_child_env

RSS_LIMIT_BYTES = 384 * 1024 * 1024


@pytest.fixture(scope="module")
def watchdog_environment(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    # The watchdog includes interpreter startup. Build private bytecode once so
    # compiling pandas and NumPy source is outside the cache measurement even
    # when the caller selects an empty PYTHONPYCACHEPREFIX.
    env = measuring_child_env({"PYTHONPYCACHEPREFIX": str(tmp_path_factory.mktemp("anchor-bytecode"))})
    warm = {key: value for key, value in env.items() if key != "PYTHONDONTWRITEBYTECODE"}
    subprocess.run(
        [sys.executable, "-c", "import numpy.testing, pandas, volas"],
        env=warm, check=True, timeout=30,
    )
    return env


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


def _run_guarded(
    body: str, expected: str, reference: bool, env: dict[str, str],
) -> tuple[int, str, str, int, bool]:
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
            EXPECTED = {expected!r}
            REFERENCE = {reference!r}

            def cached_matches_recompute(frame, expr, *, require_finite_last=False):
                shape = frame.shape
                columns = list(frame.columns)
                if REFERENCE:
                    want = frame.exec(expr)
                    assert want.shape == (shape[0],), expr
                    if require_finite_last:
                        assert np.isfinite(want[-1]), expr
                    want.view(np.uint64).tofile(EXPECTED)
                    return
                try:
                    result = frame[expr]
                except MemoryError as exc:
                    msg = str(exc)
                    assert "cannot reserve" in msg and "physical memory" in msg, f"{{expr}}: {{msg}}"
                    assert frame.shape == shape
                    assert list(frame.columns) == columns
                    return

                assert len(result) == shape[0], expr
                with open(EXPECTED, "rb") as source:
                    # Keep the copying NumPy export out of the measured cache's
                    # working set except for the block being compared.
                    for first in range(0, shape[0], 65536):
                        stop = min(first + 65536, shape[0])
                        got = result.iloc[first:stop].to_numpy().view(np.uint64)
                        assert got.shape == (stop - first,), expr
                        np.testing.assert_array_equal(
                            got, np.fromfile(source, dtype=np.uint64, count=stop-first),
                            err_msg=expr,
                        )
                    assert source.read(1) == b""
                print("CACHE_MATCHES")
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
        env=env,
    )
    killed_for_rss = False
    max_observed = 0
    deadline = time.monotonic() + 30.0
    while proc.poll() is None:
        try:
            rss = _child_rss_bytes(proc.pid)
        except (subprocess.CalledProcessError, RuntimeError) as exc:
            if proc.poll() is not None:
                break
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


def _assert_guarded(
    env: dict[str, str], body: str, case: str, *, max_cache_extra: int | None = None,
    cache_margin_percent: int = 0,
) -> None:
    # Give recompute and cache execution the same RSS limit in fresh processes.
    # Compare every cell without keeping both results and the cached states live.
    with tempfile.TemporaryDirectory() as directory:
        recompute_peak = 0
        for reference in (True, False):
            mode = "full recompute" if reference else "cache"
            rc, stdout, stderr, peak, killed = _run_guarded(
                body, os.path.join(directory, "values.u64"), reference, env,
            )
            assert not killed, f"{case} {mode} exceeded RSS ceiling ({peak} bytes): {stderr}"
            assert rc == 0, f"{case} {mode} failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
            assert peak < RSS_LIMIT_BYTES, f"{case} {mode}: peak RSS {peak} >= {RSS_LIMIT_BYTES}"
            print(f"{case} {mode} peak RSS={peak} bytes")
            if reference:
                recompute_peak = peak
            else:
                if cache_margin_percent:
                    assert "CACHE_MATCHES" in stdout.splitlines(), f"{case}: cache did not materialize"
                    assert peak * 100 <= RSS_LIMIT_BYTES * (100 - cache_margin_percent), (
                        f"{case}: cache peak {peak} leaves less than {cache_margin_percent}% "
                        f"below the {RSS_LIMIT_BYTES}-byte ceiling"
                    )
                if max_cache_extra is not None:
                    assert peak <= recompute_peak + max_cache_extra, (
                        f"{case}: cache peak {peak} > recompute peak {recompute_peak} + {max_cache_extra}"
                    )


def test_cached_wide_kernel_recursive_directives_raise_memory_error(
    watchdog_environment: dict[str, str],
) -> None:
    setup = """
        rows = 5_000_000
        marks = rows // 512
        t3_p = max(410_000, HOST_BYTES // (48 * marks) + 50_000)
        ema_p = max(2_400_000, HOST_BYTES // (8 * marks) + 100_000)
    """
    for expr in (
        "apo:2,{t3_p},8@(1)",
        "ppo:2,{t3_p},8@(1)",
        "macdext:2,1,{t3_p},8@(1)",
        "apo:2,{ema_p},1@(1)",
        "stochrsi.k:2,{ema_p}@(1)",
        "stoch.k:2,{t3_p},8,2,0@(1),(1),(1)",
    ):
        _assert_guarded(watchdog_environment, setup + f"""
        cached_matches_recompute(
            volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(rows))),
            f"{expr}",
        )
        """, expr, cache_margin_percent=5 if expr.startswith("stochrsi.k:") else 0)
    _assert_guarded(watchdog_environment, """
        rows = 3_000_000
        marks = rows // 512
        smi_p = max(700_000, HOST_BYTES // (32 * marks) + 50_000)
        cached_matches_recompute(
            volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(rows))),
            f"stoch_momentum:1,{smi_p}@(1),(1),(1)",
        )
    """, "stochastic momentum")


def test_cached_unseeded_warmup_fallback_and_chain_anchors_raise_memory_error(
    watchdog_environment: dict[str, str],
) -> None:
    _assert_guarded(watchdog_environment, """
        p = max(3_000_000, math.ceil(math.sqrt(HOST_BYTES * 64)) + 50_000)
        cached_matches_recompute(
            volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(2 * p + 5))),
            f"ema:{p}@(1)",
        )
    """, "long EMA warm-up")
    _assert_guarded(watchdog_environment, """
        p = max(1_000_000, math.ceil(math.sqrt(HOST_BYTES * 64 / 12)) + 50_000)
        cached_matches_recompute(
            volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(4 * p + 5))),
            f"adx:{p}@(1),(1),(1)",
        )
    """, "ADX fallback")
    _assert_guarded(watchdog_environment, """
        rows = 5_000_000
        marks = rows // 512
        p = max(1_000_000, HOST_BYTES // (16 * marks) + 100_000)
        cached_matches_recompute(
            volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(rows))),
            f"ema:{p}@(1) + 1",
        )
    """, "recursive chain")
    _assert_guarded(watchdog_environment, """
        rows = 10_000_000
        marks = rows // 512
        p = min(rows // 4, max(1_000_000, HOST_BYTES // (16 * marks) + 100_000))
        def stalled():
            close = np.full(rows, np.nan, dtype=np.float64)
            close[: p - 1] = 100.0
            close[-16:] = 101.0
            return volas.DataFrame({"close": close})

        cached_matches_recompute(stalled(), f"ema:{p}")
    """, "EMA stalled by missing rows", max_cache_extra=32 * 1024 * 1024)


def test_real_column_exec_control_and_small_recursive_cache_stay_exact(
    watchdog_environment: dict[str, str],
) -> None:
    _assert_guarded(watchdog_environment, """
        rows = 5_000_000
        marks = rows // 512
        t3_p = max(410_000, HOST_BYTES // (48 * marks) + 50_000)
        def make_frame():
            return volas.DataFrame({"close": np.linspace(100.0, 200.0, rows, dtype=np.float64)})

        expr = f"apo:2,{t3_p},8"
        cached_matches_recompute(make_frame(), expr, require_finite_last=True)
    """, "real-column control")

    # Small frames keep exact values and cached continuation across all affected paths.
    n = 1600
    x = np.array([100.0 + np.sin(i * 0.13) * 5.0 for i in range(n)], dtype=np.float64)
    small = volas.DataFrame({"high": x + 1.5, "low": x - 1.5, "close": x})
    for expr in ("ema:600", "adx:300", "apo:2,100,8", "stochrsi.k:2,600", "stoch_momentum:2,100", "ema:600 + 1"):
        expected = small.exec(expr)
        actual = small[expr].to_numpy()
        np.testing.assert_array_equal(actual, expected)

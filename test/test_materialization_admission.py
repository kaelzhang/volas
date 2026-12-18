"""Admission and RSS bounds for column-op plans, gathers, and row-level hash ops."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pandas as pd
import pytest

import volas

RSS_LIMIT_BYTES = 320 * 1024 * 1024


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


def _run_guarded(body: str) -> tuple[int, str, str, int, bool]:
    host = _host_memory_bytes()
    script = textwrap.dedent(
        f"""
        import os, resource, subprocess, sys
        import numpy as np
        import volas

        HOST_BYTES = {host}
        if os.name == "posix":
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        def live_rss_bytes() -> int:
            out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
            if not out.isdigit():
                raise RuntimeError(f"cannot measure live RSS via ps: unexpected output {{out!r}}")
            return int(out) * 1024
        """
    ) + textwrap.dedent(body)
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
    return proc.returncode, stdout, stderr, max_observed, killed_for_rss


def test_wide_shared_bool_abs_succeeds_zero_copy():
    rc, stdout, stderr, peak, killed = _run_guarded(
        """
        n = 16_000_000
        w = HOST_BYTES // n + 1
        col = volas.DataFrame({"x": np.ones(n, dtype=bool)})["x"]
        df = volas.DataFrame({f"c{i}": col for i in range(w)})
        out = df.abs()
        assert out.shape == (n, w)
        """
    )
    assert not killed, f"exceeded RSS ({peak}): {stderr}"
    assert rc == 0, f"rc={rc} stdout={stdout!r} stderr={stderr!r}"


@pytest.mark.parametrize(
    ("name", "body"),
    [
        pytest.param(
            "bool_cumsum_refused",
            """
            n = 16_000_000
            w = (HOST_BYTES // 4) // n + 1
            col = volas.DataFrame({"x": np.ones(n, dtype=bool)})["x"]
            df = volas.DataFrame({f"c{i}": col for i in range(w)})
            try:
                df.cumsum()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="bool_cumsum",
        ),
        pytest.param(
            "bool_cumprod_refused",
            """
            n = 16_000_000
            w = (HOST_BYTES // 4) // n + 1
            col = volas.DataFrame({"x": np.ones(n, dtype=bool)})["x"]
            df = volas.DataFrame({f"c{i}": col for i in range(w)})
            try:
                df.cumprod()
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="bool_cumprod",
        ),
        pytest.param(
            "bool_clip_promote_f64_refused",
            """
            n = 16_000_000
            w = (HOST_BYTES // 4) // n + 1
            col = volas.DataFrame({"x": np.ones(n, dtype=bool)})["x"]
            df = volas.DataFrame({f"c{i}": col for i in range(w)})
            try:
                df.clip(lower=0.5)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="bool_clip_promote_f64",
        ),
        pytest.param(
            "astype_utf8_formatted_width_refused",
            """
            n = 1_000_000
            col = volas.DataFrame({"x": np.full(n, 1.2345678901234567e300, dtype=np.float64)})["x"]
            w = HOST_BYTES // (n * 30) + 50
            df = volas.DataFrame({f"c{i}": col for i in range(w)})
            try:
                df.astype({f"c{i}": "str" for i in range(w)})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="astype_utf8_wide_f64",
        ),
    ],
)
def test_widening_column_ops_refused_before_allocating(name, body):
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"{name} exceeded RSS ({peak}): {stderr}"
    assert rc == 0, f"{name} rc={rc} stdout={stdout!r} stderr={stderr!r}"


def test_row_hash_and_isocalendar_results_and_bounded_rss():
    # Functional parity across value_counts, duplicated, is_unique, mode, isin, nunique, isocalendar.
    df = volas.DataFrame(
        {
            "i32": np.array([3, 1, 2, 1, 3], dtype=np.int32),
            "s": ["b", "a", None, "a", "b"],
            "dt": pd.to_datetime(
                ["2025-01-01", "2025-01-02", pd.NaT, "2025-01-02", "2025-01-01"],
                utc=True,
            ),
        }
    )
    vc = df["i32"].value_counts()
    assert list(vc.index) == [3, 1, 2]
    assert list(vc) == [2, 2, 1]
    vc_norm = df["i32"].value_counts(normalize=True, ascending=True)
    assert list(vc_norm.index) == [2, 3, 1]
    assert pytest.approx(list(vc_norm)) == [0.2, 0.4, 0.4]

    vc_str = df["s"].value_counts()
    assert list(vc_str.index) == ["b", "a"]
    assert list(vc_str) == [2, 2]

    assert list(df.duplicated(keep="first")) == [False, False, False, True, True]
    assert list(df.duplicated(keep="last")) == [True, True, False, False, False]
    assert list(df["i32"].duplicated(keep="first")) == [False, False, False, True, True]
    assert list(df["i32"].duplicated(keep="last")) == [True, True, False, False, False]
    assert df["i32"].is_unique is False
    assert volas.DataFrame({"u": [1, 2, 3]})["u"].is_unique is True

    assert list(df["i32"].mode()) == [1, 3]
    df_mode = df.mode()
    assert df_mode.shape == (1, 3)
    assert df_mode["i32"].iloc[0] == 1
    assert df_mode["s"].iloc[0] == "a"

    assert list(df["i32"].isin([1, 2])) == [False, True, True, True, False]
    assert list(df.nunique()) == [3, 2, 2]

    iso = df["dt"].dt.isocalendar()
    assert iso.shape == (5, 3)
    assert list(iso.columns) == ["year", "week", "day"]
    assert iso["year"].iloc[0] == 2025
    assert iso["year"].iloc[2] is volas.NA
    assert list(df["dt"].dt.year.isna()) == [False, False, True, False, False]
    assert list(df["dt"].dt.is_month_start.isna()) == [False, False, True, False, False]
    assert df["dt"].dt.microsecond.iloc[0] == 0
    assert df["dt"].dt.floor("1d").isna().iloc[2]

    # Bounded RSS check on 500k int32 value_counts / duplicated and 1M isocalendar.
    rc, stdout, stderr, peak, killed = _run_guarded(
        """
        n = 500_000
        df = volas.DataFrame({"a": np.arange(n, dtype=np.int32)})
        before = live_rss_bytes()
        vc = df["a"].value_counts()
        after_vc = live_rss_bytes()
        assert len(vc) == n
        assert (after_vc - before) < 90 * 1024 * 1024, f"value_counts RSS delta too high: {after_vc - before}"

        del vc
        before_dup = live_rss_bytes()
        dup = df.duplicated()
        after_dup = live_rss_bytes()
        assert not bool(dup.any())
        assert (after_dup - before_dup) < 40 * 1024 * 1024, f"duplicated RSS delta too high: {after_dup - before_dup}"

        del dup, df
        m = 1_000_000
        ts = np.arange(m, dtype=np.int64) * 60_000_000_000 + 1_700_000_000_000_000_000
        s = volas.DataFrame({"t": ts.view("datetime64[ns]")})["t"]
        before_iso = live_rss_bytes()
        iso = s.dt.isocalendar()
        after_iso = live_rss_bytes()
        assert iso.shape == (m, 3)
        assert (after_iso - before_iso) < 35 * 1024 * 1024, f"isocalendar RSS delta too high: {after_iso - before_iso}"
        """
    )
    assert not killed, f"RSS check killed ({peak}): {stderr}"
    assert rc == 0, f"RSS check failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"

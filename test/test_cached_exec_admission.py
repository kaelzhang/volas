"""Host-memory admission for cached directive execution on zero-column frames."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

import volas

RSS_LIMIT_BYTES = 384 * 1024 * 1024
HUGE_ROWS = (1 << 53) - 10
ANCHOR_HEAVY_ROWS = 1 << 40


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
    """Run ``body`` in an isolated child with a strict RSS ceiling and no core dump."""
    host = _host_memory_bytes()
    script = (
        textwrap.dedent(
            f"""
            import os, resource, sys
            import pandas as pd
            import volas

            HOST_BYTES = {host}
            HUGE_ROWS = {HUGE_ROWS}
            ANCHOR_HEAVY_ROWS = {ANCHOR_HEAVY_ROWS}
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


@pytest.mark.parametrize(
    ("case_name", "height_expr", "directives"),
    [
        pytest.param(
            "recursive_huge_range_index",
            "HUGE_ROWS",
            [
                "ema:5@(1)",
                "ma:5@(ema:5@(1))",
                "crsi:3,2,10@(1)",
                "mama:0.5,0.05@(1)",
                "sar:0.02,0.2@(1),(1)",
                "mavp:2,10,1@(1),(2)",
            ],
            id="recursive_huge_range",
        ),
        pytest.param(
            "recursive_anchor_heavy_range_index",
            "ANCHOR_HEAVY_ROWS",
            [
                "rsi:5@(1)",
                "ema:5@(1)",
                "ma:5@(ema:5@(1))",
            ],
            id="recursive_anchor_heavy",
        ),
        pytest.param(
            "nonrecursive_and_formula_huge_range_index",
            "HUGE_ROWS",
            [
                "ma:5@(1)",
                "sum:5@(1)",
                "wma:5@(1)",
                "trima:5@(1)",
                "boll.upper:5@(1)",
                "maxindex:5@(1)",
                "beta:5@(1),(1)",
                "correl:5@(1),(1)",
                "avgprice@(1),(1),(1),(1)",
                "bop@(1),(1),(1),(1)",
            ],
            id="nonrecursive_and_formula_huge_range",
        ),
        pytest.param(
            "combined_output_and_operand_half_host",
            "HOST_BYTES // 16 + 2",
            [
                "ema:5@(1)",
                "ma:5@(1)",
                "avgprice@(1),(1),(1),(1)",
                "ma:5@(ema:5@(1))",
            ],
            id="combined_half_host",
        ),
    ],
)
def test_cached_directive_indexing_on_huge_range_index_raises_memory_error(
    case_name: str, height_expr: str, directives: list[str]
) -> None:
    body = f"""
        n = {height_expr}
        df = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(n)))
        assert df.shape == (n, 0)
        for expr in {directives!r}:
            for call in (lambda e=expr: df[e], lambda e=expr: df.exec(e)):
                try:
                    call()
                except MemoryError as exc:
                    msg = str(exc)
                    assert "cannot reserve" in msg and "physical memory" in msg, f"{{expr}}: {{msg}}"
                else:
                    raise AssertionError(f"expected MemoryError for {{expr}}")
            assert df.shape == (n, 0), f"shape changed after failed {{expr}}"
    """
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"{case_name} exceeded RSS ceiling ({peak} bytes): {stderr}"
    assert rc == 0, f"{case_name} failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"{case_name} peak RSS {peak} >= {RSS_LIMIT_BYTES}"


def test_huge_zero_column_arrow_stream_refuses_cached_directive_evaluation() -> None:
    body = """
        import pyarrow as pa
        from test.test_arrow_foreign_buffers import _OneBatchStream, _window

        batch = pa.RecordBatch.from_struct_array(pa.array([{}], type=pa.struct([])))
        stream = _OneBatchStream(batch, _window(0, HUGE_ROWS))
        df = volas.DataFrame.from_arrow(stream, max_bytes=288)
        assert df.shape == (HUGE_ROWS, 0)
        for expr in ("ma:5@(1)", "ema:5@(1)", "avgprice@(1),(1),(1),(1)", "ma:5@(ema:5@(1))"):
            for call in (lambda e=expr: df[e], lambda e=expr: df.exec(e)):
                try:
                    call()
                except MemoryError as exc:
                    msg = str(exc)
                    assert "cannot reserve" in msg and "physical memory" in msg, f"{expr}: {msg}"
                else:
                    raise AssertionError(f"expected MemoryError for {expr}")
            assert df.shape == (HUGE_ROWS, 0)
    """
    rc, stdout, stderr, peak, killed = _run_guarded(body)
    assert not killed, f"zero-col arrow stream exceeded RSS ceiling ({peak} bytes): {stderr}"
    assert rc == 0, f"zero-col arrow stream failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"peak RSS {peak} >= {RSS_LIMIT_BYTES}"


def test_small_zero_column_cached_directives_and_position_limit_stay_exact() -> None:
    import pandas as pd

    df = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(12)))
    for expr in ("ema:5@(1)", "ma:5@(1)", "avgprice@(1),(1),(1),(1)", "ma:5@(ema:5@(1))"):
        cached = df[expr].to_numpy()
        plain = df.exec(expr)
        np.testing.assert_array_equal(cached, plain)
        assert cached[-1] == 1.0

    with pytest.raises(volas.DirectiveValueError, match='column "close" not found'):
        _ = df["ema:5"]

    past_float_positions = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex((1 << 53) + 10)))
    with pytest.raises(OverflowError):
        _ = past_float_positions["ema:5@(1)"]

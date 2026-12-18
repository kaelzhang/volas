"""Run native admission probes with a child-local physical-memory report."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

import pytest

from test.export_peak_measurement import measuring_child_env
from test.test_string_materialization_admission import RSS_LIMIT_BYTES, _sample_child_rss_or_fail


def run_capped(
    body: str, library: Path, *, pages: int = 64, measure_peak: bool = False,
) -> tuple[int, str, str, int, bool]:
    if sys.platform == "darwin":
        preload = "DYLD_INSERT_LIBRARIES"
    elif sys.platform.startswith("linux"):
        preload = "LD_PRELOAD"
    else:
        pytest.skip("host cap interposition requires Linux or macOS")

    env = measuring_child_env() if measure_peak else os.environ.copy()
    env["VOLAS_TEST_HOST_PAGES"] = str(pages)
    env[preload] = os.pathsep.join(filter(None, (str(library), env.get(preload))))

    root = str(Path(__file__).resolve().parents[1])
    script = f"import sys\nsys.path.insert(0, {root!r})\n" + textwrap.dedent("""
        import os
        import platform
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        expected_pages = int(os.environ["VOLAS_TEST_HOST_PAGES"])
        if pages != expected_pages:
            raise RuntimeError(
                f"host cap interposition failed on {platform.machine()}: "
                f"read {pages} physical pages, expected {expected_pages}"
            )
        cap = pages * page_size
        import volas
    """) + "\n" + textwrap.dedent(body) + "\n" + textwrap.dedent("""
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
        print(f"PEAK_RSS={peak}")
    """)
    with subprocess.Popen(
        [sys.executable, "-B", "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    ) as proc:
        killed_for_rss = False
        peak = 0
        deadline = time.monotonic() + 30.0
        while proc.poll() is None:
            rss = _sample_child_rss_or_fail(proc)
            if rss is None:
                break
            peak = max(peak, rss)
            if peak >= RSS_LIMIT_BYTES:
                killed_for_rss = True
                proc.kill()
                break
            if time.monotonic() >= deadline:
                proc.kill()
                break
            time.sleep(0.01)
        stdout, stderr = proc.communicate(timeout=5)
        for line in stdout.splitlines():
            if line.startswith("PEAK_RSS="):
                peak = max(peak, int(line.removeprefix("PEAK_RSS=")))
        return proc.returncode, stdout, stderr, peak, killed_for_rss

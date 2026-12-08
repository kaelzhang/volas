"""Run native admission probes with a child-local physical-memory report."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

import pytest

from test.test_string_materialization_admission import RSS_LIMIT_BYTES, _child_rss_bytes


def run_capped(body: str, library: Path, *, pages: int = 64) -> tuple[int, str, str, int, bool]:
    if sys.platform == "darwin":
        preload = "DYLD_INSERT_LIBRARIES"
    elif sys.platform.startswith("linux"):
        preload = "LD_PRELOAD"
    else:
        pytest.skip("host cap interposition requires Linux or macOS")

    env = dict(os.environ, VOLAS_TEST_HOST_PAGES=str(pages))
    env[preload] = os.pathsep.join(filter(None, (str(library), env.get(preload))))

    script = textwrap.dedent("""
        import os
        import resource
        import sys

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        page_size = os.sysconf("SC_PAGE_SIZE")
        cap = os.sysconf("SC_PHYS_PAGES") * page_size
        if cap != int(os.environ["VOLAS_TEST_HOST_PAGES"]) * page_size:
            raise RuntimeError("host cap interposition failed")
        import volas
    """) + "\n" + textwrap.dedent(body) + textwrap.dedent("""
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
            peak = max(peak, _child_rss_bytes(proc.pid))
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

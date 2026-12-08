"""The standard pytest entry point provisions the host cap for admission probes."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(
    sys.platform != "darwin" and not sys.platform.startswith("linux"),
    reason="host cap interposition requires Linux or macOS",
)
def test_default_suite_builds_and_applies_the_cap():
    # The FIFO probe checks the child's sysconf cap and refuses a field twice
    # that size. Find the probe by test name so it can run from either source tree.
    tests = Path(__file__).resolve().parent
    name = "test_csv_fifo_refuses_a_field_before_retaining_it"
    probe, = (path for path in tests.glob("test_*csv*.py")
              if f"\ndef {name}(" in path.read_text(encoding="utf-8"))
    env = {key: value for key, value in os.environ.items()
           if not (key.startswith("VOLAS_") and key.endswith("_HOST_LIBRARY"))}
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"{probe}::{name}"],
        cwd=tests.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "1 passed" in result.stdout, result.stdout

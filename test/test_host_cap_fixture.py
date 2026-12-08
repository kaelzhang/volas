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
    # that size.
    root = Path(__file__).resolve().parents[1]
    probe = "test/test_csv_datetime_admission.py::test_csv_fifo_refuses_a_field_before_retaining_it"
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", probe],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "1 passed" in result.stdout, result.stdout

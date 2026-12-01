"""Development builds check pip before `maturin develop` installs the dev group."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
OLD, NEW = "25.0.1", "25.1"


def fake_tools(tmp_path, pip_version):
    """A pip reporting `pip_version` and a maturin recording `develop` calls."""
    (tmp_path / "pip.py").write_text(
        "import sys\n"
        "assert sys.argv[1:] == ['--version'], sys.argv\n"
        f"print('pip {pip_version} from fake (python 3)')\n"
    )
    invoked = tmp_path / "develop-called"
    (tmp_path / "maturin.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "assert sys.argv[1:] == ['develop'], sys.argv\n"
        f"Path({str(invoked)!r}).touch()\n"
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path), PIP_NO_INDEX="1")
    return env, invoked


@pytest.mark.parametrize("version, ok", [(OLD, False), (NEW, True), ("26.1.1", True)])
def test_pip_check_requires_dependency_groups(tmp_path, version, ok):
    env, _ = fake_tools(tmp_path, version)
    result = subprocess.run(
        [sys.executable, "scripts/check_toolchain.py", "--pip"],
        cwd=ROOT, env=env, capture_output=True, text=True,
    )
    assert (result.returncode == 0) == ok, result.stdout + result.stderr
    if not ok:
        assert f"requires pip >= {NEW}" in result.stderr
        assert f"has pip {version}" in result.stderr
        assert "--group" in result.stderr


@pytest.mark.parametrize("version", [OLD, NEW])
def test_build_ext_checks_pip_before_develop(tmp_path, version):
    env, invoked = fake_tools(tmp_path, version)
    result = subprocess.run(
        ["make", "-C", str(ROOT), "build-ext", "PYTHON=" + sys.executable],
        env=env, capture_output=True, text=True,
    )
    if version == NEW:
        assert result.returncode == 0, result.stdout + result.stderr
        assert invoked.exists()
    else:
        assert result.returncode != 0, result.stdout + result.stderr
        assert f"requires pip >= {NEW}" in result.stderr
        assert not invoked.exists()


@pytest.mark.parametrize("script", ["coverage.sh", "audit_harness.sh"])
def test_develop_gates_check_pip_before_building_or_testing(script):
    lines = (ROOT / "scripts" / script).read_text().splitlines()
    code = [line for line in lines if not line.lstrip().startswith("#")]

    def first(command):
        return next(i for i, line in enumerate(code) if command in line)

    check = first("scripts/check_toolchain.py --pip")
    for later in ("-m maturin develop", "-m pytest", "cargo "):
        assert check < first(later), f"{script} checks pip after {later!r}"

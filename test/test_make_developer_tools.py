import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("target", "expected"), [
    ("lint", (("ruff", "check"), ("mypy", "volas"))),
    ("types", (("mypy.stubtest", "volas_rs"), ("mypy", "--strict"),
               ("pyright", "--pythonpath", sys.executable, "test/typing/check_types.py"),
               ("pyright", "--pythonpath", sys.executable, "--verifytypes"))),
    ("fix", (("ruff", "check", "--fix"),)),
])
def test_make_uses_the_selected_python_for_developer_tools(target, expected):
    result = subprocess.run(
        ["make", "-n", target, "PYTHON=" + sys.executable], cwd=ROOT,
        check=True, capture_output=True, text=True,
    )
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    for args in expected:
        command = [sys.executable, "-m", *args]
        assert any(words[:len(command)] == command for words in commands), result.stdout


@pytest.mark.parametrize(("strict_template", "fail"), [
    (True, False), (False, False), (False, True),
], ids=["gnu-template", "success", "pytest-failure"])
def test_indicator_benchmark_cleans_up_its_report_file(tmp_path, strict_template, fail):
    temp = tmp_path / "with spaces"
    temp.mkdir()
    record = tmp_path / "mktemp-path"
    mktemp = tmp_path / "mktemp"
    mktemp.write_text(
        f"#!{sys.executable}\n"
        "from pathlib import Path\n"
        "import subprocess, sys\n"
        f"if {strict_template!r} and not sys.argv[-1].endswith('XXXXXX'):\n"
        "    sys.exit('mktemp requires a template ending in XXXXXX')\n"
        f"path = subprocess.check_output([{shutil.which('mktemp')!r}, *sys.argv[1:]], text=True)\n"
        f"Path({str(record)!r}).write_text(path.strip())\n"
        "print(path, end='')\n"
    )
    mktemp.chmod(0o755)
    stub = tmp_path / "fake_benchmark.py"
    stub.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "if sys.argv[1] == 'test/test_benchmark.py':\n"
        "    path, = [a.split('=', 1)[1] for a in sys.argv if a.startswith('--benchmark-json=')]\n"
        f"    created = Path({str(record)!r}).read_text()\n"
        "    assert path == created, (path, created)\n"
        "    Path(path).write_text('{}')\n"
        f"    sys.exit({9 if fail else 0})\n"
        "assert sys.argv[1] == 'scripts/bench_indicator_report.py'\n"
        "assert Path(sys.argv[2]).read_text() == '{}'\n"
        "assert sys.argv[3:] == ['mode:3']\n"
        "print('report read the benchmark output')\n"
    )
    command = shlex.join([sys.executable, str(stub)])
    makefile = (ROOT / "Makefile").read_text().replace("\nbenchmark: build\n", "\nbenchmark:\n")
    result = subprocess.run(
        ["make", "-f", "-", "benchmark", "INDICATOR=mode:3", "BUILD_ENV=:", "PIP_MINIMUM=25.1",
         f"PYTEST={command}", f"PYTHON={command}"], cwd=ROOT,
        env=dict(os.environ, TMPDIR=str(temp), PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}"),
        input=makefile, capture_output=True, text=True,
    )
    assert (result.returncode != 0) == fail, result.stdout + result.stderr
    assert ("report read the benchmark output" in result.stdout) == (not fail), result.stdout
    assert record.is_file(), result.stdout + result.stderr
    assert not Path(record.read_text()).exists(), "single-indicator benchmark leaked the mktemp file"
    assert not list(temp.iterdir()), "single-indicator benchmark left temporary files"

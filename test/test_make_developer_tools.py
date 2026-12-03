import json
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
        assert any(
            [word for word in words if not word.startswith("PATH=")][:len(command)] == command
            for words in commands
        ), result.stdout


@pytest.mark.parametrize("on_path", [True, False], ids=["default-python", "explicit-python-off-path"])
def test_make_types_passes_absolute_path_and_exposes_python_to_verifytypes(tmp_path, on_path):
    bin_dir = tmp_path / "bin with spaces"
    bin_dir.mkdir()
    if on_path:
        interpreter = bin_dir / "python"
        interpreter.symlink_to(sys.executable)
    else:
        interpreter = Path(sys.executable)

    mypy = tmp_path / "mypy"
    mypy.mkdir()
    for module in ("__init__.py", "__main__.py", "stubtest.py"):
        (mypy / module).write_text("")
    (tmp_path / "pyright.py").write_text(
        "import json, shutil\n"
        "from pathlib import Path\n"
        "import sys\n"
        "with Path('pyright.jsonl').open('a') as record:\n"
        "    print(json.dumps(sys.argv[1:]), file=record)\n"
        "if '--verifytypes' in sys.argv:\n"
        "    assert shutil.which(Path(sys.executable).name) == sys.executable, 'Python is missing from PATH'\n"
    )
    result = subprocess.run(
        [shutil.which("make"), "-f", str(ROOT / "Makefile"), "-o", "build", "types",
         *([] if on_path else [f"PYTHON={interpreter}"])],
        cwd=tmp_path, env={"HOME": str(tmp_path), "PATH": str(bin_dir)},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(line) for line in (tmp_path / "pyright.jsonl").read_text().splitlines()]
    assert calls == [
        ["--pythonpath", str(interpreter), "test/typing/check_types.py", "test/typing/negative_types.py"],
        ["--pythonpath", str(interpreter), "--verifytypes", "volas", "--ignoreexternal"],
    ]


def test_make_cargo_test_runs_the_workspace_and_standalone_binding_test(tmp_path):
    cargo = tmp_path / "cargo"
    cargo.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "with open('cargo.jsonl', 'a') as record:\n"
        "    print(json.dumps(sys.argv[1:]), file=record)\n"
        "if sys.argv[1:] == ['test']:\n"
        "    sys.exit('volas-python is an extension module and cannot link as an unconfigured test binary')\n"
    )
    cargo.chmod(0o755)
    result = subprocess.run(
        [shutil.which("make"), "-f", str(ROOT / "Makefile"), "cargo-test", f"PYTHON={sys.executable}"],
        cwd=tmp_path, env={"HOME": str(tmp_path), "PATH": str(tmp_path)},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert [json.loads(line) for line in (tmp_path / "cargo.jsonl").read_text().splitlines()] == [
        ["test", "--workspace", "--exclude", "volas-python"],
        ["test", "-p", "volas-python", "--test", "dlpack_metadata"],
    ]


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

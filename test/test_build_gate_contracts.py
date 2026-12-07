"""Build and coverage gates exercise their platform and tooling contracts."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tomllib
from unittest.mock import patch

import pytest
import yaml

from scripts import build_config
from test.pgo_toolchain import ROOT


def test_combined_coverage_counts_python_binding_lines(tmp_path, capsys):
    from scripts import lcov_union

    cargo = tmp_path / "cargo.lcov"
    cargo.write_text("SF:crates/volas-core/src/lib.rs\nDA:1,1\nend_of_record\n")
    python = tmp_path / "pytest.lcov"
    python.write_text("SF:crates/volas-python/src/lib.rs\nDA:1,1\nDA:2,0\nend_of_record\n")
    with patch.object(sys, "argv", ["lcov_union.py", str(cargo), str(python)]):
        with pytest.raises(SystemExit, match="coverage is below 100%"):
            lcov_union.main()
    table = capsys.readouterr().out
    assert "volas-python/src/lib.rs" in table
    assert "66.67%" in table
    exporter = (ROOT / "scripts/coverage.sh").read_text().split('"$COV" export', 1)[1]
    assert "volas-python" not in exporter


def test_make_types_is_phony():
    makefile = (ROOT / "Makefile").read_text()
    phony = {word for line in makefile.splitlines() if line.startswith(".PHONY:")
             for word in line.split()[1:]}
    assert "types" in phony


def test_gate_tools_use_exact_pins_in_install_and_ci():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dev = config["dependency-groups"]["dev"]
    for name in ["coverage", "mypy", "pyright"]:
        assert any(item.startswith(name + "==") for item in dev), name
    version = subprocess.check_output(
        [sys.executable, "scripts/check_toolchain.py", "--value", "cargo-llvm-cov"],
        cwd=ROOT, text=True,
    ).strip()
    assert version.count(".") == 2
    dry = subprocess.check_output(
        ["make", "-n", "install", f"PYTHON={sys.executable}"], cwd=ROOT, text=True,
    )
    assert f"cargo install cargo-llvm-cov --version {version} --locked" in dry
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    mypy = next(item for item in dev if item.startswith("mypy=="))
    selected = subprocess.check_output(
        [sys.executable, "scripts/check_toolchain.py", "--value", "mypy"], cwd=ROOT, text=True,
    ).strip()
    assert selected == mypy
    assert any('steps.toolchain.outputs.mypy' in step.get('run', '')
               for step in jobs["lint"]["steps"])
    for job in ("test", "coverage"):
        step = next(s for s in jobs[job]["steps"] if s.get("name") == "Install cargo-llvm-cov")
        assert step["with"]["tool"] == "cargo-llvm-cov@${{ steps.toolchain.outputs['cargo-llvm-cov'] }}"


def test_lint_and_benchmark_guidance_lists_actual_checks_and_oracles():
    makefile = (ROOT / "Makefile").read_text()
    assert "DuckDB" not in makefile
    assert "pandas-ta" in makefile
    for path in ["DEVELOPMENT.md", "CONTRIBUTING.md"]:
        text = (ROOT / path).read_text()
        assert "pandas-ta" in text, path
        assert "sequence extraction" in text, path
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    assert any(step.get("run") == "python scripts/check_sequence_extraction.py"
               for step in jobs["lint"]["steps"])


def test_release_driver_imports_without_unix_resource():
    result = subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['resource'] = None; "
         "from scripts import build_release"],
        cwd=ROOT, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def msvc_tools(tmp_path, monkeypatch):
    root = tmp_path / "toolchain"
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    for name in ("rustc.exe", "cargo.exe"):
        (bin_dir / name).write_text(name)
    monkeypatch.setattr(build_config.sys, "platform", "win32")
    monkeypatch.setattr(build_config.shutil, "which", lambda _: None)

    def tool_output(command, **kwargs):
        if command[1:] == ["--print", "sysroot"]:
            return str(root)
        if command[1:] == ["-Vv"]:
            return "rustc 1.96.0\nhost: x86_64-pc-windows-msvc\nrelease: 1.96.0"
        assert command[1:] == ["-V"]
        return "cargo 1.96.0"

    monkeypatch.setattr(build_config, "out", tool_output)
    return bin_dir


def test_windows_identity_uses_the_installed_executables(msvc_tools):
    info = build_config.tools()
    for name in ("rustc", "cargo"):
        path = msvc_tools / f"{name}.exe"
        assert info[name]["path"] == str(path)
        assert info[name]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_msvc_uses_rustcs_default_linker_without_cc(msvc_tools):
    # Include the undecorated names so the linker assertion reproduces even if
    # earlier tool discovery still omits the executable suffix.
    for name in ("rustc", "cargo"):
        (msvc_tools / name).write_text(name)
    tools = build_config.tools()
    assert tools["linker"] == {"path": None, "driver": "link.exe"}
    assert not any(flag.startswith("linker=") for flag in build_config.trace_codegen(
        "normal", True, "x86_64-pc-windows-msvc", {"tools": tools},
    ))


@pytest.mark.parametrize(("parameters", "expected"), [
    ([{"name": "BOUNDED", "kind": {"const": {"type": {"primitive": "bool"}, "default": None}}}],
     "indicators::percent_oscillator::<true>(0.5, 0.5)"),
    ([{"name": "MAX", "kind": {"const": {"type": {"primitive": "bool"}, "default": None}}},
      {"name": "F", "kind": {"type": {}}}], "indicators::test_probe::<true, _>(0.5, 0.5)"),
])
def test_raw_admission_supplies_explicit_const_arguments(parameters, expected):
    from scripts.test_raw_admission import call_for

    name = expected.split("::<", 1)[0]
    signature = {
        "sig": {"inputs": [[name, {"primitive": "f64"}] for name in ("num", "den")],
                "output": {"primitive": "f64"}},
        "generics": {"params": parameters},
    }
    assert call_for(name, signature) == (0, 0, set(), expected + ".is_nan().then_some(true)")


def test_windows_flag_probe_uses_the_same_host_executables(msvc_tools, tmp_path, monkeypatch):
    target = "x86_64-pc-windows-msvc"

    def record_query(command, *, env, **kwargs):
        assert Path(command[0]) == msvc_tools / "cargo.exe"
        assert Path(env["RUSTC"]) == msvc_tools / "rustc.exe"
        suffix = ["--target", target]
        for kind in ("bin", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"):
            suffix += ["--crate-type", kind]
        query = [
            env["RUSTC"], "-", "--crate-name", "___", "--print=file-names",
            *suffix, "--print=sysroot", "--print=split-debuginfo", "--print=crate-name",
            "--print=cfg", "-Wwarnings",
        ]
        Path(env["VOLAS_RUSTC_TRACE"]).write_text(json.dumps(query) + "\n")

    monkeypatch.setattr(build_config, "run_child", record_query)
    assert build_config.resolved_flags(ROOT, target, [], tmp_path / "flags.log") == []


def test_windows_trace_uses_a_command_launcher(tmp_path, monkeypatch):
    monkeypatch.setattr(build_config.sys, "platform", "win32")
    trace = build_config.trace_environment({}, tmp_path / "rustc-argv.jsonl")
    wrapper = Path(trace["RUSTC_WRAPPER"])
    assert wrapper.suffix == ".cmd" and wrapper.is_file()
    assert trace["VOLAS_RUSTC_TRACE_PYTHON"] == sys.executable


def test_windows_release_records_wall_time_without_unix_accounting(tmp_path, monkeypatch):
    from scripts import build_release

    monkeypatch.setattr(build_release.sys, "platform", "win32")
    log = tmp_path / "probe.log"
    build_release.run([sys.executable, "-c", "print(42)"], log, tmp_path)
    metrics = json.loads(log.with_suffix(".metrics.json").read_text())
    assert log.read_text().endswith("42\n")
    assert metrics["wall_s"] > 0
    assert metrics["cpu_s"] is None and metrics["children_maxrss"] is None


def test_toolchain_rejects_a_different_coverage_plugin_version(monkeypatch):
    from scripts import check_toolchain

    child_output = check_toolchain.processes.child_output

    def output(command, **kwargs):
        if command == ["cargo", "llvm-cov", "--version"]:
            return "cargo-llvm-cov 0.0.0\n"
        return child_output(command, **kwargs)

    monkeypatch.setattr(check_toolchain.processes, "child_output", output)
    with pytest.raises(ValueError, match=rf"requires cargo-llvm-cov {check_toolchain.CARGO_LLVM_COV}"):
        check_toolchain.check(rust_only=True, cargo_llvm_cov=True)


def test_raw_admission_keeps_the_cascade_probe_width():
    from scripts.test_raw_admission import call_for

    const = {"name": "S", "kind": {"const": {"type": {"primitive": "usize"}, "default": None}}}
    signature = {
        "sig": {"inputs": [["e", {"borrowed_ref": {
            "is_mutable": True, "type": {"array": {"type": {"primitive": "f64"}, "len": "S"}},
        }}]], "output": None},
        "generics": {"params": [{"name": "'a", "kind": {"lifetime": {}}}, const]},
    }
    assert call_for("kernels::ema_cascade_step", signature)[-1] == (
        "{ let _ = kernels::ema_cascade_step::<3>(&mut [0.0; 3]); None }"
    )
    signature["generics"]["params"] = [const]
    with pytest.raises(ValueError, match="unhandled const generic S: usize"):
        call_for("kernels::unknown", signature)


def test_rust_executable_resolution_also_works_for_script_imports(monkeypatch):
    import importlib

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    standalone = importlib.import_module("build_config")
    host, paths = standalone.rust_executables()
    assert host
    assert paths["rustc"].is_file() and paths["cargo"].is_file()


def test_release_argv_requires_the_explicit_linker(tmp_path):
    target = "x86_64-unknown-linux-gnu"
    rustc = tmp_path / "rustc"
    argv = [str(rustc), "--crate-name", "volas_rs", "--target", target]
    linker = tmp_path / "cc"
    config = {"flags": [], "tools": {"rustc": {"path": str(rustc)}, "linker": {"path": str(linker)}}}
    trace = tmp_path / "rustc-argv.jsonl"
    trace.write_text(json.dumps(argv) + "\n")
    with pytest.raises(ValueError, match="actual linker mismatch"):
        build_config.validate_argv(trace, "normal", target, config=config)
    trace.write_text(json.dumps([*argv, f"-Clinker={linker}"]) + "\n")
    build_config.validate_argv(trace, "normal", target, config=config)

"""PGO asm tooling contracts."""

import platform
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_final_asm_parser_rejects_empty_output():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from pgo_asm import parse

    with pytest.raises(ValueError, match="empty disassembly"):
        parse("00000001 <missing>:\n")


def test_assembly_inventory_symbol_missing_is_an_error():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from asm_symbols import parse, require_symbol

    functions = parse("00000001 <_other>:\n00000001: ret\n")
    with pytest.raises(ValueError, match="missing assembly symbol"):
        require_symbol(functions, "probe_ma")


@pytest.mark.parametrize("metric", ["cfg_edges", "calls"])
def test_final_report_distinguishes_addresses_branches_and_calls(
    tmp_path, monkeypatch, metric
):
    import json
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import pgo_asm

    site = tmp_path / "site"
    site.mkdir()
    native = tmp_path / "unstripped-volas_rs.so"
    native.touch()
    report = tmp_path / "report"
    assembly = """00001000 <volas_directive::exec::execute>:
1000: adr x0, 0x100c
1004: cbz x0, 0x1010
1008: blr x8
100c: b 0x1010
1010: ret
"""

    def output(command):
        if command == ["rustc", "-Vv"]:
            return "host: aarch64-apple-darwin"
        if command == ["rustc", "--print", "sysroot"]:
            return "/toolchain"
        return assembly

    monkeypatch.setattr(pgo_asm, "output", output)
    monkeypatch.setattr(pgo_asm, "manifest", lambda _: {
        "mode": "use", "native_debug": {"path": str(native), "sha256": pgo_asm.sha(native)},
    })
    monkeypatch.setattr(
        sys, "argv", ["pgo_asm", "--site", str(site), "--output", str(report)]
    )
    with pytest.raises(ValueError, match="missing inventory symbols"):
        pgo_asm.main()
    function = json.loads((report / "report.json").read_text())["functions"][
        "volas_directive::exec::execute"
    ]
    expected = {"cfg_edges": [[1, 4], [3, 4]], "calls": ["blr x8"]}
    assert function[metric] == expected[metric]


@pytest.mark.parametrize(
    "opcode,operands",
    [
        ("tbz", "w0, #0x0, 0x1010"),
        ("tbnz", "w8, #0x2, 0x1010"),
        ("cbz", "w0, 0x1010"),
        ("cbnz", "x8, 0x1010"),
        ("b.eq", "0x1010"),
        ("b", "0x1010"),
        ("bl", "0x1010"),
    ],
)
def test_opcode_target_uses_address_operand(tmp_path, monkeypatch, opcode, operands):
    import json
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import pgo_asm

    site = tmp_path / "site"
    site.mkdir()
    native = tmp_path / "unstripped-volas_rs.so"
    native.touch()
    asm = f"00001000 <volas_directive::exec::execute>:\n1000: {opcode} {operands}\n1010: ret\n"

    def output(cmd):
        if cmd == ["rustc", "-Vv"]:
            return "host: aarch64-apple-darwin"
        if cmd == ["rustc", "--print", "sysroot"]:
            return "/toolchain"
        return asm

    monkeypatch.setattr(pgo_asm, "output", output)
    monkeypatch.setattr(pgo_asm, "manifest", lambda _: {
        "mode": "use", "native_debug": {"path": str(native), "sha256": pgo_asm.sha(native)},
    })
    monkeypatch.setattr(
        sys, "argv", ["pgo_asm", "--site", str(site), "--output", str(tmp_path / "out")]
    )
    with pytest.raises(ValueError, match="missing inventory symbols"):
        pgo_asm.main()
    f = json.loads((tmp_path / "out/report.json").read_text())["functions"][
        "volas_directive::exec::execute"
    ]
    assert f["cfg_edges"] == [[0, 1]]
    assert "@instruction1" in f["normalized"][0]


@pytest.mark.parametrize("changed_target", [False, True])
def test_real_hot_shell_checks_body_after_sanitizing_target(tmp_path, changed_target):
    import os
    import shutil
    import subprocess
    import sys

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for filename in ("rust-toolchain.toml", "pyproject.toml"):
        shutil.copy2(ROOT / filename, tmp_path / filename)
    for p in (ROOT / "scripts").glob("*.py"):
        shutil.copy2(p, scripts / p.name)
    shutil.copy2(ROOT / "scripts/hot_path_asm.sh", scripts)
    (scripts / "hot_asm_inventory.txt").write_text("volas-core|execute|max|test\n")
    (scripts / "hot_asm_baseline.txt").write_text(
        f"# arch: {platform.machine()})\nexecute max 1\n"
    )
    target = tmp_path / "target"
    deps = target / "release/deps"
    deps.mkdir(parents=True)
    (deps / "volas_core-old.s").write_text(
        "__ZN1x7execute17h1234567890abcdefE:\n.cfi_startproc\n"
        + ("\tret\n" if changed_target else "")
        + ".cfi_endproc\n"
    )
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "git").write_text(f'#!/bin/sh\necho "{tmp_path}"\n')
    instructions = "\tret\n" if changed_target else ""
    (bin_ / "cargo").write_text(f"""#!{sys.executable}
import os,pathlib,sys
if '--version' in sys.argv:
 print('cargo {subprocess.check_output(["cargo", "--version"], text=True).split()[1]}')
 sys.exit(0)
p=pathlib.Path(os.environ['CARGO_TARGET_DIR'])/'cross-target/release/deps'
p.mkdir(parents=True,exist_ok=True)
(p/'volas_core-built.s').write_text('__ZN1x7execute17h1234567890abcdefE:\\n.cfi_startproc\\n\\tnop\\n\\tret\\n.cfi_endproc\\n')
for a in sys.argv:
 if a.startswith('asm='):
  pathlib.Path(a[4:]).write_text('__ZN1x7execute17h1234567890abcdefE:\\n.cfi_startproc\\n' + {instructions!r} + '.cfi_endproc\\n')
""")
    for p in bin_.iterdir():
        p.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(bin_) + os.pathsep + os.environ["PATH"],
        VOLAS_PYTHON=sys.executable,
        CARGO_TARGET_DIR=str(target),
    )
    env.pop("LDFLAGS", None)
    env.pop("RUSTFLAGS", None)
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    if changed_target:
        env["CARGO_BUILD_TARGET"] = "cross-target"
    result = subprocess.run(
        ["bash", str(scripts / "hot_path_asm.sh"), "check"],
        env=env,
        capture_output=True,
        text=True,
    )
    if changed_target:
        import json

        assert result.returncode == 0, result.stdout + result.stderr
        records = list((target / "build-environments").glob("*.json"))
        # The launcher records under the invoking source's target directory.
        assert records
        assert any("CARGO_BUILD_TARGET" in json.loads(p.read_text())["environment"]["removed"]
                   for p in records)
    else:
        assert result.returncode != 0, result.stdout
        assert "empty" in result.stderr or "instruction" in result.stderr


@pytest.mark.parametrize("gate", ["asm_diff.sh", "hot_path_asm.sh"])
@pytest.mark.parametrize("table", ["build", "target.aarch64-apple-darwin"])
def test_normal_asm_rejects_cargo_feedback_before_compiler(tmp_path, gate, table):
    import os
    import shutil
    import subprocess
    import sys

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for filename in ("rust-toolchain.toml", "pyproject.toml"):
        shutil.copy2(ROOT / filename, tmp_path / filename)
    for p in (ROOT / "scripts").glob("*.py"):
        shutil.copy2(p, scripts / p.name)
    shutil.copy2(ROOT / "scripts" / gate, scripts)
    (scripts / "hot_asm_inventory.txt").write_text("volas-core|execute|max|test\n")
    (tmp_path / ".cargo").mkdir()
    (tmp_path / ".cargo/config.toml").write_text(
        f'[{table}]\nrustflags=["-Cprofile-use=/tmp/profile.profdata"]\n'
    )
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    marker = tmp_path / "compiler-started"
    (bin_ / "git").write_text(f'#!/bin/sh\necho "{tmp_path}"\n')
    (bin_ / "cargo").write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\nraise SystemExit(2)\n"
    )
    for path in bin_.iterdir():
        path.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(bin_) + os.pathsep + os.environ["PATH"],
        VOLAS_PYTHON=sys.executable,
        CARGO_TARGET_DIR=str(tmp_path / "target"),
    )
    for key in ("LDFLAGS", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS"):
        env.pop(key, None)
    result = subprocess.run(
        ["bash", str(scripts / gate), "check"], env=env, capture_output=True, text=True
    )
    assert not marker.exists(), "normal asm started Cargo with feedback flags"
    assert result.returncode != 0 and "feedback" in result.stderr


def test_inline_source_locators_verify_forwarding_wrappers_and_unique_callsites():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import pgo_asm

    wrapper = "pub fn execute(df: &DataFrame, node: &Ast) -> Result<Column> {\n    // forward\n    execute_node(df.into(), node.node())\n}\n"
    assert pgo_asm._forwarding_wrapper_call(wrapper, "execute", "execute_node") == (
        3,
        "execute_node(df.into(), node.node())",
    )
    assert pgo_asm._forwarding_wrapper_call("fn other() {}", "execute", "execute_node") is None
    assert pgo_asm._forwarding_wrapper_call(
        "pub fn execute() {\n    check();\n    execute_node(df)\n}\n",
        "execute",
        "execute_node",
    ) is None
    assert pgo_asm._forwarding_wrapper_call(
        "pub fn execute() { other_fn(df) }\n",
        "execute",
        "execute_node",
    ) is None

    callsite = "// frame.fold_forming_row(commented)\nframe.fold_forming_row(row, ops)\n"
    assert pgo_asm._unique_callsite(callsite, "fold_forming_row") == (
        2,
        "frame.fold_forming_row(row, ops)",
    )
    assert pgo_asm._unique_callsite("// frame.fold_forming_row(only_comment)\n", "fold_forming_row") is None
    assert pgo_asm._unique_callsite(
        "a.fold_forming_row(1);\nb.fold_forming_row(2);\n",
        "fold_forming_row",
    ) is None

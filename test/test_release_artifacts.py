"""`scripts/release_artifacts.py`: no build-machine path ships.

rustc remaps the workspace and the Cargo home to fixed names, the SBOM maturin
writes names the remapped workspace (with the wheel's RECORD updated), and every
file of a wheel or an sdist is checked for a build-machine path before it ships.
"""

import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import sys
import tarfile
import zipfile

import pytest

from scripts import build_release
from test.pgo_toolchain import HOST, LLVM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import release_artifacts as R  # noqa: E402

WORKSPACE = "/home/builder/src/volas"
CARGO_HOME = "/home/builder/.cargo"


def test_rustc_remaps_the_workspace_then_the_cargo_home():
    assert R.rustflags(WORKSPACE, CARGO_HOME) == [
        f"--remap-path-prefix={WORKSPACE}=/volas",
        f"--remap-path-prefix={CARGO_HOME}=/cargo",
    ]


def record_line(name, data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(data)}"


def wheel(path, files):
    files = dict(files)
    record = "volas-1.dist-info/RECORD"
    files[record] = ("\n".join([*(record_line(n, d) for n, d in files.items()), f"{record},,"]) + "\n").encode()
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def sdist(path, files):
    with tarfile.open(path, "w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return path


SBOM = f'{{"bom-ref": "path+file://{WORKSPACE}/crates/volas-core#1", "purl": "pkg:cargo/volas-core@1?download_url=file://."}}'.encode()

TYPING_FILES = ("volas_rs/__init__.pyi", "volas/_timestamp.pyi", "volas/py.typed")


@pytest.mark.parametrize("missing", TYPING_FILES)
def test_local_build_refuses_a_wheel_missing_any_typing_file(tmp_path, monkeypatch, missing):
    def build_wheel(command, log, root, env):
        output = Path(command[command.index("--out") + 1])
        output.mkdir()
        wheel(output / "volas-1-py3-none-any.whl", {
            name: b"" for name in (*TYPING_FILES, "unrelated.pyi") if name != missing
        })
        log.touch()

    def install(*args):
        pytest.fail(f"the wheel reached installation without {missing}")

    monkeypatch.setattr(build_release, "resolved_flags", lambda *args: [])
    monkeypatch.setattr(build_release, "tool_environment", lambda config: {})
    monkeypatch.setattr(build_release, "run", build_wheel)
    monkeypatch.setattr(build_release, "validate_argv", lambda *args: None)
    monkeypatch.setattr(build_release, "install", install)
    identity = {"configuration": {"flags": [], "tools": {"linker": {"path": str(tmp_path / "cc")}}}}
    with pytest.raises(ValueError, match=re.escape(missing)):
        build_release.build(ROOT, tmp_path / "artifacts", "normal", "test-target", identity)


def test_wheel_typing_files_follow_the_workspace_packaging_layout(tmp_path):
    assert R.wheel_typing_files(ROOT) == set(TYPING_FILES)

    with pytest.raises(ValueError, match="missing pyproject.toml"):
        R.wheel_typing_files(tmp_path)

    minimal = tmp_path / "minimal"
    minimal.mkdir()
    (minimal / "pyproject.toml").write_text(
        '[project]\nname = "demo"\n[tool.maturin]\npython-packages = ["pkg"]\n'
    )
    (minimal / "pkg/__pycache__").mkdir(parents=True)
    (minimal / "pkg/__init__.py").write_text("")
    (minimal / "pkg/extra.pyi").write_text("x: int\n")
    (minimal / "pkg/py.typed").write_text("")
    (minimal / "pkg/__pycache__/ignored.pyi").write_text("")
    assert R.wheel_typing_files(minimal) == {"demo/__init__.pyi", "pkg/extra.pyi", "pkg/py.typed"}

    nameless = tmp_path / "nameless"
    nameless.mkdir()
    (nameless / "pyproject.toml").write_text("[tool.maturin]\n")
    with pytest.raises(ValueError, match="extension module name"):
        R.wheel_typing_files(nameless)


def test_the_sbom_names_the_remapped_workspace_and_the_record_follows(tmp_path):
    workspace = PurePosixPath(WORKSPACE)
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {
        "volas/__init__.py": b"",
        "volas-1.dist-info/sboms/volas-python.cyclonedx.json": SBOM,
    })
    assert R.normalize(whl, workspace)
    with zipfile.ZipFile(whl) as z:
        sbom = z.read("volas-1.dist-info/sboms/volas-python.cyclonedx.json")
        record = z.read("volas-1.dist-info/RECORD").decode()
    assert sbom == SBOM.replace(f"file://{WORKSPACE}".encode(), b"file:///volas")
    assert record_line("volas-1.dist-info/sboms/volas-python.cyclonedx.json", sbom) in record.splitlines()
    assert not R.normalize(whl, workspace)
    R.check([whl], workspace, CARGO_HOME)


WORKSPACE_URIS = [
    (PurePosixPath("/home/build agent/volas"), "file:///home/build%20agent/volas"),
    (PurePosixPath("/home/builder/雪 @100%"), "file:///home/builder/%E9%9B%AA%20@100%25"),
    (PureWindowsPath(r"D:\a\volas\volas"), "file:///D:/a/volas/volas"),
    (PureWindowsPath(r"d:\a\volas @雪"), "file:///D:/a/volas%20@%e9%9b%aa"),
    (PureWindowsPath(r"D:\a\volas @雪"), "file:///d:/a/volas%20%40%E9%9B%AA"),
]


@pytest.mark.parametrize(("workspace", "uri"), WORKSPACE_URIS)
def test_normalize_rewrites_absolute_workspace_uris(tmp_path, workspace, uri):
    name = "volas-1.dist-info/sboms/volas-python.cyclonedx.json"
    sbom = f'{{"bom-ref": "path+{uri}/crates/volas-python#1"}}'.encode()
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {name: sbom, "data.txt": b"unchanged"})
    assert R.normalize(whl, workspace)
    normalized = b'{"bom-ref": "path+file:///volas/crates/volas-python#1"}'
    with zipfile.ZipFile(whl) as z:
        assert z.read(name) == normalized
        assert z.read("data.txt") == b"unchanged"
        assert record_line(name, normalized) in z.read("volas-1.dist-info/RECORD").decode().splitlines()
    assert not R.normalize(whl, workspace)
    R.check([whl], workspace, CARGO_HOME)


@pytest.mark.parametrize(("workspace", "uri"), WORKSPACE_URIS)
def test_check_rejects_absolute_workspace_uris(tmp_path, workspace, uri):
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {
        "volas-1.dist-info/sboms/s.json": f'{{"bom-ref": "path+{uri}/crates/volas-python#1"}}'.encode(),
    })
    with pytest.raises(ValueError, match="volas-1.dist-info/sboms/s.json"):
        R.check([whl], workspace, CARGO_HOME)


@pytest.mark.parametrize("leak", [r"d:\a\volas\volas\src\lib.rs", "d:/a/volas/volas/src/lib.rs"])
def test_check_rejects_workspace_paths_with_another_drive_case(tmp_path, leak):
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {"volas_rs/volas_rs.pyd": leak.encode()})
    with pytest.raises(ValueError, match="volas_rs/volas_rs.pyd"):
        R.check([whl], PureWindowsPath(r"D:\a\volas\volas"), CARGO_HOME)


@pytest.mark.parametrize("leak", [
    f"{WORKSPACE}/crates/volas-core/src/lib.rs",
    f"{CARGO_HOME}/registry/src/index.crates.io-0/arrow-55/src/lib.rs",
    "/root/.cargo/registry/src/index.crates.io-0/pyo3-0.25/src/err.rs",
    "C:\\Users\\runner\\.cargo\\registry\\src\\pyo3\\src\\err.rs",
    "/opt/.rustup/toolchains/1.96.0/lib/rustlib/src/rust/library/core/src/panic.rs",
    str(Path.home() / "notes.txt"),
])
def test_a_build_machine_path_in_any_artifact_fails_the_release(tmp_path, leak):
    payload = b"\0\x7fELF panic at " + leak.encode() + b":12:5\0"
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {"volas_rs/volas_rs.so": payload})
    with pytest.raises(ValueError, match="volas_rs/volas_rs.so"):
        R.check([whl], WORKSPACE, CARGO_HOME)
    tgz = sdist(tmp_path / "volas-1.tar.gz", {"volas-1/PKG-INFO": payload})
    with pytest.raises(ValueError, match="volas-1/PKG-INFO"):
        R.check([tgz], WORKSPACE, CARGO_HOME)


def test_remapped_paths_and_relative_sources_pass(tmp_path):
    clean = b"/cargo/registry/src/index.crates.io-0/arrow-55/src/lib.rs crates/volas-core/src/lib.rs /rustc/0/library/core/src/panic.rs"
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {"volas_rs/volas_rs.so": clean})
    tgz = sdist(tmp_path / "volas-1.tar.gz", {"volas-1/crates/volas-core/src/lib.rs": clean})
    R.check([whl, tgz], WORKSPACE, CARGO_HOME)
    with pytest.raises(ValueError, match="not a wheel or an sdist"):
        R.check([tmp_path / "volas.zip"], WORKSPACE, CARGO_HOME)


def test_the_command_line_runs_each_step(tmp_path):
    script = [sys.executable, str(ROOT / "scripts/release_artifacts.py")]
    flags = subprocess.check_output([*script, "rustflags", "--workspace", WORKSPACE, "--cargo-home", CARGO_HOME], text=True)
    assert flags.split() == R.rustflags(WORKSPACE, CARGO_HOME)
    workspace = tmp_path / "workspace"
    sbom = SBOM.replace(PurePosixPath(WORKSPACE).as_uri().encode(), workspace.as_uri().encode())
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {"volas-1.dist-info/sboms/s.json": sbom})
    out = subprocess.check_output([*script, "normalize", "--workspace", str(workspace), str(whl)], text=True)
    assert "SBOM normalized" in out
    ok = subprocess.run([*script, "check", "--workspace", str(workspace), "--cargo-home", CARGO_HOME, str(whl)], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    bad = wheel(tmp_path / "volas-2-py3-none-any.whl", {"x.so": f"{CARGO_HOME}/registry/x".encode()})
    failed = subprocess.run([*script, "check", "--workspace", WORKSPACE, "--cargo-home", CARGO_HOME, str(bad)], capture_output=True, text=True)
    assert failed.returncode == 1 and "x.so" in failed.stderr
    assert subprocess.run([*script, "check"], capture_output=True).returncode == 2


@pytest.mark.parametrize("target", ["aarch64-unknown-linux-gnu", "x86_64-pc-windows-msvc"])
def test_cross_built_wheel_strips_local_symbols_and_preserves_exports(tmp_path, monkeypatch, target):
    # A single private callee makes removal observable in both ELF and PE.
    source = tmp_path / "native.ll"
    source.write_text(
        "define internal i32 @local_helper() { ret i32 42 }\n"
        "define i32 @PyInit_volas_rs() { %value = call i32 @local_helper()\n"
        "ret i32 %value }\n"
    )
    exe = ".exe" if "windows" in HOST else ""
    obj = tmp_path / "native.o"
    subprocess.run([LLVM / ("llc" + exe), f"-mtriple={target}", "-filetype=obj", source, "-o", obj], check=True)
    coff = "windows" in target
    native = tmp_path / ("volas_rs.pyd" if coff else "volas_rs.so")
    link = ["/dll", "/noentry", "/debug:symtab", "/export:PyInit_volas_rs", f"/out:{native}"] if coff else [
        "-shared", "--build-id", "-o", native,
    ]
    subprocess.run([LLVM / ("rust-lld" + exe), "-flavor", "link" if coff else "gnu", *link, obj], check=True)
    nm = LLVM / ("llvm-nm" + exe)
    linked = native.read_bytes()
    assert " t local_helper" in subprocess.check_output([nm, native], text=True)

    member = f"volas_rs/{native.name}"
    sbom = "volas-1.dist-info/sboms/volas-python.cyclonedx.json"
    retained_members = {
        "volas_rs/__init__.pyi": b"def example() -> int: ...",
        "volas/py.typed": b"",
        "volas-1.dist-info/licenses/LICENSE": b"MIT",
        "volas-1.dist-info/METADATA": b"License-Expression: MIT\n",
    }
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {member: linked, sbom: SBOM, **retained_members})
    audit_dir = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", [
        "release_artifacts", "finalize-wheel", "--workspace", WORKSPACE, "--audit-dir",
        str(audit_dir), "--target", target, "--revision", "release-source", str(whl),
    ])
    assert R.main() == 0
    manifest = json.loads((audit_dir / "build.json").read_text())
    assert manifest["revision"] == "release-source" and manifest["target"] == target
    assert manifest["wheel_sha256"] == hashlib.sha256(whl.read_bytes()).hexdigest()
    assert Path(manifest["native_debug"]["path"]).read_bytes() == linked
    assert manifest["native_debug"]["sha256"] == hashlib.sha256(linked).hexdigest()
    with zipfile.ZipFile(whl) as archive:
        stripped = archive.read(member)
        assert manifest["native_member"] == member
        assert manifest["native_sha256"] == hashlib.sha256(stripped).hexdigest()
        record = archive.read("volas-1.dist-info/RECORD").decode().splitlines()
        assert record_line(member, stripped) in record
        assert record_line(sbom, archive.read(sbom)) in record
        assert b"file:///volas/" in archive.read(sbom)
        assert {name: archive.read(name) for name in retained_members} == retained_members
    native.write_bytes(stripped)
    assert "local_helper" not in subprocess.check_output([nm, native], text=True)
    exports = [LLVM / ("llvm-readobj" + exe), "--coff-exports"] if coff else [nm, "--dynamic"]
    assert "PyInit_volas_rs" in subprocess.check_output([*exports, native], text=True)


def test_finalization_requires_exactly_one_native_member(tmp_path):
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {"volas/__init__.py": b""})
    with pytest.raises(ValueError, match="expected one volas_rs native extension, got 0"):
        R.finalize_wheel(whl, ROOT, tmp_path / "audit", HOST, tmp_path)


def test_finalization_refuses_an_unknown_native_target(tmp_path):
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {"volas_rs/volas_rs.so": b"linked"})
    with pytest.raises(ValueError, match="unsupported wheel target for native symbol stripping"):
        R.finalize_wheel(whl, ROOT, tmp_path / "audit", "other-target", tmp_path)


def test_finalization_cli_requires_the_target_and_audit_identity(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["release_artifacts", "finalize-wheel", str(tmp_path / "volas.whl")])
    with pytest.raises(SystemExit, match="2"):
        R.main()
    assert "requires one wheel, --audit-dir, --target and --revision" in capsys.readouterr().err


if sys.platform == "darwin":
    def test_mac_wheel_retains_the_generated_dsym_with_the_same_uuid(tmp_path):
        release = tmp_path / HOST / "release"
        release.mkdir(parents=True)
        source = tmp_path / "native.c"
        source.write_text("int PyInit_volas_rs(void) { return 42; }\n")
        library = release / "libvolas_rs.dylib"
        subprocess.run(["/usr/bin/clang", "-g", "-dynamiclib", source, "-o", library], check=True)
        dsym = release / "libvolas_rs.dylib.dSYM"
        subprocess.run(["/usr/bin/dsymutil", library, "-o", dsym], check=True)
        native = "volas_rs/volas_rs.so"
        whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {native: library.read_bytes()})
        audit = tmp_path / "audit"
        build = R.finalize_wheel(whl, ROOT, audit, HOST, tmp_path)
        with zipfile.ZipFile(whl) as archive:
            shipped = tmp_path / "volas_rs.so"
            shipped.write_bytes(archive.read(native))
        debug = build["native_debug"]["dsym"]
        copied = Path(debug["path"])
        assert copied.parent == audit
        assert debug["files"] == {
            path.relative_to(dsym).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in dsym.rglob("*") if path.is_file()
        }
        assert {p.relative_to(copied).as_posix(): p.read_bytes() for p in copied.rglob("*") if p.is_file()} == {
            p.relative_to(dsym).as_posix(): p.read_bytes() for p in dsym.rglob("*") if p.is_file()
        }
        uuids = [
            subprocess.check_output(["/usr/bin/dwarfdump", "--uuid", path], text=True).split()[1]
            for path in (shipped, Path(build["native_debug"]["path"]), copied)
        ]
        assert len(set(uuids)) == 1
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", shipped], check=True)

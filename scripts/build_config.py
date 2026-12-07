"""Effective release configuration, Cargo resolution and invocation invariants."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import uuid


# This driver is also invoked against source archives. Bind the tooling that
# actually runs, independently of the checkout or archive it builds.
RELEASE_DRIVER_INPUTS = (
    "scripts/build_release.py",
    "scripts/build_config.py",
    "scripts/build_env.py",
    "scripts/build_install.py",
    "scripts/toolchain.py",
    "rust-toolchain.toml",
    "scripts/release_smoke.py",
    "scripts/release_artifacts.py",
    "scripts/rustc_record.py",
    "scripts/rustc_record.cmd",
    "scripts/pgo_diagnostics.py",
    "scripts/pgo_dependencies.py",
    "scripts/pgo_validation.py",
    "scripts/count_indicators.py",
    "scripts/pgo_train.py",
    "test/bench_workloads.py",
    "test/pgo_inventory.json",
    "scripts/pgo-requirements.txt",
    "test/bench_tf_live.py",
    "test/bench_first_cache.py",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_inputs(root):
    """Discover wheel and sdist inputs from the release packaging declarations."""
    root = Path(root).resolve()
    pyproject = root / "pyproject.toml"
    config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = config.get("project", {})
    maturin = maturin_options(config)
    manifest = (root / maturin.get("manifest-path", "Cargo.toml")).resolve()
    cargo = json.loads(out(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--offline",
         "--manifest-path", manifest], cwd=root,
    ))
    workspace = Path(cargo["workspace_root"])
    paths = {pyproject, workspace / "Cargo.toml", workspace / "Cargo.lock"}
    for directory in {root, workspace}:
        paths.update(directory / name for name in (
            ".cargo/config", ".cargo/config.toml", "rust-toolchain", "rust-toolchain.toml",
            ".gitignore", ".ignore",
        ))

    for package in cargo["packages"]:
        if package["source"] is not None:
            continue
        crate_manifest = Path(package["manifest_path"])
        crate = crate_manifest.parent
        paths.add(crate_manifest)
        # Maturin's Cargo sdist generator uses the same listing. Its generated
        # entries have no source file; metadata resolves assets outside a crate.
        listed = child_output(
            ["cargo", "package", "--list", "--allow-dirty", "--offline",
             "--manifest-path", crate_manifest, "--package", package["name"]],
            cwd=root, text=True,
        )
        paths.update(crate / name for name in listed.splitlines())
        paths.update(crate / package[key] for key in ("readme", "license_file") if package[key])

    for field in ("readme", "license"):
        value = project.get(field)
        if isinstance(value, dict) and "file" in value:
            paths.add(root / value["file"])
        elif field == "readme" and isinstance(value, str):
            paths.add(root / value)
    for pattern in project.get("license-files", ()):
        paths.update(root.glob(pattern))
    for include in maturin.get("include", ()):
        paths.update(root.glob(include if isinstance(include, str) else include["path"]))

    crate_config = tomllib.loads(manifest.read_text(encoding="utf-8"))
    module = (
        maturin.get("module-name") or crate_config.get("lib", {}).get("name")
        or project.get("name") or crate_config["package"]["name"]
    )
    packages = {*maturin.get("python-packages", ()), module.split(".")[0]}
    # Maturin can also discover <module>.data and a standalone, relocated stub.
    packages.add(f"{module}.data")
    paths.add(root / f"{module}.pyi")
    for package in packages:
        paths.update(
            path for path in (root / package).rglob("*")
            if "__pycache__" not in path.relative_to(root).parts
            and path.suffix not in {".pyc", ".pyo"}
        )
    return {Path(os.path.abspath(path)) for path in paths if path.is_file()}


def source_hash(root):
    """Hash the declared release inputs, including working-tree edits."""
    root = Path(root).resolve()
    driver = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for base, paths in (
        (root, source_inputs(root)),
        (driver, {driver / name for name in RELEASE_DRIVER_INPUTS}),
    ):
        h.update(b"\0inputs\0")
        for name in sorted(Path(os.path.relpath(path, base)).as_posix() for path in paths):
            h.update(os.fsencode(name) + b"\0")
            h.update(bytes.fromhex(sha(base / name)))
    return h.hexdigest()


def out(cmd, **kw):
    return child_output(cmd, text=True, **kw).strip()


def check_environment(env):
    if sys.flags.optimize or env.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
        raise ValueError("Python optimisation is forbidden for release acceptance")
    bad = set(env) - BUILD_ENVIRONMENT - {"PYTHONOPTIMIZE"}
    if bad:
        raise ValueError(f"ambient build overrides rejected: {sorted(bad)}")


# Only these ambient inputs may reach a build tool. Tool/flag additions are
# constructed by the caller after this boundary and recorded separately.
BUILD_ENVIRONMENT = {
    "PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "TMP", "TEMP",
    "SYSTEMROOT", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT",
    "LANG", "LC_ALL", "LC_CTYPE", "TZ",
    "CARGO_HOME", "CARGO_NET_OFFLINE", "CARGO_TARGET_DIR", "CARGO_BUILD_JOBS",
    "CARGO_REGISTRY_TOKEN",
    "CARGO_TERM_COLOR", "CARGO_TERM_PROGRESS_WHEN",
    "RUSTUP_HOME", "RUSTUP_TOOLCHAIN",
    "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME", "PYTHONPATH",
    "MACOSX_DEPLOYMENT_TARGET",
    "PIP_NO_INDEX", "PIP_FIND_LINKS", "PIP_CACHE_DIR", "PIP_DISABLE_PIP_VERSION_CHECK",
}


def build_environment(ambient=None, *, owned=None):
    """Construct child inputs; never mutate or reject a developer's shell flags."""
    ambient = os.environ if ambient is None else ambient
    # These acceptance/tool-selection inputs remain checked, as before.
    check_environment({k: v for k, v in ambient.items()
                       if k in {"PYTHONOPTIMIZE", "SDKROOT", "DEVELOPER_DIR"}})
    return {**{k: v for k, v in ambient.items() if k in BUILD_ENVIRONMENT},
            **(owned or {})}


def environment_record(ambient=None, owned=None):
    ambient = os.environ if ambient is None else ambient
    # Recording never reapplies ambient policy to an already-owned handoff.
    clean = {k: v for k, v in ambient.items() if k in BUILD_ENVIRONMENT}
    return {
        "removed": sorted(ambient.keys() - clean.keys()),
        "retained": recorded_environment(clean),
        "owned": recorded_environment(owned or {}),
    }


def child_inputs(cmd, *, env=None, owned=None, record=None):
    """Record before spawning. Explicit inputs are owned, never filtered by name.

    ``env`` is a complete environment already constructed by an owner; ``owned``
    adds intentional inputs to the ambient boundary. Never pass ambient os.environ
    as ``env`` to a build or dependency command.
    """
    if env is not None and owned is not None:
        raise ValueError("provide a complete environment or owned additions, not both")
    additions = env if env is not None else owned
    child = dict(env) if env is not None else build_environment(owned=owned)
    path = Path(record) if record else (Path(__file__).resolve().parents[1]
                                      / "target/build-environments" / f"{uuid.uuid4().hex}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = [str(x) for x in cmd]
    data = environment_record(owned=additions)
    data["effective"] = recorded_environment(child)
    path.write_text(json.dumps({"argv": argv, "environment": data},
                               indent=2) + "\n")
    return argv, child


def run_child(cmd, *, env=None, owned=None, record=None, **kwargs):
    argv, child = child_inputs(cmd, env=env, owned=owned, record=record)
    return subprocess.run(argv, env=child, **kwargs)


def child_output(cmd, *, env=None, owned=None, record=None, **kwargs):
    argv, child = child_inputs(cmd, env=env, owned=owned, record=record)
    return subprocess.check_output(argv, env=child, **kwargs)


def popen_child(cmd, *, env=None, owned=None, record=None, **kwargs):
    argv, child = child_inputs(cmd, env=env, owned=owned, record=record)
    return subprocess.Popen(argv, env=child, **kwargs)


def exec_child(cmd, *, env=None, owned=None, record=None):
    argv, child = child_inputs(cmd, env=env, owned=owned, record=record)
    os.execvpe(argv[0], argv, child)


def recorded_environment(env):
    """Authentication is operational input; retain a fingerprint, never a token."""
    return {k: {"sha256": hashlib.sha256(v.encode()).hexdigest()}
            if any(part in k.upper() for part in ("TOKEN", "PASSWORD", "SECRET", "KEY"))
            else v for k, v in env.items()}


def check_cargo_config(root):
    """Cargo owns merging; reject settings that our identity cannot represent."""
    import tomllib

    paths = [
        p / ".cargo" / name
        for p in (root, *root.parents)
        for name in ("config", "config.toml")
    ]
    home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    paths += [home / "config", home / "config.toml"]
    for path in dict.fromkeys(paths):
        if not path.is_file():
            continue
        data = tomllib.loads(path.read_text())
        for table, values in data.items():
            if table == "target" and all(
                set(v) <= {"rustflags"} for v in values.values()
            ):
                for value in values.values():
                    flags = value.get("rustflags", [])
                    validate_flags(
                        flags.split() if isinstance(flags, str) else flags, "normal"
                    )
                continue
            if table == "build" and set(values) <= {"rustflags", "jobs", "target-dir"}:
                flags = values.get("rustflags", [])
                validate_flags(
                    flags.split() if isinstance(flags, str) else flags, "normal"
                )
                continue
            if table in ("net", "registries", "registry", "source", "http", "term"):
                continue
            raise ValueError(f"unbound Cargo configuration rejected: {path}: {table}")


def rust_executables():
    """Resolve executables from the rustup-selected host sysroot."""
    if __package__:
        from .toolchain import executable_name
    else:
        from toolchain import executable_name
    sysroot = Path(out(["rustc", "--print", "sysroot"]))
    version = out(["rustc", "-Vv"])
    host = next(line.split(": ", 1)[1] for line in version.splitlines()
                if line.startswith("host: "))
    return host, {name: sysroot / "bin" / executable_name(name, host)
                  for name in ("rustc", "cargo")}


def msvc_tools(host, target):
    """Resolve Visual Studio's developer environment and hash its SDK link inputs."""
    arches = {"i686": "x86", "x86_64": "x64", "aarch64": "arm64"}
    host_arch = arches.get(host.split("-")[0])
    target_arch = arches.get(target.split("-")[0])
    if sys.platform != "win32" or not host_arch or not target_arch:
        raise ValueError(f"cannot resolve MSVC tools for {host} -> {target}")

    setup_env = {key: os.environ[key] for key in (
        "ProgramFiles(x86)", "ProgramFiles", "ProgramW6432", "ProgramData",
        "PROCESSOR_ARCHITECTURE", "USERPROFILE",
    ) if key in os.environ}
    program_files = setup_env.get("ProgramFiles(x86)") or setup_env.get("ProgramFiles", "")
    installer = Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    cmd = os.environ.get("COMSPEC", "")
    if not installer.is_absolute() or not installer.is_file() or not Path(cmd).is_absolute():
        raise ValueError("cannot locate Visual Studio installer or cmd.exe")
    component = ("Microsoft.VisualStudio.Component.VC.Tools.ARM64" if target_arch == "arm64"
                 else "Microsoft.VisualStudio.Component.VC.Tools.x86.x64")
    installation = Path(out([
        installer, "-latest", "-products", "*", "-requires", component,
        "-utf8", "-property", "installationPath",
    ], encoding="utf-8", owned=setup_env))
    setup = installation / "Common7" / "Tools"
    if not installation.is_absolute() or not (setup / "VsDevCmd.bat").is_file():
        raise ValueError(f"cannot locate Visual Studio developer tools for {target}")
    variables = out(
        [cmd, "/d", "/u", "/s", "/c",
         f"call VsDevCmd.bat -no_logo -arch={target_arch} -host_arch={host_arch} >nul && set"],
        cwd=setup, encoding="utf-16-le", owned=setup_env,
    )
    pairs = (line.partition("=") for line in variables.splitlines())
    values = {key.upper(): value for key, sep, value in pairs if key and sep}
    vc = Path(values.get("VCINSTALLDIR", ""))
    linker_path = shutil.which("link.exe", path=values.get("PATH", ""))
    if (not vc.is_absolute() or not linker_path or
            not Path(linker_path).resolve().is_relative_to(vc.resolve()) or
            values.get("VSCMD_ARG_TGT_ARCH") != target_arch):
        raise ValueError(f"unresolved linker for {target}")
    linker = Path(linker_path).resolve()
    # rustc's MSVC discovery honours a matching developer environment.
    environment = {key: values[key] for key in (
        "PATH", "LIB", "INCLUDE", "LIBPATH", "VCINSTALLDIR", "VSINSTALLDIR",
        "VSCMD_ARG_TGT_ARCH", "WINDOWSSDKDIR", "WINDOWSSDKVERSION",
    ) if values.get(key)}
    sdk = windows_sdk(environment, target_arch)
    banner = out([linker, "/?"], owned={**environment, "VSLANG": "1033"})
    version = re.search(r"\bLinker Version (\d+(?:\.\d+)+)\b", banner)
    if not version:
        raise ValueError(f"cannot determine linker version: {linker}")
    return {
        "linker": {"path": str(linker), "version": version[1], "sha256": sha(linker)},
        "sdk": sdk,
        "msvc_environment": environment,
    }


def windows_sdk(environment, arch):
    root = Path(environment.get("WINDOWSSDKDIR", ""))
    version = environment.get("WINDOWSSDKVERSION", "").rstrip("\\/")
    if not root.is_absolute() or not re.fullmatch(r"\d+(?:\.\d+)+", version):
        raise ValueError("unresolved Windows SDK path or version")
    root = root.resolve()
    search = [Path(path).resolve() for path in environment.get("LIB", "").split(os.pathsep) if path]
    libraries = [path for path in search if path.is_relative_to(root)]
    lib = root / "Lib" / version
    required = (lib / "ucrt" / arch / "ucrt.lib", lib / "um" / arch / "kernel32.lib")
    if (any(path.parent not in libraries or not path.is_file() for path in required)
            or any(not path.is_relative_to(lib) or not path.is_dir() for path in libraries)):
        raise ValueError(f"unresolved Windows SDK libraries for {arch}: {lib}")
    digest = hashlib.sha256()
    for directory in libraries:
        for path in sorted(directory.glob("*.lib")):
            with path.open("rb") as stream:
                digest.update(os.fsencode(path.relative_to(root).as_posix()) + b"\0")
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return {"path": str(root), "version": version, "sha256": digest.hexdigest()}


def tools(target=None):
    host, executables = rust_executables()
    result = {
        name: {
            "path": str(path.resolve()),
            "sha256": sha(path),
            "version": out([path, "-Vv" if name == "rustc" else "-V"]),
        }
        for name, path in executables.items()
    }
    if (target or host).endswith("-windows-msvc"):
        result.update(msvc_tools(host, target or host))
    elif sys.platform == "darwin":
        linker = Path(out(["xcrun", "--find", "clang"])).resolve()
        ld = Path(out(["xcrun", "--find", "ld"])).resolve()
        sdk = Path(out(["xcrun", "--show-sdk-path"])).resolve()
        result["linker"] = {
            "path": str(linker),
            "sha256": sha(linker),
            "version": out([linker, "--version"]),
            "ld_path": str(ld),
            "ld_sha256": sha(ld),
        }
        settings = sdk / "SDKSettings.json"
        result["sdk"] = {
            "path": str(sdk),
            "version": out(["xcrun", "--show-sdk-version"]),
            "settings_sha256": sha(settings),
        }
    else:
        linker = Path(shutil.which("cc")).resolve()
        result["linker"] = {
            "path": str(linker),
            "sha256": sha(linker),
            "version": out([linker, "--version"]),
        }
        result["sdk"] = None
    return result


def tool_environment(config):
    t = config["tools"]
    env = dict(build_environment(), RUSTC=t["rustc"]["path"], CARGO=t["cargo"]["path"])
    if "msvc_environment" in t:
        env.update(t["msvc_environment"])
    elif t["sdk"]:
        env["SDKROOT"] = t["sdk"]["path"]
    env["PATH"] = str(Path(t["cargo"]["path"]).parent) + os.pathsep + env["PATH"]
    return env


def trace_environment(env, trace):
    windows = sys.platform == "win32"
    launcher = "rustc_record.cmd" if windows else "rustc_record.py"
    traced = dict(env, RUSTC_WRAPPER=str(Path(__file__).with_name(launcher)),
                  VOLAS_RUSTC_TRACE=str(trace))
    if windows:
        traced["VOLAS_RUSTC_TRACE_PYTHON"] = sys.executable
    return traced


def resolved_flags(root, target, flags, log, *, config=None):
    """Read Cargo's target-info probe, whose middle is the complete ordered flags.

    Validate the pinned Cargo query grammar; unknown forms fail rather than losing
    arguments. A concrete-target array merges before cfg arrays. No marker cuts
    off an existing concrete-target prefix.
    """
    validate_flags(flags, "normal")
    check_cargo_config(root)
    with tempfile.TemporaryDirectory(prefix="volas-flags-") as tmp:
        probe = Path(tmp)
        (probe / "src").mkdir()
        (probe / "Cargo.toml").write_text(
            '[package]\nname="volas-flags-probe"\nversion="0.0.0"\nedition="2021"\n[workspace]\n'
        )
        (probe / "src/main.rs").write_text("fn main() {}\n")
        trace = probe / "argv.jsonl"
        if config is None:
            _, executables = rust_executables()
            cargo = str(executables["cargo"])
            env = dict(build_environment(), RUSTC=str(executables["rustc"]))
        else:
            env = tool_environment(config)
            cargo = env["CARGO"]
        env = trace_environment(env, trace)
        cmd = [
            cargo,
            "build",
            "--manifest-path",
            str(probe / "Cargo.toml"),
            "--target",
            target,
            "--target-dir",
            str(probe / "target"),
        ]
        with Path(log).open("w") as f:
            f.write(json.dumps(cmd) + "\n")
            f.flush()
            run_child(
                cmd, record=Path(log).with_suffix(".environment.json"),
                cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT, check=True
            )
        queries = [json.loads(line) for line in trace.read_text().splitlines()]
        queries = [a for a in queries if "--print=file-names" in a and "--target" in a]
        if len(queries) != 1:
            raise ValueError("unsupported Cargo flags query")
        argv = queries[0]
        prefix = ["-", "--crate-name", "___", "--print=file-names"]
        suffix = ["--target", target]
        for kind in ("bin", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"):
            suffix += ["--crate-type", kind]
        suffix += [
            "--print=sysroot",
            "--print=split-debuginfo",
            "--print=crate-name",
            "--print=cfg",
            "-Wwarnings",
        ]
        if argv[1:5] != prefix or argv[-len(suffix) :] != suffix:
            raise ValueError("unsupported Cargo flags query grammar")
        resolved = argv[5 : -len(suffix)]
        Path(log).with_suffix(".argv.json").write_text(
            json.dumps(queries, indent=2) + "\n"
        )
        resolved = [*resolved, *flags]
        validate_flags(resolved, "normal")
        return resolved


CODEGEN_OVERRIDES = {
    "linker",
    "link-arg",
    "link-args",
    "llvm-args",
    "lto",
    "codegen-units",
    "opt-level",
}


def codegen_flags(argv):
    """One rustc spelling owner; keep archived argv verbatim, normalize names only."""
    result = []
    args = iter(argv)
    for value in args:
        if value in ("-C", "--codegen"):
            try:
                option = next(args)
            except StopIteration:
                raise ValueError("incomplete codegen flag") from None
        elif value.startswith("--codegen="):
            option = value[len("--codegen=") :]
        elif value.startswith("-C"):
            option = value[2:]
        else:
            continue
        name, sep, setting = option.partition("=")
        result.append(name.replace("_", "-") + sep + setting)
    return result


def reject_response_files(flags):
    if any(value.startswith("@") for value in flags):
        raise ValueError("rustc response-file arguments are not supported")


def validate_flags(flags, mode, feedback=None, owned_codegen=()):
    reject_response_files(flags)
    parsed = codegen_flags(flags)
    if any(f.split("=", 1)[0] == "instrument-coverage" for f in parsed):
        raise ValueError("coverage instrumentation is forbidden in release builds")
    actual = [
        f for f in parsed if f.split("=", 1)[0] in ("profile-generate", "profile-use")
    ]
    expected = [] if mode == "normal" else [f"profile-{mode}={feedback}"]
    if mode not in ("normal", "generate", "use") or actual != expected:
        raise ValueError(
            f"feedback flags mismatch for {mode}: {actual}; expected {expected}"
        )
    if feedback is not None and not Path(feedback).is_absolute():
        raise ValueError("feedback path must be absolute")
    if mode != "normal" and feedback is None:
        raise ValueError("feedback path is required")
    overrides = Counter(f for f in parsed if f.split("=", 1)[0] in CODEGEN_OVERRIDES)
    if overrides - Counter(owned_codegen):
        raise ValueError("unbound codegen override rejected")


def linker_flags(config):
    """Arguments for a build whose linker is explicitly pinned."""
    path = config["tools"].get("linker", {}).get("path")
    if not path or not Path(path).is_absolute():
        raise ValueError("unresolved linker in release configuration")
    return [f"linker={path}"]


def trace_codegen(mode, is_target, target, config):
    """Only Cargo's pinned release profile and the build owners may set overrides."""
    owned = []
    if is_target:
        if config and "release" in config:
            release = config["release"]
            owned += [
                f"opt-level={release['opt-level']}",
                f"codegen-units={release['codegen-units']}",
                "lto" if release["lto"] is True else f"lto={release['lto']}",
            ]
        if mode == "use":
            owned.append("llvm-args=-pgo-warn-missing-function")
        if config:
            owned.extend(linker_flags(config))
        if target.endswith("apple-darwin"):
            owned += ["link-arg=-undefined", "link-arg=dynamic_lookup"]
            owned.append(
                "link-args=-Wl,-install_name,@rpath/volas_rs"
                + sysconfig.get_config_var("EXT_SUFFIX")
            )
    return owned


def workspace_features(root, target):
    """Record active feature sets by crate, independent of source paths and versions."""
    tree = out(
        [
            "cargo",
            "tree",
            "--locked",
            "--target",
            target,
            "-p",
            "volas-python",
            "--edges",
            "normal,build",
            "--depth",
            "workspace",
            "--prefix",
            "none",
            "--color",
            "never",
            "--format",
            "{p}|{f}",
        ],
        cwd=root,
    )
    by_crate = {}
    for line in tree.splitlines():
        package, enabled = line.removesuffix(" (*)").rsplit("|", 1)
        name = package.split(maxsplit=1)[0]
        features = tuple(sorted(enabled.split(","))) if enabled else ()
        by_crate.setdefault(name, set()).add(features)
    # A crate can be built with distinct host and target feature sets.
    return {
        name: [list(features) for features in sorted(sets)]
        for name, sets in sorted(by_crate.items())
        if any(sets)
    }


def maturin_options(pyproject):
    package = pyproject["tool"]["maturin"]
    if set(package) - {"manifest-path", "module-name", "binding", "python-packages", "include"}:
        raise ValueError("unbound maturin configuration rejected")
    return package


def configuration(root, target, log):
    toolchain = tools(target)
    options = {"config": {"tools": toolchain}} if "msvc_environment" in toolchain else {}
    flags = resolved_flags(root, target, [], log, **options)
    validate_flags(flags, "normal")
    manifests = tomllib.loads((root / "Cargo.toml").read_text())
    profile = manifests["profile"]["release"]
    if profile != {"lto": True, "codegen-units": 1, "opt-level": 3}:
        raise ValueError("requires release fat LTO / CGU=1 / opt=3")
    maturin_options(tomllib.loads((root / "pyproject.toml").read_text()))
    return {
        "flags": flags,
        "release": profile,
        "workspace_features": workspace_features(root, target),
        "tools": toolchain,
        "deployment_target": os.environ.get("MACOSX_DEPLOYMENT_TARGET"),
    }


def validate_argv(trace, mode, target, feedback=None, config=None):
    commands = [json.loads(line) for line in Path(trace).read_text().splitlines()]
    for command in commands:
        reject_response_files(command)
    commands = [
        a for a in commands if "--crate-name" in a and "--print=file-names" not in a
    ]
    target_commands = [
        a for a in commands if "--target" in a and a[a.index("--target") + 1] == target
    ]
    if not any("volas_rs" in a for a in target_commands):
        raise ValueError("missing actual cdylib rustc argv")
    for a in commands:
        if (
            config
            and Path(a[0]).resolve() != Path(config["tools"]["rustc"]["path"]).resolve()
        ):
            raise ValueError("actual rustc executable mismatch")
        is_target = a in target_commands
        validate_flags(
            a,
            mode if is_target else "normal",
            feedback if is_target else None,
            trace_codegen(mode, is_target, target, config),
        )
        if is_target and config:
            # Cargo appends flags as a contiguous sequence, preserving order/duplicates.
            flags = config["flags"]
            if flags and not any(a[n : n + len(flags)] == flags for n in range(len(a))):
                raise ValueError("actual resolved flags mismatch")
            if not set(linker_flags(config)).issubset(codegen_flags(a)):
                raise ValueError("actual linker mismatch")
        if "volas_rs" in a and target.endswith("apple-darwin"):
            if not {"link-arg=dynamic_lookup", "link-arg=-undefined"} <= set(
                codegen_flags(a)
            ):
                raise ValueError("missing macOS extension link flags")

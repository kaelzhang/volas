"""The GitHub release workflow is the only publish path, and it builds what it pins.

`.github/workflows/release.yml` runs only on a pushed tag; it builds with the
repository's Rust toolchain and maturin pins, smoke-tests each wheel it built (never
one from the index), checks every artifact for build-machine paths, and is the only
place an upload happens: `make publish` / `make upload` refuse, and
`make cargo-publish` uploads only inside that workflow.
"""

import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tomllib

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
PIN = "${{ steps.toolchain.outputs.rust }}"


def steps(job):
    return WORKFLOW["jobs"][job]["steps"]


def runs(job):
    return "\n".join(step.get("run", "") for step in steps(job))


def test_every_workflow_action_is_pinned_to_a_commit():
    unpinned = []
    for path in sorted((ROOT / ".github/workflows").rglob("*")):
        if path.suffix not in {".yml", ".yaml"}:
            continue
        workflow = yaml.safe_load(path.read_text())
        for job_name, job in workflow["jobs"].items():
            for mapping in (job, *job.get("steps", [])):
                if "uses" in mapping:
                    action = mapping["uses"]
                    if not re.fullmatch(r"[^@\s]+@[0-9a-fA-F]{40}", action):
                        unpinned.append(f"{path.relative_to(ROOT)} / {job_name}: {action}")
    assert not unpinned, "Workflow uses must pin full commit SHAs:\n" + "\n".join(unpinned)


def test_the_workflow_runs_only_on_a_pushed_tag():
    # PyYAML reads the bare key `on` as the boolean True (YAML 1.1).
    triggers = WORKFLOW[True]
    assert triggers == {"push": {"tags": ["*"]}}


def test_every_rust_and_maturin_use_is_the_repository_pin():
    for job in ("build-wheels", "publish-crates"):
        names = [step.get("uses", "") for step in steps(job)]
        assert not any(name.startswith("dtolnay/rust-toolchain@stable") for name in names), job
        rust = [step for step in steps(job) if step.get("uses", "").startswith("dtolnay/rust-toolchain")]
        assert rust and all(step["with"]["toolchain"] == PIN for step in rust), job
        assert 'python scripts/check_toolchain.py --versions >> "$GITHUB_OUTPUT"' in runs(job), job
    builds = [step for step in steps("build-wheels") if step.get("uses", "").startswith("PyO3/maturin-action")]
    assert len(builds) == 2
    for step in builds:
        assert step["with"]["maturin-version"] == "v${{ steps.toolchain.outputs.maturin }}"
        assert step["with"]["rust-toolchain"] == PIN
    sdist = runs("build-sdist")
    assert '"maturin==${{ steps.toolchain.outputs.maturin }}"' in sdist
    assert "pip install --upgrade pip maturin\n" not in sdist


def test_release_metadata_comment_matches_the_maturin_pin():
    build = tomllib.loads((ROOT / "pyproject.toml").read_text())["build-system"]
    maturin, = build["requires"]
    assert f"# maturin {maturin.split('==')[1]} emits PEP 639 metadata" in runs("publish")


def test_the_crates_job_has_the_python_its_make_target_runs():
    names = [step.get("uses", "") for step in steps("publish-crates")]
    python = next(i for i, name in enumerate(names) if name.startswith("actions/setup-python"))
    publish = next(i for i, step in enumerate(steps("publish-crates")) if "make cargo-publish" in step.get("run", ""))
    assert python < publish
    assert steps("publish-crates")[publish]["run"] == "make cargo-publish"


def test_the_smoke_test_installs_this_jobs_wheel_and_never_the_index():
    smoke = next(step for step in steps("build-wheels") if step.get("name") == "Smoke-test the wheel")["run"]
    install = next(line for line in smoke.splitlines() if "pip install" in line and "volas" in line)
    assert "--no-index" in install and "--find-links dist" in install
    assert '"$PY" scripts/release_smoke.py' in smoke


def test_every_wheel_checks_typing_files_before_the_upload_step(tmp_path):
    import zipfile

    steps_ = steps("build-wheels")
    upload = next(i for i, step in enumerate(steps_) if step.get("uses", "").startswith("actions/upload-artifact"))
    checks = [
        (step, line)
        for step in steps_[:upload]
        for line in step.get("run", "").splitlines()
        if line.startswith("python scripts/release_artifacts.py check-wheel-typing ")
    ]
    assert len(checks) == 1, "the build-wheels job does not check the typing inventory"
    step, command = checks[0]
    assert "if" not in step
    assert shlex.split(command) == ["python", "scripts/release_artifacts.py", "check-wheel-typing", "dist/*.whl"]
    wheel = tmp_path / "volas-1-py3-none-any.whl"
    files = ("volas_rs/__init__.pyi", "volas/_timestamp.pyi", "volas/py.typed")
    for missing in (*files, None):
        with zipfile.ZipFile(wheel, "w") as archive:
            for name in files:
                if name != missing:
                    archive.writestr(name, "")
        result = subprocess.run(
            [sys.executable, *shlex.split(command)[1:-1], str(wheel)],
            cwd=ROOT, capture_output=True, text=True,
        )
        if missing is None:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode == 1 and missing in result.stderr, result.stderr


def test_ci_lint_enforces_handwritten_file_line_limits():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    lint = workflow["jobs"]["lint"]
    assert any(step.get("run") == "python scripts/check_line_count.py" and "if" not in step
               for step in lint["steps"])


def test_every_artifact_is_checked_for_build_machine_paths_before_it_ships():
    wheels = runs("build-wheels")
    finalize = wheels.index("scripts/release_artifacts.py finalize-wheel")
    check = wheels.index("scripts/release_artifacts.py check")
    assert finalize < check
    upload = [i for i, step in enumerate(steps("build-wheels")) if step.get("uses", "").startswith("actions/upload-artifact")]
    checked = next(i for i, step in enumerate(steps("build-wheels")) if "release_artifacts.py check" in step.get("run", ""))
    assert upload and checked < upload[0]
    assert "scripts/release_artifacts.py check" in runs("build-sdist")
    env = [step["run"] for step in steps("build-wheels") if "release_artifacts.py rustflags" in step.get("run", "")]
    assert len(env) == 2 and all('>> "$GITHUB_ENV"' in run for run in env)


@pytest.mark.parametrize("failed_step", ["add", "commit", "tag", "push", None],
                         ids=["add", "commit", "tag", "push", "success"])
def test_bump_reports_success_only_after_every_git_step_succeeds(tmp_path, failed_step):
    home = tmp_path / "home"
    home.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record = tmp_path / "git.jsonl"
    git = bin_dir / "git"
    git.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"with Path({str(record)!r}).open('a') as log:\n"
        "    print(json.dumps(sys.argv[1:]), file=log)\n"
        f"sys.exit(23 if sys.argv[1] == {failed_step!r} else (sys.argv[1] == 'rev-parse'))\n"
    )
    git.chmod(0o755)
    python3 = bin_dir / "python3"
    python3.write_text("#!/bin/sh\necho \"ModuleNotFoundError: No module named 'tomllib'\" >&2\nexit 1\n")
    python3.chmod(0o755)
    cargo = bin_dir / "cargo"
    cargo.write_text('#!/bin/sh\n[ "$*" = "update --workspace --quiet" ]\n')
    cargo.chmod(0o755)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for script in ("bump_version.py", "build_config.py"):
        shutil.copyfile(ROOT / "scripts" / script, scripts / script)
    (tmp_path / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/volas-core"]\n\n'
        '[workspace.package]\nversion = "3.0.4"\n\n'
        '[workspace.dependencies]\n'
        'volas-core = { path = "crates/volas-core", version = "3.0.4" }\n'
    )

    # Use the real recipe in an isolated shell without the Make target or a real
    # Git on PATH. Refuse to execute even the first line if Git resolves elsewhere.
    recipe = (ROOT / "Makefile").read_text().split("\nbump:\n", 1)[1].split("\n\n", 1)[0]
    recipe = re.sub(r"^\t@?", "", recipe, flags=re.MULTILINE)
    recipe = recipe.replace("$(TYPE)", "major").replace("$(PYTHON)", shlex.quote(sys.executable))
    recipe = recipe.replace("$$", "$")
    result = subprocess.run(
        ["/bin/sh", "-c", 'test "$(command -v git)" = "$EXPECTED_GIT" || exit 99\n' + recipe],
        cwd=tmp_path,
        env={"HOME": str(home), "PATH": str(bin_dir), "EXPECTED_GIT": str(git)},
        capture_output=True, text=True,
    )
    output = result.stdout + result.stderr
    assert "tomllib" not in output, output
    assert record.is_file(), output
    calls = [json.loads(line) for line in record.read_text().splitlines()]
    expected = [
        ["status", "--porcelain"],
        ["rev-parse", "-q", "--verify", "refs/tags/4.0.0"],
        ["add", "Cargo.toml", "Cargo.lock"],
        ["commit", "-m", "chore(release): 4.0.0", "--", "Cargo.toml", "Cargo.lock"],
        ["tag", "4.0.0"],
        ["push", "origin", "HEAD", "refs/tags/4.0.0"],
    ]
    succeeded = failed_step is None
    if not succeeded:
        stop = next(i for i, call in enumerate(expected) if call[0] == failed_step)
        expected = expected[:stop + 1]
    assert (result.returncode, calls, "Released 4.0.0 -- pushed commit + tag" in output) == (
        0 if succeeded else 23, expected, succeeded,
    ), output
    manifest = tomllib.loads((tmp_path / "Cargo.toml").read_text())["workspace"]
    assert manifest["package"]["version"] == "4.0.0"
    assert manifest["dependencies"]["volas-core"]["version"] == "4.0.0"


def test_bump_changes_only_workspace_path_dependency_versions():
    from scripts.bump_version import rewrite

    original = """[workspace]
members = ["crates/volas-core"]
[workspace.package]
version = "3.0.4"
[workspace.dependencies]
volas-core = { path = "crates/volas-core", version = "3.0.4" }
serde = { version = "1.0", features = ["derive"] }
volas-registry = { version = "2.0" }
volas-path = { path = "../volas-path", version = "2.1" }
"""
    assert rewrite(original, "4.0.0") == original.replace('"3.0.4"', '"4.0.0"')


def run_release_recipe(declaration, *args, env):
    # Feed the real recipe to a differently named test target. The caller
    # supplies an empty home and only recording substitutes for the uploaders.
    source = (ROOT / "Makefile").read_text()
    original = f"\n{declaration}:\n"
    assert source.count(original) == 1
    return subprocess.run(
        [shutil.which("make"), "-f", "-", "test-release-recipe", *args,
         "PYTHON=" + sys.executable, f"BUILD_DRIVER={ROOT / 'scripts/build_env.py'}",
         "BUILD_ARTIFACTS=unused", "BENCH_STAMP=unused"], cwd=ROOT, env=env,
        input=source.replace(original, "\ntest-release-recipe:\n"), capture_output=True, text=True,
    )


@pytest.mark.parametrize("target", ["publish", "upload"])
def test_local_pypi_uploads_are_refused(target, tmp_path):
    # Hermetic even where the target is not refusing: no index credentials (HOME is
    # empty) and a `twine` that records instead of uploading.
    record = tmp_path / "twine-ran"
    fake = f"import pathlib, sys\npathlib.Path({str(record)!r}).touch()\nsys.exit(1)\n"
    (tmp_path / "twine").mkdir()
    (tmp_path / "twine/__main__.py").write_text(fake)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uploader = bin_dir / "twine"
    uploader.write_text(f"#!{sys.executable}\n" + fake)
    uploader.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "PYTHONPATH": str(tmp_path), "BUILD_ARTIFACTS": str(tmp_path / "build"),
           "PATH": str(bin_dir), "CARGO_NET_OFFLINE": "true"}
    source = (ROOT / "Makefile").read_text()
    declaration = next(line[:-1] for line in source.splitlines()
                       if line.endswith(":") and target in line[:-1].split())
    result = run_release_recipe(declaration, env=env)
    assert result.returncode != 0
    assert "publishes only from .github/workflows/release.yml" in result.stderr
    assert "build_release.py" not in result.stdout + result.stderr
    assert not record.exists()


@pytest.fixture
def fake_cargo(tmp_path):
    """A `cargo` on PATH that records its arguments instead of publishing."""
    record = tmp_path / "cargo.log"
    cargo = tmp_path / "cargo"
    cargo.write_text(f"#!{sys.executable}\nimport sys\nopen({str(record)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n")
    cargo.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "HOME": str(home),
        "PATH": str(tmp_path),
        "CARGO_NET_OFFLINE": "true",
    }
    return env, record


RELEASE_REF = "kaelzhang/volas/.github/workflows/release.yml@refs/tags/4.0.0"


def test_crates_upload_only_inside_the_release_workflow(fake_cargo):
    env, record = fake_cargo
    refused = run_release_recipe("cargo-publish", env=env)
    assert refused.returncode != 0 and "publishes only from" in refused.stderr
    assert not record.exists()
    other = dict(env, GITHUB_WORKFLOW_REF="kaelzhang/volas/.github/workflows/ci.yml@refs/tags/4.0.0")
    assert run_release_recipe("cargo-publish", env=other).returncode != 0 and not record.exists()
    release = dict(env, GITHUB_WORKFLOW_REF=RELEASE_REF)
    assert run_release_recipe("cargo-publish", env=release).returncode == 0
    calls = record.read_text().splitlines()
    assert len(calls) == 8 and all(c.startswith("publish -p ") and c.endswith("--locked") for c in calls)
    assert calls[-1] == "publish -p volas --locked"


def test_dry_run_verifies_unpublished_workspace_dependencies_together(fake_cargo):
    env, record = fake_cargo
    result = run_release_recipe("cargo-publish", "DRY=1", env=env)
    assert result.returncode == 0, result.stderr
    assert record.read_text().splitlines() == ["publish --workspace --locked --dry-run"]


def test_crates_are_published_after_their_workspace_dependencies(fake_cargo):
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--offline", "--no-deps"],
        cwd=ROOT,
    ))
    members = {
        Path(pkg["manifest_path"]).parent: pkg for pkg in metadata["packages"]
        if pkg["id"] in metadata["workspace_members"]
    }
    publishable = {
        pkg["name"] for pkg in members.values()
        if pkg["publish"] is None or "crates-io" in pkg["publish"]
    }

    env, record = fake_cargo
    result = run_release_recipe("cargo-publish", env=dict(env, GITHUB_WORKFLOW_REF=RELEASE_REF))
    assert result.returncode == 0, result.stderr
    calls = [call.split() for call in record.read_text().splitlines()]
    order = [call[2] for call in calls]
    positions = {crate: index for index, crate in enumerate(order)}
    assert positions.keys() == publishable and len(positions) == len(order), order
    for pkg in members.values():
        name = pkg["name"]
        if name not in publishable:
            continue
        for dep in pkg["dependencies"]:
            # Cargo strips unversioned dev dependencies when packaging a crate.
            path = dep.get("path")
            if path is None or (dep["kind"] == "dev" and dep["req"] == "*"):
                continue
            workspace_dep = members.get(Path(path))
            if workspace_dep is not None:
                dependency = workspace_dep["name"]
                assert dependency in positions and positions[dependency] < positions[name], (
                    f"{dependency} must be published before {name}: {order}"
                )


def test_every_release_wheel_is_finalized_before_smoke_and_keeps_separate_audit_artifacts():
    wheel_steps = steps("build-wheels")
    finalize = [i for i, step in enumerate(wheel_steps) if "release_artifacts.py finalize-wheel" in step.get("run", "")]
    assert len(finalize) == 1, "release wheel builds bypass native-symbol finalization"
    toolchain = next(step for step in wheel_steps if step.get("name") == "Set up Rust")
    assert toolchain["with"]["components"] == "${{ steps.toolchain.outputs.components }}"
    smoke = next(i for i, step in enumerate(wheel_steps) if step.get("name") == "Smoke-test the wheel")
    assert finalize[0] < smoke and "if" not in wheel_steps[finalize[0]]
    uploads = [step["with"] for step in wheel_steps if step.get("uses", "").startswith("actions/upload-artifact")]
    assert [upload["path"] for upload in uploads] == ["dist/*.whl", "wheel-audit/"]
    assert uploads[1]["name"].startswith("wheel-audit-")
    download = next(step["with"] for step in steps("publish") if step.get("uses", "").startswith("actions/download-artifact"))
    assert download["pattern"] == "wheels-*"

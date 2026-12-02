"""The GitHub release workflow is the only publish path, and it builds what it pins.

`.github/workflows/release.yml` runs only on a pushed tag; it builds with the
repository's Rust toolchain and maturin pins, smoke-tests each wheel it built (never
one from the index), checks every artifact for build-machine paths, and is the only
place an upload happens: `make publish` / `make upload` refuse, and
`make cargo-publish` uploads only inside that workflow.
"""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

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
    assert "'__init__.pyi'" in smoke


def test_every_artifact_is_checked_for_build_machine_paths_before_it_ships():
    wheels = runs("build-wheels")
    normalize = wheels.index("scripts/release_artifacts.py normalize")
    check = wheels.index("scripts/release_artifacts.py check")
    assert normalize < check
    upload = [i for i, step in enumerate(steps("build-wheels")) if step.get("uses", "").startswith("actions/upload-artifact")]
    checked = next(i for i, step in enumerate(steps("build-wheels")) if "release_artifacts.py check" in step.get("run", ""))
    assert upload and checked < upload[0]
    assert "scripts/release_artifacts.py check" in runs("build-sdist")
    env = [step["run"] for step in steps("build-wheels") if "release_artifacts.py rustflags" in step.get("run", "")]
    assert len(env) == 2 and all('>> "$GITHUB_ENV"' in run for run in env)


def make(*args, env=None):
    return subprocess.run(
        ["make", *args, "PYTHON=" + sys.executable], cwd=ROOT, env=env,
        capture_output=True, text=True,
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
    env = dict(os.environ, HOME=str(home), PYTHONPATH=str(tmp_path), BUILD_ARTIFACTS=str(tmp_path / "build"),
               PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
    result = make(target, env=env)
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
        "PATH": str(tmp_path) + os.pathsep + os.defpath,
        "CARGO_NET_OFFLINE": "true",
    }
    return env, record


def test_crates_upload_only_inside_the_release_workflow(fake_cargo):
    env, record = fake_cargo
    refused = make("cargo-publish", env=env)
    assert refused.returncode != 0 and "publishes only from" in refused.stderr
    assert not record.exists()
    other = dict(env, GITHUB_WORKFLOW_REF="kaelzhang/volas/.github/workflows/ci.yml@refs/tags/4.0.0")
    assert make("cargo-publish", env=other).returncode != 0 and not record.exists()
    release = dict(env, GITHUB_WORKFLOW_REF="kaelzhang/volas/.github/workflows/release.yml@refs/tags/4.0.0")
    assert make("cargo-publish", env=release).returncode == 0
    calls = record.read_text().splitlines()
    assert len(calls) == 7 and all(c.startswith("publish -p ") and c.endswith("--locked") for c in calls)
    assert calls[-1] == "publish -p volas --locked"


def test_a_dry_run_uploads_nothing_and_runs_anywhere(fake_cargo):
    env, record = fake_cargo
    assert make("cargo-publish", "DRY=1", env=env).returncode == 0
    calls = record.read_text().splitlines()
    assert len(calls) == 7 and all(c.endswith("--locked --dry-run") for c in calls)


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
    result = make("cargo-publish", "DRY=1", env=env)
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

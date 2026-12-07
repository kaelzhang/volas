"""Check the release smoke coverage and the source archive's install path."""

import os
import re
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("VOLAS_BATCH01_SOURCE_ROOT", str(Path(__file__).resolve().parents[1])))
JOBS = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]


def test_only_cross_compiled_linux_aarch64_wheels_are_excluded_from_smoke():
    wheels = JOBS["build-wheels"]
    smoke, = (step for step in wheels["steps"] if '"$PY" scripts/release_smoke.py' in step.get("run", ""))
    condition = re.fullmatch(r"\$\{\{\s*matrix\.platform\.label\s*!=\s*'([^']+)'\s*\}\}", smoke["if"])
    assert condition, "wheel smoke must run for every matrix entry except one platform"
    platforms = wheels["strategy"]["matrix"]["platform"]
    excluded = {platform["label"] for platform in platforms if platform["label"] == condition[1]}
    assert excluded == {"linux-aarch64"}

    guide = (ROOT / "DEVELOPMENT.md").read_text()
    release = guide.split("### Releasing\n", 1)[1].split("\n### ", 1)[0]
    assert re.search(r"`linux-aarch64` wheels[^.]*cross-compiled[^.]*x86_64[^.]*cannot run them", release), (
        "the release guide must state which wheels skip smoke and why"
    )


def test_sdist_is_built_and_smoked_from_the_local_archive_before_upload():
    job = JOBS["build-sdist"]
    steps = job["steps"]
    assert job["needs"] == "verify-version"
    assert not any(step.get("uses", "").startswith("actions/download-artifact@") for step in steps)

    upload_index, = (i for i, step in enumerate(steps) if step.get("uses", "").startswith("actions/upload-artifact@"))
    assert steps[upload_index]["with"]["name"] == "sdist"
    assert steps[upload_index]["with"]["path"] == "dist/*.tar.gz"
    commands = [
        (line.strip(), step)
        for step in steps[:upload_index]
        for line in step.get("run", "").splitlines()
    ]
    expected = [
        'python -m pip install --upgrade pip "maturin==${{ steps.toolchain.outputs.maturin }}"',
        "maturin sdist --out dist",
        'python scripts/release_artifacts.py check --workspace "$GITHUB_WORKSPACE" dist/*.tar.gz',
        "mkdir sdist-wheel",
        "python -m pip wheel --no-cache-dir --no-build-isolation --no-deps --wheel-dir sdist-wheel dist/*.tar.gz",
        "python -m venv smoke-env",
        "smoke-env/bin/python -m pip install --no-index --find-links sdist-wheel volas",
        "smoke-env/bin/python -I scripts/release_smoke.py",
    ]
    position = -1
    for command in expected:
        matches = [i for i, (line, _) in enumerate(commands) if line == command]
        assert len(matches) == 1, f"expected one command before sdist upload: {command}"
        index, = matches
        assert position < index, f"sdist smoke command is out of order: {command}"
        step = commands[index][1]
        assert "if" not in step and not step.get("continue-on-error", False)
        position = index

    rust, = (step for step in steps if step.get("uses", "").startswith("dtolnay/rust-toolchain@"))
    wheel, = (step for line, step in commands if line.startswith("python -m pip wheel "))
    rust_pin = "${{ steps.toolchain.outputs.rust }}"
    assert rust["with"]["toolchain"] == wheel["env"]["RUSTUP_TOOLCHAIN"] == rust_pin
    assert steps.index(rust) < steps.index(wheel)

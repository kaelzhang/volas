"""The CI gate runs Miri and refuses loudly when the nightly toolchain is missing."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ci_target_depends_on_miri_and_fails_loudly_without_nightly():
    makefile = (ROOT / "Makefile").read_text()
    lines = makefile.splitlines()
    phony = {word for line in lines if line.startswith(".PHONY:") for word in line.split()[1:]}
    assert {"ci", "miri"} <= phony
    ci_line = next(line for line in lines if line.startswith("ci:"))
    assert "miri" in ci_line.split(":", 1)[1].split()
    miri_block = makefile.split("\nmiri:\n", 1)[1].split("\n\n", 1)[0]
    assert "requires the Rust nightly toolchain with the miri component" in miri_block
    assert "exit 1" in miri_block

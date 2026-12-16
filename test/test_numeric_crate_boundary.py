"""Public guidance on the numeric crate for range arithmetic."""

from pathlib import Path

import pytest

CRATES = Path(__file__).resolve().parents[1] / "crates"


@pytest.mark.parametrize(("path", "old_path"), [
    ("docs/indicator-inputs.md", "`volas-compute` range module"),
    ("test/test_tampered_state_admission.py", "volas_compute::range"),
])
def test_public_guidance_uses_the_numeric_crate_for_range_arithmetic(path, old_path):
    assert old_path not in (CRATES.parent / path).read_text()

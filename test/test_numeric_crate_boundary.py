"""Keep binary64 implementation and indicator policy at their owning layers."""

from pathlib import Path
import re

import pytest

CRATES = Path(__file__).resolve().parents[1] / "crates"
CALLERS = ("volas-core", "volas-compute", "volas-directive")
NUMERIC = CRATES / "volas-numeric" / "src"


def rust_sources(crate):
    return (CRATES / crate / "src").rglob("*.rs")


@pytest.mark.parametrize(
    "pattern",
    [
        pytest.param(r"\bstruct\s+Wide\w*", id="wide-types"),
        pytest.param(r"\bfn\s+(?:fast_)?(?:two_(?:sum|prod)|binade|unbiased_exponent)\s*\(", id="binary-helpers"),
        pytest.param(r"1023\s*(?:-\s*(?:960|380)|\+\s*480)\b", id="magnitude-thresholds"),
        pytest.param(r">>\s*52\)\s*&\s*0x7ff\b", id="binary64-exponent-field"),
    ],
)
def test_shared_binary64_details_live_in_the_numeric_crate(pattern):
    duplicates = [
        path.relative_to(CRATES).as_posix()
        for crate in CALLERS for path in rust_sources(crate)
        if re.search(pattern, path.read_text())
    ]
    assert sorted(duplicates) == []


@pytest.mark.parametrize(
    "policy",
    [
        pytest.param(r"\bTA_IS_ZERO\b", id="directional-zero-rule"),
        pytest.param(r"(?mi)^\s*///.*\b(?:CCI|TRIX|TSI|SMI|Mass Index|KCW|PPO|OBV|PVT|WAD|ASI)\b", id="indicator-docs"),
    ],
)
def test_numeric_api_keeps_indicator_policy_at_the_call_site(policy):
    leaks = [
        path.relative_to(NUMERIC).as_posix()
        for path in rust_sources("volas-numeric")
        if re.search(policy, path.read_text())
    ]
    assert sorted(leaks) == []


@pytest.mark.parametrize(("path", "old_path"), [
    ("docs/indicator-inputs.md", "`volas-compute` range module"),
    ("test/test_tampered_state_admission.py", "volas_compute::range"),
])
def test_public_guidance_uses_the_numeric_crate_for_range_arithmetic(path, old_path):
    assert old_path not in (CRATES.parent / path).read_text()

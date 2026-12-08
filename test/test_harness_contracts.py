"""Contracts for the directive matrices and the public test inventory."""

import re
import subprocess

import numpy as np

from test.test_public_source_wording import ROOT, TEXT_SUFFIXES


def _mavp_period_ranges(forms):
    ranges = set()
    for form in forms:
        directive, _, operands = form.partition("@")
        head, _, arguments = directive.partition(":")
        if head == "mavp" and operands == "close,periods":
            lower, upper, *selector = map(int, arguments.split(","))
            ranges.add((selector[0] if selector else 0, lower, upper))
    return ranges


def _assert_varying_periods(periods, ranges):
    for kind, lower, upper in ranges:
        clipped = np.clip(periods, lower, upper)
        np.testing.assert_array_equal(clipped, periods)
        assert np.unique(clipped).size > 1, (kind, lower, upper)


def test_mavp_varies_periods_in_missing_and_magnitude_matrices():
    from test import test_infinity_missing as infinity
    from test import test_magnitude_robustness as magnitude
    from test.test_missing_rows import BASE

    missing_forms = _mavp_period_ranges(infinity.DIRECTIVES)
    scale_forms = _mavp_period_ranges(magnitude.DIRECTIVES)
    extreme_forms = _mavp_period_ranges(magnitude.MAGNITUDE_FORMS)
    assert {kind for kind, _, _ in missing_forms} == set(range(9)), missing_forms
    assert {kind for kind, _, _ in scale_forms} == set(range(9)), scale_forms
    assert any(kind == 0 for kind, _, _ in extreme_forms), extreme_forms

    infinite, missing = infinity._data(7)
    periods = infinite["periods"]
    assert np.isposinf(periods).any() and np.isneginf(periods).any()
    finite = np.isfinite(periods)
    np.testing.assert_array_equal(np.where(finite, periods, np.nan), missing["periods"])
    _assert_varying_periods(periods[finite], missing_forms)

    for axis, control in (("price", "close"), ("volume", "volume")):
        scaled = magnitude._scaled(10, axis)
        np.testing.assert_array_equal(scaled[control], np.ldexp(BASE[control], 10))
        np.testing.assert_array_equal(scaled["periods"], BASE["periods"])
        _assert_varying_periods(scaled["periods"], scale_forms)

    for kind in ("weighted", "positive", "opposite"):
        normal, exponents = magnitude._extreme_bars(kind)
        scaled = magnitude._scale_bars(normal, exponents)
        np.testing.assert_array_equal(scaled["periods"], BASE["periods"])
        _assert_varying_periods(scaled["periods"], extreme_forms)


def test_public_test_names_and_markers_use_product_domains():
    manifest = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
         "test/", ":(glob)crates/*/tests/**"],
        cwd=ROOT,
    ).decode().split("\0")
    numbered_batch = re.compile(r"batch[ _-]*\d+", re.IGNORECASE)
    paths = [ROOT / name for name in sorted(set(manifest)) if name and (ROOT / name).is_file()]
    assert paths, "the repository has no discoverable test files"
    findings = []
    for path in paths:
        name = path.relative_to(ROOT).as_posix()
        if numbered_batch.search(name):
            findings.append(name)
        if path.suffix in TEXT_SUFFIXES | {".s"}:
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if numbered_batch.search(line):
                    findings.append(f"{name}:{number}: {line.strip()}")
    assert not findings, "Private tracking references in tests:\n" + "\n".join(findings)

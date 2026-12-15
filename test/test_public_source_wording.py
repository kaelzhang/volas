"""Public files describe the behavior directly, without private tracking references."""

from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_SOURCE_SUFFIXES = {".py", ".c", ".rs", ".sh", ".s"}
TEXT_SUFFIXES = FIXTURE_SOURCE_SUFFIXES | {".md", ".rst", ".pyi", ".toml", ".yaml", ".yml", ".txt", ".json", ".ipynb"}
NUMBERED_BATCH = re.compile(r"batch[ _-]*\d+", re.IGNORECASE)

INTERNAL_REFERENCE = re.compile(
    r"""
    (?<!\w)
    (?:
        (?:(?:[AIMR]|DC|EX|PD|RC|SA\d+|SP)-\d+|(?:R\d+-|FU-)?P\d+-\d+)  # numbered review findings
        | (?i:[A-E]-[CFIM]-?\d+ | F-[A-Z]+\d+[A-Z]*-\d+
              | P\d+[A-Z]*-L\d+-\d+ | L\d+-\d+-\d+)
        | F(?!32\b|64\b)\d+[a-z]? | I(?!32\b|64\b)\d+ | F(?:32|64)(?=:(?!:))
        | [CDGMOPQRV]\d+ | E[1-8] | T(?![03]\b)\d+ | T[03](?=\.[A-Za-z])                         # decisions, requirements and audit entries
        | (?<!["'])N[0-4](?!["']) | I-rep | V[ ]census | Layer[ ][12](?=[:( ])
        | (?:SPEC\s*§|§)\s*\d+(?:\.\d+)*[A-Z]?
        | (?i:contract)(?:\s*\#\s*|\s+line\s+)\d+ | (?<=\()\#\d+(?=\))
        | [Dd]ecision\s*(?:\(?\d+[A-Z]?\)?|[①-⑨])
        | (?:findings-ledger|review-\d+|(?:CG|NF)-[A-Z0-9]+|tasks/04/)
        | L\d+-[a-z][a-z0-9-]*                                                                   # internal lane ids (e.g. L4-core-facade)
    )
    (?!\w)
    | (?<![A-Za-z0-9])
      (?:
          r\d+(?:_|-(?=[a-z]{2,}))                                                               # round/rule-numbered test prefixes (r12_*, test_r40_*)
          | (?i:cor)\d+[_-]
          | (?i:ar)\d+(?:[_-][A-Za-z][A-Za-z0-9]*)+[_-]\d+(?![A-Za-z0-9])
          | (?i:overhaul)[_-]                                                                    # overhaul_* process-named test suites
          | (?i:cn)[_-]regressions(?![A-Za-z0-9])                                                # lane-abbreviated regression suite
          | (?i:round)[- _]?\d+[a-z]?(?![A-Za-z0-9])                                             # round 14j, Round-12, directive_round11_regression
          | (?i:test)[_-]review[_-]                                                              # test_review_*
          | (?i:ledger)[_-][a-z]\d+(?![A-Za-z0-9])                                               # ledger_b6 (allows test/harness/ledger.py)
          | (?i:ex)[_-]fixes(?![A-Za-z0-9])                                                      # test_ex_fixes
          | (?i:(?:test[_-])?audit[_-][a-z0-9_-]+\.(?:py|rs))(?!\w)
          | (?i:[a-z0-9_-]+[_-](?:defects|followups|residuals))\.(?:py|rs)(?!\w)
          | (?i:(?:[a-z0-9_-]*[_-])?(?<!linear[_-])regressions?(?:[_-][a-z0-9_-]+)?\.(?:py|rs))(?!\w)
          | (?i:test[_-](?:[a-z0-9_-]+[_-]defects|python[_-](?:io[_-][a-z0-9_-]+|frame[_-]and[_-]isin[_-]contracts)))(?![\w-])
          | (?i:(?:test[_-])?consolidation[_-]contracts)\.(?:py|rs)(?![A-Za-z0-9])               # test_consolidation_contracts.py
      )
    | \bmod[ \t]+(?:r\#)?(?:[A-Za-z0-9_]*_)?(?<!linear_)regress\w*\b
    | (?i:\bsystematic[ \t]+audit\b)
    | (?<!\bconst\s)\bfn\s+p\d+_                                                                 # Rust test fn p1_* (allows non-test p1 and const fn p2_req)
    """,
    re.VERBOSE,
)

# Unambiguous syntax for real public names, lint selectors and POSIX TZ rules.
PUBLIC_REFERENCE = re.compile(
    r"\b(?:TimeFrame\.|PivotLine::)[DMR]\d+\b"
    r"|\bD[13](?=:\s*ClassVar\[TimeFrame\]|\(\) -> PyTimeFrame)"
    r"|\bTimeFrame::Day[13] => \"D[13]\""
    r"|\bM\d+(?=\[[a-zA-Z]+\])|\bRFC\s+\d+\s+§\d+(?:\.\d+)*|\bV0\b|\bnoqa:\s*[EF]\d+\b"
    r"|\bM\d{1,2}\.\d(?:\.\d(?:/[-+]?\d+)?)?|(?<=[,\"])M\d+(?=[,\"])"
    r'|pytest\.skip\("per-value parse guard: nothing to parse in N2/N3"\)'
)

# These tokens are part of the checked vocabulary and formula definitions.
PUBLIC_TOKENS = {
    "crates/volas-compute/src/raw/indicators/group_b/levels.rs": {"R1", "R2", "R3"},
    "crates/volas-directive/src/spec/table.rs": {"R1", "R2", "R3"},
    "crates/volas-core/src/tz/posix.rs": {"E5"},
    "crates/volas-compute/src/raw/indicators/hilbert/engine.rs": {"I1", "Q1"},
    "crates/volas-python/src/timeframe.rs": {"D1", "D3", "M1"},
    "volas_rs.pyi": {"M1"},
    "pyproject.toml": {"E4", "E7"},
    "scripts/benchmark_report.py": {"C3", "M8"},
    "test/pgo_binding_libraries.py": {"V1", "V2"},
    "test/test_pgo_binding_identity.py": {"V1", "V2"},
    "test/oracle_reference.py": {"R1", "R2", "R3"},
    "test/harness/inventory.py": {"D1"},
    "test/test_public_api_manifest.py": {"D1", "D3", "M1"},
    "test/test_pickle_copy.py": {"D1", "D3", "M1"},
    "test/test_numpy_export_kinds.py": {"V2", "V8"},
    "test/test_numpy_export_matrix.py": {"V2", "V8", "V16"},
    "test/test_numpy_missing_conversion.py": {"V2"},
    "test/test_numpy_resolved_dtype.py": {"M8", "V2", "V8"},
    "test/test_numpy_import_layouts.py": {"V4"},
    "test/test_host_memory_and_payload_admission.py": {"V4"},
}


def _wording_findings(root: Path, paths: list[str]) -> tuple[int, list[str]]:
    findings = []
    scanned = 0
    for name in sorted(set(paths)):
        path = root / name
        if not path.is_file():
            continue
        captured = name.startswith("test/fixtures/") and path.suffix not in FIXTURE_SOURCE_SUFFIXES
        rule_source = name == "test/test_public_source_wording.py"
        if name == "THIRD-PARTY-LICENSES.txt":
            continue
        if NUMBERED_BATCH.search(name) or (
            not captured
            and (INTERNAL_REFERENCE.search(name) or INTERNAL_REFERENCE.search(name.replace("_", "-")))
        ):
            findings.append(name)
        if path.suffix not in TEXT_SUFFIXES and path.name != "Makefile":
            continue
        scanned += 1
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if NUMBERED_BATCH.search(line):
                findings.append(f"{name}:{number}: {line.strip()}")
                continue
            if captured or rule_source:
                continue
            wording = PUBLIC_REFERENCE.sub("", line)
            declaration = re.match(r"\s*(?:async\s+)?(?:def|fn)\s+(test_\w+)\(", wording)
            if declaration:
                wording += " " + declaration[1].replace("_", "-").upper()
            if any(match[0] not in PUBLIC_TOKENS.get(name, ()) for match in INTERNAL_REFERENCE.finditer(wording)):
                findings.append(f"{name}:{number}: {line.strip()}")
    return scanned, findings


def test_public_source_and_docs_have_no_private_tracking_references():
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    ).decode().split("\0")
    assert any(
        (name.startswith("test/") or re.match(r"crates/[^/]+/tests/", name)) and (ROOT / name).is_file()
        for name in paths
    ), "the repository has no discoverable test files"
    scanned, findings = _wording_findings(ROOT, paths)
    print(f"Scanned {scanned} public text files")
    assert scanned > 0
    assert not findings, f"{len(findings)} private references across {scanned} files:\n" + "\n".join(findings)


@pytest.mark.parametrize(
    "sample",
    [
        "crates/volas-core/tests/r12_core_regressions.rs",
        "test/test_r40_shadow.py",
        "crates/volas-core/tests/overhaul_core_storage.rs",
        "test/test_overhaul_py_api.py",
        "crates/volas-compute/tests/cn_regressions.rs",
        "crates/volas-directive/tests/directive_round11_regression.rs",
        "test/test_review_mavp_cost.py",
        "fn r12_33_bounded_append_rows() {",
        "fn p1_bounded_live_frame() {",
        "# --- round 14j: strict admission",
        "//! Round-12 regression tests (L4-core-facade)",
        "test/test_ledger_b6.py",
        "mod ledger_b6_tests {",
        "test/test_ex_fixes.py",
        "test/test_audit_astype.py",
        "test/audit_dims.py",
        "test/fixtures/audit_order.rs",
        "crates/volas-time/src/cumulate_regression_tests.rs",
        "crates/volas-core/tests/materialization_regression.rs",
        "mod tests_budget_regressions {",
        "mod tests_budget_regress;",
        "test/test_harness_defects.py",
        "test_harness_defects",
        "crates/volas-time/tests/fold_defects.rs",
        "test/test_python_io_correctness_edges.py",
        "test/test_python_frame_and_isin_contracts.py",
        '"""Systematic audit of column constructors."""',
        "test/test_long_harness_regressions.py",
        "crates/volas-core/tests/materialization_regressions.rs",
        "test/test_admission_followups.py",
        "test/test_release_residuals.py",
        "//! COR16-FIXTURE-630",
        "def test_cor16_example_probe():",
        "test/test_r42_example_probe.py",
        "test/test_consolidation_contracts.py",
    ],
)
def test_internal_reference_rejects_private_process_and_round_names(sample):
    assert INTERNAL_REFERENCE.search(sample) is not None, f"expected INTERNAL_REFERENCE to reject {sample!r}"


@pytest.mark.parametrize(
    "sample",
    [
        "v1",
        "let p1 = x + 1.0;",
        "const fn p2_req() -> Arg {",
        "stringify_roundtrip.rs",
        "test/test_directive_roundtrip.py",
        "test/test_swma_rounding.py",
        "test/test_round_exact.py",
        "test/harness/ledger.py",
        "linreg_residuals",
        "linear_regression",
        "mod linear_regression;",
        "test/test_linear_regression_contracts.py",
        "scripts/audit_harness.sh",
        "def test_audit_shell_initializes_owned_inputs(tmp_path, mode):",
        "test/test_astype_contracts.py",
        "test/test_domain_rule_contracts.py",
        "let ar1 = coefficient * prior;",
        "def test_ar1_process_reaches_equilibrium():",
        "test/test_ar1_forecast.py",
    ],
)
def test_internal_reference_allows_ordinary_domain_and_math_identifiers(sample):
    assert INTERNAL_REFERENCE.search(sample) is None, f"unexpected INTERNAL_REFERENCE match on {sample!r}"


def test_wording_scan_checks_test_and_fixture_sources(tmp_path):
    files = {
        "Makefile": "\tbash scripts/audit_harness.sh\n",
        "test/fixtures/audit_order.rs": "mod tests_budget_regressions;\n",
        "test/fixtures/disassembly.txt": "Systematic audit\n",
        "test/fixtures/host_cap.c": "/* Systematic audit */\n",
        "test/test_window_contracts.py": '"""Systematic audit of windows."""\n',
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    assert _wording_findings(tmp_path, list(files)) == (
        5,
        [
            "test/fixtures/audit_order.rs",
            "test/fixtures/audit_order.rs:1: mod tests_budget_regressions;",
            "test/fixtures/host_cap.c:1: /* Systematic audit */",
            'test/test_window_contracts.py:1: """Systematic audit of windows."""',
        ],
    )


@pytest.mark.parametrize(
    ("reference", "flagged"),
    [
        ("COR12-FIXTURE-730", True),
        ("COR17-FIXTURE-731", True),
        ("COR107-FIXTURE-732", True),
        ("AR17-FIXTURE-733", True),
        ("AR4-FIXTURE-734", True),
        ("AR107-FIXTURE-735", True),
        ("ar1", False),
        ("ar1_forecast", False),
    ],
)
def test_wording_scan_checks_complete_tracking_ids_in_paths_declarations_and_comments(
    tmp_path, reference, flagged
):
    identifier = reference.lower().replace("-", "_")
    rust = f"tests/test_{identifier}.rs"
    python = f"test/test_{identifier}.py"
    rust_lines = [f"fn test_{identifier}() {{}}", f"// {reference}"]
    python_lines = [f"def test_{identifier}():", f"    pass  # {reference}"]
    for name, lines in [(rust, rust_lines), (python, python_lines)]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    expected = []
    if flagged:
        for name, lines in [(python, python_lines), (rust, rust_lines)]:
            expected.append(name)
            expected.extend(f"{name}:{line}: {text.strip()}" for line, text in enumerate(lines, 1))
    assert _wording_findings(tmp_path, [rust, python]) == (2, expected)


@pytest.mark.parametrize(("name", "heading"), [("README.md", "License"), ("README.zh-CN.md", "许可证")])
def test_crate_readme_ends_with_its_license(name, heading):
    path = ROOT / "crates" / "volas" / name
    _, _, license_body = path.read_text(encoding="utf-8").partition(f"\n## {heading}\n")
    assert re.fullmatch(r"\[MIT\]\([^\n]+\)", license_body.strip()), f"{path}: trailing license section expected"

"""Public files describe the behavior directly, without private tracking references."""

from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".md", ".rst", ".rs", ".py", ".pyi", ".sh", ".toml", ".yaml", ".yml", ".txt", ".c", ".json", ".ipynb"}

INTERNAL_REFERENCE = re.compile(
    r"""
    (?<!\w)
    (?:
        (?:(?:[AIMR]|DC|EX|PD|RC|SA\d+|SP)-\d+|(?:R\d+-|FU-)?P\d+-\d+)  # numbered review findings
        | F(?!32\b|64\b)\d+[a-z]? | I(?!32\b|64\b)\d+ | F(?:32|64)(?=:(?!:))
        | [CDGMOPQRV]\d+ | E[1-8] | T(?![03]\b)\d+ | T[03](?=\.[A-Za-z])                         # decisions, requirements and audit entries
        | (?<!["'])N[0-4](?!["']) | I-rep | V[ ]census | Layer[ ][12](?=[:( ])
        | (?:SPEC\s*§|§)\s*\d+(?:\.\d+)*[A-Z]?
        | (?i:contract)(?:\s*\#\s*|\s+line\s+)\d+ | (?<=\()\#\d+(?=\))
        | [Dd]ecision\s*(?:\(?\d+[A-Z]?\)?|[①-⑨])
        | (?:findings-ledger|review-\d+|(?:CG|NF)-[A-Z0-9]+|tasks/04/)
    )
    (?!\w)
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
    "test/test_audit_manifest.py": {"D1", "D3", "M1"},
    "test/test_pickle_copy.py": {"D1", "D3", "M1"},
    "test/test_numpy_export_matrix.py": {"V2", "V8", "V16"},
    "test/test_numpy_missing_conversion.py": {"V2"},
    "test/test_numpy_resolved_dtype.py": {"M8", "V2", "V8"},
    "test/test_numpy_import_layouts.py": {"V4"},
    "test/test_admission_followups.py": {"V4"},
}


def test_public_source_and_docs_have_no_private_tracking_references():
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    ).decode().split("\0")
    findings = []
    scanned = 0
    for name in sorted(set(paths)):
        path = ROOT / name
        if path == Path(__file__).resolve() or name == "THIRD-PARTY-LICENSES.txt" or name.startswith("test/fixtures/"):
            continue  # the rule itself and captured/generated files
        if not path.is_file() or (path.suffix not in TEXT_SUFFIXES and path.name != "Makefile"):
            continue
        scanned += 1
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            wording = PUBLIC_REFERENCE.sub("", line)
            declaration = re.match(r"\s*(?:def|fn)\s+(test_\w+)\(", wording)
            if declaration:
                wording += " " + declaration[1].replace("_", " ").upper()
            for match in INTERNAL_REFERENCE.finditer(wording):
                if match[0] not in PUBLIC_TOKENS.get(name, ()):
                    findings.append(f"{name}:{number}: {line.strip()}")
    print(f"Scanned {scanned} public text files")
    assert scanned > 0
    assert not findings, f"{len(findings)} private references across {scanned} files:\n" + "\n".join(findings)


@pytest.mark.parametrize(("name", "heading"), [("README.md", "License"), ("README.zh-CN.md", "许可证")])
def test_crate_readme_ends_with_its_license(name, heading):
    path = ROOT / "crates" / "volas" / name
    _, _, license_body = path.read_text(encoding="utf-8").partition(f"\n## {heading}\n")
    assert re.fullmatch(r"\[MIT\]\([^\n]+\)", license_body.strip()), f"{path}: trailing license section expected"

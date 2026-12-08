"""Exercise the public vocabulary scan on an isolated file manifest."""

import pytest

from test import test_public_source_wording as wording


def test_wording_guard_checks_inline_tests_and_fixture_source(tmp_path, monkeypatch):
    numbered = "batch" + "42"
    finding = "-".join(("F", "B01D", "4"))
    declaration = "test_" + finding.lower().replace("-", "_")
    inline_name = f"crates/example/src/inline_{numbered}_tests.rs"
    numbered_capture = f"test/fixtures/pgo-asm/{numbered}.txt"
    captures = [
        f"test/fixtures/pgo-asm/{finding}.txt",
        "test/fixtures/pgo-imports/bindings.json",
        "test/fixtures/heap.tsv",
    ]
    fixtures = [f"test/fixtures/probe{suffix}" for suffix in (".py", ".c", ".rs", ".sh", ".s")]
    contents = {
        inline_name: f"fn {declaration}() {{}}\n// {numbered}\n",
        numbered_capture: f"{numbered}\n",
        "test/fixtures/public_names.py": "day = TimeFrame.D1\n",
        "docs/scan.md": "-".join(("R", "71")) + "\n",
        **{name: finding + "\n" for name in fixtures + captures},
    }
    for name, source in contents.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    def manifest(argv, *, cwd):
        assert argv[:3] == ["git", "ls-files", "-z"] and cwd == tmp_path
        return "\0".join([*contents, ""]).encode()

    monkeypatch.setattr(wording, "ROOT", tmp_path)
    monkeypatch.setattr(wording.subprocess, "check_output", manifest)
    with pytest.raises(AssertionError) as error:
        wording.test_public_source_and_docs_have_no_private_tracking_references()
    report = str(error.value)
    entries = {line.strip() for line in report.splitlines()}
    assert inline_name in entries
    assert f"{inline_name}:1:" in report and f"{inline_name}:2:" in report
    assert numbered_capture in entries and f"{numbered_capture}:1:" in report
    for name in fixtures:
        assert f"{name}:1:" in report
    for name in captures + ["test/fixtures/public_names.py"]:
        assert name not in report

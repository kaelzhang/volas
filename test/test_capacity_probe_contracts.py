"""Contracts for building, launching and measuring capped subprocesses."""

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from test import conftest
from test import test_csv_datetime_admission as csv_probe
from test import test_host_cap_fixture as cap_self_check
from test import test_numpy_flexible_targets as flexible_exports
from test.export_peak_measurement import child_prelude
from test.host_cap import RSS_LIMIT_BYTES, run_capped
from test.input_admission_fixtures import UNREADABLE


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux interposition")
def test_linux_interposer_builds_and_overrides_physical_pages(tmp_path_factory, monkeypatch):
    compiler = os.environ.get("CC") or "cc"
    monkeypatch.setenv("CC", f"{compiler} -std=c11")
    library = conftest.host_cap_library.__wrapped__(tmp_path_factory)

    code, stdout, stderr, peak, killed = run_capped("""
        print("PHYSICAL_PAGES", os.sysconf("SC_PHYS_PAGES"))
    """, library, pages=67)
    assert code == 0 and not killed, (code, stdout, stderr, peak)
    assert "PHYSICAL_PAGES 67" in stdout.splitlines(), stdout
    csv_probe.test_csv_fifo_refuses_a_field_before_retaining_it(library)

    # Some headers expose the dynamic loader extension even in strict mode.
    source = Path(__file__).with_name("fixtures") / "host_cap.c"
    directives = source.read_text(encoding="utf-8").split("#include", 1)[0]
    assert re.search(r"^#\s*define\s+_GNU_SOURCE\b", directives, re.MULTILINE)


@pytest.mark.parametrize(
    ("read_peak", "failure", "reason"),
    [
        (None, pytest.fail.Exception, "reset denied by kernel"),
        ("unreadable()", pytest.fail.Exception, "peak read denied by kernel"),
        ("None", pytest.fail.Exception, "invalid byte count None"),
        ("-1", pytest.fail.Exception, "invalid byte count -1"),
        ("cap // 2", AssertionError, "cap"),
        ("0", None, None),
        ("cap // 2 - 1", None, None),
    ],
    ids=["failed-reset", "failed-read", "null", "negative", "at-ceiling", "zero", "below-ceiling"],
)
def test_a_missing_interval_peak_fails_the_ceiling_check(
    host_cap_library, monkeypatch, read_peak, failure, reason,
):
    override = textwrap.dedent("""
        import test.export_peak_measurement as measurement

        def reset_denied():
            raise OSError("reset denied by kernel")

        def unreadable():
            raise OSError("peak read denied by kernel")
    """)
    if read_peak is None:
        override += "measurement.begin_interval = reset_denied\n"
    else:
        override += "measurement.begin_interval = lambda: 0\n"
        override += f"measurement.interval_peak_bytes = lambda baseline: {read_peak}\n"

    def run_with_peak_probe(body, library, *, env_overrides):
        return run_capped(child_prelude() + override + body, library, env_overrides=env_overrides)

    monkeypatch.setattr(flexible_exports, "run_capped", run_with_peak_probe)
    if failure is None:
        flexible_exports.test_flexible_targets_refuse_before_a_trial_conversion(host_cap_library)
    else:
        with pytest.raises(failure, match=reason):
            flexible_exports.test_flexible_targets_refuse_before_a_trial_conversion(host_cap_library)


def test_host_cap_self_check_has_one_fifo_target(tmp_path, monkeypatch):
    tests = tmp_path / "test"
    tests.mkdir()
    node = "test_csv_fifo_refuses_a_field_before_retaining_it"
    filename = "test_csv_datetime_admission.py"
    for name in (filename, "test_alternate_csv_probe.py"):
        (tests / name).write_text(f"\ndef {node}():\n    pass\n", encoding="utf-8")

    monkeypatch.setattr(cap_self_check, "__file__", str(tests / "test_host_cap_fixture.py"))
    monkeypatch.setenv("PYTEST_ADDOPTS", "--disable-warnings")
    calls = []

    def capture(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout="1 passed\n", stderr="")

    monkeypatch.setattr(cap_self_check.subprocess, "run", capture)
    cap_self_check.test_default_suite_builds_and_applies_the_cap()

    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv == [
        sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"test/{filename}::{node}",
    ]
    assert kwargs["cwd"] == tmp_path
    assert kwargs["env"] == dict(os.environ)
    assert kwargs["timeout"] == 60


def test_capped_child_can_load_helpers_outside_the_repository(host_cap_library, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    code, stdout, stderr, peak, killed = run_capped("""
        from test.export_peak_measurement import status_bytes

        assert status_bytes("VmRSS: 2 kB", "VmRSS") == 2048
        print("HELPER_PAGES", os.sysconf("SC_PHYS_PAGES"), cap // page_size)
    """, host_cap_library, pages=73)
    assert code == 0 and not killed, (code, stdout, stderr, peak)
    assert "HELPER_PAGES 73 73" in stdout.splitlines(), stdout
    assert 0 < peak < RSS_LIMIT_BYTES, peak


def test_unreadable_input_template_is_self_contained():
    scope = {}
    exec(UNREADABLE, scope)
    for name, dtype in (("Unreadable", "float64"), ("UnreadableFlags", "bool"), ("UnreadableText", "U1")):
        filler = scope[name](3)
        assert len(filler) == 3 and filler.ndim == 1 and filler.dtype == dtype
        for read in (lambda: iter(filler), filler.__array__, filler.tolist):
            with pytest.raises(scope["FillerRead"], match="a filler is never read"):
                read()


@pytest.mark.parametrize("architecture", ["arm64", "x86_64"])
def test_macos_interposer_matches_the_running_python_slice(architecture, tmp_path_factory, monkeypatch):
    monkeypatch.setattr(conftest, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(conftest, "platform", SimpleNamespace(machine=lambda: architecture), raising=False)
    monkeypatch.setenv("CC", "cc")
    commands = []

    def capture(argv, **kwargs):
        commands.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="")

    monkeypatch.setattr(conftest.subprocess, "run", capture)
    library = conftest.host_cap_library.__wrapped__(tmp_path_factory)
    assert library.suffix == ".dylib"
    command, = commands
    assert command.count("-arch") == 1, command
    assert command[command.index("-arch") + 1] == architecture
    assert "-dynamiclib" in command
    assert command[command.index("-o") + 1] == str(library)

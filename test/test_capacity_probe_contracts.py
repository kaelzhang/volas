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

    def run_with_peak_probe(body, library, **kwargs):
        return run_capped(child_prelude() + override + body, library, **kwargs)

    monkeypatch.setattr(flexible_exports, "run_capped", run_with_peak_probe)
    if failure is None:
        flexible_exports.test_flexible_targets_refuse_before_a_trial_conversion(host_cap_library)
    else:
        with pytest.raises(failure, match=reason):
            flexible_exports.test_flexible_targets_refuse_before_a_trial_conversion(host_cap_library)


@pytest.mark.skipif(sys.platform == "win32", reason="measures the macOS or Linux footprint")
@pytest.mark.parametrize("probe", ["export", "labelled-export", "precision", "row", "series", "series-export"])
def test_an_unavailable_interval_peak_fails_the_plan_check(probe, monkeypatch, request, tmp_path):
    import pyarrow as pa

    from test import test_export_allocation as allocation
    from test import test_export_peak_precision as precision
    from test import test_export_plans as plans
    from test import test_series_admission_plans as series

    reason = "allocator measurement API denied"
    fault = child_prelude() + textwrap.dedent(f"""
        from types import SimpleNamespace
        from test import export_peak_measurement as measurement

        def load_allocator(_):
            raise OSError({reason!r})

        measurement.ctypes = SimpleNamespace(CDLL=load_allocator)
    """)
    run = subprocess.run

    def run_without_measurement(argv, **kwargs):
        if argv[0] == sys.executable and argv[-2] == "-c":
            argv = [*argv[:-1], fault + argv[-1]]
        return run(argv, **kwargs)

    library = request.getfixturevalue("host_cap_library") if probe == "row" else None
    monkeypatch.setattr(subprocess, "run", run_without_measurement)
    path = str(tmp_path / "table.arrow")
    if probe in ("export", "labelled-export"):
        table = pa.table({"x": [1.0, 2.0], "k": [3, 4]})
        with pa.OSFile(path, "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)

    def table_file(*_):
        return path

    setup = "s = volas.DataFrame({'x': [1.0, 2.0]})['x']"
    try:
        with pytest.raises(pytest.fail.Exception, match=reason):
            if probe == "export":
                plans.test_an_export_holds_what_its_plan_lists(table_file, "Series", "to_list", "float", "none", False)
            elif probe == "labelled-export":
                plans.test_a_labelled_export_holds_what_its_plan_lists(table_file, "items", "int")
            elif probe == "precision":
                precision._plan_and_peak(setup, "s._export_plan('to_list')", "s.to_list()", warmup="run()")
            elif probe == "row":
                allocation.test_row_exports_are_catalogued_and_admitted(library)
            elif probe == "series":
                monkeypatch.setattr(series, "ROWS", 4)
                series._peak_bytes("float", "s * 2")
            else:
                series._export_plan_and_peak(setup, "to_list")
    except pytest.skip.Exception as error:
        pytest.fail(f"The missing interval peak skipped the plan check: {error}")


def test_host_cap_self_check_has_one_fifo_target(tmp_path, monkeypatch):
    tests = tmp_path / "test"
    tests.mkdir()
    node = "test_csv_fifo_refuses_a_field_before_retaining_it"
    filename = "test_csv_datetime_admission.py"
    for name in (filename, "test_alternate_csv_probe.py"):
        (tests / name).write_text(f"\ndef {node}():\n    pass\n", encoding="utf-8")

    monkeypatch.setattr(cap_self_check, "__file__", str(tests / "test_host_cap_fixture.py"))
    monkeypatch.setenv("PYTEST_ADDOPTS", f"-k 'not {node}'")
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
    expected_env = dict(os.environ)
    del expected_env["PYTEST_ADDOPTS"]
    assert kwargs["env"] == expected_env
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


@pytest.mark.skipif(sys.platform != "darwin", reason="exercises the macOS allocator")
def test_darwin_interval_refuses_a_child_launched_with_the_medium_zone():
    code = child_prelude() + textwrap.dedent("""
        try:
            begin_interval()
        except OSError as error:
            print(error)
    """)
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env={**os.environ, "MallocMediumZone": "1"}, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "interval peak measurement requires MallocMediumZone=0 at process startup"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="exercises Linux VmHWM")
def test_linux_interval_measures_resident_pages_without_malloc_trim():
    code = child_prelude() + textwrap.dedent("""
        import mmap, os
        from types import SimpleNamespace
        from test import export_peak_measurement as measurement

        # Simulate libc's symbol table on musl. The procfs reset and both
        # resident-set reads still run against the Linux kernel.
        measurement.ctypes = SimpleNamespace(CDLL=lambda _: object())
        baseline = begin_interval()
        with mmap.mmap(-1, 16 << 20) as output:
            for offset in range(0, len(output), os.sysconf("SC_PAGE_SIZE")):
                output[offset] = 1
            print(interval_peak_bytes(baseline))
    """)
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    peak = int(result.stdout)
    assert 8 << 20 <= peak <= 32 << 20, peak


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

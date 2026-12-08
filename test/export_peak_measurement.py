"""The peak memory an export holds, measured over an interval in an isolated child.

``begin_interval()`` resets the process's resettable peak and returns the
resident baseline; ``interval_peak_bytes(baseline)`` then returns how far the
peak rose above that baseline while the measured result stayed alive. Run both
in a fresh child process, after a warm-up of the measured operation, with the
input in anonymous memory the child owns (a memory-mapped Arrow file would
count its touched file pages on Linux), and keep the result alive until the
peak is read.

- macOS: the kernel's interval maximum of the physical footprint
  (``proc_reset_footprint_interval``), after handing the memory the C allocator
  keeps for blocks the setup freed back to the system, so the export cannot
  reuse it unseen.
- Linux: ``VmHWM`` from ``/proc/self/status`` after writing ``5`` to
  ``/proc/self/clear_refs``, which resets it to the current ``VmRSS``.

Where no resettable peak exists (another platform, a kernel without
``clear_refs`` or a reset that does not take), ``begin_interval`` raises
``OSError``: the platform configuration is unmeasured, never measured from a
lifetime maximum.
"""

from __future__ import annotations

import ctypes
import os
import sys

_FIELD_UNITS = {"kB": 1024}


class _Usage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(36)]


def status_bytes(status: str, field: str) -> int:
    """The bytes of ``field`` (``VmRSS``, ``VmHWM``) in a ``/proc/<pid>/status`` text."""
    for line in status.splitlines():
        name, _, value = line.partition(":")
        if name == field:
            amount, unit = value.split()
            if unit not in _FIELD_UNITS:
                raise OSError(f"{field} is reported in {unit!r}, not kB")
            return int(amount) * _FIELD_UNITS[unit]
    raise OSError(f"/proc status has no {field}")


def _status() -> str:
    with open("/proc/self/status", encoding="ascii") as status:
        return status.read()


def _darwin_usage() -> tuple[int, int]:
    """(current, interval maximum) physical footprint."""
    usage = _Usage()
    proc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if proc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)) != 0:
        raise OSError("proc_pid_rusage failed")
    return usage.f7, usage.f33  # ri_phys_footprint, ri_interval_max_phys_footprint


# How far VmHWM may stay above VmRSS right after a reset that took: the pages
# the interpreter releases between the reset and the status read.
RESET_SLACK_BYTES = 1 << 20


def reset_linux_peak(write_clear_refs=None, read_status=None) -> int:
    """Reset ``VmHWM`` to the current ``VmRSS`` and return the reset peak.

    A reset that does not take (``VmHWM`` left above the resident set it was
    reset to, past the slack of what the interpreter releases meanwhile)
    raises ``OSError``: an earlier, larger peak would otherwise hide the
    measured one.
    """
    write_clear_refs = write_clear_refs or _write_clear_refs
    read_status = read_status or _status
    write_clear_refs()
    status = read_status()
    current, peak = status_bytes(status, "VmRSS"), status_bytes(status, "VmHWM")
    # The reset sets VmHWM to the resident set at that moment; the two reads
    # are one status snapshot, so a VmHWM well above it is an earlier peak.
    if peak > current + RESET_SLACK_BYTES:
        raise OSError(f"clear_refs did not reset VmHWM ({peak - current} bytes above the resident {current})")
    return peak


def _write_clear_refs() -> None:
    with open("/proc/self/clear_refs", "w", encoding="ascii") as clear_refs:
        clear_refs.write("5")


def begin_interval() -> int:
    """Reset the process's peak and return the resident baseline in bytes."""
    libc = ctypes.CDLL(None)
    if sys.platform == "darwin":
        libc.malloc_zone_pressure_relief(None, ctypes.c_size_t(0))
        proc = ctypes.CDLL("/usr/lib/libproc.dylib")
        if proc.proc_reset_footprint_interval(os.getpid()) != 0:
            raise OSError("proc_reset_footprint_interval failed")
        return _darwin_usage()[0]
    if sys.platform.startswith("linux"):
        libc.malloc_trim(ctypes.c_size_t(0))
        return reset_linux_peak()
    raise OSError(f"no resettable process peak on {sys.platform}")


def interval_peak_bytes(baseline_bytes: int) -> int:
    """How far the peak rose above ``baseline_bytes`` since ``begin_interval``."""
    if sys.platform == "darwin":
        return _darwin_usage()[1] - baseline_bytes
    if sys.platform.startswith("linux"):
        return status_bytes(_status(), "VmHWM") - baseline_bytes
    raise OSError(f"no resettable process peak on {sys.platform}")


def child_prelude() -> str:
    """Statements that make this module importable in a child started with ``-c``."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return f"import sys; sys.path.insert(0, {root!r})\nfrom test.export_peak_measurement import begin_interval, interval_peak_bytes\n"

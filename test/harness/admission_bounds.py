"""Independent byte-model bounds and env-aware capped-child runner for export admission tests."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

import pytest

from test.export_peak_measurement import measuring_child_env
from test.test_string_materialization_admission import RSS_LIMIT_BYTES, _child_rss_bytes


def run_capped_with_env(
    body: str,
    library: Path,
    *,
    pages: int = 64,
    flags: tuple[str, ...] = (),
    extra_env: dict[str, str] | None = None,
    measure_peak: bool = False,
) -> tuple[int, str, str, int, bool]:
    """Run `body` in a child with host physical memory capped to `pages` pages,
    supporting interpreter `flags` (e.g. `-X dev`) and `extra_env` (e.g. `PYTHONMALLOC=debug`)."""
    if sys.platform == "darwin":
        preload = "DYLD_INSERT_LIBRARIES"
    elif sys.platform.startswith("linux"):
        preload = "LD_PRELOAD"
    else:
        pytest.skip("host cap interposition requires Linux or macOS")

    env = measuring_child_env() if measure_peak else os.environ.copy()
    if extra_env:
        env.update(extra_env)
    env["VOLAS_TEST_HOST_PAGES"] = str(pages)
    env[preload] = os.pathsep.join(filter(None, (str(library), env.get(preload))))

    root = str(Path(__file__).resolve().parents[2])
    script = f"import sys\nsys.path.insert(0, {root!r})\n" + textwrap.dedent("""
        import os
        import platform
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        expected_pages = int(os.environ["VOLAS_TEST_HOST_PAGES"])
        if pages != expected_pages:
            raise RuntimeError(
                f"host cap interposition failed on {platform.machine()}: "
                f"read {pages} physical pages, expected {expected_pages}"
            )
        cap = pages * page_size
        import volas
    """) + "\n" + textwrap.dedent(body) + "\n" + textwrap.dedent("""
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
        print(f"PEAK_RSS={peak}")
    """)
    with subprocess.Popen(
        [sys.executable, "-B", *flags, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    ) as proc:
        killed_for_rss = False
        peak = 0
        deadline = time.monotonic() + 30.0
        while proc.poll() is None:
            peak = max(peak, _child_rss_bytes(proc.pid))
            if peak >= RSS_LIMIT_BYTES:
                killed_for_rss = True
                proc.kill()
                break
            if time.monotonic() >= deadline:
                proc.kill()
                break
            time.sleep(0.01)
        stdout, stderr = proc.communicate(timeout=5)
        for line in stdout.splitlines():
            if line.startswith("PEAK_RSS="):
                peak = max(peak, int(line.removeprefix("PEAK_RSS=")))
        return proc.returncode, stdout, stderr, peak, killed_for_rss


def dict_table_bounds(entries: int) -> tuple[int, int]:
    """Lower and upper single-table byte bounds for CPython's dict keys table."""
    slots = 8
    while 2 * slots // 3 < entries:
        slots *= 2
    index = 1 if slots <= 1 << 7 else 2 if slots <= 1 << 15 else 4 if slots <= 1 << 31 else 8
    least = slots * index + 3 * 8 * (2 * slots // 3)
    return least, least + 64 + 4096


def alloc_upper(size: int, *, debug_hooks: bool = False) -> int:
    """Conservative upper bound on allocator block size for a single CPython object."""
    raw = size + (64 if debug_hooks else 0)
    if raw <= 512:
        return ((raw + 15) // 16) * 16 + 16
    if raw <= 4096:
        # System malloc coarse quanta (e.g. macOS 512B/1536B classes).
        return int(raw * 1.55) + 64
    return ((raw + 4095) // 4096) * 4096 + 4096


def ascii_str_object_bounds(length: int, *, debug_hooks: bool = False) -> tuple[int, int]:
    """Lower and upper per-object bytes for a distinct ASCII str of `length` chars."""
    base = 41 + length  # CPython compact ASCII PyASCIIObject + payload + NUL
    low = base + (32 if debug_hooks else 0)
    high = alloc_upper(base, debug_hooks=debug_hooks)
    return low, high


def text_export_bounds(
    rows: int, length: int, export: str, *, debug_hooks: bool = False,
) -> tuple[int, int]:
    """Independent (lower, upper) byte bounds for exporting `rows` ASCII strings of `length`."""
    obj_lo, obj_hi = ascii_str_object_bounds(length, debug_hooks=debug_hooks)
    # NumPy StringDType (default `to_numpy` on text) stores 16-byte descriptors + UTF-8 heap arena
    # rather than PyUnicode objects, so its lower bound can be raw string bytes + 16B/row.
    if export == "to_numpy":
        lo = rows * (length + 16)
        hi = int(rows * max(obj_hi + 16, length * 1.65 + 128) * 1.15)
        return int(lo * 0.90), hi
    if export in ("to_list", "to_numpy_object"):
        lo = rows * (8 + obj_lo)
        hi = int(rows * (8 + obj_hi) * 1.15)
        return int(lo * 0.90), hi
    if export == "items":
        # List pointer (8) + 2-tuple (56..80) + int key (28..48) + str object
        tup_lo = 56 + (32 if debug_hooks else 0)
        tup_hi = alloc_upper(56, debug_hooks=debug_hooks)
        key_lo = 28 + (32 if debug_hooks else 0)
        key_hi = alloc_upper(28, debug_hooks=debug_hooks)
        lo = rows * (8 + tup_lo + key_lo + obj_lo)
        hi = int(rows * (8 + tup_hi + key_hi + obj_hi) * 1.15)
        return int(lo * 0.90), hi
    if export == "to_dict":
        key_lo = 28 + (32 if debug_hooks else 0)
        key_hi = alloc_upper(28, debug_hooks=debug_hooks)
        t_lo, t_hi = dict_table_bounds(rows)
        lo = rows * (key_lo + obj_lo) + t_lo
        hi = int((rows * (key_hi + obj_hi) + 2 * t_hi) * 1.15)
        return int(lo * 0.90), hi
    raise ValueError(f"unknown export: {export}")


_ITEM_BYTES = {
    "float": 8, "float32": 4, "int": 8, "int32": 4, "bool": 1, "datetime": 8, "text": 40,
}
_DTYPE_BYTES = {
    "float": 4, "float32": 8, "int": 4, "int32": 8, "bool": 1, "datetime": 8, "text": 160, "mixed": 160,
}
_OBJECT_HI_PER_COL = {
    "float": 64, "float32": 64, "int": 64, "int32": 64, "bool": 28, "datetime": 104, "text": 144, "mixed": 280,
}


def export_matrix_bounds(
    owner: str, name: str, kind: str, missing: str, filled: bool, rows: int,
) -> tuple[int, int]:
    """Independent tight (lower, upper) byte bounds for a succeeding case in the 647-case export matrix."""
    if name == "index":
        if kind == "text":
            return int(rows * 12 * 0.80), int(rows * 140 * 1.25)
        return int(rows * 8 * 0.80), int(rows * 24 * 1.25)

    cols = 1 if (owner == "Series" or name.startswith("exec")) else (3 if kind == "mixed" else 2)

    if name in ("to_numpy", "exec"):
        if kind == "mixed":
            lo = (24 if missing == "all" else 110) * rows
            hi = (64 if missing == "all" else 280) * rows
            return int(lo * 0.80), int(hi * 1.25)
        if kind == "text":
            lo = cols * (8 if missing == "all" else 40) * rows
            hi = cols * (48 if missing == "all" else 160) * rows
            return int(lo * 0.80), int(hi * 1.25)
        b = _ITEM_BYTES[kind]
        return int(cols * b * rows * 0.80), int(cols * (b * 2 + 4) * rows * 1.30)

    if name in ("to_numpy_object", "exec_object", "to_list"):
        lo = cols * 8 * rows
        hi = (1 if kind == "mixed" else cols) * _OBJECT_HI_PER_COL[kind] * rows
        return int(lo * 0.80), int(hi * 1.25)

    if name in ("to_numpy_dtype", "exec_dtype"):
        if kind in ("text", "mixed"):
            if missing == "all":
                return 0, int(cols * 24 * rows + 4_000_000)
            lo = cols * 120 * rows
            hi = cols * 260 * rows
            return int(lo * 0.80), int(hi * 1.25)
        src = _ITEM_BYTES[kind]
        dst = _DTYPE_BYTES[kind]
        return int(cols * dst * rows * 0.80), int(cols * (src + dst + 4) * rows * 1.35)

    if name == "items":
        lo = rows * (8 + 56 + 24)
        hi = rows * (_OBJECT_HI_PER_COL[kind] + 140)
        return int(lo * 0.80), int(hi * 1.25)

    if name == "to_dict":
        t_lo, t_hi = dict_table_bounds(rows)
        lo = rows * 24 + t_lo
        hi = rows * (_OBJECT_HI_PER_COL[kind] + 48) + 2 * t_hi
        return int(lo * 0.80), int(hi * 1.25)

    if name == "to_masked_array":
        if kind in ("text", "mixed"):
            lo = cols * 9 * rows
            hi = (1 if kind == "mixed" else cols) * (_OBJECT_HI_PER_COL[kind] + 4) * rows
            return int(lo * 0.80), int(hi * 1.25)
        b = _ITEM_BYTES[kind]
        return int(cols * (b + 1) * rows * 0.80), int(cols * (b * 2 + 6) * rows * 1.35)

    if name == "to_pandas_arrow":
        if kind == "mixed":
            hi = 220 * rows
        elif kind == "text":
            hi = cols * 120 * rows
        else:
            hi = cols * (_ITEM_BYTES[kind] * 3 + 12) * rows
        return 0, int(hi * 1.30 + 4_000_000)

    if name in ("to_pandas", "to_pandas_numpy"):
        if kind == "mixed":
            lo = (20 if missing == "all" else 36) * rows
            hi = 260 * rows
            return int(lo * 0.80), int(hi * 1.25)
        if kind == "text":
            lo = cols * (8 if missing == "all" else 16) * rows
            hi = cols * (64 if missing == "all" else 150) * rows
            return int(lo * 0.80), int(hi * 1.25)
        if kind == "bool":
            return int(cols * rows * 0.80), int(cols * 24 * rows * 1.25)
        b = _ITEM_BYTES[kind]
        return int(cols * b * rows * 0.80), int(cols * (max(b, 8) * 2 + 8) * rows * 1.35)

    raise ValueError(f"unhandled export: {owner}.{name}")


def labelled_export_bounds(name: str, labels: str, rows: int) -> tuple[int, int]:
    """Independent tight (lower, upper) byte bounds for Series.items / Series.to_dict on a non-range index."""
    label_lo = {"int": 28, "text": 52, "datetime": 32}[labels]
    label_hi = {"int": 48, "text": 96, "datetime": 104}[labels]
    val_lo, val_hi = 24, 48
    if name == "items":
        lo = rows * (8 + 56 + val_lo + label_lo)
        hi = rows * (8 + 80 + val_hi + label_hi)
        return int(lo * 0.80), int(hi * 1.25)
    if name == "to_dict":
        t_lo, t_hi = dict_table_bounds(rows)
        lo = rows * (val_lo + label_lo) + t_lo
        hi = rows * (val_hi + label_hi) + 2 * t_hi
        return int(lo * 0.80), int(hi * 1.25)
    raise ValueError(f"unknown labelled export: {name}")

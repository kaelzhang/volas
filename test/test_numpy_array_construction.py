"""Checked NumPy array construction: a NULL from NumPy raises MemoryError, never
a Rust PanicException or process crash, and every construction site goes through
the single owner in ``crates/volas-python/src/numpy_array.rs``.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import tomllib

import pytest

ROOT = Path(__file__).resolve().parents[1]
BINDING_SRC = ROOT / "crates" / "volas-python" / "src"
OWNER = BINDING_SRC / "numpy_array.rs"

# Unchecked rust-numpy constructors whose NULL returns either panic across FFI
# (Bound::from_owned_ptr) or dereference NULL in PyArray_SetBaseObject.
FORBIDDEN_RUST_NUMPY = re.compile(
    r"\b(?:IntoPyArray|ToPyArray)\b"
    r"|\.(?:into_pyarray|to_pyarray)\s*\("
    r"|\bPyArray(?:[0-6]|Dyn)?(?:::<[^>]*>)?::"
    r"(?:zeros|new|from_vec|from_slice|from_iter|from_array|from_owned_array"
    r"|from_owned_object_array|borrow_from_array|from_vec2|from_vec3|arange)\b"
    r"|\bpyarray!\s*[\(\[\{]"
)

# Raw NumPy C-API array constructors and base attachment must stay inside the owner.
RAW_NUMPY_CTORS = re.compile(
    r"\b(?:PyArray_Zeros|PyArray_Empty|PyArray_NewFromDescr|PyArray_New"
    r"|PyArray_Arange|PyArray_ArangeObj|PyArray_SetBaseObject)\b"
)

REQUIRED_DISALLOWED_METHODS = {
    "numpy::convert::IntoPyArray::into_pyarray",
    "numpy::convert::ToPyArray::to_pyarray",
    "numpy::array::PyArray::zeros",
    "numpy::array::PyArray::new",
    "numpy::array::PyArray::from_vec",
    "numpy::array::PyArray::from_slice",
    "numpy::array::PyArray::from_iter",
    "numpy::array::PyArray::from_array",
    "numpy::array::PyArray::from_owned_array",
    "numpy::array::PyArray::from_owned_object_array",
    "numpy::array::PyArray::borrow_from_array",
    "numpy::array::PyArray::from_vec2",
    "numpy::array::PyArray::from_vec3",
    "numpy::array::PyArray::arange",
}


def _strip_rust_comments(text: str) -> str:
    """Drop line comments so prose naming forbidden APIs does not mask real code."""
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def test_all_numpy_array_construction_goes_through_single_owner():
    assert OWNER.is_file(), f"missing NumPy array construction owner: {OWNER}"
    rust_numpy_hits: list[str] = []
    raw_ctor_hits: list[str] = []
    for path in sorted((ROOT / "crates").rglob("*.rs")):
        code = _strip_rust_comments(path.read_text(encoding="utf-8"))
        rel = path.relative_to(ROOT)
        for lineno, line in enumerate(code.splitlines(), 1):
            if FORBIDDEN_RUST_NUMPY.search(line):
                rust_numpy_hits.append(f"{rel}:{lineno}: {line.strip()}")
            if path != OWNER and RAW_NUMPY_CTORS.search(line):
                raw_ctor_hits.append(f"{rel}:{lineno}: {line.strip()}")
    assert not rust_numpy_hits, "unchecked rust-numpy constructors found:\n" + "\n".join(rust_numpy_hits)
    assert not raw_ctor_hits, "raw NumPy C-API constructors outside owner:\n" + "\n".join(raw_ctor_hits)


def test_clippy_config_forbids_unchecked_rust_numpy_constructors():
    config = tomllib.loads((ROOT / "clippy.toml").read_text(encoding="utf-8"))
    disallowed = {entry["path"] for entry in config.get("disallowed-methods", [])}
    missing = sorted(REQUIRED_DISALLOWED_METHODS - disallowed)
    assert not missing, f"clippy.toml missing disallowed rust-numpy methods: {missing}"


@pytest.mark.parametrize(
    ("src_dtype", "expr"),
    [
        ("np.bool_", "df.to_numpy(dtype='float64')"),
        ("np.int32", "df.to_numpy(dtype='datetime64[ns]')"),
        ("np.bool_", "np.asarray(df, dtype='float64')"),
        ("np.int32", "np.asarray(df, dtype='datetime64[ns]')"),
    ],
)
def test_wide_export_allocation_failure_raises_memory_error_not_panic(src_dtype, expr):
    # A 100M-row column shared across 180,000 columns has shape
    # (100_000_000, 180_000): 144 TB fits isize::MAX so shape admission passes,
    # then NumPy's PyArray_Zeros rejects the allocation and returns NULL with
    # _ArrayMemoryError (a MemoryError subclass) without touching heap pages.
    script = f"""
import numpy as np
import volas

arr = np.zeros(100_000_000, dtype={src_dtype})
col = volas.DataFrame({{"c": arr}})["c"]
del arr
df = volas.DataFrame({{f"c{{i}}": col for i in range(180_000)}})
del col

try:
    {expr}
except MemoryError as exc:
    assert isinstance(exc, Exception)
    print(f"OK:{{type(exc).__name__}}")
except BaseException as exc:
    raise SystemExit(f"WRONG:{{type(exc).__module__}}.{{type(exc).__qualname__}}:{{exc}}")
else:
    raise SystemExit("NO_ERROR")
"""
    run = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, f"rc={run.returncode} stdout={run.stdout!r} stderr={run.stderr!r}"
    assert run.stdout.strip().startswith("OK:"), f"stdout={run.stdout!r} stderr={run.stderr!r}"

"""Checked NumPy array construction: a NULL from NumPy raises MemoryError, never
a Rust PanicException or process crash, and clippy forbids unchecked rust-numpy
array constructors across the workspace.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

ROOT = Path(__file__).resolve().parents[1]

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

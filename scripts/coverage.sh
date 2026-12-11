#!/usr/bin/env bash
#
# True-union Rust line coverage for volas (cargo test ∪ pytest).
#
# volas's Python layer is a thin re-export over the Rust extension, so
# `pytest --cov volas` only sees volas/__init__.py and reports a meaningless
# "100%". The meaningful coverage is the Rust crates — and they are exercised
# two complementary ways: directly by `cargo test`, and through the compiled
# `.so` by the Python suite. Each reaches lines the other does not (e.g. parser
# edge cases and `lookback.rs` are pytest-only; the indicator dispatch is
# cargo-only).
#
# We want their UNION: a line counts as covered if it ran in either suite.
# `llvm-cov` cannot compute that directly — the `cargo test` build and the
# maturin cdylib have different coverage-mapping hashes, so it counts each as a
# separate instantiation and reports their *average* (which penalises files one
# suite covers well and the other does not). So we export per-line LCOV from
# each suite independently and union them in `lcov_union.py`.
#
# Requires cargo-llvm-cov (`cargo install cargo-llvm-cov`) and llvm-tools-preview
# (`rustup component add llvm-tools-preview`). Pass VOLAS_PYTHON (the Makefile does)
# or rely on PATH; the env maturin needs is derived from it below.
#
# Usage: scripts/coverage.sh

set -euo pipefail
cd "$(dirname "$0")/.."

# Resolve the interpreter and set the env maturin needs to find it, so this runs
# from a bare shell — not only an activated one (mirrors the Makefile's
# MATURIN_DEVELOP_ENV). Pass VOLAS_PYTHON (the Makefile does) or rely on PATH.
PYTHON="${VOLAS_PYTHON:-${PYTHON:-python}}"
PY_PREFIX="$("$PYTHON" -c 'import sys; print(sys.prefix)')"
export VIRTUAL_ENV="$PY_PREFIX" CONDA_PREFIX="$PY_PREFIX"

# The instrumented build's maturin develop installs the dev dependency group:
# refuse a pip that cannot before any suite runs.
"$PYTHON" scripts/check_toolchain.py --pip

PROF_DIR="target/volas-cov"
rm -rf "$PROF_DIR"
mkdir -p "$PROF_DIR"

# Refuse an installed release from different sources before running any suites.
# Preserve the exact verified wheel across the instrumented build.
RELEASE_SNAPSHOT="$PWD/$PROF_DIR/release-build.json"
RELEASE_WHEEL="$("$PYTHON" scripts/build_install.py save "$RELEASE_SNAPSHOT")"

# Hostile-allocator guard: fill fresh allocations with a non-zero pattern so a
# kernel that leaves an output slot unwritten (the `set_len` contract behind
# `buf::build_f64`) surfaces as a wild value the parity suite rejects — never a
# lucky zero. macOS reads MallocPreScribble; glibc reads MALLOC_PERTURB_ (each
# ignores the other).
export MallocPreScribble=1 MALLOC_PERTURB_=170

# Run the binding's library unit tests, including the entry-point budgets.
# Link their executable to Python without changing the extension-module feature.
echo ">> volas-python library unit tests..."
"$PYTHON" scripts/test_python_budgets.py

# Locate the LLVM tools shipped with the active toolchain (llvm-tools-preview).
HOST="$("$PYTHON" scripts/build_env.py -- rustc -vV | sed -n 's/^host: //p')"
LLVM_BIN="$("$PYTHON" scripts/build_env.py -- rustc --print sysroot)/lib/rustlib/$HOST/bin"
PROFDATA="$LLVM_BIN/llvm-profdata"
COV="$LLVM_BIN/llvm-cov"
if [ ! -x "$PROFDATA" ] || [ ! -x "$COV" ]; then
    echo "error: llvm-tools not found in $LLVM_BIN" >&2
    echo "       run: rustup component add llvm-tools-preview" >&2
    exit 1
fi

# A release wheel is tested directly before the separate coverage build replaces it.
# Coverage is never proof of PGO behavior.
if [ -n "$RELEASE_WHEEL" ]; then
    echo ">> testing the installed release wheel before coverage: $RELEASE_WHEEL"
    "$PYTHON" -m pytest test/ --benchmark-skip -q --basetemp="$PWD/$PROF_DIR/release-pytest"
fi

restore() {
    if [ -n "$RELEASE_WHEEL" ]; then
        echo ">> restoring the exact release wheel..."
        "$PYTHON" scripts/build_install.py restore "$RELEASE_SNAPSHOT"
    else
        echo ">> restoring a normal release through the build owner..."
        "$PYTHON" scripts/build_release.py --mode normal --artifacts "$PWD/target/coverage-restore-$(date +%Y%m%d-%H%M%S)" --install
    fi
}
trap restore EXIT

# The exporter metadata owner has a Python-free native allocation test binary.
# Run it separately because the Cargo coverage run excludes the extension crate;
# its binding lines enter the union from the instrumented pytest run.
"$PYTHON" scripts/build_env.py --set MallocPreScribble=1 --set MALLOC_PERTURB_=170 -- cargo test -p volas-python --test dlpack_metadata --quiet

# --- 1. cargo test side ----------------------------------------------------
# cargo-llvm-cov runs the workspace unit/integration tests under instrumentation
# and emits LCOV in one self-contained step (its own target dir + profiles).
echo ">> cargo test coverage..."
"$PYTHON" scripts/build_env.py --rust-checks test_work --set MallocPreScribble=1 --set MALLOC_PERTURB_=170 -- cargo llvm-cov --workspace --exclude volas-python --quiet \
    --lcov --output-path "$PROF_DIR/cargo.lcov" \
    --ignore-filename-regex 'volas-python'

# --- 2. pytest / .so side --------------------------------------------------
# Instrument the optimized cdylib. Unoptimized native code and link metadata
# add resident pages to the Python process and can exhaust the RSS tests'
# budget with the same live kernel buffers. Export LCOV for the exact .so tested.
echo ">> building instrumented extension..."
"$PYTHON" scripts/build_env.py --set MallocPreScribble=1 --set MALLOC_PERTURB_=170 \
    --rust-checks coverage \
    --set LLVM_PROFILE_FILE="$PWD/$PROF_DIR/build-%m-%p.profraw" \
    -- "$PYTHON" -m maturin develop --release --quiet
# maturin may install volas_rs as a package shim (`from .volas_rs import *`), so
# the native object lives inside the package dir, not at `.origin`.
SO="$("$PYTHON" - <<'PY'
import importlib.util as u, os, glob
s = u.find_spec("volas_rs")
origin = (s.origin or "") if s else ""
if origin.endswith((".so", ".dylib", ".pyd")):
    print(origin)
elif origin:
    d = os.path.dirname(origin)
    hits = glob.glob(os.path.join(d, "**", "*.so"), recursive=True) \
        + glob.glob(os.path.join(d, "**", "*.dylib"), recursive=True)
    print(hits[0] if hits else "")
PY
)"
if [ -z "$SO" ] || [ ! -f "$SO" ]; then
    echo "error: could not locate the volas_rs extension (.so)" >&2
    exit 1
fi

echo ">> running Python suite against the instrumented extension..."
LLVM_PROFILE_FILE="$PWD/$PROF_DIR/pytest-%p-%m.profraw" \
    "$PYTHON" -m pytest test/ --benchmark-skip -q --basetemp="$PWD/$PROF_DIR/coverage-pytest"

"$PYTHON" scripts/build_env.py -- "$PROFDATA" merge -sparse "$PROF_DIR"/pytest-*.profraw -o "$PROF_DIR/pytest.profdata"
"$PYTHON" scripts/build_env.py -- "$COV" export --format=lcov --instr-profile="$PROF_DIR/pytest.profdata" "$SO" \
    --ignore-filename-regex '/\.cargo/|/rustc/|library/(core|std|alloc)' \
    > "$PROF_DIR/pytest.lcov"

# --- 3. union + report -----------------------------------------------------
echo ">> combined coverage (true union):"
"$PYTHON" scripts/lcov_union.py "$PROF_DIR/cargo.lcov" "$PROF_DIR/pytest.lcov" "$PROF_DIR/union.lcov"

# Optional HTML render (requires lcov's `genhtml`).
if [ "${1:-}" = "--html" ]; then
    if command -v genhtml >/dev/null 2>&1; then
        echo ">> rendering HTML to target/volas-cov/html/ ..."
        genhtml --quiet --output-directory "$PROF_DIR/html" "$PROF_DIR/union.lcov"
        echo "   open $PROF_DIR/html/index.html"
    else
        echo ">> genhtml not found (install lcov); merged LCOV at $PROF_DIR/union.lcov"
    fi
fi

files = volas test $(wildcard *.py)
test_files = *
# Prefer an explicit VOLAS_PYTHON (the conda-env interpreter) so `make test` /
# `make types` reproduce identically across shells; else the PATH python.
PYTHON ?= $(or $(VOLAS_PYTHON),python)
PIP ?= $(PYTHON) -m pip
PYTEST ?= $(PYTHON) -m pytest
MATURIN ?= $(PYTHON) -m maturin
BUILD_DRIVER := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))scripts/build_env.py
BUILD_ENV = $(PYTHON) "$(BUILD_DRIVER)" --
# Lazy (`=`, not `:=`): the interpreter is probed only when a maturin recipe actually
# expands MATURIN_DEVELOP_ENV — so targets that need no Python (asm-diff, lint) don't
# print `python: command not found` when neither `python` nor VOLAS_PYTHON is set.
PY_PREFIX = $(shell $(PYTHON) -c "import sys; print(sys.prefix)")
MATURIN_DEVELOP_ENV = VIRTUAL_ENV="$(PY_PREFIX)" CONDA_PREFIX="$(PY_PREFIX)"

.PHONY: release help install install-rust build build-pkg build-ext clean test test-quick count-indicators coverage coverage-html audit-harness audit-harness-release audit-harness-checked docs benchmark perf-ab asm-diff asm-diff-update hot-asm hot-asm-check hot-asm-update x86-fma-check anime-fonts anime lint types fix fmt check cargo-test miri cargo-publish upload publish bump dev ci

# Both local provisioning and CI read the repository pins through one reader.
RUST_TOOLCHAIN = $(shell $(PYTHON) scripts/check_toolchain.py --value rust)
LLVM_COMPONENTS = $(shell $(PYTHON) scripts/check_toolchain.py --value components)
MATURIN_VERSION = $(shell $(PYTHON) scripts/check_toolchain.py --value maturin)
PIP_MINIMUM = $(shell $(PYTHON) scripts/check_toolchain.py --value pip)
CARGO_LLVM_COV = $(shell $(PYTHON) scripts/check_toolchain.py --value cargo-llvm-cov)

install: install-rust
	@$(BUILD_ENV) $(PIP) install "maturin==$(MATURIN_VERSION)" "pip>=$(PIP_MINIMUM)"
	@$(BUILD_ENV) cargo install cargo-llvm-cov --version $(CARGO_LLVM_COV) --locked
	@$(BUILD_ENV) $(PIP) install --no-build-isolation -e . --group dev
	@$(PYTHON) scripts/check_toolchain.py --cargo-llvm-cov

# rustup selects rust-toolchain.toml automatically for every repo cargo/rustc.
install-rust:
	@which rustup > /dev/null || $(BUILD_ENV) curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | $(BUILD_ENV) sh -s -- -y --default-toolchain none
	@$(BUILD_ENV) rustup toolchain install $(RUST_TOOLCHAIN) --profile default --component $(LLVM_COMPONENTS)
	@$(PYTHON) scripts/check_toolchain.py --rust-only

# Build the Rust extension and install the package in-place (development)
BUILD_OPT ?= normal
ifndef BUILD_ARTIFACTS
BUILD_ARTIFACTS := $(CURDIR)/target/release-build-$(shell date +%Y%m%d-%H%M%S)
endif

build:
	@$(PYTHON) scripts/build_release.py --mode $(BUILD_OPT) --artifacts "$(BUILD_ARTIFACTS)" --install

release: build

build-pkg:
	@$(PYTHON) scripts/build_release.py --mode $(BUILD_OPT) --artifacts "$(BUILD_ARTIFACTS)" --sdist

# Build the Rust extension only (development mode)
build-ext:
	@$(PYTHON) "$(dir $(BUILD_DRIVER))check_toolchain.py" --pip
	@$(MATURIN_DEVELOP_ENV) $(BUILD_ENV) $(MATURIN) develop

# Clean build artifacts
clean:
	rm -rf dist build target/wheels
	rm -rf volas/*.so volas_rs*.so
	rm -rf *.egg-info
	rm -rf .eggs
	rm -rf .coverage .coverage.* htmlcov
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

# Run the full suite (cargo test + the Python suite) and finish by printing the
# combined Python+Rust line-coverage report. An alias for `coverage` so the
# default test run always ends with the coverage summary. Needs cargo-llvm-cov +
# llvm-tools-preview (installed by `make install`); for a fast inner loop without
# coverage instrumentation use `make test-quick`.
test: coverage

# Fast functional tests only — no coverage, no instrumented rebuild (the dev loop).
# Benchmarks are skipped here (see `make benchmark`); `--ignore` does not exclude an
# explicitly-globbed file, so use `--benchmark-skip`.
test-quick:
	@$(PYTHON) scripts/build_install.py check
	$(PYTEST) -s -v test/test_$(test_files).py --benchmark-skip

# Print the built-in indicator count (main commands + sub-command lines + candle
# patterns), derived from the Rust source; `--check` (run by the test suite)
# asserts README / INDICATORS.md cite it.
count-indicators:
	@$(PYTHON) scripts/count_indicators.py

# True-union Rust line coverage: `cargo test` ∪ the Python suite exercising the
# compiled extension (see scripts/coverage.sh for why llvm-cov cannot union the
# two builds itself, and why `pytest --cov` is meaningless for a Rust package). Runs
# both suites and prints the combined per-file + total report.
coverage:
	@VOLAS_PYTHON="$(PYTHON)" bash scripts/coverage.sh

# Differential test harness: random op sequences and whole-inventory schedules on
# plain / tf / windowed frames checked against an independent event-ledger oracle,
# open-defect reproductions, and the Rust resume-vs-full matrix — run against the
# release extension and against a `-C debug-assertions -C overflow-checks` build in
# its own target dir (the normal extension is restored afterwards). A short budget
# also runs inside `make test`; raise it here:
#
#   make audit-harness                                   # both modes, short budget
#   make audit-harness VOLAS_HARNESS_PROFILE=long        # the long budget
#   make audit-harness-checked VOLAS_HARNESS_SECONDS=600 # 10 CPU-min per property test
audit-harness: audit-harness-release audit-harness-checked

audit-harness-release:
	@VOLAS_PYTHON="$(PYTHON)" bash scripts/audit_harness.sh release

audit-harness-checked:
	@VOLAS_PYTHON="$(PYTHON)" bash scripts/audit_harness.sh checked

# Same, rendered to a browsable HTML report under target/volas-cov/html/.
coverage-html:
	@VOLAS_PYTHON="$(PYTHON)" bash scripts/coverage.sh --html

# Build the same strict Sphinx site that Read the Docs publishes. Install the
# pinned toolchain first with `$(PIP) install -r docs/requirements.txt`.
docs:
	@$(PYTHON) -m sphinx -W --keep-going -b html docs docs/_build/html

# Run the multi-library performance benchmark (pandas / stock-pandas / polars /
# TA-Lib / pandas-ta / volas), for both batch indicator computation and the
# incremental "append one bar" path. Depends on `build` so the volas extension is
# compiled in release mode, then installs the `dev` + `benchmark` dependency groups
# (pyproject.toml, so the list stays single-sourced; the volas extension itself is
# NOT reinstalled, preserving the release build). A comparison
# library that is absent is skipped by the harness.
#
#   make benchmark                    # full run, archived under .benchmarks/<stamp>/
#   make benchmark SECTION=windowed   # one report section only (console, not archived)
#   make benchmark INDICATOR=roc:10   # one coverage row only, not archived
#
# SECTION runs just one report section's tests for a fast iteration loop (the full
# run is ~850 tests); valid sections are the report's: windowed / append / api /
# calc / coverage. Like INDICATOR it prints the console table and does NOT archive.
#
# Every full run is persisted to .benchmarks/<date>-<time>-<short-commit>[-dirty]/ (the
# whole dir is gitignored), each holding benchmark.json + report.html + meta.txt,
# so a given Git commit's performance can be retrieved and compared later (e.g.
#   python scripts/perf_gate.py .benchmarks/<new>/benchmark.json \
#       --base .benchmarks/<old>/benchmark.json
# ). The latest run is also mirrored to .benchmarks/last.json + ./benchmark-report.html.
BENCH_OPTS := --benchmark-only --benchmark-group-by=func,param:indicator \
              --benchmark-columns=mean,median,ops,rounds --benchmark-sort=name
BENCH_STAMP := $(shell date +%Y-%m-%d-%H%M%S)-$(shell git rev-parse --short HEAD 2>/dev/null || echo nogit)$(shell git diff --quiet HEAD 2>/dev/null || echo -dirty)
BENCH_DIR := .benchmarks/$(BENCH_STAMP)
# `SECTION=` filters `make benchmark` / `make perf-ab` via `-k test_<section>`.
# The volas-only live, first-cache and window moment rows are gated without
# appearing in the comparison report.
BENCH_SECTIONS := windowed append api calc coverage tf_live first_cache window_covariance ewm_moment
ifdef SECTION
ifeq ($(filter $(SECTION),$(BENCH_SECTIONS)),)
$(error SECTION must be one of: $(BENCH_SECTIONS))
endif
endif
benchmark: build
	@echo "\033[1m>> Installing dev + benchmark comparison libraries... <<\033[0m"
	@$(BUILD_ENV) $(PIP) install -q "pip>=$(PIP_MINIMUM)"
	@$(BUILD_ENV) $(PIP) install -q --group dev --group benchmark
ifdef SECTION
	@echo "\033[1m>> Benchmarking the '$(SECTION)' section only (console, not archived) <<\033[0m"
	$(PYTEST) test/test_benchmark.py $(BENCH_OPTS) -k "test_$(SECTION)"
else ifdef INDICATOR
	@set -e; \
	ind_json=$$(mktemp "$${TMPDIR:-/tmp}/volas-ind-bench.XXXXXX"); \
	trap 'rm -f "$$ind_json"' EXIT; \
	$(PYTEST) test/test_benchmark.py $(BENCH_OPTS) --volas-benchmark-indicator="$(INDICATOR)" \
	    --benchmark-json="$$ind_json"; \
	echo; \
	$(PYTHON) scripts/bench_indicator_report.py "$$ind_json" "$(INDICATOR)"
else
	@mkdir -p $(BENCH_DIR)
	$(PYTEST) test/test_benchmark.py $(BENCH_OPTS) --benchmark-json=$(BENCH_DIR)/benchmark.json
	@$(PYTHON) scripts/benchmark_report.py $(BENCH_DIR)/benchmark.json $(BENCH_DIR)/report.html
	@$(PYTHON) scripts/bench_trim.py $(BENCH_DIR)/benchmark.json   # drop ~1GB of per-round data; keep stats
	@printf 'commit: %s\ndate:   %s\ndirty:  %s\nmethodology: %s\n' "$$(git rev-parse HEAD 2>/dev/null || echo none)" "$$(date -u +%FT%TZ)" "$$(git diff --quiet HEAD 2>/dev/null && echo no || echo yes)" "$$($(PYTHON) -c 'from test.test_benchmark import METHODOLOGY; print(METHODOLOGY)')" > $(BENCH_DIR)/meta.txt
	@$(PYTHON) scripts/bench_leader.py $(BENCH_DIR)/benchmark.json # compare vs the all-time leader; crown if better
	@cp $(BENCH_DIR)/benchmark.json .benchmarks/last.json
	@cp $(BENCH_DIR)/report.html benchmark-report.html
	@echo "\033[1m>> Benchmark archived to $(BENCH_DIR)/ <<\033[0m"
endif

# Standardized local A/B performance comparison: build BASE from a git archive
# and HEAD (current tree, including uncommitted changes) into separate sites.
# Identical fresh pytest processes alternate AB/BA for six paired rounds.
# Reports use the median of per-round HEAD/base ratios, with relative MAD noise;
# base times are round medians, head times are base times multiplied by paired
# ratios. The 5us floor, geomean <= 1.10 and per-item <= 1.60 are unchanged.
# Auto-calibrated items get 0.05s/process; the 500-round pedantic budget is
# spread across pairs (84 per process for six pairs, same for BASE and HEAD).
# Repeated cost-check rounds are divided across pairs, rounding up.
# First-cache keeps 20 rounds per process to stabilize million-row medians under load.
# The full gate measures every volas section and release cost bounds.
# Sub-5us rows contribute one summed bucket per section, with the same limits.
# Nothing is archived unless PERF_AB_JSON_DIR is explicitly supplied.
#
#   make perf-ab BASE=HEAD~1                       # full suite
#   make perf-ab BASE=HEAD~1 INDICATOR=bop         # one indicator
#   make perf-ab BASE=HEAD~1 SECTION=windowed      # one report section
#   BASE_SITE=/isolated/site make perf-ab BASE=HEAD  # reuse a prebuilt BASE
#   PERF_AB_ROUNDS=10 make perf-ab BASE=HEAD       # even, >= 6 pairs
# PERF_AB_KSELECT overrides the default full-suite selector for focused probes.
BASE ?= HEAD~1
perf-ab:
	@BUILD_OPT=$(BUILD_OPT) VOLAS_PYTHON=$(PYTHON) bash scripts/perf_ab.sh "$(BASE)" "$(INDICATOR)" "$(SECTION)"

# Instruction-level regression gate: disassemble the hot-kernel probes and compare
# each instruction count to scripts/asm_baseline.txt (numeric kernels must stay
# unchanged in instruction count, the string kernel must not grow its per-element count). Arch-specific;
# reports unsupported on a host whose arch differs from the baseline's.
#
#   make asm-diff           # check against the committed baseline
#   make asm-diff-update     # refresh the baseline after a reviewed, justified change
asm-diff:
	@bash scripts/asm_diff.sh

asm-diff-update:
	@ASM_UPDATE=1 bash scripts/asm_diff.sh

# Hot-path assembly for the BROAD hot-path functions (per-bar fold, window kernels) that
# are too large to inline into an asm-diff wrapper probe. `hot-asm` DUMPS each function's
# disassembly + instruction count for review; `hot-asm-check` GATES the counts (a `max`
# gate: a hot path must not grow silently); `hot-asm-update` refreshes the baseline.
# Counted directly from `rustc --emit asm`. Complements the exact instruction count `asm-diff` kernels.
#
#   make hot-asm               # dump the inventory (FN=combine_at for one function)
#   make hot-asm-check          # gate the gated functions against scripts/hot_asm_baseline.txt
#   make hot-asm-update         # refresh the baseline after a reviewed change
hot-asm:
	@bash scripts/hot_path_asm.sh dump

hot-asm-check:
	@bash scripts/hot_path_asm.sh check

hot-asm-update:
	@bash scripts/hot_path_asm.sh update

x86-fma-check:
	@$(PYTHON) scripts/x86_fma_check.py

# Download/check the fonts used by the README / GitHub Pages animated GIFs.
anime-fonts:
	@$(BUILD_ENV) $(PIP) install -q pillow
	@$(PYTHON) docs/animated_gif/generate_gif.py --ensure-fonts --check-fonts --strict-fonts --no-render

# Generate the README / GitHub Pages animated explainer GIFs locally and open a
# preview when the host has a desktop opener. The GIF files are generated assets
# and are ignored by git; GitHub Pages regenerates them during its own build.
anime: anime-fonts
	@$(PYTHON) docs/animated_gif/generate_gif.py --strict-fonts
	@echo "\033[1m>> Generated docs/animated_gif/after-append-indicator-en.gif <<\033[0m"
	@echo "\033[1m>> Generated docs/animated_gif/after-append-indicator-zh-cn.gif <<\033[0m"
	@if command -v open >/dev/null 2>&1; then \
		open docs/animated_gif/after-append-indicator-en.gif docs/animated_gif/after-append-indicator-zh-cn.gif; \
	elif command -v xdg-open >/dev/null 2>&1; then \
		xdg-open docs/animated_gif/after-append-indicator-en.gif >/dev/null 2>&1 || true; \
		xdg-open docs/animated_gif/after-append-indicator-zh-cn.gif >/dev/null 2>&1 || true; \
	else \
		echo "Preview manually from docs/animated_gif/"; \
	fi

# Run linters
lint:
	@echo "\033[1m>> Checking handwritten file line counts... <<\033[0m"
	@$(PYTHON) scripts/check_line_count.py
	@echo "\033[1m>> Running ruff... <<\033[0m"
	@$(PYTHON) -m ruff check $(files)
	@echo "\033[1m>> Running mypy (package)... <<\033[0m"
	@$(PYTHON) -m mypy volas
	@echo "\033[1m>> Running cargo clippy (warnings are errors)... <<\033[0m"
	@$(PYTHON) "$(BUILD_DRIVER)" --rust-checks test_work -- cargo clippy --workspace --all-targets -- -D warnings
	@echo "\033[1m>> Checking that no PyO3 Vec extraction reserves a declared length... <<\033[0m"
	@$(BUILD_ENV) $(PYTHON) scripts/check_sequence_extraction.py

# Static type gates — deterministic oracles that prove the shipped typings are correct
# (no human review needed). Needs the extension built so the stub is installed.
#   stubtest      — the .pyi matches the runtime module (signatures, params, attrs)
#   mypy/pyright  — the @overload-driven dynamic surfaces resolve to the right types,
#                   and known-wrong usage is flagged (negative_types.py)
#   --verifytypes — the public API is 100% typed
PY_EXECUTABLE = $(shell $(PYTHON) -c "import sys; print(sys.executable)")
PY_EXECUTABLE_DIR = $(shell $(PYTHON) -c "import os, sys; print(os.path.dirname(sys.executable))")
types: build
	@echo "\033[1m>> stubtest (stub == runtime)... <<\033[0m"
	@$(PYTHON) -m mypy.stubtest volas_rs --allowlist stubtest_allowlist.txt
	@echo "\033[1m>> mypy --strict (assert_type + negative)... <<\033[0m"
	@$(PYTHON) -m mypy --strict test/typing/check_types.py test/typing/negative_types.py
	@echo "\033[1m>> pyright (assert_type + negative)... <<\033[0m"
	@$(PYTHON) -m pyright --pythonpath "$(PY_EXECUTABLE)" test/typing/check_types.py test/typing/negative_types.py
	@echo "\033[1m>> pyright --verifytypes (public-API completeness)... <<\033[0m"
	@PATH="$(PY_EXECUTABLE_DIR):$$PATH" $(PYTHON) -m pyright --pythonpath "$(PY_EXECUTABLE)" --verifytypes volas --ignoreexternal

# Auto-fix lint issues
fix:
	$(PYTHON) -m ruff check --fix $(files)
	cargo fmt

# Format Rust code
fmt:
	cargo fmt

# Check Rust code
check:
	$(BUILD_ENV) cargo check
	$(BUILD_ENV) cargo clippy

# Run the workspace tests and the standalone PyO3 metadata test.
cargo-test:
	$(PYTHON) "$(BUILD_DRIVER)" --rust-checks test_work -- cargo test --workspace --exclude volas-python
	$(BUILD_ENV) cargo test -p volas-python --test dlpack_metadata

# Run Miri over the core buffer and history proof tests (Stacked Borrows and Tree Borrows).
# Fails loudly if the nightly toolchain or miri component is not installed.
miri:
	@cargo +nightly miri --version >/dev/null 2>&1 || { \
		echo "error: 'make miri' requires the Rust nightly toolchain with the miri component (install via: rustup toolchain install nightly --component miri)" >&2; \
		exit 1; \
	}
	cargo +nightly miri test -p volas-core --lib buffer::
	cargo +nightly miri test -p volas-core --lib dataframe::history::proof
	MIRIFLAGS="-Zmiri-tree-borrows" cargo +nightly miri test -p volas-core --lib buffer::

# Releases have one publish path: pushing a version tag (`make bump`) runs
# .github/workflows/release.yml, which builds every wheel and the sdist and publishes
# them to PyPI and the crates to crates.io. Nothing uploads from anywhere else.
PUBLISH_REFUSAL = "volas publishes only from .github/workflows/release.yml, which a pushed version tag runs: use 'make bump TYPE={major|minor|patch}'."

# Publish the Rust crates to crates.io in dependency order — the release workflow's
# publish-crates job runs this, and only there does it upload. `volas-python` is the
# PyO3 cdylib (publish = false) and is skipped. The release workflow tests check
# this order against Cargo's workspace dependency graph. `cargo publish` builds
# and verifies each crate and waits for it to appear in the index.
# The dry run verifies unpublished dependencies together in one workspace build.
cargo-publish:
	@if [ -n "$(DRY)" ]; then \
		exec $(BUILD_ENV) cargo publish --workspace --locked --dry-run; \
	fi; \
	case "$$GITHUB_WORKFLOW_REF" in */.github/workflows/release.yml@refs/tags/*) ;; *) echo $(PUBLISH_REFUSAL) >&2; exit 1;; esac; \
	for c in volas-numeric volas-core volas-arrow volas-compute volas-time volas-directive volas-io volas; do \
		echo "\033[1m>> cargo publish $$c --locked <<\033[0m"; \
		$(BUILD_ENV) cargo publish -p $$c --locked || exit 1; \
	done

# PyPI uploads come only from the release workflow (its publish job).
upload publish:
	@echo $(PUBLISH_REFUSAL) >&2; exit 1

# Bump the workspace version, commit, tag (no `v` prefix), then push the commit and
# the tag to origin. The pushed tag triggers the GitHub release workflow, which
# verifies the tag matches the Cargo.toml version, then publishes the crates to
# crates.io and the wheels to PyPI — both via Trusted Publishing (OIDC, no stored
# tokens). Usage: make bump TYPE={major|minor|patch}
bump:
	@test -n "$(TYPE)" || { echo "TYPE is required: make bump TYPE={major|minor|patch}"; exit 1; }
	@test -z "$$(git status --porcelain)" || { echo "working tree is not clean -- commit or stash first"; exit 1; }
	@next=$$($(PYTHON) scripts/bump_version.py --next "$(TYPE)") || exit 1; \
	if git rev-parse -q --verify "refs/tags/$$next" >/dev/null 2>&1; then \
		echo "tag $$next already exists -- aborting"; exit 1; \
	fi; \
	echo "\033[1m>> Bumping version to $$next <<\033[0m"; \
	$(PYTHON) scripts/bump_version.py "$(TYPE)" >/dev/null || exit 1; \
	git add Cargo.toml Cargo.lock && \
	git commit -m "chore(release): $$next" -- Cargo.toml Cargo.lock && \
	git tag "$$next" && \
	git push origin HEAD "refs/tags/$$next" && \
	echo "\033[1m>> Released $$next -- pushed commit + tag <<\033[0m"

# Development workflow: build and fast test (no coverage) for a tight inner loop.
dev: build test-quick

# Full CI check: lint, full suite with combined coverage, and Miri UB checks.
ci: lint test miri

# Show the main verification commands and the release performance protocol.
help:
	@echo "make test       Full correctness suite and 100% Rust line coverage, including Python bindings"
	@echo "make x86-fma-check  Check runtime-dispatched x86-64 release assembly"
	@echo "make lint       Source size, ruff, mypy, clippy and sequence extraction checks"
	@echo "make docs       Strict Sphinx documentation build"
	@echo "make perf-ab BASE=<ref>   All volas sections + original release cost bounds"
	@echo "  Six balanced AB/BA pairs; geomean <=1.10, item <=1.60; sub-5us rows summed by section"
	@echo "  SECTION=<section> / INDICATOR=<directive> for focused measurements"
	@echo "  PERF_AB_JSON_DIR=<dir> retains raw pairs, cost checks and logs (including failures)"

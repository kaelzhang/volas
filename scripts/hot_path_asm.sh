#!/usr/bin/env bash
# Hot-path assembly: the DISCOVERY-and-GATE half of volas's perf pipeline, for the
# BROAD hot-path functions (the per-bar fold, the window kernels) that are too large
# to inline into an `asm-diff` wrapper probe. It regenerates each core crate's release
# asm (`rustc --emit asm`) and counts each hot-path function's OWN symbol directly.
#
# Three modes (1st arg, default `dump`):
#   dump    — extract each function's disassembly (label -> next `.cfi_endproc`) to
#             target/hot-asm/<fn>.s and print an instruction-count table. Read these to
#             spot per-bar heap allocations (`bl _..._alloc`), un-elided bounds-check
#             panics (`b.hs ...; bl ...panic`), broken inlining, spills, or missed SIMD.
#   check   — compare each GATED function's count to scripts/hot_asm_baseline.txt and
#             FAIL if it grew (a `max` gate: a hot path must not get heavier silently).
#   update  — rewrite the baseline (after a reviewed, justified change).
#
# This is the broad-function GATE; `make asm-diff` stays the gate for exact instruction counts for the
# tiny ma/ema/string kernels. Counts are arch- and compiler-specific (the baseline
# records the arch and the gate reports unsupported on a different host).
#
#   make hot-asm                 # dump the whole inventory (FN=combine_at for one)
#   make hot-asm-check            # gate the GATED functions against the baseline
#   make hot-asm-update           # refresh the baseline
#
# INVENTORY (the single source of truth for "what is a hot path"): <crate>|<fn>|<gates>|<why>
#   gate = column-span -> outer per-column back-edge span, with a separate whole-symbol max.
#   gate = `loop32` -> whole SIMD scan loop instructions per 32 input rows.
#   gate = `max` -> instruction-count must not increase;  `-` -> dump only (e.g. the
#   indicator `dispatch` switch legitimately grows as commands are added).
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
"${VOLAS_PYTHON:-python3}" -c 'import sys; sys.path.insert(0,"scripts"); from build_release import check_environment; from build_config import check_cargo_config, build_environment; import os; from pathlib import Path; check_environment(build_environment()); check_cargo_config(Path.cwd())'
"${VOLAS_PYTHON:-python3}" scripts/check_toolchain.py --rust-only
if [ -n "${PGO_SITE:-}" ]; then
  "${VOLAS_PYTHON:-python3}" scripts/pgo_asm.py --site "$PGO_SITE" --output "${PGO_ASM_OUT:?set PGO_ASM_OUT for the separate final-library report}"
fi
ARCH="$(uname -m)"
MODE="${1:-dump}"
TARGET="${CARGO_TARGET_DIR:-$ROOT/target}"
OUT="$TARGET/hot-asm"
mkdir -p "$TARGET"
ASM_DIR="$(mktemp -d "$TARGET/hot-asm-build.XXXXXX")"
trap 'rm -rf "$ASM_DIR"' EXIT
BASELINE="scripts/hot_asm_baseline.txt"
FN_FILTER="${FN:-}"

INVENTORY="$(cat scripts/hot_asm_inventory.txt)"

# --- emit release asm once per distinct crate (bash-3.2 portable; no assoc arrays) ---
emit_asm() {
  local crates
  crates="$(printf '%s\n' "$INVENTORY" | awk -F'|' -v mode="$MODE" 'NF>=4 && (mode=="dump" || $3!="-"){print $1}' | sort -u)"
  for crate in $crates; do
    echo ">> emitting release asm for $crate ..." >&2
    "${VOLAS_PYTHON:-python3}" "$ROOT/scripts/build_env.py" -- cargo rustc --release -q --target-dir "$TARGET" -p "$crate" -- \
      --emit "asm=$ASM_DIR/$crate.s" -C "llvm-args=-x86-asm-syntax=intel"
  done
}
asm_of() { [ -s "$ASM_DIR/$1.s" ] && printf '%s\n' "$ASM_DIR/$1.s"; }

# Instruction count of the selected symbol in the crate's assembly; also writes its body to
# target/hot-asm/<fn>.s when $1 == keep.
count_fn() { # $1 keep|nokeep  $2 crate  $3 fn  $4 max|loop32|column-span|-
  local asm body target=""
  asm="$(asm_of "$2")"
  [ -n "$asm" ] || { echo "hot-asm: missing assembly for $2" >&2; return 2; }
  if [ "$3" = CheckpointFold::candidate ]; then
    # Generic validation can produce multiple bodies. Gate the exact
    # specialization actually called by the forming landing entry.
    target="$(asm_body "$asm" PreparedCheckpoint::land_checked | awk '
      $1 == "bl" && $2 ~ /14CheckpointFold9candidate17h[0-9a-f]+E$/ {print $2}
    ' | sort -u)"
    if [ -z "$target" ] || [[ "$target" == *$'\n'* ]]; then
      echo "hot-asm: missing or ambiguous candidate call from land_checked" >&2
      return 2
    fi
  fi
  body="$(asm_body "$asm" "$3" "$target")"
  [ -n "$body" ] || { echo "hot-asm: missing symbol $3" >&2; return 2; }
  if [ "$1" = keep ]; then mkdir -p "$OUT"; printf '%s\n' "$body" > "$OUT/$3.s"; fi
  if [ "${4:-max}" = loop32 ]; then
    printf '%s\n' "$body" | "${VOLAS_PYTHON:-python3}" scripts/asm_symbols.py --source-count \
      --comparisons "$([ "$3" = any_nonfinite_f32 ] && echo 8 || echo 16)"
  elif [ "${4:-max}" = column-span ]; then
    printf '%s\n' "$body" | "${VOLAS_PYTHON:-python3}" scripts/asm_symbols.py --source-count --column-loop "$3"
  else
    printf '%s\n' "$body" | "${VOLAS_PYTHON:-python3}" scripts/asm_symbols.py --source-count
  fi
}

asm_body() {
  awk -v pat="$2" -v exact="${3:-}" '
    # Decode complete legacy Rust path components, including a qualified owner.
    function is_target(symbol, n, component, previous, owner) {
      sub(/:$/, "", symbol)
      if (exact != "") return symbol == exact
      sub(/^_+ZN/, "", symbol)
      while (match(symbol, /^[0-9]+/)) {
        n = substr(symbol, 1, RLENGTH) + 0
        symbol = substr(symbol, RLENGTH + 1)
        component = substr(symbol, 1, n)
        symbol = substr(symbol, n + 1)
        if (symbol == "E" && component ~ /^h[0-9a-f]+$/)
          return pat == previous || pat == owner "::" previous
        owner = previous
        previous = component
      }
      return 0
    }
    !f && /^[A-Za-z_$].*:$/ && is_target($0) { f = 1 }
    f { print }
    f && /\.cfi_endproc/ { exit }
  ' "$1"
}

baseline_count() { sed -n "s/^$1 ${2:-max} \\([0-9]*\\).*/\\1/p" "$BASELINE" 2>/dev/null | head -1; }

# Each inventory entry can gate both the complete symbol and its column loop.
gated_metrics() {
  printf '%s\n' "$INVENTORY" | awk -F'|' 'NF>=4 && $3!="-" {
    n = split($3, gates, ",")
    for (i = 1; i <= n; i++) print $1 "|" $2 "|" gates[i]
  }'
}

# --- update: write the baseline (gated functions only) ---
if [ "$MODE" = update ]; then
  emit_asm
  historical=""
  if [ -f "$BASELINE" ]; then historical="$(sed -n '/^# Historical:/p' "$BASELINE")"; fi
  {
    echo "# Instruction-level baseline for the broad hot-path functions (arch: $ARCH)."
    echo "# <fn> max <count>: the function's release-asm instruction count must not"
    echo "# increase. Counted from rustc --emit asm. Refresh only after a reviewed change."
    printf '%s\n' "$historical"
    gated_metrics | while IFS='|' read -r crate fn gate; do
      n="$(count_fn nokeep "$crate" "$fn" "$gate")"
      echo "$fn $gate $n"
    done
  } > "$BASELINE"
  echo "hot-asm: baseline written ($ARCH)"
  exit 0
fi

# --- check: gate gated functions against the baseline ---
if [ "$MODE" = check ]; then
  [ -f "$BASELINE" ] || { echo "hot-asm: no baseline; run 'make hot-asm-update'"; exit 2; }
  base_arch="$(sed -n 's/.*arch: \([^)]*\)).*/\1/p' "$BASELINE" | head -1)"
  if [ -n "$base_arch" ] && [ "$base_arch" != "$ARCH" ]; then
    echo "hot-asm: baseline is for '$base_arch', host is '$ARCH' — unsupported (arch-specific)."
    exit 2
  fi
  emit_asm
  regressed=0
  invalid=0
  printf '%-37s %-11s %8s %8s %8s  %s\n' FUNCTION METRIC CURRENT BASELINE DELTA VERDICT
  while IFS='|' read -r crate fn gate; do
    if ! cur="$(count_fn nokeep "$crate" "$fn" "$gate")" || [ -z "$cur" ]; then
      invalid=1
      continue
    fi
    base="$(baseline_count "$fn" "$gate")"
    if [ -z "$base" ]; then
      echo "hot-asm: missing baseline $fn $gate" >&2
      invalid=1
      continue
    fi
    verdict=ok
    if [ "$cur" -gt "$base" ]; then
      verdict=REGRESSED
      regressed=1
    fi
    printf '%-37s %-11s %8s %8s %+8d  %s\n' "$fn" "$gate" "$cur" "$base" "$((cur - base))" "$verdict"
  done < <(gated_metrics)
  if [ "$invalid" -ne 0 ]; then
    echo "hot-asm: FAIL — one or more gated metrics could not be measured."
    exit 2
  fi
  if [ "$regressed" -ne 0 ]; then
    echo "hot-asm: FAIL — a hot-path function's instruction count grew. Review the change;"
    echo "         if intended and justified, refresh with 'make hot-asm-update'."
    exit 1
  fi
  echo "hot-asm: PASS — no gated hot-path function regressed."
  exit 0
fi

# --- dump (default): extract + tabulate, with baseline delta when available ---
emit_asm
rm -rf "$OUT"; mkdir -p "$OUT"
printf '%-37s %-15s %-11s %8s %9s  %s\n' FUNCTION CRATE METRIC INSTRS VS-BASE HOT-PATH
printf '%s\n' "$INVENTORY" | awk -F'|' 'NF>=4' | while IFS='|' read -r crate fn gates why; do
  [ -n "$FN_FILTER" ] && [[ "$fn" != *"$FN_FILTER"* ]] && continue
  IFS=',' read -r -a metrics <<< "$gates"
  for gate in "${metrics[@]}"; do
    n="$(count_fn keep "$crate" "$fn" "$gate")"
    delta="-"
    if [ "$gate" != - ]; then
      base="$(baseline_count "$fn" "$gate")"
      [ -n "$base" ] && delta="$(printf '%+d' "$((n - base))")"
    fi
    printf '%-37s %-15s %-11s %8s %9s  %s\n' "$fn" "$crate" "$gate" "$n" "$delta" "$why"
  done
done
echo
echo "full disassembly under $OUT/  (arch: $ARCH, release profile)"

"""Assembly fixtures for the distinction between a dispatch and its fallback."""

import runpy

import pytest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUSED = "_ZN5probe6kernel5fused17h0000000000000000E"
DISPATCH = "_ZN5probe6kernel17h0000000000000000E"
BASELINE = "_ZN5probe8baseline17h0000000000000000E"
UNWRAPPED = "_ZN5probe5fused17h0000000000000000E"
COUNTER = "_ZN13volas_numeric3isa8BASELINE17h0000000000000000E"


@pytest.mark.parametrize("extra", ["", "outside_fallback", "exported", "hardware", "baseline_name", "fused_name"])
def test_fma_gate_only_exempts_the_dispatch_fallback(tmp_path, monkeypatch, extra):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    check = runpy.run_path(str(ROOT / "scripts/x86_fma_check.py"))["check"]
    path = tmp_path / "fixture.s"
    hardware = "vfmadd132sd %xmm0, %xmm1, %xmm2"
    outside = extra == "outside_fallback"
    asm = [
        f"_{FUSED}:", f"\t{hardware}", "\t.cfi_endproc",
        f"_{DISPATCH}:", f"\tmovq _{COUNTER}(%rip), %rax", f"\tcallq _{FUSED}",
        "\tcallq _fma",
    ]
    ir = [
        'target triple = "x86_64-apple-macosx10.12.0"',
        f"define void @{FUSED}() #0 {{",
        "start:", "  ret void", "}",
        f"define void @{DISPATCH}() #0 {{",
        "start:",
        *["  call double @llvm.fma.f64()" for _ in range(outside)],
        f"  %state = load atomic i64, ptr @{COUNTER} monotonic, align 8",
        "  %enabled = icmp eq i64 %state, 0",
        "  br i1 %enabled, label %hardware, label %software",
        "hardware:", f"  call void @{FUSED}()", "  ret void",
        "software:", "  call double @llvm.fma.f64()", "  ret void", "}",
    ]
    if outside:
        asm += ["\tcallq _fma"]
    asm += ["\t.cfi_endproc"]
    if extra in {"exported", "hardware", "baseline_name", "fused_name"}:
        name = {"baseline_name": BASELINE, "fused_name": UNWRAPPED}.get(extra, "exported_kernel")
        operation = hardware if extra in {"hardware", "fused_name"} else "callq _fma"
        asm += [f"_{name}:", f"\t{operation}", "\t.cfi_endproc"]
        ir += [f"define void @{name}() #0 {{", "start:", "  ret void", "}"]
    path.write_text("\n".join(asm) + "\n")
    path.with_suffix(".ll").write_text("\n".join(ir) + "\n")
    assert check([path]) == bool(extra)

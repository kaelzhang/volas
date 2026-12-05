"""Final linked reports locate reviewed source carriers for inlined inventory."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pgo_asm  # noqa: E402
from build_config import sha, source_hash  # noqa: E402

FOLD_CONTAINER = (
    "volas_rs::frame_tf::_$LT$impl$u20$volas_rs..frame..PyDataFrame$GT$::fold_bars"
)
EXECUTE_CONTAINER = "volas_directive::exec::execute_node"


def build_with_symbols(tmp_path, source):
    native = tmp_path / "unstripped-volas_rs.so"
    native.write_bytes(b"unstripped native image")
    return {"identity": {"source": source}, "native_debug": {
        "path": str(native), "sha256": sha(native),
    }}


@pytest.mark.parametrize("suffix", ["", "::h0123456789abcdef"])
@pytest.mark.parametrize("prefix", ["", "_"])
@pytest.mark.parametrize("fold", [FOLD_CONTAINER, "volas_rs::frame_tf::<impl volas_rs::frame::PyDataFrame>::fold_bars"])
def test_final_report_covers_inlined_inventory_without_zero_counts(tmp_path, monkeypatch, suffix, prefix, fold):
    site = tmp_path / "site"
    site.mkdir()
    (site / "volas_rs.so").touch()
    source = source_hash(ROOT)
    build = build_with_symbols(tmp_path, source)
    monkeypatch.setattr(pgo_asm, "manifest", lambda _: build)
    monkeypatch.setattr(pgo_asm, "disassemble", lambda *a: f"""00001000 <{prefix}{fold}{suffix}>:
1000: bl 0x2000
1004: ret
00002000 <{prefix}{EXECUTE_CONTAINER}{suffix}>:
2000: ret
""")
    inventory = tmp_path / "hot_asm_inventory.txt"
    inventory.write_text("core|fold_forming_row|max|fold\ndirective|execute|-|eval\n")
    monkeypatch.setattr(pgo_asm, "__file__", str(tmp_path / "pgo_asm.py"))
    monkeypatch.setattr(sys, "argv", ["pgo_asm", "--site", str(site), "--output", str(tmp_path / "report"), "--source", str(ROOT)])
    pgo_asm.main()
    report = json.loads((tmp_path / "report/report.json").read_text())
    assert set(report["inline_sites"]) == {"fold_forming_row", "execute"}
    assert report["standalone_missing_symbols"] == ["fold_forming_row", "execute"]
    assert report["missing_symbols"] == []
    assert report["status"] == "review-required"
    assert all(f["non_nop"] > 0 for f in report["functions"].values())
    assert prefix + fold + suffix in report["functions"]
    assert all(e["isolated_instruction_count"] is None for e in report["inline_sites"].values())
    assert all("source" in evidence for evidence in report["inline_sites"].values())


def test_inline_source_mismatch_fails_before_reporting(tmp_path, monkeypatch):
    monkeypatch.setattr(pgo_asm, "manifest", lambda _: {"identity": {"source": "wrong"}})
    monkeypatch.setattr(sys, "argv", ["pgo_asm", "--site", str(tmp_path), "--output", str(tmp_path / "out"), "--source", str(ROOT)])
    with pytest.raises(ValueError, match="source.*mismatch"):
        pgo_asm.main()


def test_report_rejects_a_modified_unstripped_binary(tmp_path, monkeypatch):
    build = build_with_symbols(tmp_path, "")
    Path(build["native_debug"]["path"]).write_bytes(b"different linked image")
    monkeypatch.setattr(pgo_asm, "manifest", lambda _: build)
    monkeypatch.setattr(sys, "argv", ["pgo_asm", "--site", str(tmp_path), "--output", str(tmp_path / "out")])
    with pytest.raises(ValueError, match="unstripped native library hash mismatch"):
        pgo_asm.main()
    assert not (tmp_path / "out").exists()


def test_inline_mapping_rejects_unrelated_or_similarly_named_containers():
    evidence = pgo_asm.inline_carriers(ROOT, {
        "volas_core::dataframe::refold_forming_row": {},
        "other::exec::execute_node": {},
        "volas_rs::frame_tf::PyDataFrame::fold_bars_other": {},
    })
    assert evidence == {}


def test_unknown_missing_symbol_cannot_claim_complete_comparison(tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    (site / "volas_rs.so").touch()
    build = build_with_symbols(tmp_path, source_hash(ROOT))
    monkeypatch.setattr(pgo_asm, "manifest", lambda _: build)
    monkeypatch.setattr(pgo_asm, "disassemble", lambda *a: "00001000 <other::function>:\n1000: ret\n")
    (tmp_path / "hot_asm_inventory.txt").write_text("core|execute|-|eval\n")
    monkeypatch.setattr(pgo_asm, "__file__", str(tmp_path / "pgo_asm.py"))
    monkeypatch.setattr(sys, "argv", ["pgo_asm", "--site", str(site), "--output", str(tmp_path / "report"), "--source", str(ROOT)])
    with pytest.raises(ValueError, match="missing inventory symbols"):
        pgo_asm.main()
    report = json.loads((tmp_path / "report/report.json").read_text())
    assert report["missing_symbols"] == ["execute"]
    assert report["comparison_complete"] is False


def test_incomplete_base_report_cannot_claim_complete_comparison(tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    (site / "volas_rs.so").touch()
    build = build_with_symbols(tmp_path, source_hash(ROOT))
    monkeypatch.setattr(pgo_asm, "manifest", lambda _: build)
    monkeypatch.setattr(pgo_asm, "disassemble", lambda *a: f"""00001000 <{FOLD_CONTAINER}>:
1000: ret
00002000 <volas_directive::exec::execute_node>:
2000: ret
""")
    (tmp_path / "hot_asm_inventory.txt").write_text("core|fold_forming_row|max|fold\ndirective|execute|-|eval\n")
    monkeypatch.setattr(pgo_asm, "__file__", str(tmp_path / "pgo_asm.py"))
    base = tmp_path / "base"
    base.mkdir()
    missing = ["fold_forming_row", "execute"]
    (base / "report.json").write_text(json.dumps({
        "functions": {}, "missing_symbols": missing, "comparison_complete": False,
    }))
    monkeypatch.setattr(sys, "argv", ["pgo_asm", "--site", str(site), "--output", str(tmp_path / "report"), "--source", str(ROOT), "--base-report", str(base)])
    with pytest.raises(ValueError, match="base report missing inventory symbols"):
        pgo_asm.main()
    report = json.loads((tmp_path / "report/report.json").read_text())
    assert report["missing_symbols"] == []
    assert report["base_missing_symbols"] == missing
    assert report["comparison_complete"] is False


@pytest.fixture
def inline_report_entry(tmp_path, monkeypatch):
    """Run the real report entry with controlled linked text and real source."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "volas_rs.so").touch()
    build = build_with_symbols(tmp_path, source_hash(ROOT))
    monkeypatch.setattr(pgo_asm, "manifest", lambda _: build)
    monkeypatch.setattr(pgo_asm, "output", lambda cmd: (
        "host: aarch64-apple-darwin" if "-Vv" in cmd else "/toolchain"
    ))
    (tmp_path / "hot_asm_inventory.txt").write_text(
        "core|fold_forming_row|max|fold\ndirective|execute|-|eval\n"
    )
    monkeypatch.setattr(pgo_asm, "__file__", str(tmp_path / "pgo_asm.py"))
    report_path = tmp_path / "report/report.json"

    def run(fold=FOLD_CONTAINER, execute=EXECUTE_CONTAINER, base=None):
        monkeypatch.setattr(pgo_asm, "disassemble", lambda *a: (
            f"00001000 <{fold}>:\n1000: ret\n"
            f"00002000 <{execute}>:\n2000: ret\n"
        ))
        argv = ["pgo_asm", "--site", str(site), "--output", str(report_path.parent), "--source", str(ROOT)]
        if base is not None:
            base_path = tmp_path / "base"
            base_path.mkdir()
            (base_path / "report.json").write_text(json.dumps(base))
            argv += ["--base-report", str(base_path)]
        monkeypatch.setattr(sys, "argv", argv)
        pgo_asm.main()

    return run, report_path


@pytest.mark.parametrize("item,symbol", [
    ("execute", "other_volas_directive::exec::execute_node"),
    ("execute", "other::volas_directive::exec::execute_node"),
    ("execute", "volas_directive::wrong::execute_node"),
    ("execute", EXECUTE_CONTAINER + "_other"),
    ("execute", EXECUTE_CONTAINER + "::h0123456789abcdeg"),
    ("execute", EXECUTE_CONTAINER + "::h0123456789abcdef_extra"),
    ("fold_forming_row", "volas_rs::frame_tf::WrongType::fold_bars"),
    ("fold_forming_row", FOLD_CONTAINER.replace("PyDataFrame", "WrongType")),
    ("fold_forming_row", "volas_rs::frame_tf::<impl volas_rs::frame::WrongType>::fold_bars"),
    ("fold_forming_row", "other_" + FOLD_CONTAINER),
    ("fold_forming_row", FOLD_CONTAINER.replace("..frame..", "..wrong..")),
    ("fold_forming_row", FOLD_CONTAINER + "_other"),
])
def test_final_entry_rejects_unrelated_inline_container(inline_report_entry, item, symbol):
    run, report_path = inline_report_entry
    kwargs = {"execute" if item == "execute" else "fold": symbol}
    with pytest.raises(ValueError, match="missing inventory symbols"):
        run(**kwargs)
    report = json.loads(report_path.read_text())
    assert report["missing_symbols"] == [item]
    assert report["comparison_complete"] is False
    assert item not in report["inline_sites"]
    assert symbol not in report["functions"]


@pytest.mark.parametrize("missing", [
    {}, {"missing_symbols": None}, {"missing_symbols": ""},
    {"missing_symbols": {}}, {"missing_symbols": [None]},
    {"missing_symbols": ["execute", 1]},
], ids=["absent", "null", "string", "object", "null-element", "mixed-elements"])
def test_final_entry_rejects_invalid_base_missing_symbols(inline_report_entry, missing):
    run, report_path = inline_report_entry
    with pytest.raises(ValueError, match="base report.*missing_symbols.*list of strings"):
        run(base={"functions": {}, "comparison_complete": False, **missing})
    assert not report_path.exists()


def test_final_entry_accepts_explicit_empty_base_missing_symbols(inline_report_entry):
    run, report_path = inline_report_entry
    run(base={"functions": {}, "missing_symbols": [], "comparison_complete": True})
    report = json.loads(report_path.read_text())
    assert report["base_missing_symbols"] == []
    assert report["comparison_complete"] is True

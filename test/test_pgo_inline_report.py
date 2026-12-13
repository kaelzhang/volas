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
    "volas_rs::frame_tf::_$LT$impl$u20$volas_rs..frame..PyDataFrame$GT$::fold_append_in_budget"
)
EXECUTE_CONTAINER = "volas_directive::exec::execute_frame_in"
FORMING_CANDIDATE = "volas_time::fold_input::bound::CheckpointFold::candidate"
FORMING_LAND = "volas_time::fold_input::bound::PreparedCheckpoint::land_checked"
FORMING_FOLD = "volas_time::forming_bar::FormingBar::fold_bar_inner"
INVENTORY = (
    "volas-time|CheckpointFold::candidate|max,column-span|fold proposal\n"
    "volas-time|FormingBar::fold_bar_inner|max|fold bar\n"
    "volas-time|PreparedCheckpoint::land_checked|max|fold publication\n"
    "volas-directive|execute|-|eval\n"
)


def linked_text(
    *, candidate=FORMING_CANDIDATE, fold_bar=FORMING_FOLD, land=FORMING_LAND,
    execute=EXECUTE_CONTAINER, prefix="", suffix="", retired=None,
):
    text = f"""Sections:
Idx Name Size VMA Type
  0 .text 00004004 00001000 TEXT

Disassembly of section .text:
00001000 <{prefix}{candidate}{suffix}>:
1000: ret
00002000 <{prefix}{land}{suffix}>:
2000: bl 0x1000
2004: ret
00003000 <{prefix}{fold_bar}{suffix}>:
3000: ret
00004000 <{prefix}{execute}{suffix}>:
4000: ret
"""
    if retired is not None:
        text += f"00005000 <{prefix}{retired}{suffix}>:\n5000: ret\n"
    return text


def build_with_symbols(tmp_path, source):
    native = tmp_path / "unstripped-volas_rs.so"
    native.write_bytes(b"unstripped native image")
    return {"identity": {"source": source}, "native_debug": {
        "path": str(native), "sha256": sha(native),
    }}


@pytest.mark.parametrize("suffix", ["", "::h0123456789abcdef"])
@pytest.mark.parametrize("prefix", ["", "_"])
@pytest.mark.parametrize("fold", [FOLD_CONTAINER, "volas_rs::frame_tf::<impl volas_rs::frame::PyDataFrame>::fold_append_in_budget"])
def test_final_report_covers_inlined_inventory_without_zero_counts(tmp_path, monkeypatch, suffix, prefix, fold):
    site = tmp_path / "site"
    site.mkdir()
    (site / "volas_rs.so").touch()
    source = source_hash(ROOT)
    build = build_with_symbols(tmp_path, source)
    monkeypatch.setattr(pgo_asm, "manifest", lambda _: build)
    monkeypatch.setattr(pgo_asm, "disassemble", lambda *a: linked_text(prefix=prefix, suffix=suffix, retired=fold))
    inventory = tmp_path / "hot_asm_inventory.txt"
    inventory.write_text(INVENTORY)
    monkeypatch.setattr(pgo_asm, "__file__", str(tmp_path / "pgo_asm.py"))
    monkeypatch.setattr(sys, "argv", ["pgo_asm", "--site", str(site), "--output", str(tmp_path / "report"), "--source", str(ROOT)])
    pgo_asm.main()
    report = json.loads((tmp_path / "report/report.json").read_text())
    assert set(report["inline_sites"]) == {"execute"}
    assert report["standalone_missing_symbols"] == ["execute"]
    assert report["missing_symbols"] == []
    assert report["status"] == "review-required"
    assert all(f["non_nop"] > 0 for f in report["functions"].values())
    assert set(report["functions"]) == {
        prefix + symbol + suffix
        for symbol in (FORMING_CANDIDATE, FORMING_FOLD, FORMING_LAND, EXECUTE_CONTAINER)
    }
    assert prefix + fold + suffix not in report["functions"]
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
        "volas_time::forming_bar::FormingBar::fold_bar_other": {},
        "other::exec::execute_frame": {},
        "volas_rs::frame_tf::PyDataFrame::fold_append_in_budget_other": {},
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
    monkeypatch.setattr(pgo_asm, "disassemble", lambda *a: linked_text(retired=FOLD_CONTAINER))
    (tmp_path / "hot_asm_inventory.txt").write_text(INVENTORY)
    monkeypatch.setattr(pgo_asm, "__file__", str(tmp_path / "pgo_asm.py"))
    base = tmp_path / "base"
    base.mkdir()
    missing = ["CheckpointFold::candidate", "execute"]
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
    (tmp_path / "hot_asm_inventory.txt").write_text(INVENTORY)
    monkeypatch.setattr(pgo_asm, "__file__", str(tmp_path / "pgo_asm.py"))
    report_path = tmp_path / "report/report.json"

    def run(base=None, **symbols):
        monkeypatch.setattr(pgo_asm, "disassemble", lambda *a: linked_text(**symbols))
        argv = ["pgo_asm", "--site", str(site), "--output", str(report_path.parent), "--source", str(ROOT)]
        if base is not None:
            base_path = tmp_path / "base"
            base_path.mkdir()
            (base_path / "report.json").write_text(json.dumps(base))
            argv += ["--base-report", str(base_path)]
        monkeypatch.setattr(sys, "argv", argv)
        pgo_asm.main()

    return run, report_path


@pytest.mark.parametrize("symbol", [
    "other_volas_directive::exec::execute_frame",
    "other::volas_directive::exec::execute_frame",
    "volas_directive::wrong::execute_frame",
    EXECUTE_CONTAINER + "_other",
    EXECUTE_CONTAINER + "::h0123456789abcdeg",
    EXECUTE_CONTAINER + "::h0123456789abcdef_extra",
])
def test_final_entry_rejects_unrelated_inline_container(inline_report_entry, symbol):
    run, report_path = inline_report_entry
    with pytest.raises(ValueError, match="missing inventory symbols"):
        run(execute=symbol)
    report = json.loads(report_path.read_text())
    assert report["missing_symbols"] == ["execute"]
    assert report["comparison_complete"] is False
    assert "execute" not in report["inline_sites"]
    assert symbol not in report["functions"]


@pytest.mark.parametrize("entry,symbol,retired,missing", [
    ("candidate", FORMING_CANDIDATE.replace("CheckpointFold", "WrongType"),
     "volas_rs::frame_tf::WrongType::fold_append_in_budget", ["CheckpointFold::candidate"]),
    ("fold_bar", FORMING_FOLD.replace("FormingBar", "WrongType"),
     FOLD_CONTAINER.replace("PyDataFrame", "WrongType"), ["FormingBar::fold_bar_inner"]),
    ("land", FORMING_LAND.replace("PreparedCheckpoint", "WrongType"),
     "volas_rs::frame_tf::<impl volas_rs::frame::WrongType>::fold_append_in_budget",
     ["CheckpointFold::candidate", "PreparedCheckpoint::land_checked"]),
    ("candidate", "other_" + FORMING_CANDIDATE,
     "other_" + FOLD_CONTAINER, ["CheckpointFold::candidate"]),
    ("fold_bar", FORMING_FOLD.replace("::forming_bar::", "::wrong::"),
     FOLD_CONTAINER.replace("..frame..", "..wrong.."), ["FormingBar::fold_bar_inner"]),
    ("land", FORMING_LAND + "_other", FOLD_CONTAINER + "_other",
     ["CheckpointFold::candidate", "PreparedCheckpoint::land_checked"]),
])
def test_final_entry_rejects_unrelated_forming_symbols(inline_report_entry, entry, symbol, retired, missing):
    run, report_path = inline_report_entry
    with pytest.raises(ValueError, match="missing inventory symbols"):
        run(**{entry: symbol}, retired=retired)
    report = json.loads(report_path.read_text())
    assert report["missing_symbols"] == missing
    assert report["comparison_complete"] is False
    assert all(item not in report["inline_sites"] for item in missing)
    assert symbol not in report["functions"]
    assert retired not in report["functions"]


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

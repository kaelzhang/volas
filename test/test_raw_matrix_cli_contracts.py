"""Regression contracts for generated raw admission probes."""

import pytest

from scripts.test_raw_admission import call_for, generate
from test.pgo_toolchain import ROOT
from test.test_build_gate_contracts import raw_path, raw_signature, raw_slice


BOOL = {"primitive": "bool"}
END = ("end", {"primitive": "usize"})
SNAPSHOT = ("self", {"borrowed_ref": {"is_mutable": False, "type": {"generic": "Self"}}})
SNAPSHOT_RECEIVER = (
    "case.input.snapshot_stage()"
    ".capture_pass(&[1.0; SNAPSHOT_ROWS], 0, &[SNAPSHOT_MARK], None).unwrap().unwrap().1"
)
MATRIX = ROOT / "crates/volas-compute/tests/raw_admission_matrix"


def test_snapshot_probes_cover_the_ema_identity_boundary():
    has = raw_signature(SNAPSHOT, END, output=BOOL)
    write = raw_signature(
        SNAPSHOT, END, ("out", raw_path("StateWordWriter", mutable=True)),
        output=raw_path("Result", {"tuple": []}),
    )
    _, _, has_fields, has_call = call_for("indicators::MaSnapshots::has", has)
    _, _, write_fields, write_call = call_for("indicators::MaSnapshots::write", write)
    assert has_fields == {"boundary"}
    assert write_fields == {"boundary", "writer"}
    assert has_call == f"Some(!{SNAPSHOT_RECEIVER}.has(case.input.end))"
    assert write_call == (
        f"Some({SNAPSHOT_RECEIVER}.write(case.input.end, "
        "&mut StateWordWriter::new(&mut case.writer, case.input.width).unwrap()).is_err())"
    )
    assert "SnapshotStage::EmaOne => indicators::MaStage::ema(1)" in (MATRIX / "support.rs").read_text()
    assert "(SnapshotStage::EmaOne, &[0, 1, 2, 3, 4, 5, 6, 7, 8])" in (
        MATRIX / "self_test.rs"
    ).read_text()


def test_state_predicate_counts_only_true_and_uses_its_own_capture():
    path = "indicators::volume_index_state_admits"
    signature = raw_signature(("state", raw_slice("f64")), output=BOOL)
    columns, periods, fields, call = call_for(path, signature)
    assert (columns, periods) == (0, 0)
    assert call == "Some(!indicators::volume_index_state_admits(case.input.state()))"
    assert "seed: Some(|input| indicators::nvi_final_state(input.prefix(0), input.prefix(1)))" in fields
    assert {"state", "state_predicate", "exact_state_width: Some(5)"} <= fields

    write = raw_signature(("words", raw_slice("f64", mutable=True)), output=BOOL)
    _, _, fields, call = call_for("indicators::SmoothingState::write_snapshot", write)
    assert fields == {"next"}
    assert call == "Some(!indicators::SmoothingState::write_snapshot(&mut case.next[..case.input.width]))"


def test_generated_queries_have_no_admission_verdict(tmp_path):
    names = {"1": "needs_wide", "2": "admits"}
    receiver = ("self", {"generic": "Self"})
    signatures = {
        "1": raw_signature(receiver, *((name, raw_slice("f64")) for name in ("data", "fast", "slow")), output=BOOL),
        "2": raw_signature(receiver, ("state", raw_slice("f64")), output=BOOL),
    }
    methods = {
        key: {"name": name, "visibility": "public", "inner": {"function": signatures[key]},
              "span": {"filename": "ppo.rs", "begin": [int(key), 0]}}
        for key, name in names.items()
    }
    generate({
        "index": {**methods, "3": {"inner": {"impl": {"trait": None, "items": [1, 2]}}},
                  "4": {"inner": {"struct": {"impls": [3]}}}},
        "paths": {"4": {"path": ["volas_compute", "raw", "indicators", "RecursivePpo"], "kind": "struct"}},
    }, tmp_path, ROOT)
    query, = [line for line in (tmp_path / "src/entries.rs").read_text().splitlines() if '::needs_wide"' in line]
    predicate, = [line for line in (tmp_path / "src/entries.rs").read_text().splitlines() if '::admits"' in line]
    assert "no_admission: true" in query and "total: true" in query
    assert ".needs_wide(case.input.column(0), case.input.column(1), case.input.column(2)); None }" in query
    assert "no_admission" not in predicate and ".admits(case.input.state()))" in predicate


def test_unclassified_boolean_requires_an_observation_rule():
    with pytest.raises(ValueError, match="unclassified boolean"):
        call_for("indicators::unclassified", raw_signature(output=BOOL))


def test_scalar_row_probe_observes_both_nan_rejection_and_success():
    path = "indicators::tr_at"
    signature = raw_signature(
        *((name, raw_slice("f64")) for name in ("high", "low", "close")),
        ("i", {"primitive": "usize"}),
        output={"primitive": "f64"},
    )
    _, _, _, call = call_for(path, signature)
    assert call == (
        "Some(indicators::tr_at(case.input.column(0), case.input.column(1), "
        "case.input.column(2), case.input.position).is_nan())"
    )


@pytest.mark.parametrize(("name", "parameters"), [
    ("adx_fallback_layout", ("head_rows",)),
    ("stochrsi_capture_layout", ("rows", "fastk_period", "marks")),
    ("stoch_momentum_capture_layout", ("rows", "k", "d", "marks")),
    ("MaStage::t3_capture_layout", ("rows", "marks")),
])
def test_capture_layouts_are_observed_as_queries(name, parameters):
    inputs = [(name, {"primitive": "usize"}) for name in parameters]
    output = raw_path("KernelCaptureLayout")
    if name.startswith("MaStage::"):
        inputs.insert(0, ("self", {"generic": "Self"}))
        output = raw_path("Option", output)
    path = f"indicators::{name}"
    signature = raw_signature(*inputs, output=output)
    _, _, _, call = call_for(path, signature)
    assert call.endswith("; None }")


@pytest.mark.parametrize("name", ["nvi_resume", "pvi_resume"])
def test_volume_index_bulk_probe_uses_five_encoded_words(name):
    fixed_state = {"borrowed_ref": {"is_mutable": False, "type": {"array": {"type": {"primitive": "f64"}, "len": "5"}}}}
    signature = raw_signature(("state", fixed_state), output=raw_path("Option", raw_path("Vec", {"primitive": "f64"})))
    _, _, _, call = call_for(f"indicators::{name}", signature)
    assert call == f"rejection(indicators::{name}(&[1.0, 0.0, 0.0, 1.0, 1.0]))"

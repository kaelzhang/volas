"""The lint gate that keeps PyO3's `Vec<T>` extraction (it reserves a sequence's declared
length before reading an item) out of the Python binding, exercised on MIR statements
the binding compiled to when it still used that extraction."""

import os

import pytest

from scripts import check_sequence_extraction as gate

_HEADER = ("fn series_support::bool_mask_key(_1: &pyo3::Bound<'_, pyo3::PyAny>) "
           "-> Result<Option<BoolMask>, pyo3::PyErr> {")


@pytest.mark.parametrize("statement", [
    # an explicit or inferred `.extract()` of a Vec, of a Vec of tuples, on a `Borrowed`
    "_22 = <pyo3::Bound<'_, pyo3::PyAny> as pyo3::types::PyAnyMethods<'_>>::extract::<'_, Vec<bool>>(move _23) -> [return: bb18, unwind: bb102];",
    "_4 = <pyo3::Bound<'_, pyo3::PyAny> as pyo3::types::PyAnyMethods<'_>>::extract::<'_, Vec<(String, pyo3::Bound<'_, pyo3::PyAny>)>>(copy _1) -> [return: bb1, unwind continue];",
    "_21 = pyo3::Borrowed::<'_, '_, pyo3::PyAny>::extract::<Vec<String>>(copy _1) -> [return: bb15, unwind continue];",
    # a method argument typed `Vec` / `Option<Vec>`
    "_74 = pyo3::impl_::extract_argument::extract_argument_with_default::<'_, '_, '_, Option<Vec<String>>, true>(move _75, copy _78, move _79, move _80) -> [return: bb31, unwind: bb138];",
    "_29 = pyo3::impl_::extract_argument::extract_required_argument::<'_, '_, '_, Vec<pyo3::Py<pyo3::PyAny>>, true>(move _30, copy _33, move _34) -> [return: bb12, unwind: bb40];",
    # the trait called directly
    "_3 = <Vec<String> as pyo3::FromPyObject<'_, '_>>::extract(move _4) -> [return: bb2, unwind continue];",
])
def test_every_form_of_vec_extraction_is_found_in_its_function(statement):
    mir = f"{_HEADER}\n    let mut _2: bool;\n    bb0: {{\n        {statement}\n    }}\n}}\n"
    assert gate.violations(mir) == [("series_support::bool_mask_key", statement)]


def test_other_extractions_and_the_sequence_reader_pass():
    mir = "\n".join([
        _HEADER,
        "        _24 = <pyo3::Bound<'_, pyo3::PyAny> as pyo3::types::PyAnyMethods<'_>>::extract::<'_, String>(move _25) -> [return: bb13, unwind: bb166];",
        "        _5 = sequence::sequence_items::<'_, bool>(copy _1, const \"mask values\") -> [return: bb3, unwind continue];",
        "    let mut _37: std::result::Result<T, <T as pyo3::FromPyObject<'_, '_>>::Error>;",
        "        _9 = Vec::<bool>::new() -> [return: bb4, unwind continue];",
        "}",
    ])
    assert gate.violations(mir) == []


def test_the_gate_reports_each_extraction_and_fails(monkeypatch, capsys):
    statement = "_22 = <pyo3::Bound<'_, pyo3::PyAny> as pyo3::types::PyAnyMethods<'_>>::extract::<'_, Vec<bool>>(move _23);"
    monkeypatch.setattr(gate, "binding_mir", lambda: f"{_HEADER}\n        {statement}\n}}\n")
    assert gate.main() == 1
    captured = capsys.readouterr()
    assert captured.out == f"series_support::bool_mask_key: {statement}\n"
    assert "1 PyO3 Vec extraction(s)" in captured.err
    monkeypatch.setattr(gate, "binding_mir", lambda: f"{_HEADER}\n}}\n")
    assert gate.main() == 0
    assert capsys.readouterr().out == "no PyO3 Vec extraction in volas-python\n"


def test_the_binding_mir_is_the_newest_one_cargo_emitted(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(gate, "TARGET", tmp_path)
    monkeypatch.setattr(gate.processes, "run_child", lambda command, **kwargs: commands.append((command, kwargs)))
    with pytest.raises(SystemExit, match="no MIR under"):
        gate.binding_mir()
    deps = tmp_path / "debug" / "deps"
    deps.mkdir(parents=True)
    (deps / "volas_rs-old.mir").write_text("old")
    (deps / "volas_rs-new.mir").write_text("new")
    os.utime(deps / "volas_rs-old.mir", (1, 1))
    assert gate.binding_mir() == "new"
    command, kwargs = commands[-1]
    assert command[:7] == ["cargo", "rustc", "-p", "volas-python", "--lib", "--crate-type", "rlib"]
    assert command[-2:] == ["--", "--emit=mir"] and kwargs == {"cwd": gate.ROOT, "check": True}

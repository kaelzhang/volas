"""Public Python stub and PyO3 docstring contract checks."""

import ast
from pathlib import Path

import pytest

import volas

_REPO = Path(__file__).resolve().parent.parent


def _stub_method_docstring(class_name: str, method_name: str) -> str:
    stub = ast.parse((_REPO / "volas_rs.pyi").read_text(encoding="utf-8"))
    cls = next(
        node for node in stub.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    method = next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    doc = ast.get_docstring(method)
    assert doc is not None
    return doc


def test_public_docstrings_and_stubs_match_overflow_and_na_contracts():
    fill_into_doc = _stub_method_docstring("DataFrame", "fill_into")
    assert "OverflowError" in fill_into_doc
    assert "TypeError" not in fill_into_doc

    dlpack_doc = volas.Series.__dlpack__.__doc__ or ""
    assert "in an int/bool column" not in dlpack_doc
    assert "NA" in dlpack_doc

    shift_doc = volas.Series.shift.__doc__ or ""
    assert "with NA" in shift_doc
    assert "with NaN" not in shift_doc

    diff_doc = volas.Series.diff.__doc__ or ""
    assert "are NA" in diff_doc
    assert "are NaN" not in diff_doc

    where_doc = volas.Series.where.__doc__ or ""
    assert "default NA" in where_doc
    assert "default NaN" not in where_doc

    append_doc = volas.DataFrame.append.__doc__ or ""
    assert "NA-padded" in append_doc
    assert "NaN-padded" not in append_doc

    frame_doc = volas.DataFrame.__doc__ or ""
    assert "NA-filled" in frame_doc
    assert "NaN-filled" not in frame_doc


def test_series_setitem_keeps_int64_for_na_and_rejects_nan():
    s = volas.DataFrame({"a": [1, 2]})["a"]
    s[0] = volas.NA
    assert s.dtype == "int64"
    assert s.iat[0] is volas.NA
    assert s.to_list() == [volas.NA, 2]
    with pytest.raises(TypeError):
        s[1] = float("nan")

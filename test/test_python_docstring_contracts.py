"""Public Python stub and PyO3 docstring contract checks."""

import ast
import collections.abc
from pathlib import Path

import numpy as np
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
    assert "PrecisionLossError" in fill_into_doc
    assert "ValueError" in fill_into_doc
    assert "±2**24" in fill_into_doc
    assert "±2**53" in fill_into_doc
    assert "OutOfBoundsError" in fill_into_doc
    assert "OverflowError" in fill_into_doc
    assert "outside ±2**53 raises" not in fill_into_doc
    assert "TypeError" not in fill_into_doc

    errors_doc = volas.errors.__doc__ or ""
    assert "binding/execution" not in errors_doc
    assert "binding/argument" in errors_doc
    assert "keep their own class" in errors_doc
    assert "±2**24" in errors_doc
    assert "±2**11" in errors_doc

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
    assert "PrecisionLossError" in append_doc
    assert "OutOfBoundsError" in append_doc
    assert "a lossy value raises ``TypeError``" not in append_doc

    frame_doc = volas.DataFrame.__doc__ or ""
    assert "NA-filled" in frame_doc
    assert "NaN-filled" not in frame_doc


def test_series_setitem_keeps_int64_for_na_and_rejects_nan():
    s = volas.DataFrame({"a": [1, 2]})["a"]
    s[0] = volas.NA
    assert s.dtype == "int64"
    assert s.iat[0] is volas.NA
    assert s.to_list() == [volas.NA, 2]
    with pytest.raises(volas.errors.InvalidCastValueError):
        s[1] = float("nan")


def test_frame_diff_shift_and_dt_docstrings_match_universal_na_contract():
    diff_doc = volas.DataFrame.diff.__doc__ or ""
    assert "volas.NA" in diff_doc
    assert "for int/bool" not in diff_doc

    shift_doc = volas.DataFrame.shift.__doc__ or ""
    assert "volas.NA" in shift_doc
    assert "for int/bool" not in shift_doc

    iso_doc = volas.DataFrame({"t": volas.to_datetime([0])})["t"].dt.isocalendar.__doc__ or ""
    assert "NA" in iso_doc
    assert "NaT" not in iso_doc

    stub_text = (_REPO / "volas_rs.pyi").read_text(encoding="utf-8")
    assert "preserve NaT" not in stub_text


def test_lossless_infinity_to_int_raises_overflow_error():
    class _Declared(collections.abc.Sequence):
        ndim = 1

        def __init__(self, cells, dtype):
            self.cells = list(cells)
            self.dtype = np.dtype(dtype)

        def __len__(self):
            return len(self.cells)

        def __getitem__(self, i):
            return self.cells[i]

        def tolist(self):
            return list(self.cells)

    s_i64 = volas.DataFrame({"a": [1, 2]})["a"]
    s_i32 = s_i64.astype("int32")
    for inf in (float("inf"), float("-inf")):
        with pytest.raises(OverflowError, match="out of the int64 range"):
            s_i64[0] = inf
        with pytest.raises(OverflowError, match="out of the int32 range"):
            s_i32[0] = inf
        df = volas.DataFrame({"a": [1]})
        with pytest.raises(OverflowError, match="out of the int64 range"):
            df.append({"a": inf})
        with pytest.raises(OverflowError, match="out of the int64 range"):
            volas.DataFrame({"a": _Declared([inf], "i8")})

    with pytest.raises(ValueError, match="not exactly representable as int64"):
        s_i64[0] = float("nan")
    with pytest.raises(ValueError, match="not exactly representable as int64"):
        s_i64[0] = 2.5

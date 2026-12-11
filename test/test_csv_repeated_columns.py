"""Regression tests for DataFrame.to_csv(columns=...) with repeated labels."""

from pathlib import Path

import pytest

import volas


def test_to_csv_repeated_columns_string() -> None:
    df = volas.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    assert df.to_csv(columns=["a", "a"]) == ",a,a\n0,1,1\n1,2,2\n"
    assert df.to_csv(columns=["a", "b", "a"], index=False) == "a,b,a\n1,x,1\n2,y,2\n"


def test_to_csv_repeated_columns_file(tmp_path: Path) -> None:
    df = volas.DataFrame({"a": [10, 20], "b": [1.5, volas.NA]})
    out = tmp_path / "repeated.csv"
    assert df.to_csv(out, columns=["b", "a", "b"], index=False) is None
    assert out.read_text(encoding="utf-8") == "b,a,b\n1.5,10,1.5\n,20,\n"


def test_to_csv_empty_columns_without_index_raises() -> None:
    df = volas.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="no field"):
        df.to_csv(columns=[], index=False)

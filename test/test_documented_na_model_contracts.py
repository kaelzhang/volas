"""Regression tests verifying documented NA-model and interop contracts match runtime."""

import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import volas

_REPO = Path(__file__).resolve().parent.parent
_ZH_INTEROP = _REPO / "docs" / "zh-CN" / "interop.md"


def test_arrow_in_budget_refusal_documented_as_memory_error():
    english = (_REPO / "docs" / "interop.md").read_text(encoding="utf-8")
    chinese = _ZH_INTEROP.read_text(encoding="utf-8")
    assert "budget that the host still refuses raises `MemoryError`" in english
    assert "raises `ValueError` too" not in english
    assert "预算之内的分配若仍被宿主机拒绝，则抛出 `MemoryError`" in chinese
    assert "预算之内的分配若仍被宿主机拒绝，同样抛出 `ValueError`" not in chinese


def test_masked_array_bool_mask_read_and_write_docs_match_runtime():
    df = volas.DataFrame({"a": [1, 2, 3]})
    mask = np.ma.array([True, True, False], mask=[False, True, False])
    assert df[mask]["a"].to_list() == [1]
    with pytest.raises(ValueError, match="volas.NA"):
        df[mask] = 0
    compat = (_REPO / "docs" / "pandas-compatibility.md").read_text(encoding="utf-8")
    chinese = _ZH_INTEROP.read_text(encoding="utf-8")
    assert "This applies to reads and writes." not in compat
    assert "MaskedArray 的未知布尔信号会抛错" not in chinese


def test_readme_to_numpy_default_matrix_dtype_matches_runtime():
    df = volas.DataFrame({"a": [2**53 + 1], "b": [1]})
    mixed = volas.DataFrame({"a": [2**53 + 1], "b": [1.0]})
    assert df.to_numpy().dtype == np.dtype("int64")
    assert df.to_numpy()[0, 0] == 2**53 + 1
    assert mixed.to_numpy().dtype == np.dtype("object")
    assert mixed.to_numpy()[0, 0] == 2**53 + 1
    with pytest.raises(OverflowError):
        df.to_numpy(dtype="float64")
    out = np.empty((1, 2), dtype=np.float64)
    with pytest.raises(OverflowError):
        df.fill_into(out)
    readme = (_REPO / "README.md").read_text(encoding="utf-8")
    zh_readme = (_REPO / "README.zh-CN.md").read_text(encoding="utf-8")
    migration = (_REPO / "docs" / "migration-3-to-4.md").read_text(encoding="utf-8")
    assert "The default numeric matrix is `float64`" not in readme
    assert "raises `OverflowError` for integers outside `±2**53`" in readme
    assert "显式 `dtype='float64'` 导出对超出 `±2**53` 的整数抛出 `OverflowError`" in zh_readme
    assert "超出 `±2**53` 时会抛出带列名的 `TypeError`" not in zh_readme
    assert "| Default float64 export |" not in migration
    assert "raises `OverflowError` for integers outside `±2**53`" in migration


def test_directive_bool_mask_read_excludes_na_and_matches_docs():
    df = volas.DataFrame({"close": [2.0, 1.0, 5.0]})
    assert df["close > ma:2"].to_list() == [volas.NA, False, True]
    assert df[df["close > ma:2"]]["close"].to_list() == [5.0]
    directives = (_REPO / "docs" / "directives.md").read_text(encoding="utf-8")
    assert "state what an unknown row means first" not in directives


def test_cumulation_docs_list_count_aggregator():
    df = volas.DataFrame(
        {"x": [1.0, None]},
        index=volas.to_datetime(["2024-01-01 00:00", "2024-01-01 00:01"]),
    )
    out = df.cumulate("1h", cumulators={"x": "count"})
    assert out["x"].dtype == "int64"
    assert out["x"].to_list() == [1]
    zh_cum = (_REPO / "docs" / "zh-CN" / "cumulation.md").read_text(encoding="utf-8")
    df_api = (_REPO / "docs" / "dataframe-api.md").read_text(encoding="utf-8")
    zh_readme = (_REPO / "README.zh-CN.md").read_text(encoding="utf-8")
    assert "`sum` 和 `count`" in zh_cum
    cum_section = df_api.split("### df.cumulate(", 1)[1].split("\n### ", 1)[0]
    assert "'count'" in cum_section
    assert "Every aggregate of a bucket holding a missing value is missing" not in cum_section
    assert zh_readme.count("- `'count'`") >= 2


def test_window_count_counts_non_na_including_nan_and_inf_in_docs():
    s = volas.DataFrame({"x": [1.0, float("nan"), float("inf"), None]})["x"]
    assert s.rolling(4, min_periods=1).count().to_list() == [1, 2, 3, 3]
    ops = " ".join(
        (_REPO / "pandas-differences" / "operators-and-aggregation.md")
        .read_text(encoding="utf-8")
        .split()
    )
    assert "volas counts only finite inputs" not in ops


def test_pickle_wire_format_docs_match_current_version():
    unpickle, (state,) = volas.DataFrame({"a": [1.0]}).__reduce__()
    assert state["version"] == 7
    stale = dict(state, version=4)
    with pytest.raises(
        ValueError,
        match="invalid volas pickle: format or schema version does not match",
    ):
        unpickle(stale)
    indexing = (_REPO / "pandas-differences" / "indexing-and-assignment.md").read_text(
        encoding="utf-8"
    )
    migration = (_REPO / "docs" / "migration-3-to-4.md").read_text(encoding="utf-8")
    assert "wire format 4" not in indexing
    assert "format 5" not in migration


def test_pandas_differences_na_and_datetime_epoch_cast_docs():
    df = volas.DataFrame({"close": [10.0, 11.0]})
    assert df["change"].iat[0] is volas.NA
    s = volas.DataFrame({"t": [1.0]})["t"]
    with pytest.raises(TypeError, match="need int64"):
        s.astype("datetime64[s]")
    indicators = (
        _REPO / "pandas-differences" / "indicators-and-cumulation.md"
    ).read_text(encoding="utf-8")
    time_doc = (
        _REPO / "pandas-differences" / "time-and-time-zones.md"
    ).read_text(encoding="utf-8")
    migration = (_REPO / "docs" / "migration-3-to-4.md").read_text(encoding="utf-8")
    assert "first row NaN" not in indicators
    assert "with `NaT` as its missing value" not in time_doc
    assert "Cast it to int64 or float64 first" not in migration


def test_pandas_numeric_precision_four_rules_match_runtime():
    csv_col = volas.read_csv(io.StringIO("x\nnan\n"), keep_default_na=False)["x"]
    assert csv_col.dtype == "float64" and math.isnan(csv_col.iat[0])
    assert volas.DataFrame({"b": [True, None]})["b"].clip(lower=-1).iat[1] is volas.NA
    with pytest.raises(TypeError):
        volas.DataFrame({"f": [float("nan")]})["f"].astype("int32")
    with pytest.raises(OverflowError):
        volas.DataFrame({"f": [float("inf")]})["f"].astype("int32")
    with pytest.raises(TypeError):
        volas.DataFrame({"f": [1.0]})["f"].astype("datetime64[s]")
    precision = (_REPO / "docs" / "pandas-numeric-precision.md").read_text(
        encoding="utf-8"
    )
    assert "with `NaN` for missing cells" not in precision
    assert "raises `ValueError` for a non-finite value" not in precision
    assert "(`keep_default_na=False`) is text" not in precision


def test_frame_input_admission_docs_match_categorical_and_arrow_routes():
    pdf = pd.DataFrame(
        {
            "c": pd.Categorical.from_codes(
                [0, -1], categories=pd.Index([1, 2], dtype="int8")
            )
        }
    )
    df = volas.DataFrame.from_pandas(pdf)
    assert df["c"].dtype == "int64"
    assert df["c"].to_list() == [1, volas.NA]
    admission = " ".join(
        (_REPO / "docs" / "frame-input-admission.md")
        .read_text(encoding="utf-8")
        .split()
    )
    assert "an `int8` categorical with a missing cell is `float64`" not in admission


def test_rust_readme_validity_mask_comments_cover_all_dtypes():
    en = (_REPO / "crates" / "volas" / "README.md").read_text(encoding="utf-8")
    zh = (_REPO / "crates" / "volas" / "README.zh-CN.md").read_text(encoding="utf-8")
    assert (
        "Integer / bool / string columns carry a validity mask instead of a sentinel."
        not in en
    )
    assert "整数 / 布尔 / 字符串列用有效性掩码，而非哨兵值。" not in zh

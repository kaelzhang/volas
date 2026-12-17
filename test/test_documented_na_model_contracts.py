"""Regression tests verifying documented NA-model and interop contracts match runtime."""

import math
from pathlib import Path
import re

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
    with pytest.raises(volas.errors.PrecisionLossError):
        df.to_numpy(dtype="float64")
    out = np.empty((1, 2), dtype=np.float64)
    with pytest.raises(volas.errors.PrecisionLossError):
        df.fill_into(out)
    readme = (_REPO / "README.md").read_text(encoding="utf-8")
    readme_flat = " ".join(readme.split())
    zh_readme = (_REPO / "README.zh-CN.md").read_text(encoding="utf-8")
    migration = (_REPO / "docs" / "migration-3-to-4.md").read_text(encoding="utf-8")
    migration_flat = " ".join(migration.split())
    assert "The default numeric matrix is `float64`" not in readme
    assert "for integers outside `±2**53`" not in readme_flat
    assert "outside `±2**53` raise `PrecisionLossError`" not in readme_flat
    assert "`±2**53` (`float64`), `±2**24` (`float32`), or `±2**11` (`float16`)" in readme_flat
    assert "`±2**53` (`float64`) or `±2**24` (`float32`)" in readme_flat
    assert "显式 `dtype='float64'` 导出对超出 `±2**53` 的整数抛出" not in zh_readme
    assert "`±2**53` 对 `float64`、`±2**24` 对 `float32`、`±2**11` 对 `float16`" in zh_readme
    assert "超出 `±2**53` 时会抛出带列名的 `TypeError`" not in zh_readme
    assert "| Default float64 export |" not in migration
    assert "for integers outside `±2**53`" not in migration_flat
    assert "`±2**53` (`float64`), `±2**24` (`float32`), or `±2**11` (`float16`)" in migration_flat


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
    assert state["version"] == 9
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


def test_pandas_numeric_precision_four_rules_match_runtime(tmp_path):
    csv_path = tmp_path / "nan.csv"
    csv_path.write_text("x\nnan\n", encoding="utf-8")
    csv_col = volas.read_csv(csv_path, keep_default_na=False)["x"]
    assert csv_col.dtype == "float64" and math.isnan(csv_col.iat[0])
    assert volas.DataFrame({"b": [True, None]})["b"].clip(lower=-1).iat[1] is volas.NA
    with pytest.raises(volas.errors.InvalidCastValueError):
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


def test_unsupported_arrow_column_type_raises_type_error_and_matches_docs():
    pa = pytest.importorskip("pyarrow")
    with pytest.raises(
        TypeError, match=re.escape('unsupported Arrow column format "w:64"')
    ):
        volas.Series.from_arrow(pa.array([], type=pa.binary(64)))
    english = (_REPO / "docs" / "interop.md").read_text(encoding="utf-8")
    chinese = _ZH_INTEROP.read_text(encoding="utf-8")
    assert "Any other Arrow type raises `UnsupportedDTypeError` (a `TypeError`) naming" in english
    assert "Any other Arrow type raises `ValueError`" not in english
    assert "其余 Arrow 类型在读取任何缓冲区之前抛出 `UnsupportedDTypeError`（`TypeError`）" in chinese
    assert "其余 Arrow 类型在读取任何缓冲区之前抛出 `ValueError`" not in chinese


def test_float32_fill_into_and_to_numpy_rounding_docs_match_runtime():
    df = volas.DataFrame({"x": [0.1, 0.5]})
    expected = np.array([[np.float32(0.1)], [np.float32(0.5)]], dtype=np.float32)
    arr = df.to_numpy(dtype="float32")
    assert arr.dtype == np.dtype("float32")
    np.testing.assert_array_equal(arr, expected)
    out = np.full((2, 1), -1.0, dtype=np.float32)
    df.fill_into(out)
    np.testing.assert_array_equal(out, expected)

    df_api = (_REPO / "docs" / "dataframe-api.md").read_text(encoding="utf-8")
    io_diff = (
        _REPO / "pandas-differences" / "io-and-rendering.md"
    ).read_text(encoding="utf-8")
    readme = (_REPO / "README.md").read_text(encoding="utf-8")
    zh_readme = (_REPO / "README.zh-CN.md").read_text(encoding="utf-8")
    assert "A float32 target rounds float64 values to nearest float32." in df_api
    assert "wf[['close', 'atr:14']].to_numpy('float32')" in df_api
    assert "buf = np.empty((30, len(COLS)), dtype=np.float32)" in df_api
    assert "(±2**24 for float32, ±2**53 for float64)" in io_diff
    assert "A float32 destination\nthen rounds each float value to the nearest float32." in io_diff
    assert "Every present value must be exactly representable in `out`'s dtype" not in readme
    assert "wf[['close', 'atr:14']].to_numpy('float32')" in zh_readme
    assert "buf = np.empty((30, len(COLS)), dtype=np.float32)" in zh_readme


def test_astype_datetime64_int64_only_exact_cast_docs_match_runtime():
    assert (
        volas.DataFrame({"t": [1704187800]})["t"].astype("datetime64[s]").dtype
        == "datetime64[ns]"
    )
    with pytest.raises(TypeError, match="need int64"):
        volas.DataFrame({"t": [1704187800.5]})["t"].astype("datetime64[s]")
    with pytest.raises(TypeError, match="need int64"):
        volas.DataFrame({"t": np.array([1704187800], dtype=np.int32)})["t"].astype(
            "datetime64[s]"
        )

    functions = (_REPO / "docs" / "functions.md").read_text(encoding="utf-8")
    compat = (_REPO / "docs" / "pandas-compatibility.md").read_text(encoding="utf-8")
    zh_readme = (_REPO / "README.zh-CN.md").read_text(encoding="utf-8")
    assert "**truncating** cast" not in functions
    assert "exact `int64` epoch cast" in functions
    assert "numeric epoch -> datetime (unit s|ms|us|ns; truncating)" not in compat
    assert "exact int64 epoch -> datetime" in compat
    assert "**截断式** cast" not in zh_readme
    assert "数值 epoch -> datetime（单位 s|ms|us|ns；截断式）" not in zh_readme


def test_rsv_warmup_parse_dates_arrow_borrow_and_cumulation_grid_docs_match_runtime(
    tmp_path,
):
    ohlc = volas.DataFrame(
        {"high": [2.0, 3.0], "low": [1.0, 2.0], "close": [1.5, 2.5]}
    )
    assert ohlc["rsv:2"].iat[0] is volas.NA

    empty_dates = tmp_path / "empty_dates.csv"
    empty_dates.write_text("id,t\n1,\n2,\n", encoding="utf-8")
    parsed = volas.read_csv(empty_dates, parse_dates=["t"])
    assert parsed["t"].dtype == "datetime64[ns]"
    assert parsed["t"].to_list() == [volas.NA, volas.NA]

    with pytest.raises(ValueError, match="not a period start"):
        volas.DataFrame(
            {"close": [1.0]},
            index=volas.to_datetime(["2024-01-01 00:01"]),
            time_frame="5m",
        )

    indicators_volas = (_REPO / "docs" / "indicators-volas.md").read_text(
        encoding="utf-8"
    )
    zh_readme = (_REPO / "README.zh-CN.md").read_text(encoding="utf-8")
    interop = (_REPO / "docs" / "interop.md").read_text(encoding="utf-8")
    df_api = (_REPO / "docs" / "dataframe-api.md").read_text(encoding="utf-8")
    zh_interop = _ZH_INTEROP.read_text(encoding="utf-8")
    zh_cum = (_REPO / "docs" / "zh-CN" / "cumulation.md").read_text(encoding="utf-8")
    migration = (_REPO / "docs" / "migration-3-to-4.md").read_text(encoding="utf-8")

    assert "before the first full window are NaN (warm-up)." not in indicators_volas
    assert "before the first full window are NA (warm-up)." in indicators_volas
    assert "全 `NaT`" not in zh_readme
    assert "全部为 `volas.NA`" in zh_readme
    assert "dense ns-datetime" not in interop
    assert "dense ns-datetime" not in df_api
    assert "密集 ns-datetime" not in zh_interop
    assert "它无法校验这一点" not in zh_cum
    assert "volas 要求每行的标签都落在周期网格上" in zh_cum
    assert "yields NaNs until warm-up" not in migration


def test_migration_and_interop_docs_cover_error_classes_and_float_widths():
    migration = (_REPO / "docs" / "migration-3-to-4.md").read_text(encoding="utf-8")
    migration_flat = " ".join(migration.split())
    for cls_name in volas.errors.__all__:
        assert f"`{cls_name}`" in migration
    for variant in (
        "UnsupportedDType",
        "Key",
        "Overflow",
        "PrecisionLoss",
        "InvalidCastValue",
        "Memory",
        "Directive",
        "Io",
        "DuplicateIndexLabel",
    ):
        assert f"`{variant}" in migration
    assert "SafeRescaleNotApplicable" not in migration
    assert "for the variants added since 3.0.4:" in migration_flat

    interop = " ".join(
        (_REPO / "docs" / "interop.md").read_text(encoding="utf-8").split()
    )
    zh_interop = _ZH_INTEROP.read_text(encoding="utf-8")
    assert "outside `±2**53` exported to `float64`" not in interop
    assert "`±2**24` (`float32`), or `±2**11`" in interop
    assert "超出 `±2**53` 的整数或 datetime 纪元纳秒值导出到 `float64`" not in zh_interop
    assert "`±2**53`、`±2**24`、`±2**11`" in zh_interop

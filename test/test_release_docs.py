from pathlib import Path
import re
import subprocess

import numpy as np
import pytest

import volas


DOCS = Path(__file__).resolve().parents[1] / "docs"


def _removed_numeric_references(text):
    removed_stats = (
        r"binade|corr|correlation_from|correlation_wide|cov|covariance_from|"
        r"deviation_products|deviation_sums|kurt|mean|read_wide_skew|"
        r"recover_correlation|recover_covariance|sem|skew|skew_present|"
        r"sorted_median|sorted_quantile|std_ddof|var|var_ddof"
    )
    # Paths can appear in prose or in grouped Rust imports that span lines.
    group_start = r"(?:\{(?:[^,{}]*,)*?\s*)?"
    removed = re.compile(
        rf"\bvolas_core\s*::\s*{group_start}(?:"
        rf"(?:float|isa|decimal|fma_dispatch)\b|"
        rf"stats\s*::\s*{group_start}(?:{removed_stats})\b)"
    )
    references = []
    for match in removed.finditer(text):
        number = text.count("\n", 0, match.start()) + 1
        references.append((number, " ".join(match[0].split())))
    return references


def test_shipped_docs_use_current_numeric_paths():
    root = DOCS.parent
    # Rust source also carries rustdoc comments and doc attributes.
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
         "*.md", "*.rst", "crates/*.rs"],
        cwd=root,
    ).decode().split("\0")
    findings = []
    for name in sorted(set(paths) - {""}):
        path = root / name
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            findings.extend(f"{name}:{number}: {reference}"
                            for number, reference in _removed_numeric_references(text))

    assert not findings, "Removed numeric API paths:\n" + "\n".join(findings)


@pytest.mark.parametrize(("text", "expected"), [
    ("Call `volas_core::stats::std_ddof`.", [(1, "volas_core::stats::std_ddof")]),
    ("\nuse volas_core::stats::{\n    sum,\n    var_ddof,\n};", [(2, "volas_core::stats::{ sum, var_ddof")]),
    ("use volas_core::{Column, stats::{mean}};", [(1, "volas_core::{Column, stats::{mean")]),
    ("use volas_core::stats::{sum, rank};", []),
    ("use volas_numeric::moments::{std_ddof, var_ddof};", []),
], ids=["qualified-call", "multiline-import", "nested-import", "retained-stats", "current-moments"])
def test_numeric_path_check_recognizes_removed_statistics_members(text, expected):
    assert _removed_numeric_references(text) == expected


def test_mode_directive_documents_the_full_window_missing_rule():
    data = volas.DataFrame({"close": [1., 1., None, 1., 2., 1.]})
    assert data["mode:3"].to_list() == [volas.NA] * 5 + [1.]
    nan_data = volas.DataFrame({"close": [1., 1., float("nan"), 1., 2., 1.]})
    mode_out = nan_data["mode:3"]
    assert mode_out.isna().to_list() == [True, True, False, False, False, False]
    assert np.isnan(mode_out.to_numpy()[2:5]).all()
    text = (DOCS / "indicators-tradingview.md").read_text()
    mode = text.split('id="indicator-mode"', 1)[1].split("\n## ", 1)[0]
    body = " ".join(mode.split())
    assert "NA" in body and "NaN" in body
    assert "position" in body and "observation" in body
    assert "](indicator-inputs.md)" in body


@pytest.mark.parametrize(("section", "details"), [
    ("Rust crates", ("`ndarray`", "`ArrayView1<f64>`", "`&[f64]`", "`Vec<f64>`",
                     "`sma`", "`rolling_std`", "`rolling_mean_std`", "`origin`",
                     "`ema_cascade_step`", "`k: f64`", "`period: NonZeroUsize`", "`volas_compute::raw`")),
    ("Rust crates", ("`volas::core`", "`volas_core`", "`volas::Column`")),
    ("Rust crates", ("`ColumnView`", "`.view()`", "`Series::new`", "`Result<Self>`",
                     "`name()`", "`data()`", "`index()`")),
    ("Rust crates", ("`chrono`", "`chrono-tz`", "`thiserror`", "`Copy`", "`Arc<ZoneRules>`",
                     "`TZDIR`", "`Tz::from_tzif`")),
    ("Python package", ("`tzdata`", "runtime dependency", "`zoneinfo.TZPATH`")),
], ids=["compute-kernels", "umbrella-core", "column-and-series", "rust-time-zone", "python-tzdata"])
def test_migration_guide_covers_breaking_changes(section, details):
    migration = (DOCS / "migration-3-to-4.md").read_text()
    focused = migration.split(f"\n## {section}\n", 1)[1].split("\n## ", 1)[0]
    assert not (missing := [detail for detail in details if detail not in focused]), missing


@pytest.mark.parametrize(("area", "details"), [
    ("`volas_compute` resume functions", (
        "`(Vec<f64>, Vec<f64>)`",
        "`volas_compute::{raw, pass, missing}`",
        "no longer public",
        "`volas_compute::indicators::*`",
        "`volas_compute::kernels::*`",
        "`IndicatorOptions`",
        "`MemoryBudget`",
        "`volas_compute::IndicatorCodec`",
        "`advance_row`",
        "`advance_words`",
        "`write_words`",
    )),
    ("Rust directive execution", (
        "`execute_refresh`", "`execute_resume_one`", "`execute_resume_one_node`",
        "`execute_resume_default_series`", "`execute_resume_default_series_one`", "`execute_resume_value`",
        "`exec::execute_resume`", "`row..row + 1`", "`since`", "`refresh_frame`",
        "source-bound checkpoint", "memory budget", "nullable column",
        "`Ok(None)`", "`Err(VolasError::Memory(_))`",
    )),
    ("Indicator input extents and continuation outputs", (
        "shorter column", "equal-length columns", "valid row bounds",
        "`volas_compute::indicators::*`", "`volas_compute::IndicatorCodec`",
        "`Err`", "without mutating caller buffers",
    )),
    ("Rust computed columns", (
        "`volas_directive::LiveFrame`",
        "`LiveFrame::set_computed(&mut self, name: &str, directive: Ast, reach: Reach) -> Result<()>`",
        "`volas_directive::lookback::reach`", "`Ok(())`", "`VolasError::Overflow`",
        "`LiveFrame::install_computed`", "`LiveFrame::publish_computed`",
        "`LiveFrame::advance_computed`", "`LiveFrame::refresh_cached`",
    )),
    ("Core table and error APIs", (
        "`Column::{neg, concat, top_positions, join_lossless}`",
    )),
    ("Names of cumulative indexes", (
        "The first aggregate row uses the destination index name",
        "keeps its index name when it starts a later period",
    )),
    ("Command and subcommand spelling", (
        "`MACD.SIGNAL`", "`macd.signal`", "ASCII", "Column names remain case-sensitive",
    )),
], ids=["raw-option", "directive-range", "raw-extents", "computed-result", "lossless-join", "index-name", "subcommand-case"])
def test_migration_guide_describes_current_rust_continuation_calls(area, details):
    migration = (DOCS / "migration-3-to-4.md").read_text()
    row = next((line for line in migration.splitlines() if line.startswith(f"| {area} |")), "")
    assert row, f"missing migration row for {area}"
    assert not (missing := [detail for detail in details if detail not in row]), missing


def test_pandas_differences_indexes_every_topic():
    entry = DOCS.parent / "PANDAS-DIFFERENCES.md"
    topics = set((entry.parent / "pandas-differences").glob("*.md"))
    indexed = re.findall(r"\]\((pandas-differences/[^/# )]+\.md)(?:#[^)]*)?\)", entry.read_text())
    assert topics
    assert {entry.parent / link for link in indexed} == topics


def test_pandas_differences_links_resolve_relative_to_each_page():
    root = DOCS.parent
    pages = [root / "PANDAS-DIFFERENCES.md", *sorted((root / "pandas-differences").glob("*.md"))]
    for page in pages:
        links = re.findall(r"\]\(([^/: #]+(?:/[^/: #]+)*\.md)(?:#[^)]*)?\)", page.read_text())
        assert links, page.name
        assert not (broken := sorted({link for link in links if not (page.parent / link).is_file()})), (
            page.name, broken
        )


@pytest.mark.parametrize(("page", "details"), [
    ("cumulation.md", ("首条聚合行使用目标索引名", "进入下一周期时保留当前聚合的索引名")),
    ("interop.md", ("解引用之前", "结构体指针均存在且对齐", "array 与 schema capsule 互不重叠",
                    "`null_count == 0`", "位图中没有空值")),
], ids=["aggregate-index-name", "arrow-import-checks"])
def test_chinese_docs_cover_the_current_cumulation_and_arrow_contracts(page, details):
    text = (DOCS / "zh-CN" / page).read_text()
    assert not (missing := [detail for detail in details if detail not in text]), missing


def test_candle_style_links_to_the_talib_pattern_table():
    text = (DOCS / "indicators-statistics.md").read_text()
    style = text.split('id="indicator-style"', 1)[1].split("\n## ", 1)[0]
    link = re.search(
        r"\]\(https://github\.com/kaelzhang/volas/blob/main/docs/"
        r"(indicators-talib\.md)#user-content-(indicator-cdl-2crows)\)", style,
    )
    assert link, "candle style should direct readers to the TA-Lib pattern table"
    page, anchor = link.groups()
    assert f'id="{anchor}"' in (DOCS / page).read_text()
    assert "in the table below" not in style

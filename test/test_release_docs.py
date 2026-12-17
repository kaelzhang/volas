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
    assert data["mode:3"].to_list() == [volas.NA] * 3 + [1., 1., 1.]
    assert volas.DataFrame({"close": [1., 1., None, 1., 2., 1.]}).exec("mode:3", dtype="object", window_basis="rows").tolist() == [volas.NA] * 5 + [1.]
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


@pytest.mark.parametrize(("section", "details", "forbidden"), [
    ("Rust crates", (
        "`ndarray`", "`volas::directive::{parse, execute}`", "`volas::IndicatorOptions`",
        "`volas::LiveFrame`", "`volas::compute::window`", "`WindowRequest`",
        "`&Column`", "`&mut MemoryBudget`", "`Clock::Observations`",
        "`MemoryBudget::host_default()`", "`#[doc(hidden)]`", "not part of the documented API",
    ), (
        "volas_compute::", "volas::compute::indicators", "volas::compute::kernels",
        "IndicatorCodec", "ema_cascade_step", "rolling_mean_std",
    )),
    ("Rust crates", (
        "`volas::core`", "`volas::Column`", "`volas::DataFrame`", "`volas::Series`",
        "`volas::LiveFrame`", "`volas::directive`", "`volas::compute::window`",
        "`volas::time`", "depend only on `volas`",
    ), (
        "volas_core::", "`volas_core`",
    )),
    ("Rust crates", (
        "`ColumnView`", "`.view()`", "`Series::new`", "`Result<Self>`",
        "`name()`", "`data()`", "`index()`",
    ), ()),
    ("Rust crates", (
        "`chrono`", "`chrono-tz`", "`thiserror`", "`Copy`", "`Clone`",
        "`Tz::Named`", "`TZDIR`", "`Tz::parse`", "`Tz::fixed`",
    ), (
        "Tz::from_tzif", "Arc<ZoneRules>",
    )),
    ("Python package", ("`tzdata`", "runtime dependency", "`zoneinfo.TZPATH`"), ()),
], ids=["compute-kernels", "umbrella-core", "column-and-series", "rust-time-zone", "python-tzdata"])
def test_migration_guide_covers_breaking_changes(section, details, forbidden):
    migration = (DOCS / "migration-3-to-4.md").read_text()
    focused = migration.split(f"\n## {section}\n", 1)[1].split("\n## ", 1)[0]
    assert not (missing := [detail for detail in details if detail not in focused]), missing
    assert not (leaked := [item for item in forbidden if item in focused]), leaked


@pytest.mark.parametrize(("area", "details", "forbidden"), [
    ("Indicator evaluation and resume", (
        "`(Vec<f64>, Vec<f64>)`",
        "raw kernel modules",
        "`volas::directive::{parse, execute}`",
        "`volas::IndicatorOptions`",
        "`volas::LiveFrame`",
        "Recapture persisted 3.x state",
    ), (
        "volas_compute::",
        "IndicatorCodec",
        "advance_row",
        "advance_words",
        "write_words",
        "volas::compute::indicators",
        "volas::compute::kernels",
    )),
    ("Legacy Rust directive helpers", (
        "`execute_refresh`", "`execute_resume_one`", "`execute_resume_one_node`",
        "`execute_resume_default_series`", "`execute_resume_default_series_one`",
        "`execute_resume_value`", "removed",
        "`volas::directive::execute`", "`volas::LiveFrame`",
    ), (
        "exec::execute_resume", "refresh_frame", "volas_directive::",
    )),
    ("Candle inputs and EMA cascades", (
        "equal OHLC column lengths", "`VolasError::Shape`",
        "Multi-stage EMA directives", "first seed",
    ), (
        "volas_compute::indicators", "volas_compute::IndicatorCodec",
    )),
    ("Cached Rust state and checkpoints", (
        "`volas::LiveFrame`", "`LiveFrame::install_computed`",
        "`LiveFrame::refresh_cached`", "`&mut MemoryBudget`",
        "Internal checkpoint and state-buffer types are not part of the documented API",
    ), (
        "volas_directive::", "volas_compute::",
    )),
    ("Rust computed columns", (
        "`volas::LiveFrame`",
        "`volas::directive::Ast`",
        "`LiveFrame::install_computed(&mut self, name, directive, options, budget) -> std::result::Result<(), ServiceError>`",
        "`LiveFrame::bounded`",
        "`VolasError::Overflow`",
        "`2^53`",
    ), (
        "volas_directive::",
        "set_computed",
        "publish_computed",
        "advance_computed",
        "with_continuation",
        "compact_tail",
    )),
    ("Rust cached column refresh", (
        "`LiveFrame::refresh_cached(&mut self, only: Option<&str>, budget: &mut MemoryBudget) -> std::result::Result<RefreshOutcome, ServiceError>`",
        "`outcome.changed`",
    ), ()),
    ("Core table and error APIs", (
        "`volas::DataFrame`",
        "`DataFrame::set_column`",
        "`VolasError::Io(_)`",
        "`volas::LiveFrame`",
        "`CombineOp::name`",
    ), (
        "join_lossless", "top_positions", "Column::{neg", "volas::time::Agg",
    )),
    ("Names of cumulative indexes", (
        "The first aggregate row uses the destination index name",
        "keeps its index name when it starts a later period",
    ), ()),
    ("Command and subcommand spelling", (
        "`MACD.SIGNAL`", "`macd.signal`", "ASCII", "Column names remain case-sensitive",
    ), ()),
], ids=[
    "raw-option", "directive-range", "raw-extents", "cached-state",
    "computed-result", "cached-refresh", "lossless-join", "index-name", "subcommand-case",
])
def test_migration_guide_describes_current_rust_continuation_calls(area, details, forbidden):
    migration = (DOCS / "migration-3-to-4.md").read_text()
    row = next((line for line in migration.splitlines() if line.startswith(f"| {area} |")), "")
    assert row, f"missing migration row for {area}"
    assert not (missing := [detail for detail in details if detail not in row]), missing
    assert not (leaked := [item for item in forbidden if item in migration]), leaked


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

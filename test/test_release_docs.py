from pathlib import Path
import re

import numpy as np
import pytest

import volas


DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_mode_directive_documents_the_full_window_missing_rule():
    values = volas.DataFrame({"close": [1., 1., float("nan"), 1., 2., 1.]})["mode:3"].to_list()
    np.testing.assert_equal(values, [np.nan, np.nan, np.nan, np.nan, np.nan, 1.])
    text = (DOCS / "indicators-tradingview.md").read_text()
    mode = text.split('id="indicator-mode"', 1)[1].split("\n## ", 1)[0]
    body = " ".join(mode.split())
    assert "Missing cells are ignored" not in body
    assert re.search(r"window containing a missing value yields `NaN`", body)
    assert "](indicator-inputs.md)" in body


@pytest.mark.parametrize(("section", "details"), [
    ("Rust crates", ("`ndarray`", "`ArrayView1<f64>`", "`&[f64]`", "`Vec<f64>`",
                     "`sma`", "`rolling_std`", "`rolling_mean_std`", "`origin`",
                     "`ema_cascade_step`", "`k: f64`", "`period: usize`", "`volas_compute::raw`")),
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

"""The public documentation is an oracle and must agree with the runtime.

  1. coverage — every public class and key method is documented somewhere.
  2. promises — the documentation's headline behavioural claims (the NA model,
                the guard claims) are pinned directly to the runtime.
  3. removals — a removed API leaves no dangling documentation reference.

The fenced Python examples themselves are executed by `test_doc_examples.py`,
on every page and in both languages.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from inspect import Parameter, signature
from pathlib import Path
import tomllib

import pytest

import volas
from test.test_doc_examples import doc_pages

_REPO = Path(__file__).resolve().parent.parent


def _doc_text():
    return "\n".join((_REPO / page).read_text(encoding="utf-8") for page in doc_pages())


# --- 1. coverage: doc ⊇ public API -----------------------------------------
def test_core_classes_documented():
    text = _doc_text()
    for cls in ("DataFrame", "Series", "Timestamp", "TimeFrame", "volas.NA"):
        assert cls in text, f"public surface {cls} is undocumented (doc ⊇ API)"


def test_key_methods_documented():
    text = _doc_text()
    for m in ("fillna", "astype", "to_numpy", "to_pandas", "cumulate", "isna", "exec"):
        assert m in text, f"method {m} is undocumented"


def test_top_level_functions_have_reference_entries():
    page = (_REPO / "docs/functions.md").read_text(encoding="utf-8")
    headings = set(re.findall(r"^## (\w+)\(", page, re.MULTILINE))
    exported_functions = {name for name in volas.__all__ if callable(getattr(volas, name))
                          and not isinstance(getattr(volas, name), type)}
    assert headings >= exported_functions


# --- 2. description-O consistency: the docs' headline behavioural promises ---
# The values the PANDAS-DIFFERENCES / README transcripts show are prose (the
# example runner does not compare them), so the promises they make are pinned
# directly to the runtime here.
def test_documented_na_model_claims():
    # "int stays int; the hole is volas.NA" (PANDAS-DIFFERENCES).
    s = volas.DataFrame({"qty": [1, None, 3]})["qty"]
    assert s.dtype == "int64"
    assert s.to_list() == [1, volas.NA, 3]
    # Float cells expose NA and valid NaN independently.
    import math
    f = volas.DataFrame({"x": [1.0, None, float("nan"), 3.0]})["x"]
    assert f.to_list()[1] is volas.NA
    assert math.isnan(f.to_list()[2])
    assert f.notna().to_list() == [True, False, True, True]
    assert math.isnan(f.to_numpy()[1])
    # "the +1 survives" where pandas (2**53+1 -> float) loses it.
    big = volas.DataFrame({"x": [2 ** 53 + 1, None]})["x"]
    assert big.to_list()[0] == 2 ** 53 + 1


def test_documented_guard_claims():
    # "an extra column is rejected so data is never silently dropped".
    with pytest.raises(ValueError):
        volas.DataFrame({"x": [1.0]}).append(volas.DataFrame({"x": [2.0], "z": [9.0]}))
    # reductions skip NA: documented `sum() -> 4` for [1, NA, 3].
    assert volas.DataFrame({"x": [1, None, 3]})["x"].sum() == 4


# --- 3. removals: doc must not outlive the API --------------------
def test_remove_candidates_doc_state():
    """`unify` and `tolist` are removed: the docs must not retain dangling
    references to them."""
    text = _doc_text()
    assert "tf.unify" not in text and ".unify(" not in text, "dangling unify doc reference"
    # NumPy arrays and masks have their own tolist method.
    native_calls = r"\.(?:to_numpy\([^()\n]*\)|to_masked_array\(\)\.mask)\.tolist\("
    assert ".tolist(" not in re.sub(native_calls, "", text), "dangling tolist doc reference"


def test_talib_parity_table_rows_have_a_talib_original():
    """The 'TA-Lib-compatible directives' table is strictly upstream
    correspondences: every row's `TA-Lib original` column must name a real
    TA-Lib function — a `—` placeholder means a volas-native command was
    appended to the wrong section (it belongs under 'Built-in Commands for
    Statistics')."""
    table = (_REPO / "docs" / "indicators-talib.md").read_text()
    offenders = [
        line.split("|")[1].strip()
        for line in table.splitlines()
        if line.startswith("| `") and line.split("|")[2].strip() in ("—", "-", "")
    ]
    assert not offenders, f"native commands in the TA-Lib parity table: {offenders}"


def test_migration_table_keeps_the_arithmetic_recovery_column():
    text = (_REPO / "docs/migration-3-to-4.md").read_text()
    table = text[text.index("| Arithmetic at risk |"):].split("\n\n", 1)[0]
    widths = [line.count("|") - 1 for line in table.splitlines()]
    assert set(widths) == {3}, f"table renderer uses {widths[0]} columns for rows {widths[2:]}"


@pytest.mark.parametrize("language", ["README.md", "README.zh-CN.md"])
def test_rust_guide_names_the_owning_crate_for_lower_level_symbols(language):
    path = _REPO / "crates/volas" / language
    symbols = (
        "volas::time::FormingBar",
        "volas::directive::LiveFrame",
        "volas::CombineOp",
        "volas::compute::window",
        "volas::directive::parse",
        "#[doc(hidden)]",
    )
    text = path.read_text()
    missing = [symbol for symbol in symbols if symbol not in text]
    assert not missing, f"{path.name} is missing documented facade paths: {missing}"
    subcrate_paths = re.findall(
        r"\bvolas_(?:core|compute|directive|time|io|numeric|arrow)::\S+", text
    )
    assert not subcrate_paths, f"{path.name} must not expose internal sub-crate paths: {subcrate_paths}"
    hidden = [
        item for item in ("Bitmap", "bind_frame", "types::Form") if item in text
    ]
    assert not hidden, f"{path.name} must not document hidden/internal items: {hidden}"


@pytest.mark.parametrize("page", ["dataframe-api", "series-api", "interop"])
def test_public_markdown_uses_links_that_github_can_render(page):
    text = (_REPO / f"docs/{page}.md").read_text()
    assert not re.search(r"\{ref\}`|^\([\w-]+\)=$", text, re.MULTILINE)


def test_dataframe_reference_has_a_series_arrow_import_section():
    text = (_REPO / "docs/dataframe-api.md").read_text()
    assert re.search(r"^### Series\.from_arrow\b", text, re.MULTILINE)
    assert "(series-api.md#seriesfrom_arrow)" in text


def test_chinese_readme_describes_naive_and_aware_datetime_labels():
    naive = volas.DataFrame({"close": [1.0]}, index=[datetime(2026, 1, 1)])
    aware = volas.DataFrame({"close": [1.0]}, index=[datetime(2026, 1, 1, tzinfo=timezone.utc)])
    assert naive.tz is None and aware.tz is not None
    section = (_REPO / "README.zh-CN.md").read_text().split("\n## 时区\n", 1)[1].split("\n## ", 1)[0]
    assert "默认是 UTC" not in section
    assert "naive" in section and "`tz=None`" in section


def test_chinese_readme_explains_missing_directive_booleans():
    df = volas.DataFrame({"close": [None, float("nan"), 1.0]})
    assert df["close > 0"].to_list() == [volas.NA, False, True]
    assert df["(close > 0) & 0"].to_list() == [False, False, False]
    assert df["(close > 0) | 1"].to_list() == [True, True, True]
    readme = (_REPO / "README.zh-CN.md").read_text()
    operators = readme.split("\n#### 运算符\n", 1)[1].split("\n## ", 1)[0]
    assert "`volas.NA`" in operators and "Kleene" in operators
    assert ".fillna(False)" in operators and "na_value=" in operators
    assert "比较与逻辑" in readme.split("\n## 缺失值（`volas.NA`）\n", 1)[1]


@pytest.mark.parametrize("page", ["docs/functions.md", "README.zh-CN.md"])
def test_csv_signature_documents_the_runtime_delimiter_position(page):
    heading = re.search(r"^#+ read_csv\(([^\n]+)\)", (_REPO / page).read_text(), re.M)[1]
    params = list(signature(volas.read_csv).parameters)
    assert heading.split(", delimiter=None,")[0].endswith("sep=None")
    assert params.index("delimiter") == params.index("sep") + 1


@pytest.mark.parametrize("page,cls", [
    ("docs/dataframe-api.md", volas.DataFrame),
    ("docs/series-api.md", volas.Series),
    ("docs/zh-CN/interop.md", volas.DataFrame),
    ("docs/zh-CN/interop.md", volas.Series),
])
def test_arrow_import_signatures_show_copy_and_max_bytes_as_keyword_only(page, cls):
    parameters = signature(cls.from_arrow).parameters
    assert all(parameters[name].kind == Parameter.KEYWORD_ONLY for name in ("copy", "max_bytes", "nan_to_na"))
    assert re.search(rf"{cls.__name__}\.from_arrow\([^()\n]+, \*, copy=False, max_bytes=None, nan_to_na=None\)",
                     (_REPO / page).read_text())


def test_migration_names_the_rust_statistics_owner():
    text = (_REPO / "docs/migration-3-to-4.md").read_text()
    rust_section = text.split("\n## Rust crates\n", 1)[1].split("\n## ", 1)[0]
    intro = rust_section.split("\n### ", 1)[0]
    assert "`volas-numeric`" in intro
    assert "`#[doc(hidden)]`" in intro
    assert "not part of the documented API" in intro
    assert "`volas::compute::window`" in rust_section
    assert "`WindowRequest`" in rust_section
    assert "volas_numeric::" not in text
    assert "Depend on volas-numeric" not in text


def test_compute_crate_documentation_names_the_core_dependency():
    root = _REPO / "crates/volas-compute"
    assert "volas-core" in tomllib.loads((root / "Cargo.toml").read_text())["dependencies"]
    docs = (root / "src/lib.rs").read_text()
    assert "This crate has no dependencies" not in docs and "`volas-core`" in docs


@pytest.mark.parametrize("page", ["docs/pandas-compatibility.md", "README.zh-CN.md"])
def test_missing_value_guides_link_directly_to_numpy_export_rules(page):
    text = (_REPO / page).read_text()
    assert "sections above." not in text and "见上文 `df.to_numpy`" not in text
    assert "见其专属小节" not in text
    assert re.search(r"\]\([^\n)]+#dfto_numpy[^\n)]*\)", text)
    assert re.search(r"\]\([^\n)]+#seriesto_numpy[^\n)]*\)", text)


def test_development_guide_names_the_current_build_manifest_schema():
    from scripts.build_release import MANIFEST_SCHEMA

    text = (_REPO / "DEVELOPMENT.md").read_text()
    assert f"Schema {MANIFEST_SCHEMA} manifests" in text


def test_benchmark_guide_names_the_branch_built_by_pages():
    import yaml

    pages = yaml.safe_load((_REPO / ".github/workflows/pages.yml").read_text())
    branch, = pages[True]["push"]["branches"]
    assert f"weekly from `{branch}`" in (_REPO / "benchmarks/README.md").read_text()

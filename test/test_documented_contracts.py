"""User-facing examples and descriptions agree with the runtime."""

import ast
import contextlib
import io
import re

import numpy as np
import pandas as pd
import pytest
import volas

from test.test_doc_examples import _FENCE, _REPO, doc_pages, python_blocks


@pytest.mark.parametrize("page", ["README.zh-CN.md", "docs/functions.md"])
def test_epoch_example_preserves_the_instant(page):
    source = next(source for _, _, source in python_blocks(page)
                  if "df.set_index('time')" in source and "unit='s'" in source)
    # One winter instant suffices to detect the five-hour reinterpretation.
    values = {"df": volas.DataFrame({"time": [1704187800], "close": [100.]})}
    exec(source, values)
    assert values["df"].tz == "America/New_York"
    assert values["df"].index.view("int64").tolist() == [1704187800000000000]


@pytest.mark.parametrize(("page", "heading"), [
    ("README.zh-CN.md", "### to_datetime"),
    ("docs/functions.md", "## to_datetime"),
])
def test_fractional_second_documentation_matches_round_trip_precision(page, heading):
    text = (_REPO / page).read_text(encoding="utf-8")
    section = text.split(heading, 1)[1].split("\n" + heading.split()[0] + " ", 1)[0]
    # The last three digits distinguish truncation from a lossless round-trip.
    stamp = volas.Timestamp("2024-01-01 00:00:00.123456789")
    for directive, suffix, delta in [("%f", "123456", -789), ("%9f", "123456789", 0)]:
        fmt = f"%Y-%m-%d %H:%M:%S.{directive}"
        formatted = stamp.strftime(fmt)
        assert formatted == f"2024-01-01 00:00:00.{suffix}"
        assert volas.to_datetime([formatted], format=fmt)[0].value - stamp.value == delta
    assert re.search(r"`%f`[^。]*(?:six (?:fractional )?digits|六位)", " ".join(section.split()))
    assert "`%9f`" in section and "`%.f`" in section


@pytest.mark.parametrize("page", ["docs/cumulation.md", "docs/zh-CN/cumulation.md"])
def test_cumulation_tutorial_prints_the_shown_tables(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = (_REPO / page).read_text(encoding="utf-8")
    namespace = {"read_csv": volas.read_csv}
    blocks = list(_FENCE.finditer(text))
    tables = []
    for block, following in zip(blocks, blocks[1:]):
        if block.group(3):
            exec(block.group(4), namespace)
        elif block.group(1) == "py":
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                exec(block.group(2), namespace)
            if "print(" in block.group(2):
                assert following.group(1) == "", f"{page}: missing table after print"
                actual = "\n".join(line.rstrip() for line in printed.getvalue().splitlines())
                tables.append((actual, following.group(2).rstrip("\n")))
                if len(tables) == 6:
                    break
    assert len(tables) == 6
    mismatches = [(i, actual, expected) for i, (actual, expected) in enumerate(tables, 1)
                  if actual != expected]
    assert not mismatches


@pytest.mark.parametrize("page", [
    page for page in doc_pages() if "zh-CN" in page
])
def test_chinese_prose_has_no_soft_line_breaks(page):
    text = (_REPO / page).read_text(encoding="utf-8")
    prose = _FENCE.sub(lambda match: "\n" * match.group().count("\n"), text)
    prose = re.sub(r"(?m)^#{1,6} .+$", "", prose)
    matches = list(re.finditer(r"[\u3400-\u9fff，。！？、；：]\n(?=[\u3400-\u9fffA-Za-z0-9])", prose))
    assert not [(page, prose.count("\n", 0, match.start()) + 1) for match in matches]


@pytest.mark.parametrize("name", ["DataFrame", "Series", "Timestamp"])
def test_public_stub_methods_have_runtime_documentation(name):
    filename = "volas/_timestamp.pyi" if name == "Timestamp" else "volas_rs.pyi"
    stub = ast.parse((_REPO / filename).read_text(encoding="utf-8"))
    cls = next(node for node in stub.body if isinstance(node, ast.ClassDef) and node.name == name)
    runtime = getattr(volas, name)
    methods = {node.name for node in cls.body
               if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")}
    assert methods
    assert not sorted(method for method in methods if not getattr(runtime, method).__doc__)


def test_dataframe_docstring_describes_the_actual_window_margin():
    # MA needs 49 rows to warm up and 50 rows to resume.
    frame = volas.DataFrame({"close": [1.] * 51}, window=1, max_lookback=["ma:50"])
    assert len(frame) == 1 and frame.ready and frame["ma:50"].to_list() == [1.0]
    assert "margin 50" in volas.DataFrame.__doc__
    text = " ".join((_REPO / "docs/dataframe-api.md").read_text(encoding="utf-8").split())
    assert "cached columns it carries only when their lookback fits the margin" in text
    assert "Recursive caches must also fit their resume reach" in text


def test_integer_index_slice_documentation_accepts_float_bounds():
    frame = volas.DataFrame({"v": [10, 20]}, index=[0, 1])
    assert frame.loc[0.5:1.5]["v"].to_list() == [20]
    assert frame["v"].loc[0.5:1.5].to_list() == [20]
    with pytest.raises(TypeError):
        frame.loc["0":"1"]
    text = " ".join((_REPO / "docs/pandas-compatibility.md").read_text(encoding="utf-8").split())
    assert "such as a string against an integer index" in text
    assert "a string or float against an integer index" not in text


def test_pandas_differences_documents_trailing_linear_interpolation():
    frame = volas.DataFrame({"v": [2., volas.NA]})
    assert frame.interpolate()["v"][1] is volas.NA
    assert frame["v"].interpolate()[1] is volas.NA
    assert pd.Series([2., float("nan")]).interpolate().tolist() == [2., 2.]
    assert frame.interpolate().ffill()["v"].to_list() == [2., 2.]
    nan = volas.DataFrame({"v": [2., float("nan")]})
    for result in (nan.interpolate()["v"], nan["v"].interpolate(), nan.interpolate().ffill()["v"]):
        assert result.notna().to_list() == [True, True]
        assert np.isnan(result.iloc[1])
    differences = (_REPO / "PANDAS-DIFFERENCES.md").read_text(encoding="utf-8")
    assert re.search(r"interpolate\(\).*?trailing.*?ffill\(\)", differences, re.S)
    assert "trailing gaps stay missing" in volas.DataFrame.interpolate.__doc__


def test_pandas_differences_documents_integer_series_positions():
    series = volas.DataFrame({"v": [10, 20]}, index=[1, 0])["v"]
    assert series[0] == 10
    assert series.loc[0] == pd.Series([10, 20], index=[1, 0])[0] == 20
    series[0] = 30
    assert series.to_list() == [30, 20]
    differences = (_REPO / "PANDAS-DIFFERENCES.md").read_text(encoding="utf-8")
    assert re.search(r"Series\[int\].*?position.*?s\.loc\[k\]", differences, re.S)


def test_chinese_readme_documents_derived_frames_and_directive_identity():
    text = (_REPO / "README.zh-CN.md").read_text(encoding="utf-8")
    paragraph = next(line for line in text.splitlines() if "#derived-frames" in line)
    assert "连续" in paragraph and "续算" in paragraph and "新序列" in paragraph
    assert "`ema:2`" in text and "`EMA:02`" in text

import re
from os.path import relpath
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _read(source: str) -> str:
    return (ROOT / source).read_text(encoding="utf-8")


def _section(source: str, heading: str) -> str:
    _, found, body = _read(source).partition(f"\n{heading}\n")
    assert found, f"{source} is missing {heading}"
    level = len(heading.split(maxsplit=1)[0])
    lines = body.splitlines(keepends=True)
    fenced = False
    for position, line in enumerate(lines):
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and re.match(rf"^#{{1,{level}}} ", line):
            return "".join(lines[:position])
    return body


def _link_target(source: str, target: str, heading: str) -> str:
    anchor = heading.lstrip("# ").lower().replace(" ", "-")
    if source == "README.md":
        return f"https://github.com/kaelzhang/volas/blob/main/{target}#{anchor}"
    path = Path(relpath(ROOT / target, (ROOT / source).parent)).as_posix()
    return f"{path}#{anchor}"


def test_series_operator_documentation_links_to_one_rule():
    target = "docs/series-api.md"
    heading = "## Bitwise operators"
    for source in ("README.md", "pandas-differences/construction-and-dtypes.md"):
        text = " ".join(_read(source).split())
        assert re.search(
            r"(?:NaT scalars? raises? `TypeError` in arithmetic (?:or|and) "
            r"bitwise operations with non-datetime columns"
            r"|on non-datetime columns it raises `DTypeError` \([^\)]*`TypeError`[^\)]*\) "
            r"across [^.]*arithmetic, bitwise operations, and comparisons)",
            text,
        ), source
        assert f"]({_link_target(source, target, heading)})" in text, source

    source = "README.zh-CN.md"
    missing = _section(source, "## 缺失值（`volas.NA`）")
    assert "整数位运算和一元 `~` 传播缺失值" in missing
    assert "`&` / `|` / `^` 的布尔结果遵循 Kleene 三值逻辑" in missing
    assert "浮点、文本和 datetime 列及这些类型的非缺失标量抛出 `TypeError`" in missing
    assert "布尔与整数混用也会抛出 `TypeError`" in missing
    assert "算术、位运算与比较均抛出 `DTypeError`（`TypeError`）" in missing
    assert "指令逻辑运算遵循 [Kleene 三值逻辑](#运算符)" in missing
    assert f"]({_link_target(source, target, heading)})" in missing

    migration = _section(
        "docs/migration-3-to-4.md",
        "### Python-object exports price boxed memory analytically",
    )
    now = re.search(r"^- Now: [^\n]+(?:\n {2}[^\n]+)*", migration, re.MULTILINE)
    assert now
    now_text = " ".join(now[0].split())
    assert re.search(
        r"analytical boxed-object size estimates \(`sys\.getsizeof`",
        now_text,
    )
    assert re.search(
        r"Exports work under any Python allocator, including while `tracemalloc` "
        r"is active and under CPython 3\.13's `mimalloc`",
        now_text,
    )
    assert _section(target, heading).strip()


def test_cumulation_entry_links_resolve_directly_to_its_contract():
    target = "docs/cumulation.md"
    heading = "## Live cumulation API"
    for source, label in (
        ("README.md", "Live cumulation"),
        ("pandas-differences/indicators-and-cumulation.md", "live cumulation"),
    ):
        assert f"[{label}]({_link_target(source, target, heading)})" in _read(source), source

    contract = " ".join(_section(target, heading).split())
    assert (
        "One append of multiple fine bars commits the entire batch together. "
        "A rejected bar leaves the frame, cached directives and open period unchanged."
    ) in contract
    assert "A same-period append that raises `MemoryError` also leaves them unchanged." in contract

"""A README published to a package registry is rendered away from the repository.

PyPI and crates.io show the README named by a manifest on their own pages, where
a path relative to the repository (`docs/social.png`, `INDICATORS.md`,
`#installation`) resolves to nothing: a broken image or a dead link. Every link
and image target of such a README is therefore an absolute URL.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
_ABSOLUTE = re.compile(r"(?:https?://|mailto:)\S")
_FENCE = re.compile(r"^(```|~~~).*?^\1[ \t]*$", re.S | re.M)
_CODE_SPAN = re.compile(r"(`+)(?!`).*?(?<!`)\1(?!`)", re.S)
_INLINE = re.compile(r"\]\(\s*<?([^)\s>]*)>?(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)")
_DEFINITION = re.compile(r"^ {0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s|$)", re.M)
_HTML = re.compile(r"<[a-zA-Z][^>]*?\b(?:href|src)\s*=\s*[\"']?([^\"'\s>]*)")


def registry_readmes():
    """The README each published manifest names, as repository-relative paths."""
    project = tomllib.loads((_REPO / "pyproject.toml").read_text())["project"]
    found = {project["readme"]}
    for manifest in sorted((_REPO / "crates").glob("*/Cargo.toml")):
        readme = tomllib.loads(manifest.read_text())["package"].get("readme")
        if isinstance(readme, str):
            found.add((manifest.parent / readme).relative_to(_REPO).as_posix())
    return sorted(found)


def relative_targets(markdown):
    """Every link / image target of `markdown` that is not an absolute URL."""
    prose = _CODE_SPAN.sub("", _FENCE.sub("", markdown))
    targets = [m.group(1) for pattern in (_INLINE, _DEFINITION, _HTML)
               for m in pattern.finditer(prose)]
    return [target for target in targets if not _ABSOLUTE.match(target)]


def test_the_registry_readmes_are_the_published_ones():
    assert registry_readmes() == [
        "README.md",
        "crates/volas-arrow/README.md",
        "crates/volas-compute/README.md",
        "crates/volas-core/README.md",
        "crates/volas-directive/README.md",
        "crates/volas-io/README.md",
        "crates/volas-numeric/README.md",
        "crates/volas-time/README.md",
        "crates/volas/README.md",
    ]


@pytest.mark.parametrize("readme", registry_readmes())
def test_registry_readme_links_are_absolute(readme):
    relative = relative_targets((_REPO / readme).read_text(encoding="utf-8"))
    assert not relative, f"{readme} has relative link or image targets: {relative}"


@pytest.mark.parametrize("markdown,expected", [
    ("[guide](docs/index.md)", ["docs/index.md"]),
    ("![logo](docs/social.png)", ["docs/social.png"]),
    ("[![logo](docs/social.png)](https://example.com)", ["docs/social.png"]),
    ("[install](#installation)", ["#installation"]),
    ("[guide](<docs/index.md> \"title\")", ["docs/index.md"]),
    ("[guide][g]\n\n[g]: docs/index.md", ["docs/index.md"]),
    ('<img src="docs/social.png">', ["docs/social.png"]),
    ("<a href='LICENSE'>MIT</a>", ["LICENSE"]),
    ("[empty]()", [""]),
    ("[site](https://example.com/a.md#x) and <mailto:a@example.com>", []),
    ("![logo](https://example.com/logo.png)", []),
    ("`[code](docs/index.md)` is not a link", []),
    ("```py\ndf[col](x)\ns = '[a](b.md)'\n```\n", []),
])
def test_relative_targets_are_found(markdown, expected):
    assert relative_targets(markdown) == expected


def test_pypi_points_upgrading_users_to_the_migration_guide():
    project = tomllib.loads((_REPO / "pyproject.toml").read_text())["project"]
    migration = "https://github.com/kaelzhang/volas/blob/main/docs/migration-3-to-4.md"
    assert project["urls"]["Changelog"] == migration
    install = (_REPO / project["readme"]).read_text().split("## Installation\n")[1].split("\n## ")[0]
    assert migration in install


def test_pypi_introduction_keeps_rust_validity_details_in_the_crate_guide():
    project = tomllib.loads((_REPO / "pyproject.toml").read_text())["project"]
    introduction = (_REPO / project["readme"]).read_text().split("\n## ")[0]
    assert "Rust validity reads check row bounds." not in introduction
    chinese_intro = (_REPO / "README.zh-CN.md").read_text().split("\n## ")[0]
    assert "Rust 的有效性读取会检查行下标。" not in chinese_intro

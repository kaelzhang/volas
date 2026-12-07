"""Every fenced Python example in the public documentation is executed.

A page is read top to bottom, so its examples run in order in one namespace
that starts from `_page_namespace()`: `volas` and its public names, `np`, and
`df`, a one-minute OHLCV frame with a datetime index (the frame the pages call
`df` without building it; `sample_bars()` builds a fresh one). An example may
use names an earlier example on the same page defined.

Rules, applied to every ```py / ```python block of every page:

- a plain block runs statement by statement and no statement may raise, except
  a statement whose own trailing comment starts with an exception class name
  (`df.loc[0:5]   # KeyError: ...`): that statement must raise that exception;
  a `try` statement with handlers and no `else` must raise in its body, because
  an example that catches an exception documents that it is raised;
- a `>>>` transcript runs example by example; an example whose shown output is
  an exception line (`TypeError: ...`) or a traceback must raise that
  exception, every other example must not raise. Shown values are prose and
  are not compared;
- a block preceded by the line `<!-- doc-example: illustrative -->` is not
  executed: it needs something a reader supplies (a data file, a feed, a
  third-party package that is not a test dependency) or is a signature, not a
  program.

Where an example is worth executing, the page states what it assumes a reader
already has (a CSV file, the next bar) in a hidden block that runs like a plain
block at its place on the page:

    <!-- doc-example: setup
    new_bar = DataFrame({...})
    -->
"""

from __future__ import annotations

import ast
import contextlib
import doctest
import functools
import io
import os
import re
import tempfile
import tokenize
from pathlib import Path

import numpy as np
import pytest

import volas

_REPO = Path(__file__).resolve().parent.parent
_ILLUSTRATIVE = "<!-- doc-example: illustrative -->"
_FENCE = re.compile(r"^```(\w*)[^\n]*\n(.*?)^```[ \t]*$|^<!-- doc-example: (setup)\n(.*?)^-->[ \t]*$",
                    re.S | re.M)
_EXPECTED_IN_COMMENT = re.compile(r"#\s*([A-Z]\w*(?:Error|Exception))\b")
_EXPECTED_IN_OUTPUT = re.compile(r"(?:[\w.]*\.)?([A-Z]\w*(?:Error|Exception))\b")
_RAN = "_doc_example_try_body_ran"


def doc_pages():
    """Every public Markdown page, found by location so a new page is covered."""
    pages = sorted(_REPO.glob("*.md"))
    pages += sorted((_REPO / "pandas-differences").glob("*.md"))
    pages += sorted(p for p in (_REPO / "docs").rglob("*.md") if "_build" not in p.parts)
    pages += sorted((_REPO / "crates").glob("*/README*.md"))
    pages += [_REPO / "examples" / "README.md", _REPO / "benchmarks" / "README.md"]
    return [p.relative_to(_REPO).as_posix() for p in pages if p.exists()]


def python_blocks(page):
    """(line of the opening fence, illustrative?, source) of each Python block
    and each hidden setup block, in page order."""
    text = (_REPO / page).read_text(encoding="utf-8")
    out = []
    for m in _FENCE.finditer(text):
        before = text[:m.start()].splitlines()
        if m.group(3):
            out.append((len(before) + 1, False, m.group(4)))
        elif m.group(1) in ("py", "python"):
            illustrative = bool(before) and before[-1].strip() == _ILLUSTRATIVE
            out.append((len(before) + 1, illustrative, m.group(2)))
    return out


def sample_bars():
    """600 one-minute OHLCV bars with a datetime index."""
    rng = np.random.default_rng(7)
    n = 600
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.3, n))
    open_ = np.concatenate(([100.0], close[:-1]))
    spread = np.abs(rng.normal(0.0, 0.2, n))
    start = np.datetime64("2024-01-02T09:30", "ns")
    return volas.DataFrame({
        "open": open_,
        "high": np.maximum(open_, close) + spread,
        "low": np.minimum(open_, close) - spread,
        "close": close,
        "volume": rng.integers(1_000, 5_000, n).astype("float64"),
    }, index=start + np.arange(n) * np.timedelta64(1, "m"))


def _page_namespace():
    ns = {name: getattr(volas, name) for name in volas.__all__}
    ns.update(volas=volas, np=np, df=sample_bars(), sample_bars=sample_bars)
    return ns


def _raised(run):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            run()
    except Exception as error:  # noqa: BLE001 - the examples may raise anything
        return error
    return None


def _judge(error, expected, what):
    """One problem line, or None when the outcome is the documented one."""
    if error is None and expected is None:
        return None
    if error is None:
        return f"{what}: documented to raise {expected}, but it ran"
    got = [c.__name__ for c in type(error).__mro__]
    if expected in got:
        return None
    shown = f"{type(error).__name__}: {error}"
    if expected is None:
        return f"{what}: raised {shown}"
    return f"{what}: documented to raise {expected}, raised {shown}"


def _plain_problems(source, where, ns):
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"{where}: not valid Python ({error.msg}, block line {error.lineno})"]
    comments = {}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            comments[tok.start[0]] = tok.string
    problems = []
    for node in tree.body:
        if isinstance(node, (ast.Try, ast.With, ast.For, ast.While, ast.If,
                             ast.FunctionDef, ast.ClassDef)):
            expected = None
        else:
            found = _EXPECTED_IN_COMMENT.match(comments.get(node.end_lineno, ""))
            expected = found.group(1) if found else None
        catches = isinstance(node, ast.Try) and node.handlers and not node.orelse
        if catches:      # an example that catches an exception documents that it is raised
            node.body.append(ast.parse(f"{_RAN} = True").body[0])
            ast.fix_missing_locations(node)
        code = compile(ast.Module([node], []), where, "exec")
        text = source.splitlines()[node.lineno - 1].strip()
        what = f"{where} (block line {node.lineno}) `{text}`"
        problem = _judge(_raised(lambda: exec(code, ns)), expected, what)
        if problem is None and catches and ns.pop(_RAN, False):
            problem = f"{what}: the `try` body is documented to raise, but it ran"
        if problem:
            problems.append(problem)
    return problems


def _transcript_problems(source, where, ns):
    problems = []
    for example in doctest.DocTestParser().get_examples(source):
        first = example.want.strip().splitlines()[0] if example.want.strip() else ""
        if example.exc_msg is not None:
            first = example.exc_msg
        found = _EXPECTED_IN_OUTPUT.match(first)
        expected = found.group(1) if found else None
        try:
            code = compile(example.source, where, "single")
        except SyntaxError as error:
            problems.append(f"{where}: not valid Python ({error.msg}) `{example.source.strip()}`")
            continue
        problem = _judge(_raised(lambda: exec(code, ns)), expected,
                         f"{where} (block line {example.lineno + 1}) `{example.source.strip()}`")
        if problem:
            problems.append(problem)
    return problems


@functools.lru_cache(maxsize=None)
def _page_results(page):
    """{fence line: problems} for the executed blocks of one page, run in order."""
    ns = _page_namespace()
    results = {}
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)
        try:
            for line, illustrative, source in python_blocks(page):
                if illustrative:
                    continue
                check = _transcript_problems if ">>>" in source else _plain_problems
                results[line] = check(source, f"{page}:{line}", ns)
        finally:
            os.chdir(cwd)
    return results


_BLOCKS = [(page, line) for page in doc_pages()
           for line, illustrative, _ in python_blocks(page) if not illustrative]


@pytest.mark.parametrize("page,line", _BLOCKS, ids=[f"{p}:{n}" for p, n in _BLOCKS])
def test_doc_example_runs(page, line):
    problems = _page_results(page)[line]
    assert not problems, "\n".join(problems)


def test_every_documentation_page_and_language_is_covered():
    pages = doc_pages()
    for page in ("README.md", "README.zh-CN.md", "INDICATORS.md", "PANDAS-DIFFERENCES.md",
                 "docs/series-api.md", "docs/zh-CN/cumulation.md", "docs/zh-CN/interop.md"):
        assert page in pages
    tracked = {p.relative_to(_REPO).as_posix() for p in (_REPO / "docs").rglob("*.md")
               if "_build" not in p.parts}
    tracked.update(p.relative_to(_REPO).as_posix()
                   for p in (_REPO / "pandas-differences").glob("*.md"))
    assert tracked <= set(pages)


def test_most_examples_are_executed():
    """Illustrative blocks are the exception: the marker cannot quietly become
    the way a page passes."""
    total = sum(len(python_blocks(page)) for page in doc_pages())
    assert total >= 200, f"only {total} Python blocks found: the fence pattern lost blocks"
    assert len(_BLOCKS) >= 0.8 * total, f"{len(_BLOCKS)}/{total} blocks executed"


def test_python_fences_are_recognised_under_both_names(tmp_path, monkeypatch):
    page = tmp_path / "page.md"
    page.write_text("```python\nx = 1\n```\n\n```py\ny = 2\n```\n\n"
                    f"{_ILLUSTRATIVE}\n```py\nz\n```\n\n```sh\nmake\n```\n\n"
                    "<!-- doc-example: setup\nw = 3\n-->\n")
    monkeypatch.setattr(f"{__name__}._REPO", tmp_path)
    assert python_blocks("page.md") == [(1, False, "x = 1\n"), (5, False, "y = 2\n"),
                                        (10, True, "z\n"), (18, False, "w = 3\n")]


@pytest.mark.parametrize("source,fails", [
    ("x = 1\n", False),
    ("1 / 0\n", True),
    ("1 / 0   # ZeroDivisionError: stated\n", False),
    ("1 / 0   # ArithmeticError\n", False),
    ("1 / 0   # KeyError\n", True),
    ("1 + 1   # ZeroDivisionError\n", True),
    ("x = (\n", True),
    ("try:\n    1 / 0\nexcept ZeroDivisionError:\n    pass\n", False),
    ("try:\n    1 + 1\nexcept ZeroDivisionError:\n    pass\n", True),
    ("try:\n    1 + 1\nexcept ZeroDivisionError:\n    pass\nelse:\n    pass\n", False),
    ("try:\n    1 / 0\nexcept KeyError:\n    pass\n", True),
    (">>> 1 / 0\nZeroDivisionError: division by zero\n", False),
    (">>> 1 / 0\nTraceback (most recent call last):\n  ...\nZeroDivisionError: x\n", False),
    (">>> 1 / 0\n0.5\n", True),
    (">>> 1 + 1\nZeroDivisionError: division by zero\n", True),
    (">>> 1 + 1\n2\n", False),
])
def test_the_runner_fails_on_an_undocumented_outcome(source, fails):
    check = _transcript_problems if ">>>" in source else _plain_problems
    assert bool(check(source, "page.md:1", {})) is fails

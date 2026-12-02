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
from pathlib import Path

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
    # "a float hole stays np.nan" (README) — the dtype-specific NA surface.
    import math
    f = volas.DataFrame({"x": [1.0, None, 3.0]})["x"]
    assert math.isnan(f.to_list()[1])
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
    assert ".tolist(" not in text, "dangling tolist doc reference"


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

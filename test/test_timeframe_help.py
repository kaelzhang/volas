import re

import pytest

import volas
import volas_rs


@pytest.mark.parametrize("module", [volas, volas_rs], ids=["volas", "volas_rs"])
def test_timeframe_help_names_existing_python_entry_points(module):
    references = re.findall(
        r"``((?:volas\.|df\.)?\w+)(?:\([^`\n]*\))?``",
        module.TimeFrame.__doc__,
    )
    assert references, "TimeFrame help should name the Python API"

    missing = []
    for reference in references:
        if reference.startswith("df."):
            owner, name = volas.DataFrame, reference.removeprefix("df.")
        elif reference.startswith("volas.") or re.fullmatch(r"[A-Z][a-z]\w*", reference):
            # Bare class names are entry points; period constants and keyword
            # argument names belong to the class and signatures respectively.
            owner, name = volas, reference.removeprefix("volas.")
        else:
            continue
        if not hasattr(owner, name):
            missing.append(reference)

    assert not missing, f"TimeFrame help names missing Python entry points: {missing}"

"""where/mask keep numeric, string, and datetime type domains separate."""

import numpy as np
import pytest

import volas


def test_where_and_mask_reject_cross_domain_aligned_and_scalar_replacements():
    ints = volas.DataFrame({"x": [1, 2]})["x"]
    strings = volas.DataFrame({"s": ["a", "b"]})["s"]
    all_na_strings = volas.DataFrame({"s": [None, None]}, dtype="str")["s"]
    instants = volas.DataFrame({"t": np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[ns]")})["t"]

    all_false = volas.DataFrame({"c": [False, False]})["c"]
    all_true = volas.DataFrame({"c": [True, True]})["c"]

    for source, other in [
        (ints, "x"),
        (ints, strings),
        (ints, all_na_strings),
        (ints, instants),
        (strings, ints),
        (strings, 1),
        (instants, ints),
        (instants, 1),
    ]:
        with pytest.raises(TypeError):
            source.where(all_false, other)
        with pytest.raises(TypeError):
            source.mask(all_true, other)

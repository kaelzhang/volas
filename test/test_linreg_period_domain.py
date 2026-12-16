"""Linear-regression indicator family requires period >= 2 across directive boundaries."""

import numpy as np
import pytest
import volas
from volas import DataFrame

LINREG_FAMILY = (
    "linearreg",
    "linearreg_slope",
    "linearreg_intercept",
    "linearreg_angle",
    "tsf",
)


def _df() -> DataFrame:
    c = np.arange(1.0, 11.0)
    return DataFrame({"close": c})


@pytest.mark.parametrize("name", LINREG_FAMILY)
@pytest.mark.parametrize("period", (0, 1))
def test_linreg_family_rejects_period_below_two(name: str, period: int) -> None:
    directive = f"{name}:{period}"
    df = _df()
    with pytest.raises(volas.DirectiveValueError):
        _ = df[directive]
    with pytest.raises(volas.DirectiveValueError):
        df.exec(directive)
    with pytest.raises(volas.DirectiveValueError):
        volas.directive_lookback(directive)
    with pytest.raises(volas.DirectiveValueError):
        volas.directive_stringify(directive)


@pytest.mark.parametrize("name", LINREG_FAMILY)
def test_linreg_family_accepts_period_two(name: str) -> None:
    directive = f"{name}:2"
    df = _df()
    assert len(df[directive]) == 10
    assert len(df.exec(directive)) == 10
    assert volas.directive_lookback(directive) == 1
    assert volas.directive_stringify(directive) == directive

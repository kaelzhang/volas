"""Persist covered period activity without reloading displaced source rows."""

import pickle

import pytest

from test.exact import assert_exact
from volas import DataFrame
import volas_rs


@pytest.mark.parametrize("matype", [0, 1])
def test_packed_mavp_pickle_restores_dormant_periods_for_a_window_consumer(matype):
    name = f"median:3@(mavp:2,4,{matype}@close,p)"
    prices = [float(row * row + 3) if row in (0, 5, 11, 16) or row >= 29 else None
              for row in range(38)]
    periods = [3.0 if row == 29 else 4.0 if row == 30 else 2.0 for row in range(38)]
    full = DataFrame({"close": prices, "p": periods})
    expected = full.exec(name)
    frame = DataFrame(full.iloc[:28], window=1, max_lookback=[name])
    state = frame.__reduce__()[1][0]
    assert state["version"] == 9 and isinstance(state["continuation"], bytes)
    assert frame._physical_height < 28

    restored = pickle.loads(pickle.dumps(frame))
    assert restored.__reduce__()[1][0]["continuation"] == state["continuation"]
    assert_exact(restored[name], expected[27:28])
    for row in range(28, len(full)):
        restored.append(full.iloc[row:row + 1])
        assert_exact(restored[name], expected[row:row + 1])

    with pytest.raises(ValueError, match="malformed live continuation record"):
        volas_rs._unpickle(dict(state, continuation=state["continuation"][:-1]))

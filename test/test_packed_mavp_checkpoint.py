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
    cached, = state["computed"]
    checkpoint = cached["checkpoint"]
    assert checkpoint["kind"] == "raw"
    assert 16 < checkpoint["binding"]["covered"][1] < 28
    assert len(checkpoint["positions"]) == 1
    (positions, (dtype, words, missing)), *_ = checkpoint["stages"]
    assert positions == [] and dtype == "float64" and missing is None

    restored = pickle.loads(pickle.dumps(frame))
    round_trip = restored.__reduce__()[1][0]["computed"][0]["checkpoint"]
    assert round_trip["stages"][0][1][1].tobytes() == words.tobytes()
    assert_exact(restored[name], expected[27:28])
    for row in range(28, len(full)):
        restored.append(full.iloc[row:row + 1])
        assert_exact(restored[name], expected[row:row + 1])

    forged = dict(checkpoint, stages=[([], (dtype, words[:-1], None)), *checkpoint["stages"][1:]])
    with pytest.raises(ValueError, match="checkpoint"):
        volas_rs._unpickle(dict(state, computed=[dict(cached, checkpoint=forged)]))

"""A failed refresh leaves the entire target cache at its previous version."""

import operator
import pickle

import pytest

from volas import DataFrame


def fulfill(frame, _name):
    frame.fulfill()


@pytest.mark.parametrize("access", [fulfill, operator.getitem, DataFrame.get_column])
@pytest.mark.parametrize("view", ["whole", "tail", "middle", "pickled_middle"])
def test_failed_refresh_keeps_the_cached_column(access, view):
    name = "ema:2"
    frame = DataFrame({"close": [1, 2, 3, 4, 5]})
    frame[name]
    end = 5
    if view == "tail":
        frame = frame.iloc[-1:]
    if view in {"middle", "pickled_middle"}:
        frame = frame.iloc[1:4]
        end = 4
    if view == "pickled_middle":
        frame = pickle.loads(pickle.dumps(frame))

    # Only the first new row can be represented exactly as a float64.
    frame.append(DataFrame({"close": [end + 1, 2**53 + 1]}, index=[end, end + 1]))
    sibling = frame.copy()
    before = pickle.dumps(frame)
    with pytest.raises(OverflowError, match="outside the float64-exact range"):
        access(frame, name)
    assert pickle.dumps(frame) == before
    assert pickle.dumps(sibling) == before

    frame.append(DataFrame({"close": [end + 2]}, index=[end + 1]))
    assert frame[name].to_list()[-3:] == [end - 0.5, end + 0.5, end + 1.5]
    assert pickle.dumps(sibling) == before


def test_failed_refresh_keeps_a_lazy_slice_unrestored():
    name = "mavp:2,3,1@close,p"
    frame = DataFrame({"close": list(range(1, 9)), "p": [2] * 8})
    frame[name]
    middle = frame.iloc[2:6]
    middle.append(DataFrame({"close": [7, 2**53 + 1], "p": [2, 2]}, index=[6, 7]))
    before = pickle.dumps(middle)
    assert middle.__reduce__()[1][0]["computed"][0]["state"] is None
    with pytest.raises(OverflowError, match="outside the float64-exact range"):
        middle.fulfill()
    assert pickle.dumps(middle) == before


def test_failed_lead_refresh_keeps_a_short_tail():
    name = "wma:3"
    frame = DataFrame({"close": [1, 2, 3, 4, 5]})
    frame[name]
    tail = frame.iloc[-1:]
    assert tail.__reduce__()[1][0]["lead_rows"] > 0
    tail.append(DataFrame({"close": [6, 2**53 + 1]}, index=[5, 6]))
    before = pickle.dumps(tail)
    with pytest.raises(OverflowError, match="outside the float64-exact range"):
        tail.fulfill()
    assert pickle.dumps(tail) == before


def test_failed_chain_refresh_keeps_its_cached_state():
    name = "ema:2 + ema:3"
    frame = DataFrame({"close": [1, 2, 3, 4, 5]})
    frame[name]
    frame.append(DataFrame({"close": [6, 2**53 + 1]}, index=[5, 6]))
    before = pickle.dumps(frame)
    with pytest.raises(OverflowError, match="outside the float64-exact range"):
        frame.fulfill()
    assert pickle.dumps(frame) == before

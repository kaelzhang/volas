"""Every Series assignment converts values while the target can be read."""

import pytest

from volas import DataFrame


@pytest.mark.parametrize("accessor", ["direct", "iloc", "loc", "iat", "at"])
@pytest.mark.parametrize("protocol", ["__index__", "__float__"])
def test_scalar_conversion_reads_target_and_refuses_mutating_reentry(accessor, protocol):
    values = [10, 20, 35] if protocol == "__index__" else [10., 20., 35.]
    target = DataFrame({"value": values}, index=["a", "b", "c"])["value"]
    container = target if accessor == "direct" else getattr(target, accessor)
    key = "b" if accessor in ("loc", "at") else 1

    def read(self):
        assert target.iat[1] == 20
        with pytest.raises(RuntimeError):
            target[0] = 99
        assert target.iat[0] == 10
        return 27 if protocol == "__index__" else 27.5

    container[key] = type("ReadTarget", (), {protocol: read})()
    expected = [10, 27 if protocol == "__index__" else 27.5, 35]
    assert target.to_list() == expected

    def fail(self):
        assert target.iat[1] == expected[1]
        raise ValueError("conversion stopped")

    with pytest.raises(ValueError, match="conversion stopped"):
        container[key] = type("FailConversion", (), {protocol: fail})()
    assert target.to_list() == expected
    assert target.index.tolist() == ["a", "b", "c"]


def test_direct_mask_assignment_allows_target_reads_and_aliases():
    series = DataFrame({"value": [2, 3, 5]})["value"]
    mask = DataFrame({"mask": [True, False, True]})["mask"]

    class ReadMask:
        def __index__(self):
            assert series.iat[0] == 2
            return 7

    series[mask] = ReadMask()
    assert series.to_list() == [7, 3, 7]
    mask[mask] = False
    assert mask.to_list() == [False, False, False]


@pytest.mark.parametrize("accessor", ["direct", "iloc", "iat"])
@pytest.mark.parametrize("action", ["read", "raise", "mutate"])
def test_positional_assignment_keys_run_under_the_shared_borrow(accessor, action):
    target = DataFrame({"value": [10, 20]}, index=[11, 37])["value"]
    container = target if accessor == "direct" else getattr(target, accessor)

    class Key:
        def __index__(self):
            assert target.iat[0] == 10
            assert target.index.tolist() == [11, 37]
            if action == "mutate":
                # A misplaced key conversion would let this write survive the exception.
                target.iat[0] = 99
                raise ValueError("key stopped after mutating")
            if action == "raise":
                raise ValueError("key stopped")
            return 1

    if action == "read":
        container[Key()] = 37
        assert target.to_list() == [10, 37]
    else:
        error = RuntimeError if action == "mutate" else ValueError
        with pytest.raises(error):
            container[Key()] = 37
        assert target.to_list() == [10, 20]
    assert target.index.tolist() == [11, 37]


@pytest.mark.parametrize("accessor", ["loc", "at"])
@pytest.mark.parametrize("action", ["read", "raise", "mutate"])
def test_datetime_assignment_keys_run_under_the_shared_borrow(accessor, action):
    from datetime import datetime

    import numpy as np

    labels = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[ns]")
    target = DataFrame({"value": [10, 20]}, index=labels)["value"]
    container = getattr(target, accessor)

    class Key(datetime):
        def utcoffset(self):
            assert target.iat[0] == 10
            np.testing.assert_array_equal(target.index, labels)
            if action == "mutate":
                target[0] = 99
                raise ValueError("key stopped after mutating")
            if action == "raise":
                raise ValueError("key stopped")
            return None

    key = Key(2024, 1, 2)
    if action == "read":
        container[key] = 37
        assert target.to_list() == [10, 37]
    else:
        error = RuntimeError if action == "mutate" else ValueError
        with pytest.raises(error):
            container[key] = 37
        assert target.to_list() == [10, 20]
    np.testing.assert_array_equal(target.index, labels)

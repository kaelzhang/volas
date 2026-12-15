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

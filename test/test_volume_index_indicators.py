"""A projected infinity or zero must not replace the volume-index carry."""

import math
import pickle

import numpy as np
import pytest

from volas import DataFrame


@pytest.mark.parametrize(
    "command,exponents,volume,projection",
    [
        ("nvi", [-600, 600, 600, -600], [4.0, 3.0, 3.0, 2.0], math.inf),
        ("pvi", [600, -600, -600, 600], [1.0, 2.0, 2.0, 3.0], 0.0),
    ],
)
def test_volume_index_recovers_after_projected_range_excursions(command, exponents, volume, projection):
    data = {"close": [math.ldexp(1.0, exponent) for exponent in exponents], "volume": volume}
    expected = np.array([1000.0, projection, projection, 1000.0]).view(np.uint64)
    full = DataFrame(data)
    np.testing.assert_array_equal(np.asarray(full.exec(command, dtype="float64")).view(np.uint64), expected)
    np.testing.assert_array_equal(full[command].to_numpy().view(np.uint64), expected)

    for cut in (2, 3):
        for drop_head, restore in ((False, False), (True, False), (False, True), (True, True)):
            frame = DataFrame({name: values[:cut] for name, values in data.items()})
            np.testing.assert_array_equal(frame[command].to_numpy().view(np.uint64), expected[:cut])
            head = int(drop_head)
            if drop_head:
                frame = frame.iloc[head:]
            if restore:
                frame = pickle.loads(pickle.dumps(frame))
            frame.append(DataFrame({name: values[cut:] for name, values in data.items()}))
            np.testing.assert_array_equal(frame[command].to_numpy().view(np.uint64), expected[head:])

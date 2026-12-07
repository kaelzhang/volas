"""Series operations timed over prebuilt float64 inputs."""

import numpy as np
import pytest

from volas import DataFrame


@pytest.mark.parametrize('candidate', ['volas'])
@pytest.mark.parametrize('indicator', ['float_floordiv', 'rolling_median'])
def test_api_series(benchmark, indicator, candidate):
    rng = np.random.default_rng(7)
    if indicator == 'float_floordiv':
        size = 1_000_000
        frame = DataFrame({'left': rng.normal(size=size), 'right': rng.uniform(0.5, 2.0, size=size)})
        left, right = frame['left'], frame['right']
        benchmark(lambda: left // right)
    else:
        series = DataFrame({'value': rng.normal(size=50_000)})['value']
        benchmark(lambda: series.rolling(32).median())

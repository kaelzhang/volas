"""Acceptance of the final review's variance-family probe at every price scale."""

import numpy as np
import pytest

from test.exact import assert_exact
from volas import DataFrame


@pytest.mark.parametrize('exponent', range(498, 514))
def test_directive_dispersion_scales_bitwise_in_batch_live_and_window(exponent):
    rng = np.random.default_rng(0)
    close = np.abs(64 + np.cumsum(rng.normal(scale=1.5, size=400))) + 1
    open_ = close + rng.normal(scale=1, size=len(close))
    normal = dict(close=close, open=open_, high=np.maximum(open_, close) + 1, low=np.minimum(open_, close) - 1)
    scaled = {name: np.ldexp(values, exponent) for name, values in normal.items()}
    degrees = {
        'var:20': 2, 'var:50': 2, 'stddev:20': 1, 'stddev:50': 1,
        'boll.upper:20': 1, 'boll.lower:20': 1, 'bbw:20': 0,
        'correl:20@close,open': 0, 'ttm_squeeze.on': 0,
    }
    ordinary, batch = DataFrame(normal), DataFrame(scaled)
    seed = 20
    prefix = {name: values[:seed] for name, values in scaled.items()}
    live = DataFrame(prefix)
    window = DataFrame(prefix, window=64, max_lookback=list(degrees))
    expected = {}
    for directive, degree in degrees.items():
        with np.errstate(over='ignore'):
            want = np.ldexp(ordinary[directive].to_numpy(dtype='float64'), exponent * degree)
        expected[directive] = want
        assert_exact(batch[directive].to_numpy(dtype='float64'), want, f'{directive} batch')
        for frame in (live, window):
            assert_exact(frame[directive].to_numpy(dtype='float64'), want[:seed], f'{directive} prefix')

    for row in range(seed, len(close)):
        bar = {name: float(values[row]) for name, values in scaled.items()}
        for label, frame in (('live', live), ('window', window)):
            frame.append(bar)
            frame.fulfill()
            for directive, want in expected.items():
                value = np.asarray([frame[directive].iloc[-1]], dtype='float64')
                assert_exact(value, want[row:row + 1], f'{directive} {label} row {row}')

    for label, frame in (('live', live), ('window', window)):
        for directive, want in expected.items():
            values = frame[directive].to_numpy(dtype='float64')
            assert_exact(values, want[-len(values):], f'{directive} {label} final')

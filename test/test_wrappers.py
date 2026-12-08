"""Group E wrapper equivalence — bias / dma are formula-identical to apo / ppo.

bias and dma are dominant China-market names whose formulas reduce exactly to existing
directives: ``bias:N`` ≡ ``ppo:1,N,0`` (close's percentage deviation from its N-period SMA),
and dma's DDD line ≡ ``apo:fast,slow,0`` (fast SMA − slow SMA), with AMA = the M-period SMA of
that line. The wrapper equivalences are checked bit for bit. The composed AMA
projection also has an independent exact rational reference.
"""

from fractions import Fraction

import numpy as np
import pytest

from volas import DataFrame

from test.exact import assert_exact


@pytest.fixture(scope='module')
def df():
    rng = np.random.default_rng(20260609)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 300)))
    return DataFrame({'close': close})


def _bits_equal(a, b):
    assert_exact(a, b)


@pytest.mark.parametrize('n', [6, 12, 24])
def test_bias_equals_ppo(df, n):
    """bias:N is bit-identical to ppo:1,N,0."""
    _bits_equal(df[f'bias:{n}'].to_numpy(), df[f'ppo:1,{n},0'].to_numpy())


def test_bias_default_period(df):
    """bias with no argument uses the China BIAS1 default N=6."""
    _bits_equal(df['bias'].to_numpy(), df['ppo:1,6,0'].to_numpy())


@pytest.mark.parametrize('fast,slow', [(10, 50), (5, 20), (3, 10)])
def test_dma_line_equals_apo(df, fast, slow):
    """dma's DDD line is bit-identical to apo:fast,slow,0; dma.ddd is an alias of it."""
    apo = df[f'apo:{fast},{slow},0'].to_numpy()
    _bits_equal(df[f'dma:{fast},{slow}'].to_numpy(), apo)
    _bits_equal(df[f'dma.ddd:{fast},{slow}'].to_numpy(), apo)


def test_dma_default_periods(df):
    """dma with no arguments uses the China defaults fast=10, slow=50."""
    _bits_equal(df['dma'].to_numpy(), df['apo:10,50,0'].to_numpy())


@pytest.mark.parametrize('fast,slow,m', [(10, 50, 10), (5, 20, 6)])
def test_dma_ama_rounds_the_sma_of_exact_line_values_once(df, fast, slow, m):
    close = [Fraction(value) for value in df['close'].to_list()]
    line = [
        sum(close[end - fast:end]) / fast - sum(close[end - slow:end]) / slow
        for end in range(slow, len(close) + 1)
    ]
    expected = np.full(len(close), np.nan)
    expected[slow + m - 2:] = [float(sum(line[end - m:end]) / m) for end in range(m, len(line) + 1)]
    _bits_equal(df[f'dma.ama:{fast},{slow},{m}'].to_numpy(), expected)


def test_unknown_subcommands_rejected(df):
    """Only the DDD / AMA outputs exist; an unknown sub-command is a directive error."""
    for bad in ['dma.bogus', 'bias.foo']:
        with pytest.raises(Exception):
            df[bad]

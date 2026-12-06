"""Checked matrix exports report exactness and preserve caller-owned buffers."""

import numpy as np
import pytest

from volas import DataFrame, Series, to_datetime


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fill_into_rejects_out_of_domain_datetime_before_writing(dtype):
    # The first epoch outside the float64 domain is one nanosecond past 2**53.
    epoch = 2**53 + 1
    df = DataFrame({"x": [7], "when": to_datetime([epoch], unit="ns")})
    out = np.full((1, 2), -1, dtype=dtype)
    with pytest.raises(TypeError, match=rf'when.*epoch nanoseconds.*{epoch}'):
        df.fill_into(out)

    np.testing.assert_array_equal(out, [[-1, -1]])
    assert df.to_numpy(dtype="int64").tolist() == [[7, epoch]]


def test_fill_into_keeps_exact_datetimes_and_nat():
    edge = 2**53
    df = DataFrame({"when": to_datetime([-edge, None, edge], unit="ns")})
    out = np.empty((3, 1))
    df.fill_into(out)
    np.testing.assert_array_equal(out[:, 0], [-edge, np.nan, edge])


def test_default_export_exact_integer_message():
    df = DataFrame({"x": [2**53 + 1]})
    with pytest.raises(TypeError) as exc:
        df.to_numpy()
    assert str(exc.value) == (
        'cannot export column "x" as float64: int64 value 9007199254740993 '
        'is outside the float64-exact range |x| <= 2^53. '
        "Use dtype='int64' or dtype='object' for exact values"
    )


def test_value_counts_missing_label_message():
    with pytest.raises(ValueError) as exc:
        DataFrame({"x": [1, None]})["x"].value_counts(dropna=False)
    assert str(exc.value) == (
        "value_counts(dropna=False) is unsupported: a volas index has no "
        "missing-label slot; count NA separately via isna().sum()"
    )


@pytest.mark.parametrize(
    ("method", "phrases"),
    [
        (DataFrame.to_numpy, ("2⁵³", "raises", 'dtype="object"')),
        (DataFrame.fill_into, ("2⁵³", "TypeError", "unchanged", "every column")),
        (DataFrame.exec, ("2⁵³", "TypeError")),
        (DataFrame.to_pandas, ("2⁵³", "TypeError", "numpy_nullable")),
        (Series.to_numpy, ("2⁵³", "TypeError")),
        (Series.to_pandas, ("2⁵³", "TypeError", "numpy_nullable")),
    ],
)
def test_export_help_states_the_default_exactness_contract(method, phrases):
    doc = method.__doc__
    assert doc is not None
    for phrase in phrases:
        assert phrase in doc
    assert "all numeric /" not in doc
    assert "contract governs *computation*" not in doc

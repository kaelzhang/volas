"""Regression tests for directive vs execution-time error variant separation.

Directive parse/bind/argument/option/missing-column errors return
``VolasError::Directive`` (mapped to ``DirectiveValueError`` via ``pyerr``),
while execution-time data errors keep their own domain exception classes.
"""

from __future__ import annotations

import pytest

from volas import DataFrame, errors


def test_missing_default_column_raises_directive_value_error():
    df = DataFrame({"open": [1.0, 2.0, 3.0, 4.0, 5.0]})

    with pytest.raises(errors.DirectiveValueError, match=r'column "close" not found') as exc_item:
        _ = df["ema:5"]
    assert isinstance(exc_item.value, errors.DirectiveError)
    assert isinstance(exc_item.value, ValueError)

    with pytest.raises(errors.DirectiveValueError, match=r'column "close" not found') as exc_exec:
        df.exec("ema:5")
    assert isinstance(exc_exec.value, errors.DirectiveError)
    assert isinstance(exc_exec.value, ValueError)


def test_unknown_bare_name_and_bind_errors_raise_directive_value_error():
    df = DataFrame({"close": [1.0, 2.0, 3.0, 4.0]})

    for expr in ("no_such_col", "no_such_cmd:2", "ma:0", "sum:2@close,open"):
        with pytest.raises(errors.DirectiveValueError):
            _ = df[expr]
        with pytest.raises(errors.DirectiveValueError):
            df.exec(expr)

    with pytest.raises(errors.DirectiveSyntaxError) as exc_syntax:
        df.exec("ma:2 +")
    assert not isinstance(exc_syntax.value, errors.DirectiveValueError)


def test_unsupported_row_window_basis_raises_directive_value_error():
    df = DataFrame({"close": [1.0, 2.0, 3.0, 4.0, 5.0]})

    with pytest.raises(errors.DirectiveValueError, match="recursive_clock=positions"):
        df.exec("ht_trendline", ignore_na=False)

    with pytest.raises(errors.DirectiveValueError, match="recursive_clock=positions"):
        row_df = DataFrame({"close": [1.0, 2.0, 3.0, 4.0, 5.0]}, window=5, max_lookback=["ht_trendline"], ignore_na=False)
        _ = row_df["ht_trendline"]


def test_execution_data_errors_keep_domain_classes_not_directive_error():
    with_nan = DataFrame({"close": [1.0, float("nan"), 3.0, 4.0]})

    for expr in ("ma:2", "ema:2"):
        with pytest.raises(ValueError, match="NaN") as exc_exec:
            with_nan.exec(expr, nan_policy="raise")
        assert not isinstance(exc_exec.value, errors.DirectiveError)

    cached = DataFrame({"close": [1.0, 2.0, 3.0]}, window=5, max_lookback=["ema:2"], nan_policy="raise")
    _ = cached["ema:2"]
    cached.append({"close": float("nan")})
    with pytest.raises(ValueError, match="NaN") as exc_refresh:
        _ = cached["ema:2"]
    assert not isinstance(exc_refresh.value, errors.DirectiveError)

    str_df = DataFrame({"close": ["a", "b", "c"]})
    with pytest.raises(errors.DTypeError) as exc_dtype:
        str_df.exec("ma:2")
    assert isinstance(exc_dtype.value, TypeError)
    assert not isinstance(exc_dtype.value, errors.DirectiveError)

    wide_int = DataFrame({"close": [1, (1 << 53) + 1, 3]})
    with pytest.raises(errors.PrecisionLossError) as exc_prec:
        wide_int.exec("ma:2")
    assert isinstance(exc_prec.value, ValueError)
    assert not isinstance(exc_prec.value, errors.DirectiveError)

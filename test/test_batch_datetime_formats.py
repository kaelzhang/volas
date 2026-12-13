"""Compiled batches retain scalar format semantics and validation timing."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import volas


@pytest.mark.parametrize('fmt', ['%', '%Q', '%#z', '%F %Z'])
def test_empty_and_missing_batches_defer_format_errors(fmt):
    for values in [[], [''], [' ', None], [None]]:
        strings = volas.DataFrame({'t': np.array(values, dtype=object) if values else np.array([], dtype=str)})['t']
        # Use a typed string column even for all-null input.
        strings = strings.astype('str')
        got = volas.to_datetime(strings, format=fmt)
        assert got.isna().to_list() == [True] * len(values)
        assert got.dt.strftime(fmt).isna().to_list() == [True] * len(values)
    with pytest.raises(ValueError):
        volas.to_datetime(['', '2024-01-01', 'bad'], format=fmt)
    with pytest.raises(ValueError):
        volas.to_datetime(['', '2024-01-01']).dt.strftime(fmt if fmt != '%F %Z' else '%Q')


@pytest.mark.parametrize('fmt', [
    '%Y|%C|%y|%G|%g|%m|%d|%e|%H|%k|%I|%l|%M|%S|%j|%q|%u|%w|%U|%V|%W',
    '%D|%x|%F|%v|%R|%T|%X|%r|%c',
    '%-f|%_f|%0f|%f|%.f|%3f|%6f|%9f|%.3f|%.6f|%.9f',
    '%a|%A|%b|%B|%h|%p|%P|%s|%z|%:z|%::z|%:::z|%Z|%+',
    '日期 %Y%n%t%%',
])
def test_compiled_format_batch_equals_scalar_at_range_and_fraction_edges(fmt):
    values = np.array([np.iinfo(np.int64).min + 1, -1, 0, 1, 123_000_000,
                       123_456_000, 123_456_789, np.iinfo(np.int64).max], dtype=np.int64)
    series = volas.to_datetime(values)
    want = [volas.Timestamp(int(ns), tz='UTC').strftime(fmt) for ns in values]
    assert series.dt.strftime(fmt).to_list() == want


def test_compiled_parse_preserves_first_value_error_and_redundant_fields():
    with pytest.raises(ValueError, match='"bad-first" does not match'):
        volas.to_datetime(['', 'bad-first', 'bad-second'], format='%F %T')
    with pytest.raises(ValueError, match='2024-01-07 2025'):
        volas.to_datetime(['2024-01-07 2024', '2024-01-07 2025'], format='%F %Y')
    expected = volas.to_datetime(['2024-01-07T03:04:05.123456789+05:21:10']).to_numpy()
    got = volas.to_datetime(['2024-01-07 03:04:05.123456789+05:21:10'], format='%F %T%.9f%::z')
    np.testing.assert_array_equal(got.to_numpy(), expected)


@pytest.fixture(params=['list', 'unicode', 'object', 'series'])
def string_input(request):
    if request.param == 'list':
        return list
    if request.param == 'series':
        return lambda values: volas.DataFrame({'t': values})['t']
    return lambda values: np.array(values, dtype=str if request.param == 'unicode' else object)


@pytest.fixture(params=[
    ('%f', '123456', 123_456_000),
    ('%.f', '.5', 500_000_000),
    ('%3f', '123', 123_000_000),
    ('%6f', '123456', 123_456_000),
    ('%9f', '123456789', 123_456_789),
    ('%.3f', '.123', 123_000_000),
    ('%.6f', '.123456', 123_456_000),
    ('%.9f', '.123456789', 123_456_789),
    ('%-f', '1', 1),
    ('%_f', '        1', 1),
    ('%0f', '000000001', 1),
], ids=lambda case: case[0])
def fraction_field(request):
    return request.param


def test_fraction_defaults_omitted_seconds_to_zero(string_input, fraction_field):
    fmt, text, ns = fraction_field
    values = string_input([f'2024-01-07 {text}'])
    assert volas.to_datetime(values, format=f'%Y-%m-%d {fmt}')[0].value == 1_704_585_600_000_000_000 + ns


@pytest.mark.parametrize('text, fmt, expected', [
    ('2024-01-07 123456', '%Y-%m-%d %f', 1_704_585_600_123_456_000),
    ('123456', '%f', -2_208_988_799_876_544_000),
    ('09:30.123456', '%H:%M.%f', -2_208_954_599_876_544_000),
])
def test_fraction_without_seconds_matches_pandas_and_python(text, fmt, expected):
    assert pd.to_datetime([text], format=fmt)[0].value == expected
    assert pd.Timestamp(datetime.strptime(text, fmt)).value == expected
    assert volas.to_datetime([text], format=fmt)[0].value == expected


def test_fraction_refines_explicit_wall_seconds(string_input, fraction_field):
    fmt, text, ns = fraction_field
    values = string_input([f'2024-01-07 07 {text}'])
    assert volas.to_datetime(values, format=f'%Y-%m-%d %S {fmt}')[0].value == 1_704_585_607_000_000_000 + ns


def test_fraction_refines_explicit_epoch_seconds(string_input, fraction_field):
    fmt, text, ns = fraction_field
    values = string_input([f'-2 {text}'])
    assert volas.to_datetime(values, format=f'%s {fmt}')[0].value == -2_000_000_000 + ns


@pytest.mark.parametrize('text, fmt', [('12', '%3f'), ('.1234567', '%.6f')])
def test_invalid_fraction_width_is_rejected_without_seconds(string_input, text, fmt):
    with pytest.raises(ValueError, match='does not match format'):
        volas.to_datetime(string_input([text]), format=fmt)


def test_percent_f_sub_nanosecond_trailing_zeros_accepted_nonzero_raises(string_input):
    expected = volas.Timestamp('1900-01-01 00:00:00.123456789', tz='UTC').value
    assert volas.to_datetime(string_input(['1234567890']), format='%f')[0].value == expected
    with pytest.raises(volas.PrecisionLossError):
        volas.to_datetime(string_input(['1234567891']), format='%f')

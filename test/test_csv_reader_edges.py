"""read_csv / to_csv edges: a bool ``index_col``, missing-value tokens matched as
written (whitespace is data), and file failures as ``OSError`` subclasses."""

import errno
import zoneinfo

import pytest

import volas
from volas import NA, DataFrame


def csv(tmp_path, text):
    path = tmp_path / 'data.csv'
    path.write_text(text)
    return path


def test_index_col_false_keeps_every_column_as_data(tmp_path):
    path = csv(tmp_path, 'date,close\n2024-01-01,10.0\n')
    for index_col in (False, None):
        df = volas.read_csv(path, index_col=index_col)
        assert df.columns == ['date', 'close'] and list(df.index) == [0]
    assert volas.read_csv(path, index_col=0).columns == ['close']
    with pytest.raises(ValueError, match="index_col couldn't be 'True'"):
        volas.read_csv(path, index_col=True)
    with pytest.raises(TypeError, match='index_col must be a column name or an integer position'):
        volas.read_csv(path, index_col=1.5)
    with pytest.raises(TypeError, match='masked value is not a position'):
        volas.read_csv(path, index_col=__import__('numpy').ma.array(0, mask=True))


def test_a_file_of_no_record_reads_an_empty_index(tmp_path):
    # no label to type the index column by: an empty integer index, or an empty
    # datetime index when the column is parsed as dates
    path = csv(tmp_path, 'date,close\n')
    df = volas.read_csv(path, index_col=0)
    assert df.columns == ['close'] and len(df) == 0 and df.index.dtype == 'int64'
    dated = volas.read_csv(path, index_col='date', parse_dates=['date'])
    assert len(dated) == 0 and str(dated.index.dtype).startswith('datetime64')


@pytest.mark.parametrize('sep', ['', ';;', '"', '\n', '\r'])
def test_a_separator_no_file_can_be_read_with_is_rejected(tmp_path, sep):
    path = csv(tmp_path, 'a\n1\n')
    with pytest.raises(ValueError, match='single-byte character other than a quote or a line break'):
        volas.read_csv(path, sep=sep)


def test_whitespace_cells_are_text_not_missing(tmp_path):
    path = csv(tmp_path, 's,x\na, 1\n" ", 2 \nb,\n')
    df = volas.read_csv(path)
    assert df['s'].to_list() == ['a', ' ', 'b']
    # a number is still read trimmed; the empty cell is the default missing token
    assert df['x'].to_list()[:2] == [1.0, 2.0] and df['x'].isna().to_list() == [False, False, True]


def test_na_values_match_the_cell_as_written(tmp_path):
    path = csv(tmp_path, 's\na\n" "\n NA\nNA\n')
    assert volas.read_csv(path)['s'].to_list() == ['a', ' ', ' NA', NA]
    listed = volas.read_csv(path, keep_default_na=False, na_values=[' '])
    assert listed['s'].to_list() == ['a', NA, ' NA', 'NA']
    # a whitespace cell in a numeric column is text too, so the column reads as text
    mixed = volas.read_csv(csv(tmp_path, 'x\n1\n" "\n3\n'))
    assert mixed.dtypes == {'x': 'str'} and mixed['x'].to_list() == ['1', ' ', '3']


def test_a_declared_date_column_reads_blank_cells_as_missing(tmp_path):
    path = csv(tmp_path, 't,x\n2024-01-01,1\n" ",2\n,3\nNA,4\n')
    with pytest.raises(ValueError, match='could not parse datetime'):
        volas.read_csv(path, parse_dates=['t'])
    df = volas.read_csv(path, parse_dates=['t'], na_values=['', ' ', 'NA'])
    assert df['t'].isna().to_list() == [False, True, True, True]
    with pytest.raises(ValueError):
        volas.read_csv(csv(tmp_path, 't\n NA\n'), parse_dates=['t'])


@pytest.mark.parametrize(
    ("fractional", "whole", "options"),
    [
        (b"2262-04-11 23:47:16.8547758085", b"2262-04-11 23:47:16.8547758080", {"parse_dates": ["t"]}),
        (b"9223372036854775808.5", b"9223372036854775808.0", {"index_col": 0, "date_unit": "ns"}),
    ],
)
def test_csv_datetime_text_prioritizes_subnanosecond_precision_past_range(tmp_path, fractional, whole, options):
    path = tmp_path / "timestamps.csv"
    path.write_bytes(b"t,value\n" + fractional + b",7\n")
    with pytest.raises(volas.PrecisionLossError):
        volas.read_csv(path, **options)

    path.write_bytes(b"t,value\n" + whole + b",7\n")
    with pytest.raises(volas.OutOfBoundsError):
        volas.read_csv(path, **options)


def test_tz_takes_a_tzinfo(tmp_path):
    path = csv(tmp_path, 'date,close\n2024-01-01,10.0\n')
    by_name = volas.read_csv(path, index_col='date', tz='Asia/Shanghai')
    by_zone = volas.read_csv(path, index_col='date', tz=zoneinfo.ZoneInfo('Asia/Shanghai'))
    assert by_zone.tz == by_name.tz == 'Asia/Shanghai' and by_zone.equals(by_name)
    with pytest.raises(TypeError, match='tz must be a timezone string'):
        volas.read_csv(path, index_col='date', tz=8)


def test_a_missing_file_is_a_file_not_found_error(tmp_path):
    missing = tmp_path / 'absent.csv'
    with pytest.raises(FileNotFoundError) as info:
        volas.read_csv(missing)
    assert info.value.errno == errno.ENOENT and info.value.filename == str(missing)
    assert isinstance(info.value, OSError) and not isinstance(info.value, ValueError)
    assert str(info.value) == f"[Errno 2] No such file or directory: '{missing}'"


def test_reading_a_directory_is_an_os_error(tmp_path):
    with pytest.raises(IsADirectoryError) as info:
        volas.read_csv(tmp_path)
    assert info.value.filename == str(tmp_path)


def test_writing_into_a_missing_directory_is_a_file_not_found_error(tmp_path):
    target = tmp_path / 'no' / 'such' / 'out.csv'
    with pytest.raises(FileNotFoundError) as info:
        DataFrame({'a': [1]}).to_csv(target)
    assert info.value.errno == errno.ENOENT and info.value.filename == str(target)
    with pytest.raises(IsADirectoryError):
        DataFrame({'a': [1]}).to_csv(tmp_path)


def test_malformed_content_stays_a_value_error(tmp_path):
    path = tmp_path / 'bad.csv'
    path.write_bytes(b'a,b\n\xff\xfe,1\n')
    with pytest.raises(ValueError, match='bad CSV record') as info:
        volas.read_csv(path)
    assert not isinstance(info.value, OSError)
    header = tmp_path / 'header.csv'
    header.write_bytes(b'\xff\xfe,b\n1,2\n')
    with pytest.raises(ValueError, match='bad CSV header'):
        volas.read_csv(header)


@pytest.mark.parametrize(
    ("suffix", "error"),
    [
        (b'\r\n', "unterminated quoted field"),
        (b'"junk\r\n', "unexpected byte after closing quote"),
    ],
)
def test_csv_malformed_quotes_report_record_and_line_across_reads(tmp_path, suffix, error):
    path = tmp_path / 'quotes.csv'
    prefix = b'\r\nx\r\n"first\r\nvalid"\r\n\r\n'
    payload = b'a' * (8192 - len(prefix) - 2)
    path.write_bytes(prefix + b'"' + payload + suffix)
    with pytest.raises(ValueError, match=rf'bad CSV record: record 3 \(line 6\): {error}'):
        volas.read_csv(path)


def test_csv_keeps_doubled_quotes_and_crlf_across_reads(tmp_path):
    path = tmp_path / 'quotes.csv'
    prefix = b'x\r\n"first\r\n'
    padding = b'a' * (8191 - len(prefix))
    path.write_bytes(prefix + padding + b'""last"\r\nbare"quote\r\n')
    frame = volas.read_csv(path)
    assert len(frame) == 2
    assert frame['x'].to_list() == ['first\r\n' + padding.decode() + '"last', 'bare"quote']

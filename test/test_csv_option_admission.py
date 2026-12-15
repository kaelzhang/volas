"""`read_csv`'s string options share the one string intake.

`parse_dates` and `na_values` — a list, a tuple, another sequence, or one `str` label —
are counted from each string's code points (an aliased string once per occurrence),
admitted against the reader's budget beside the slots the reader reserves, and only
then copied once, from the code points, into the reader's own buffer: no UTF-8 copy is
made or cached on any option string, and options past the host's memory are refused
before any of them is encoded.
"""

import collections.abc
import sys

import pytest

import volas
from test.test_string_materialization_admission import _host_memory_bytes


class Labels(collections.abc.Sequence):
    """A sequence of labels that is no list or tuple."""

    def __init__(self, labels):
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.labels[i]


CONTAINERS = {'list': list, 'tuple': tuple, 'sequence': Labels}


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / 'bars.csv'
    path.write_text('time,close,flag\n2024-01-02,1.5,ééé\n2024-01-03,2.5,x\n', encoding='utf-8')
    return path


@pytest.mark.parametrize('container', CONTAINERS)
@pytest.mark.parametrize('option', ['parse_dates', 'na_values'])
def test_non_ascii_options_refuse_before_encoding(csv_file, container, option):
    # one two-byte-a-character label aliased often enough that its UTF-8 bytes, counted
    # per occurrence, exceed the host's memory
    label = 'é' * (1 << 20)
    unencoded = sys.getsizeof(label)
    copies = _host_memory_bytes() // (2 << 20) + 1
    labels = CONTAINERS[container]([label] * copies)
    with pytest.raises(MemoryError):
        volas.read_csv(csv_file, **{option: labels})
    # no UTF-8 copy was made of the label, nor cached on it
    assert sys.getsizeof(label) == unencoded


@pytest.mark.parametrize('container', CONTAINERS)
def test_short_non_ascii_options_are_read(csv_file, container):
    flag = 'é' * 3
    unencoded = sys.getsizeof(flag)
    frame = volas.read_csv(csv_file, parse_dates=CONTAINERS[container](['time']),
                           na_values=CONTAINERS[container]([flag]))
    assert frame.dtypes == {'time': 'datetime64[ns]', 'close': 'float64', 'flag': 'str'}
    assert frame['flag'].isna().to_list() == [True, False]
    assert sys.getsizeof(flag) == unencoded
    # one label given alone, and the slot the index column's date parse takes
    alone = volas.read_csv(csv_file, na_values=flag)
    assert alone['flag'].isna().to_list() == [True, False]
    assert sys.getsizeof(flag) == unencoded
    indexed = volas.read_csv(csv_file, parse_dates=CONTAINERS[container](['time']), index_col='time', tz='UTC')
    assert list(indexed.columns) == ['close', 'flag']
    assert indexed.tz == 'UTC'


def test_parse_dates_given_one_label_is_refused_as_a_label_list(csv_file):
    with pytest.raises(TypeError, match='str'):
        volas.read_csv(csv_file, parse_dates='time')


def test_index_name_is_priced_before_encoding_or_opening_the_csv(host_cap_library, tmp_path):
    from test.host_cap import run_capped

    missing = tmp_path / "absent.csv"
    status, _, errors, _, killed = run_capped(f"""
        import sys
        import pytest

        label = "é" * (cap // 2)
        unencoded = sys.getsizeof(label)
        with pytest.raises(MemoryError, match="CSV index label"):
            volas.read_csv({str(missing)!r}, index_col=label)
        assert sys.getsizeof(label) == unencoded
    """, host_cap_library)
    assert status == 0 and not killed, errors


@pytest.mark.parametrize("index", ["time", 0, -3])
def test_positional_and_named_indexes_share_date_and_na_rules(csv_file, index):
    import numpy as np

    frame = volas.read_csv(csv_file, index_col=index, tz="UTC", na_values=["ééé"])
    assert list(frame.columns) == ["close", "flag"]
    assert frame.tz == "UTC"
    np.testing.assert_array_equal(frame.index, np.array(["2024-01-02", "2024-01-03"], dtype="datetime64[ns]"))
    assert frame["close"].to_list() == [1.5, 2.5]
    assert frame["flag"].to_list() == [volas.NA, "x"]

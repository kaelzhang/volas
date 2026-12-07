"""Shared test fixtures and helpers (volas port of stock-pandas's test/common.py).

Fully pandas-free: the Tencent kline data is loaded natively with
``volas.read_csv``. (The stock-pandas parity oracle, which does need a raw pandas
frame, builds its own in ``test_volas.py``.)
"""

from pathlib import Path
import re

import numpy as np

from volas import DataFrame, read_csv

_data_dir = Path(__file__).parent / 'data'

COLUMNS = ['open', 'high', 'low', 'close', 'volume']
TIME_KEY = 'time_key'
simple_list = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
names = 'abcdef'


def _whole(message: str) -> str:
    """A `pytest.raises(match=...)` pattern that matches `message` and nothing more."""
    return '^' + re.escape(message) + '$'


# The refusals of the NumPy kinds no volas dtype holds, anchored whole: Python `bytes`
# have a refusal of their own that shares the bytes tail, so a NumPy value routed to
# that branch must not match.
_NUMPY_BYTES = 'NumPy byte-string and void values hold bytes, and bytes have no volas dtype'
BYTES_REFUSAL = _whole(_NUMPY_BYTES)
MASKED_BYTES_REFUSAL = _whole('masked ' + _NUMPY_BYTES)
COMPLEX_REFUSAL = _whole('complex values have no volas dtype; take .real / .imag / abs() explicitly')
TIMEDELTA_REFUSAL = _whole(
    "timedelta values have no volas dtype; convert them explicitly, e.g. arr / np.timedelta64(1, 's') "
    "for float seconds or arr.astype('int64') for integer counts of the array's unit"
)


def _tencent_path(filename: str = 'tencent.csv') -> str:
    return str((_data_dir / filename).resolve())


def get_tencent(date_col: bool = True, filename: str = 'tencent.csv') -> DataFrame:
    """A native volas DataFrame of the Tencent kline data (OHLCV columns).

    With ``date_col`` (default) the ``time_key`` column becomes a DatetimeIndex;
    otherwise the frame keeps a default RangeIndex.
    """
    path = _tencent_path(filename)
    df = read_csv(path, parse_dates=[TIME_KEY], index_col=TIME_KEY) if date_col else read_csv(path)
    return df[COLUMNS]


def create_stock() -> DataFrame:
    """A small in-memory volas DataFrame, mirroring stock-pandas's create_stock()."""
    return DataFrame({
        'open': list(simple_list),
        'close': [x + 1 for x in simple_list],
        'high': [x + 10 for x in simple_list],
        'low': [x - 1 for x in simple_list],
        'volume': [x * 100 for x in simple_list],
    })


def get_stock_update() -> DataFrame:
    return DataFrame(dict(open=[8.0], close=[9.0], high=[18.0], low=[7.0], volume=[800.0]))


def get_last(series):
    arr = series.to_numpy() if hasattr(series, 'to_numpy') else np.asarray(series)
    return arr[len(arr) - 1]


def to_fixed(n: float, precision: int = 4) -> str:
    return format(n, f'.{precision}f')

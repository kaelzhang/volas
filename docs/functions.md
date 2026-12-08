# Top-level functions

This page covers the CSV reader, datetime parser, directive helpers, and timezone
database lookup. The classes are documented in the
[DataFrame API](dataframe-api.md) and the [Series API](series-api.md).

## read_csv(path, sep=None, delimiter=None, header=True, parse_dates=None, index_col=None, na_values=None, keep_default_na=True, tz=None, date_unit=None, *, nan_to_na=None) -> DataFrame

A top-level function that reads a CSV file into a `DataFrame`, inferring per-column
dtypes — a fast, pandas-subset CSV reader.

- **path** `str | os.PathLike` the CSV file path — a string or any `os.PathLike`
  (e.g. `pathlib.Path`).
- **sep?** `str | None = None` the field separator. It defaults to a comma when
  both `sep` and `delimiter` are omitted. It must be a single-byte character other
  than a quote or a line break (else `ValueError`, the rule `to_csv` shares).
- **delimiter?** `str | None = None` an alternative field separator that takes
  precedence over `sep` when supplied.
- **header?** `bool = True` `True` (or omitted) treats the first row as the header;
  `False` / `None` means no header (columns are named `'0'`…`'n-1'`).
  The first occurrence of each explicit name keeps its name. Later occurrences
  receive the next available numeric suffix, reserving every explicit name.
  For example, `a,a,a.1` becomes `a,a.2,a.1`, so `index_col='a.1'` selects the
  third column. Empty fields get `Unnamed: {position}` (zero-based) after the
  explicit names are resolved, with a suffix if needed.
- **parse_dates?** `list[str] | None = None` column names to parse into datetime
  columns. The text `NaT` is case-insensitive and gives a missing cell.
- **index_col?** `str | int | None = None` a column name or integer position to move
  into the row index; applied *after* `parse_dates`, so naming a parsed date column
  yields a `DatetimeIndex`. `False`, like `None`, keeps every column as data (the
  pandas spelling); `True` raises `ValueError`. An absent column name raises `KeyError`,
  including when the file contains only a header. A file with no data row has no label
  to type the index by: its index is an empty integer index (an empty datetime
  index when the column is parsed as dates). An index selected from a blank
  header is unnamed. A literal header such as `Unnamed: 0` stays the index name.
- **na_values?** `str | list[str] | None = None` extra missing-value tokens. A token
  matches a cell exactly as it is written, as in pandas: surrounding whitespace is
  data, so a `" "` cell is the string `" "` (and makes its column text) unless `' '`
  is listed here. An empty field is always missing. A whitespace-only field in
  a date column raises `ValueError` unless its exact text is a missing token.
  A number or a bool is still read with its whitespace trimmed.
- **keep_default_na?** `bool = True` also treat the default NA tokens as missing.
  Floating NaN spelling is a value by default. List a token in `na_values` to mark it missing.
- **nan_to_na?** `bool | None = None` converts valid parsed NaN to NA when true.
- **tz?** `str | tzinfo | None = None` the timezone for the `index_col` datetime: a *naive* date
  string is read in `tz` (stored UTC, the index tagged with `tz` — `'UTC'` included,
  so the index is tz-aware); the column may also be listed in `parse_dates`. See
  [Timezones](cumulation.md#timezones). Accepts either:
  - a fixed UTC offset, e.g. `'+08:00'` / `'-05:00'`
  - an exact-case canonical IANA timezone key, e.g. `'America/New_York'` / `'Asia/Shanghai'` / `'UTC'` (case aliases such as `'america/new_york'` raise `ValueError` on every platform)
  - a `zoneinfo.ZoneInfo` or any other `tzinfo`
- **date_unit?** `str | None = None` read `index_col` as an epoch number in this unit,
  exactly from its text (absolute UTC, a fractional epoch kept to the nearest
  nanosecond; `tz` then only sets the display zone). One of `'s'` (seconds), `'ms'`
  (milliseconds), `'us'` (microseconds) and `'ns'` (nanoseconds). An invalid
  unit raises `ValueError` even if the index column has no timestamps.

A file the operating system refuses raises the matching `OSError` subclass, as
`open` does — `FileNotFoundError` for a missing file, `PermissionError`,
`IsADirectoryError` — with its `errno` and `filename` (so does `df.to_csv(path)`);
malformed content raises `ValueError`.

<!-- doc-example: illustrative -->
```py
from volas import read_csv

df = read_csv('klines.csv')                        # RangeIndex
df = read_csv('klines.csv',
              parse_dates=['time_key'],            # parse to datetime
              index_col='time_key')                # -> DatetimeIndex
df = read_csv('data.tsv', sep='\t', header=False,  # no header -> '0'..'n-1'
              na_values=['NA', 'null'])
```

## to_datetime(obj, unit='ns', format=None, *, errors='raise', nan_to_na=None) -> Series

A top-level function that converts epoch numbers or datetime strings to a
datetime `Series`, mirroring `pandas.to_datetime`. `obj` may be a `Series`, a 1-D
NumPy array, a list, or a datetime-valued pandas Series or DatetimeIndex. NA
remains NA. Use `to_datetime` to parse floating epochs. A native floating
`astype` cast to datetime raises `TypeError`.

- **obj** the values to convert — integer or floating-point epochs (32- or
  64-bit), datetime strings, or an
  already-datetime `Series` (returned unchanged).
- **unit?** `str = 'ns'` the epoch unit for **numeric** input (sub-unit fractions are
  preserved, like `pd.to_datetime`). One of `'s'` (seconds), `'ms'` (milliseconds),
  `'us'` (microseconds) and `'ns'` (nanoseconds, the default). An invalid unit
  raises `ValueError` even for empty or all-missing numeric input.
- **format?** `str | None = None` an explicit datetime format for **string** input
  (pandas `format=`, e.g. `'%Y-%m-%d %H:%M:%S'`) — faster and unambiguous; ignored for
  numeric input. Any `strftime`/`strptime` directive string; `None` auto-infers. Every
  parsed field is honored. An offset (`%z` / `%:z`) makes the value an absolute
  instant and accepts `Z` for UTC. It can directly precede another field, as in
  `%z%Y-%m-%d`. Omitted calendar fields default to those of `1900-01-01`,
  omitted time fields default to zero, and `%I` without `%p` uses AM.
  Two-digit years follow the `strptime` split at 69. `%s` reads signed epoch
  seconds. `%f` reads a fraction of a second of one to nine digits (`.5` is half a
  second, as in Python and pandas); the fraction is preserved when the whole second
  defaults to zero. Formatting with `%f` writes six digits and truncates
  sub-microsecond precision. To preserve nanoseconds, use `%9f` or `%.f` with the full
  date, time and any required offset. `%Z` (a zone *name*) raises `ValueError`. Use a
  numeric offset.

- **errors?** `'raise'` raises `ValueError` on valid NaN or a failed parse.
  `'coerce'` marks that cell NA. Option validation precedes cell parsing.
- **nan_to_na?** With `True`, valid input NaN becomes NA before parsing.

Case-insensitive `NaT` text gives a missing cell. Datetime index labels
still require valid in-range timestamps.

Numeric epochs and offset-aware strings (`…+08:00`) represent absolute instants.
The offset may follow a time or a bare date (`2024-01-01+08:00`). After
setting the index, anchor it with `tz_localize('UTC')` and use `tz_convert`
to select the display zone. Strings without an offset preserve their wall-clock
fields. Use `tz_localize(zone)` directly when those fields are local times.
See [Timezones](cumulation.md#timezones).

<!-- doc-example: setup
df = DataFrame({'time': [1704187800, 1704187860], 'close': [100.0, 100.5]})
-->
```py
from volas import to_datetime

# parse an epoch-seconds column to datetime, then make it the index
df['time'] = to_datetime(df['time'], unit='s')
df = df.set_index('time')                       # -> DatetimeIndex
df = df.tz_localize('UTC').tz_convert('America/New_York')  # keep instants, change display zone
```

For an in-place, **truncating** cast (the NumPy / pandas `astype` idiom), use
`df.astype({'time': 'datetime64[s]'})` instead.

## directive_stringify(directive: str) -> str

Get the canonical full name of a `directive` — the actual column name volas caches
it under. The command name is lowercased, each argument is written as its value, and
default arguments / series are dropped to save space, so every spelling of a directive
has one name (see [Cached column names](directives.md#cached-column-names)).

```py
from volas import directive_stringify

directive_stringify('kdj.j')
# 'kdj.j'

directive_stringify('kdj.j:9,3,2,100@high,close,close')
# 'kdj.j:,,2,100@,close'

# command names are case-insensitive and canonicalize to lowercase; default
# arguments are dropped
directive_stringify('MACD:12,26')
# 'macd'

# arguments are written as their values
directive_stringify('ma:05')
# 'ma:5'
```

## directive_lookback(directive: str) -> int

Get the lookback period of a `directive` — the minimum number of prior data points
required before the indicator produces a valid result.

```py
from volas import directive_lookback

directive_lookback('ma:20')
# 19

directive_lookback('boll')
# 19 (default period 20)

# Compound directive: lookback accumulates across nested expressions.
# repeat:5 needs 4 extra points, boll.upper (period 20) needs 19 -> 23
directive_lookback('repeat:5@(close > boll.upper)')
# 23
```

## tz_database(key: str = 'UTC') -> dict[str, str | None]

Report the timezone database source and IANA release selected on first use for an
exact-case canonical IANA zone key. The call initializes the key if it has not been
used yet.

- **`source`** is the selected `TZPATH` directory or `'tzdata'` for the Python package.
- **`version`** is the IANA release string when available and `None` otherwise.

See [reproducible timezone deployment](cumulation.md#reproducible-timezone-deployment)
for source selection and how to pin the database across processes.

```py
from volas import tz_database

database = tz_database('America/New_York')
assert isinstance(database['source'], str)
```

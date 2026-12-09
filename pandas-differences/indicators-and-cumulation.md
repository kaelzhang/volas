# Indicators and cumulation

## `pct_change` → the `change` directive

volas has no `Series.pct_change()` / `DataFrame.pct_change()` method: rate-of-change
is an *indicator*, and indicators live in the directive engine (one computation
path). The equivalent of pandas `df['close'].pct_change()` is:

```py
df['change']          # (close - prev_close) / prev_close, first row NaN
df.exec('change')     # same values as a raw ndarray
```

Both directive entry points raise `MemoryError` if their required buffers cannot be reserved.

Mapping notes: `change` operates on the `close` column with a 1-bar period
(`pct_change()`'s default `periods=1`). Both leave the warm-up row missing.
`change` subtracts the two values before dividing to retain small changes.
pandas rounds the quotient before subtracting one. A zero prior gives NaN in
`change`. For a different period or column, see the directive syntax in
[`docs/directives.md`](../docs/directives.md).

## `cumulate` across a DST transition: one local grid for every bar

Sub-day time frames bucket by real instants on the frame's **local** grid (anchored
at local midnight), and day-and-coarser frames by the local civil calendar. pandas
instead lays absolute-length bins from the first day's local midnight. The two agree
whenever the offset change is a whole multiple of the step — e.g. New York's one-hour
DST under `1h` and finer: on a fall-back day the repeated `01:00` hour is two bars in
both. They differ otherwise: after the transition pandas' bins leave the local grid,
while volas keeps every bar on it —
- a multi-hour frame across a one-hour change (on 2026-11-01 in `America/New_York`,
  pandas `resample('2h')` labels `00:00`, `01:00`, `03:00`, …; volas `00:00`, `02:00`,
  `04:00`, …, the `00:00` bar spanning three real hours that day);
- a half-hour DST (`Australia/Lord_Howe`) under `1h` or coarser, and historical LMT
  offsets that are not whole minutes, under any step;
- a fall-back across local midnight (`America/St_Johns` until 2010, set back at
  `00:01`) under `1d` or coarser: the repeated last hour of the evening before stays
  in the day that had already begun, so the day's bar starts at its first midnight
  and periods never step back.

So a bar's period never depends on where the data happens to start, and live folding
can place each bar on its own.

## Cumulation uses the column's NA and NaN policies

Batch and live folding skip NA by default. A bucket with no participating
values returns NA under the default `min_count=1`. A valid NaN propagates by
default. The `nan_policy` option can omit it or raise an error. Positive and
negative infinity participate in arithmetic. `count` counts all valid cells.
See [live cumulation](../docs/cumulation.md#live-cumulation-api).

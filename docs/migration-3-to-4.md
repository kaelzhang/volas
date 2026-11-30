# Upgrading from 3.0.4 to 4.0.0

volas 4.0.0 changes public behaviour that 3.0.4 code may rely on, so it is a major
version: a project pinned to `volas>=3,<4` keeps 3.0.4 until it upgrades on purpose.
This page lists each breaking change with what changed and what to do. It is built
from the breaking commits since the `3.0.4` tag (`git log 3.0.4..` — the commits
marked `!`) and from the behaviour changes of the pre-release fixes.

## Python package

### Datetime columns export as UTC-aware instants

Commit `3cebab6` (`feat(python)!`).

- Before: a datetime column exported naive values: `to_pandas()` gave
  `datetime64[ns]`, Arrow gave a timestamp without a time zone, and a cell read gave
  a naive `Timestamp`.
- Now: a datetime column holds instants and exports them as UTC: pandas
  `datetime64[ns, UTC]`, Arrow `timestamp[ns, tz=UTC]`, UTC `Timestamp` cells,
  `.dt.tz == 'UTC'`, and `to_numpy()` typed objects are UTC-aware.
- To do: compare and format datetime cells as UTC instants; convert to a local zone
  explicitly where a local wall time is wanted
  ([Cumulation, time frames and timezones](cumulation.md)).

### Timestamp compares with strings and integers as pandas does

Commit `c0d7b33` (`fix(python)!`).

- Before: comparing a `Timestamp` with a string or an integer followed volas' own
  rules.
- Now: `==` is `False` and `!=` is `True` against a string or an integer, ordering
  comparisons (`<`, `<=`, `>`, `>=`) raise `TypeError`, NaT is unequal to everything,
  and NumPy arrays defer to `Timestamp`'s comparison.
- To do: parse text into a `Timestamp` (or compare `.value`) before ordering.

### A bool column with missing values needs a stated fill to reach NumPy

Commit `df389c3` (`fix(python)!`).

- Before: a bool column holding `volas.NA` converted to NumPy implicitly.
- Now: `to_numpy()`, `__array__` and `exec` raise unless `na_value=` is given or the
  requested dtype is a float or object dtype; `to_pandas()` keeps `pd.NA`.
- To do: pass `na_value=` (for example `na_value=False`) or `dtype=float` / `object`.

### Foreign imports are snapshots by default

Commit `296b1c2` (`fix(interop)!`).

- Before: importing foreign memory (Arrow, DLPack, NumPy) kept a view of the caller's
  buffer by default.
- Now: the data are copied into volas' own buffers before anything is cached;
  `copy=False` keeps an explicit immutable borrow.
- To do: pass `copy=False` where the zero-copy borrow is wanted and the source stays
  unchanged ([Interop](interop.md)).

### Bounded frames keep every computed column equal to the unbounded history

Commits `d671412` and `7d944b3` (`fix(window)!`).

- Before: a computed column of a bounded (`window=`) frame could depend on how much
  history the frame still held.
- Now: declared directives are computed over the whole seed, and a recursion keeps a
  checkpoint it replays on recompute, so every computed column equals the unbounded
  history; a directive requested later is admitted only when it is window-local
  within the frame's margin, and raises otherwise. Each directive has one of three
  history classes, which decides how it is admitted and how its warm-up counts toward
  readiness.
- To do: declare the directives a bounded frame needs when it is built (`max_lookback`
  / the directive list), or give the frame a margin that covers a directive added
  later ([DataFrame API](dataframe-api.md)).

## Rust crates

### Published window helpers validate their parameters

Commit `8195ca3` (`fix(compute)!`).

- Before: the window helpers of `volas-compute` accepted parameters they could not
  honour.
- Now: they validate them and return an error instead.
- To do: handle the returned error.

### Every public write needs checked ownership

Commit `0226506` (`fix(core)!`).

- Before: the `volas-core` data model accepted writes through paths that skipped the
  index admission checks.
- Now: every public write goes through checked ownership, reusing the index
  admission plans and typed exports; a rejected write leaves the frame unchanged.
- To do: write through the checked constructors and write methods.

## Pre-release fixes

The behaviour changes of the pre-release review fixes follow, one entry each in the
form above.

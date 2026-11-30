# Benchmark FAQ

The published report is at **https://volas.ost.ai/**. For what it measures and
how to reproduce it, see
[benchmarks/README.md](https://github.com/kaelzhang/volas/blob/main/benchmarks/README.md).

## Is the benchmark fair to TA-Lib?

TA-Lib is used as both an oracle (a correctness reference) and a comparator for
indicators where it has a matching function surface. volas is not claiming to
replace every TA-Lib use case — the comparison is about OHLCV indicator
workloads and append-one-bar refresh. The coverage table is restricted to the
indicators **both** libraries implement, and reports volas-vs-TA-Lib in both the
after-append and batch columns so you can see each separately.

## Why does append-one-bar matter?

In a live system the input grows by one bar (or the forming bar updates) on
every tick. Recomputing the full RSI / MACD / ATR series on each tick repeats
work that did not change. volas caches directive columns on the frame and
refreshes only the stale tail in `O(lookback)`. The append section of the report
isolates exactly this cost.

## Why can the numbers change?

Hardware, CPU frequency governor, library versions, fixture length, and the
metric you pick (mean vs best-of) all move results. That is why the report ships
a `meta.txt` (commit, UTC date, dirty flag, methodology key) and why every
headline names the exact metric — currently **139 / 157 covered indicators by
the default ratio**. If you reproduce different numbers, the fixture, versions,
or machine almost certainly differ; please include them when you report.

## What does the regression gate cover?

`make perf-ab BASE=<ref>` builds isolated release wheels and measures six balanced
AB/BA process pairs. It gates every volas section, including first caching,
append, windowed streams, calc, all coverage variants, API, live time frames and
true-range workloads. Each row retains its section and full parametrized identity.
The geometric-mean ratio limit is 1.10; the individual-item limit is 1.60.
Items below the 5 µs floor are summed by section **within each pair**, then gated
using the median paired ratio with the same limits.

The regression comparison requires matching compiler flags, release profile,
toolchain, target, Python ABI, build mode and enabled Cargo features of the
workspace crates in the wheel build. Changes to the third-party Cargo
dependency graph are part of the source revision being compared. If reusing a
`BASE_SITE`, build it with the current release driver so both manifests use
the same schema.

The API section includes DataFrame and Series Arrow import / export and DLPack
import / export at the API fixture length and 1,000,000 rows. Arrow frames carry
five dense float64 columns. Setup is outside timing; exports use owned dense
inputs. DLPack import uses the supported `np.from_dlpack` → frame-constructor
bridge (NumPy imports copy); export measures `np.from_dlpack(series)`. pandas /
polars comparisons appear where they expose the operation.

The full gate also runs the original complexity and cost-ratio checks on release
builds. Comparison order alternates across the six pairs, and each original
strict bound applies to the median normalized cost ratio. `make test` still
executes their operations and checks their values, preserving coverage without
applying wall-clock bounds to instrumented code. Deterministic allocation checks
stay in the correctness suite. The preserved bounds and reproduction commands
are listed in the [benchmark guide](https://github.com/kaelzhang/volas/blob/main/benchmarks/README.md).

The output reports measurement time, total build-plus-measurement time and
between-pair noise. `PERF_AB_JSON_DIR=<directory>` retains raw rounds, cost
samples and logs, including failed runs. `SECTION` / `INDICATOR` limit focused
probes; use the full gate for a complete verdict.

## Why not just report one big "X× faster" number?

A single multiplier hides the distribution: volas wins big on some indicators,
modestly on others, and loses on a handful. The report shows the full coverage
table (including the indicators where volas is slower) rather than a cherry-
picked aggregate.

## Where volas does *not* try to win

General-purpose dataframe workloads — joins, group-bys, pivots, arbitrary
reshaping — are out of scope; use pandas or polars. volas is a narrow DataFrame
for live OHLCV indicator pipelines.

## How do I challenge or extend the benchmark?

Comment on the standing
[benchmark challenge thread](https://github.com/kaelzhang/volas/issues/13), open a
[benchmark-case issue](https://github.com/kaelzhang/volas/issues/new?template=benchmark_case.yml),
or send a PR with a reproducible script (fixture, indicators, scenario, library
versions, hardware). Realistic cases where volas loses are explicitly welcome.

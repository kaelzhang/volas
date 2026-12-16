# Directives

## Syntax of `directive`

```
command . sub : args @ series  op  command ...
   |      |     |      |
   |      |     |      └── operand column / sub-expression  (e.g. @open, @(boll))
   |      |     └── comma-separated arguments               (e.g. ma:20, kdj.k:9,3)
   |      └── sub-command                                   (e.g. macd.signal)
   └── indicator name                                       (e.g. ma, macd, boll)
```

Built-in command and sub-command names are ASCII case-insensitive.
`MACD.SIGNAL`, `macd.signal` and `Macd.DeA` resolve to the same output line
and share the canonical column name `macd.signal`. Ordinary column names are
case-sensitive.

### `directive` Example

Here lists several use cases of column names

```py
# The middle band of bollinger bands
#   which is actually a 20-period (default) moving average
df['boll']

# kdj j less than 0
# This returns a series of bool type
df['kdj.j < 0']

# kdj %K cross up kdj %D
df['kdj.k // kdj.d']

# 5-period simple moving average
df['ma:5']

# 10-period simple moving average on (@) open prices
df['ma:10@open']

# A DataFrame of 5-period, 10-period and 30-period ma
df[[
    'ma:5',
    'ma:10',
    'ma:30'
]]

# Which means we use the default values of the first and the second parameters,
# and specify the third parameter (for macd.signal)
df['macd.signal:,,10']

# We must wrap a parameter which is a nested command or directive
df['increase:3@(ma:20@close)']

# volas has a powerful directive parser,
# so we could even write directives like this:
df['''
repeat
    :   5
    @   (
            close > boll.upper
        )
''']
```

### Operators

```
left operator right
```

- `//` — whether `left` **crosses up** through `right` (from below to above),
  which we call a "gold cross": `df['macd // macd.signal']`.
- `\\` — whether `left` **crosses down** through `right`, a "dead cross". In a
  Python string the backslash must be escaped, so we write `'macd \\ macd.signal'`.
- `><` — whether `left` crosses `right`, either up or down.
- `<` `<=` `==` `!=` `>=` `>` — for the same record, the value comparison between
  `left` and `right`, returning a `bool` series.
- arithmetic `+ - * /`, logical `& | ^`, and unary `~` (not) / `-` (negate).

NA propagates through arithmetic and comparisons. Valid NaN compares false
except for inequality, and both signs of infinity take part in IEEE arithmetic
and comparisons. A valid NaN read as a condition is true. Use `isfinite()` on
the input column when selecting finite rows.

`df.exec(directive, nan_policy="propagate", ignore_na=True, window_basis="observations")`
sets evaluation policies. The constructor accepts the same options for persistent
directives. In a mixed expression, `ignore_na` controls recursive nodes and
`window_basis` controls finite-window nodes.
[Indicator input rules](indicator-inputs.md#missing-and-non-finite-inputs)

**A directive boolean is missing where it cannot be known.** A comparison whose
operand is missing — e.g. the warm-up rows of `close > ma:20` — is `volas.NA`, not
`False`; a cross is missing while either of its two rows is (so its first row is
too, unless the current row already rules the cross out); and `~ & | ^` follow
Kleene logic: a present `False` decides `&`, a present `True` decides `|`, and
anything else involving a missing truth stays missing (`~` of a missing truth is
missing, never `True`). `style` and `repeat` follow the same rule; `increase`
follows the indicator `nan_policy` and window clock (skipping `NA` rows and
yielding `NA` on them under the default observation clock, and keeping
positional pairing with Kleene AND under the positional clock). A
cached boolean keeps its missing rows through `append` and refresh, exactly as a
full recompute gives them. Using such a signal as a row mask
(`df[df['close > ma:20']]`) keeps only `True` rows and excludes `NA` rows; use
`.fillna(False)` (or `.fillna(True)`) when you need an explicit boolean for
assignment masks or to treat unknown rows as matching. At the NumPy boundary,
a boolean result holding a missing truth has no bare NumPy form
(a `nan` placeholder would read `True` in `np.where` or indexing), so
`df.exec('close > ma:20')`, `np.asarray(df['close > ma:20'])` and `.to_numpy()`
raise until you pass `na_value=` (e.g. `False`), `dtype='float64'` (missing → `NaN`)
or `dtype='object'` (missing → `volas.NA`) — `df.exec(d, na_value=False)`. Numeric
results export as before (`np.asarray(df.exec('ma:20'), dtype=np.float64)`).

**Numbers stay exact.** An integer literal is an exact int64
(`volume > 9007199254740993` compares against that integer, not its float64
neighbour) — written with zero decimals (`9007199254740993.0`) too — and a
comparison orders integers exactly — `2**53 + 1 > 2**53`. A whole-number literal
past int64 that no float64 holds exactly is a `DirectiveSyntaxError`, never a
rounded value. The
arithmetic operators and every indicator compute in float64, so an int64 operand
past `±2**53` (whose float64 image is not its value) raises `PrecisionLossError` (a `ValueError`) instead
of computing from a rounded input. Unary `-` negates an integer exactly (as an int64:
an integer zero has no sign, so `-(0)` is `0` like the literal `-0`), and a float in
float64 (`-0.0` keeps its sign). Leading-dot zeros follow the same rule.
`.0` canonicalizes to `0`, and `-.0` canonicalizes to `-0.0`.

`df[directive]` **caches** the result as a real column (so repeated reads are
free), then auto-refreshes its stale tail on access after an `append`. Use
`df.exec(directive)` to compute a directive as a NumPy array **without**
caching it (see [Usage](dataframe-api.md#usage)).

### Refresh cost

A refresh after an `append` reads only a trailing window of the frame — the
directive's lookback twice over — whatever the frame's height: a recursive indicator
continues its carried state over the new row, a running window sum continues its
sums, and any other finite window is recomputed over its last window. An int64 or
float32 input is converted over that window only, and an `@` expression operand
(`ema:14@(close + open)`, `rsi:14@(ma:5)`) is evaluated over it alone. A recursion or
a row position anywhere in a directive — inside an `@` operand (`rsi:14@(ema:5)`,
`ema:3@(maxindex:5)`) or combined with other values (`close - ma:5 + obv`,
`ema:5 > ma:10`) — carries a state of its own and its last few values, so the
directive continues over that window too, and a slice keeps it cached. Each node also
carries the complete input rows its resume reads: an EMA needs none, RSI needs its
previous complete row. Missing rows, even a long missing run, never make a continuation
read or convert the whole column. Single-row chains step their kernels directly using
reused input scratch and scalar expression evaluation. Chains such as
`-(ema:3 > ema:5)` refresh the tail as nullable `int64`, including missing results.
`ema:5@(ema:3)`,
`close-ma:5+obv` and `close>ema:5` allocate nothing on complete inputs. Declared chains
on bounded frames use the same state for checkpoints and replay after writes or head
compaction. A warm-up checkpoint can replay a write from its raw input rows
before the chain can publish a terminal state. Replay uses the directive's
original history start, including when first cached on a slice. CRSI, stochastic momentum,
and composite averages (`apo`, `ppo`, `macdext`, `mavp`, `stoch`, `stochf.d`,
`stochrsi`) carry their constituent states at every MA type. Their append cost
is bounded by the rows their stages read and the new rows. For `stochrsi.d` with
MAMA, the ignored smoothing period does not enlarge the retained input tail.
`ma` at a recursive
MA type continues as that average does. `ttm_squeeze` still recomputes its column.

A covered `mavp` checkpoint keeps the displaced prices that future period
selections can read. Finite averages keep a bounded trailing window. During
warm-up and while a recursive period can still be selected for the first time,
the checkpoint shares the displaced prices among the period states. Selecting
a dormant recursive period may replay that shared history. Once every required
recursive state is initialized, the checkpoint releases those prices. MAMA
shares a single recursion across periods greater than one.
A packed checkpoint for a mixed expression keeps the selected MAVP period
states and the displaced jointly participating prices, up to the expression's
declared replay reach. A finite average only needs its trailing prices. A
dormant recursive period may need the whole participating prefix. If that
prefix exceeds the bound, the head-dropping operation raises a history error.
A short bounded seed can evaluate normally until the first append that would
drop required input rows. A seed that already needs a head cut can raise the same
error during construction. A refused append preserves the prior rows and cache.

Window frames, head-dropping slices, and their pickle round-trips produce the
same float64 values bit for bit as `exec` on the full history, including finite
prices whose intermediate seed sums, differences, or volatility exceed float64.
See [bounded rolling windows](dataframe-api.md#bounded-rolling-window).

Cached recursions record periodic checkpoints once their states are seeded.
Small states use 512-row spacing. Wider states increase the spacing to bound
the total snapshot storage by the number of rows. Checkpoints also retain the
states of finite-window children in a recursive expression. Cached
recursive `mavp` and expressions containing it omit these periodic checkpoints and
seal only where a history boundary needs it. Finite-window checkpoints keep
the inputs each stage needs for its next output. An observation window keeps
participating inputs with their original row positions. A positional window
keeps a physical suffix so missing rows still count. If the available history
cannot prove a bounded replay, the operation raises a history error.
Recovering terminal states for a slice advances only the periods used by the
history and the replayed rows. A warm-up checkpoint can replay after a column
replacement when both parts share a lossless dtype.
In Rust, cached directive execution and its continuation checkpoints are
managed automatically by `volas::LiveFrame`.

Directive evaluation and replay raise `MemoryError` when the required operands,
results, and continuation storage exceed the host memory budget or a reservation
fails.

The exclusive end of a frame that caches directives must be at most `2**53`.
Caching, growing a cached frame, and computing directives that return absolute
extremum positions raise `OverflowError` beyond this limit.


### Names: a data column or a built-in command

A bare name in a directive (`close`, `obv`, `change` — no colon, no arguments) reads a
**data column** of the frame or runs the **built-in command** of that name. It never
reads a cached directive column: a new directive (`df[d]`, `df.exec(d)`) computes from
the data columns, so `df['close - obv']` runs the `obv` command even when `obv` is also
cached (and possibly stale after an `append`).

A data column owns every spelling of its directive-shaped name. If `atr:14` is a
plain data column (for example, after `df[['close', 'atr:14']]`), `ATR:14`,
`atr:14 + 0` and `ema:2@(atr:14)` all read that data; they never recompute ATR.
This also applies to bare command names: with a data column `change`, both
`close * change` and `close * change:` read that column. Rename or drop the data
column to compute the built-in command on that frame.

Each canonical identity has at most one column, whether physical data or cached
directive. Construction, window declarations, column addition, renaming, and
unpickling reject equivalent labels such as `ema:2` and `EMA:02`, or `1` and
`1.0`, with an error naming both owners. Equivalent spellings in getters,
expressions and nested operands always resolve to that same label.

A cached directive retains the data/command bindings chosen when it was cached.
Adding a data column under any equivalent spelling of a computation it uses raises:
`close * CHANGE`, `close * ChAnGe` and `close * change:` all prevent adding either
`change` or `CHANGE`. Drop the cached directive first, then add the data column;
every equivalent command spelling will read that data on subsequent binding:

```text
ValueError: cannot add column 'change': the cached directive 'close*change' uses the built-in command 'change' under that name. Rename the new column, or drop the cached directive first — df.drop(['close*change'], axis=1).
```

`df.exec(d)` remains pure and reads only data columns; it never consumes a cached
column's stale values.

### Cached column names

A cached directive's column is named by `directive_stringify` of it — its canonical
name: whitespace removed, minimal parentheses, every argument written as its value
(`ma:05` is `ma:5`, `hv:10,1W` is `hv:10,1w`) and default arguments / series dropped.
The name does not depend on the spelling: `boll`, `boll:`, `BOLL` and `boll:20@close`
all cache as one column `boll`. The cached column keeps the directive it was bound to
when it was cached, and an append continues exactly that directive — never a re-read of
its name. A bound operand retains the exact physical data label for execution, while
its rendered name uses that label's canonical directive syntax: `ema:2@(EMA:02)` names
`ema:2@(ema:2)`. Expression labels retain their grouping even under unary operators or
inside `@` operands. Re-parsing the name against the same data schema gives the same
values. Projections and window declarations use this canonical name too.

## Error handling

Directive problems raise typed exceptions. Both `DirectiveSyntaxError` and
`DirectiveValueError` subclass `DirectiveError`, which inherits from both the
built-in `ValueError` and `volas.errors.VolasError` (see
[Errors](functions.md#errors)), so existing `except ValueError` handling keeps
working alongside `except VolasError`. In Rust, `parse` reports malformed
syntax and rejects unknown explicit commands. A bare name parses before
`execute` resolves it as a column or command against the frame. See
[Rust indicator continuations](indicator-inputs.md#rust-indicator-continuations).

```py
from volas import DirectiveSyntaxError, DirectiveValueError

try:
    df['rsi:2,3']                # too many arguments
except DirectiveValueError as e:
    ...                          # unknown command/sub-command, bad arg, bad value

try:
    df['a >']                    # malformed expression
except DirectiveSyntaxError as e:
    ...                          # message carries the line / column of the error
```

A directive's lookback is its history margin in rows, including the greatest
lookback among its `@` operands. The total must fit within the frame row limit
(2⁶⁰ − 1 on a 64-bit build). More raises `DirectiveValueError` when binding the
directive for `df[...]`, `exec`, `directive_lookback`, or a `max_lookback`
declaration. Periods within that limit can exceed the frame's current height.
A kernel that requires a full window yields missing rows until that window is
available. Its carried state is sized using the rows the frame actually holds.

Warm-up depends on the output. The default KDJ lines use a 27-row lookback for
retention and can publish at row zero from the bars available so far. Pivots
publish on confirmation, which can come later than their lookback.
`increase` and `repeat` can publish false before their windows are full.

A name that is neither a column of the frame nor a built-in command raises
`DirectiveValueError` too — not the `KeyError` pandas raises for a missing column —
and the message keeps the spelling you wrote (a column name is case-sensitive, so
`Close` is not `close`):

```py
df['Close']   # DirectiveValueError: "Close" is neither a column nor a built-in command
```

A directive may nest at most 128 levels (each parenthesised group, `@(...)` series
group, unary operator and binary operator adds one) and hold at most 4096 nodes.
Real directives stay far below both; anything beyond them raises
`DirectiveSyntaxError` rather than exhausting the stack.

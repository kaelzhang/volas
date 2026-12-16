"""A missing row does not exist for a recursive indicator.

A row where any input of a recursive command (EMA / Wilder / cumulative / Hilbert /
SAR families, and a TA-Lib MA-type argument that selects a recursive average) is
NA, the recursion continues from the last observation. The output equals the
command run on the participating rows with NA reinserted at the deleted positions.
Valid NaNs and infinities participate under the directive's configured policy.

Every incremental path (the plain append resume, the tf forming row, the period
rollover) must agree with a from-scratch full recompute, row for row.
"""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import volas
import volas_rs
from volas import DataFrame

from test.harness.inventory import COMMAND_FIXTURES, PERIOD_COLUMN, _args, _sub_tokens, fixture_form, fixture_periods
from test.test_window_locality import RECURSIVE, SUBCOMMANDS

from test.exact import assert_exact

ROOT = Path(__file__).resolve().parent.parent
OHLCV = ("open", "high", "low", "close", "volume")

_C = ("close",)
_HL = ("high", "low")
_HLC = ("high", "low", "close")
_CV = ("close", "volume")
_HLCV = ("high", "low", "close", "volume")

# The input columns each recursive command reads (its default `@` series).
INPUTS = {
    **{c: _C for c in (
        "ema", "smma", "macdfix", "dema", "tema", "t3", "kama", "macd", "rsi", "cmo",
        "trix", "stochrsi", "tsi", "crsi", "keltner", "ht_dcperiod", "ht_dcphase",
        "ht_phasor", "ht_sine", "ht_trendline", "ht_trendmode", "mama",
    )},
    **{c: _HL for c in ("sar", "sarext", "plus_dm", "minus_dm", "mass_index")},
    **{c: _HLC for c in (
        "kdj", "stoch_momentum", "wad", "supertrend", "atr", "plus_di",
        "minus_di", "dx", "adx", "adxr", "natr", "kcw",
    )},
    **{c: _CV for c in ("pvt", "nvi", "pvi", "efi", "obv")},
    **{c: _HLCV for c in ("ad", "adosc")},
    "asi": ("open", "high", "low", "close"),
}
SUB_INPUTS = {"keltner.upper": _HLC, "keltner.lower": _HLC}
_DIRECTIONAL_HLC = {"plus_di", "minus_di", "dx", "adx", "adxr"}

# A TA-Lib MA-type argument that selects a recursive average makes the command recursive.
# These forms share input with the missing-row and magnitude matrices.
MAVP_MATRIX_MAX_PERIOD = 8

MATYPE = {
    "ma:5,1": _C,
    "ma:5,7": _C,
    "apo:5,10,1": _C,
    "ppo:5,10,3": _C,
    "macdext:5,1,10,6": _C,
    "macdext.signal:5,0,10,0,4,1": _C,
    "stoch.k:5,3,1": _HLC,
    "stoch.d:5,3,0,3,4": _HLC,
    "stochf.d:5,3,1": _HLC,
}
for _mt in [1, 3, 4, 6, 7, 8]:
    for _form, _inputs in {
        'ma:5,{m}': _C, 'apo:5,10,{m}': _C, 'ppo:5,10,{m}': _C,
        'macdext:5,{m},10,{m}': _C,
        'macdext.signal:5,{m},10,{m},3,{m}': _C,
        'macdext.histogram:5,{m},10,{m},3,{m}': _C,
        'stoch.k:5,3,{m},3,{m}': _HLC, 'stoch.d:5,3,{m},3,{m}': _HLC,
        'stochf.d:5,3,{m}': _HLC, 'stochrsi.d:14,5,3,{m}': _C,
        'stochrsi.k:14,5,3,{m}': _C,
    }.items():
        MATYPE[_form.format(m=_mt)] = _inputs
    _mavp = fixture_form("mavp", max_period=MAVP_MATRIX_MAX_PERIOD, matype=_mt)
    MATYPE[_mavp] = COMMAND_FIXTURES["mavp"].operands

# Explicit operands: the inputs are what the operands read.
OPERANDS = {
    "ema:5@open": ("open",),
    "obv@open,volume": ("open", "volume"),
    "rsi:5@(close + open)": ("close", "open"),
    "ema:5@(rsi:5)": _C,
    "atr:5@high,low,open": ("high", "low", "open"),
}


def _sub_key(key):
    return key.split(":", 1)[0]


CASES = {
    **{d: INPUTS[c] for c, d in RECURSIVE.items()},
    **{d: SUB_INPUTS.get(k, INPUTS[k.split(".", 1)[0]])
       for k, d in SUBCOMMANDS.items() if k.split(".", 1)[0] in RECURSIVE},
    **MATYPE,
    **OPERANDS,
}

N = 260
_rng = np.random.default_rng(7)
_c = 100.0 + np.cumsum(_rng.standard_normal(N))
BASE = dict(
    open=_c + _rng.uniform(-0.5, 0.5, N), high=_c + 1.0 + _rng.uniform(0, 1, N),
    low=_c - 1.0 - _rng.uniform(0, 1, N), close=_c.copy(),
    volume=_rng.integers(100, 900, N).astype(float),
)
BASE[PERIOD_COLUMN[0]] = fixture_periods(N, max_period=MAVP_MATRIX_MAX_PERIOD)

# name -> {column: rows set to NA}
PATTERNS = {
    "row": {c: [100] for c in OHLCV},
    "run": {c: list(range(120, 125)) for c in OHLCV},
    "close_only": {"close": [90, 91, 160]},
    "high_only": {"high": [130]},
    "volume_only": {"volume": [140, 200]},
    "open_only": {"open": [110]},
    "lead_and_interior": {
        **{c: [0, 1, 2, 100, 150, 151, 152] for c in OHLCV},
        "close": [0, 1, 2, 100, 150, 151, 152, 230],
    },
    "last_rows": {c: [N - 2, N - 1] for c in OHLCV},
    "lead": {c: list(range(6)) for c in OHLCV},
    "lead_staggered": {
        "close": list(range(5)), "high": [0, 1], "low": [0, 1, 2, 3, 4, 5, 6],
        "open": [0], "volume": list(range(3)),
    },
}


def _masked_rows(missing):
    data = {k: np.ma.array(v.copy(), mask=np.zeros(len(v), dtype=bool)) for k, v in BASE.items()}
    for col, rows in missing.items():
        data[col].mask[rows] = True
    return data


def _mutated(pattern):
    return _masked_rows(PATTERNS[pattern])


def _bit_exact(got, want, ctx):
    assert_exact(got, want, ctx)


def _deleted(directive, data, inputs):
    """The float64 export after reinserting the excluded rows."""
    missing = np.zeros(N, dtype=bool)
    for col in inputs:
        missing |= np.ma.getmaskarray(data[col])
    kept = ~missing
    out = np.full(N, np.nan)
    out[kept] = np.asarray(DataFrame({k: v[kept] for k, v in data.items()}).exec(directive, dtype='float64'), float)
    return out


@pytest.mark.parametrize("pattern", sorted(PATTERNS))
@pytest.mark.parametrize("directive", sorted(CASES))
def test_missing_rows_are_deleted_rows(directive, pattern):
    data = _mutated(pattern)
    got = np.asarray(DataFrame(data).exec(directive, dtype='float64'), float)
    _bit_exact(got, _deleted(directive, data, CASES[directive]), f"{directive} [{pattern}]")


def test_wad_missing_high_skips_the_entire_rising_bar():
    gap = {"high": [2.0, volas.NA, 8.0], "low": [0.0, 0.0, 6.0], "close": [1.0, 4.0, 7.0]}
    kept = {name: [values[0], values[2]] for name, values in gap.items()}
    expected = DataFrame(kept).exec("wad", dtype="float64")
    assert_exact(expected, [0.0, 6.0])
    full = DataFrame(gap)["wad"]
    assert full.iloc[1] is volas.NA
    assert_exact(full.to_numpy(dtype="float64")[[0, 2]], expected)
    for stop in (1, 2):
        live = _plain_frame(gap, slice(None, stop))
        live["wad"]
        live.append(_plain_frame(gap, slice(stop, None)))
        resumed = live["wad"]
        assert resumed.iloc[1] is volas.NA
        assert_exact(resumed.to_numpy(dtype="float64")[[0, 2]], expected)


def test_recursion_continues_from_the_last_complete_row():
    close = [*np.arange(10.0, 30.0)]
    close[8] = volas.NA
    result = DataFrame({"close": close})["ema:3"]
    assert result.iloc[8] is volas.NA
    # the row-7 state (16.0) stepped over close[9] = 19 with k = 0.5
    assert result.iloc[9] == 17.5
    assert result.isfinite().to_list()[9:] == [True] * 11


@pytest.mark.parametrize('bad', [np.inf, -np.inf])
def test_infinity_participates_in_recursive_state(bad):
    close = np.arange(10.0, 30.0)
    close[8] = bad
    result = DataFrame({"close": close})["ema:3"]
    assert result.iloc[7] == 16.0
    assert result.to_list()[8:] == [bad] * 12
    assert result.notna().to_list()[8:] == [True] * 12
    close = BASE["close"].copy()
    close[100] = bad
    full = DataFrame({"close": close})["stochrsi.d"]
    live = DataFrame({"close": close[:100]})
    live["stochrsi.d"]
    live.append(DataFrame({"close": close[100:]}))
    resumed = live["stochrsi.d"]
    assert_exact(resumed, full)
    assert resumed.notna().to_list() == full.notna().to_list()
    assert full.isfinite().to_list()[50:100] == [True] * 50
    assert full.notna().to_list()[100:] == [True] * (len(full) - 100)
    assert full.isnan().to_list()[101:] == [True] * (len(full) - 101)


def test_an_integer_column_na_is_a_missing_row():
    close = BASE["close"][:40].copy()
    volume = [int(v) for v in BASE["volume"][:40]]
    got = DataFrame({"close": close, "volume": volume[:20] + [None] + volume[21:]}).exec("obv")
    kept = [i for i in range(40) if i != 20]
    want = np.full(40, np.nan)
    want[kept] = np.asarray(
        DataFrame({"close": close[kept], "volume": [volume[i] for i in kept]}).exec("obv"), float
    )
    _bit_exact(np.asarray(got, float), want, "obv over an int volume with NA")


def test_a_required_operand_left_out_is_still_an_error():
    with pytest.raises(ValueError, match="series argument #1 is required"):
        DataFrame(BASE).exec("mavp:2,8,8@close,")


@cache
def _production_lines():
    # Enumerate the registry, including commands requiring explicit operands.
    # Probe all sub-line tokens from the spec, never from this test's dictionaries.
    lines = {}
    for command in volas_rs._directive_commands:
        for head in [command] + [command + '.' + token for token in _sub_tokens()]:
            args = _args(head)
            complete = fixture_form(head, args)
            try:
                volas_rs._directive_facts(complete)
                canonical = volas.directive_stringify(complete).split(':', 1)[0].split('@', 1)[0]
            except ValueError:
                continue
            form, at, operands = complete.partition('@')
            lines[canonical] = SimpleNamespace(head=canonical, form=form, series_suffix=at + operands, args=args)
    return tuple(lines.values())


def test_every_recursive_command_is_covered():
    """The spec's classification of recursive lines is exactly the one exercised here:
    each command recursive whatever its arguments (not a generic average's type)."""
    lines = _production_lines()
    recursive = {line.head.split('.', 1)[0] for line in lines
                 if volas_rs._directive_facts(line.form + line.series_suffix)["history"] == "recursive"
                 and not volas_rs._directive_facts(line.form + line.series_suffix)["accumulates"]}
    assert recursive == set(RECURSIVE)
    tested = {_sub_key(d).split('@', 1)[0] for d in CASES}
    expected = {line.head for line in lines
                if volas_rs._directive_facts(line.form + line.series_suffix)["history"] == "recursive"}
    assert expected <= tested, expected - tested
    # Discover MA selectors from the validator's domains, independently of MATYPE.
    for line in lines:
        slots = [i for i, arg in enumerate(line.args)
                 if arg.kind == 'int' and arg.lo == 0 and arg.hi == 8]
        if not slots:
            continue
        for kind in [1, 3, 4, 6, 7, 8]:
            args = [str(kind) if i in slots else '5' for i in range(len(line.args))]
            form = line.head + ':' + ','.join(args) + line.series_suffix
            if volas_rs._directive_facts(form)['history'] != 'recursive':
                continue
            covered = False
            for directive in MATYPE:
                head, _, args = directive.split('@', 1)[0].partition(':')
                values = args.split(',')
                if head == line.head and all(i < len(values) and values[i] == str(kind) for i in slots):
                    covered = True
            assert covered, form




@pytest.mark.parametrize("directive", sorted(CASES))
def test_inputs_are_what_the_command_reads(directive):
    """An NA in a required input affects the result at that row."""
    clean = np.asarray(DataFrame(BASE).exec(directive, dtype='float64'), float)
    row = 150
    for col in OHLCV:
        data = _masked_rows({col: [row]})
        frame = DataFrame(data)
        if col == 'close' and _sub_key(directive) in _DIRECTIONAL_HLC:
            result = frame.exec(directive, dtype='object')
            assert result[row] is volas.NA, f"{directive}: missing HLC observation"
            want = _deleted(directive, data, _HLC)
            _bit_exact(result[row:row + 2], want[row:row + 2], f"{directive}: skips the missing HLC row")
            continue
        if col in CASES[directive]:
            assert frame.exec(directive, dtype='object')[row] is volas.NA, f"{directive}: missing input {col}"
        else:
            _bit_exact(frame.exec(directive, dtype='float64'), clean, f"{directive}: {col} is not an input")


# --- every incremental path agrees with a full recompute --------------------------

# Plain frames retain every operand, including mavp periods.
_LIVE = sorted(set(CASES) - set(OPERANDS)) + [
    "ema:5@open", "obv@open,volume",
]


def _live_matches(live, ref, ctx):
    """Every live path is bit-exact with a full recompute: no tolerance, no exception."""
    _bit_exact(live, ref, ctx)


def _plain_frame(data, rows):
    return DataFrame({k: v[rows] for k, v in data.items()})


def _append_matches(directive, missing, seed):
    """Append `BASE` with NA at the selected rows from row `seed` on, single-bar
    (scalar resume) and multi-bar (Vec resume), checking the column after each append."""
    data = _masked_rows(missing)
    live = _plain_frame(data, slice(0, seed))
    live[directive]
    i, k = seed, 0
    steps = [1, 1, 3, 1, 2]
    while i < N:
        j = min(N, i + steps[k % len(steps)])
        live.append(_plain_frame(data, slice(i, j)))
        live.fulfill()
        ref = _plain_frame(data, slice(0, j))
        _live_matches(live[directive], ref.exec(directive), f"{directive} @{j}")
        i, k = j, k + 1


@pytest.mark.parametrize("directive", _LIVE + sorted(set(OPERANDS) - set(_LIVE)))
def test_plain_append_matches_a_full_recompute(directive):
    # missing rows around the cache seed, back to back, and at the newest row
    _append_matches(directive, {
        "close": [99, 120, 121, 170, 171, 172, 205, 230, 259],
        "high": [100, 182, 240],
        "low": [190],
        "volume": [150, 211],
        "open": [215],
    }, seed=100)


_HT = sorted(d for d in _LIVE if d.startswith(("ht_", "mama")))


@pytest.mark.parametrize("directive", _HT)
def test_plain_append_resumes_past_missing_rows_into_a_clean_tail(directive):
    """A Hilbert resume reads a long window back: once the missing rows are well behind
    (a clean tail of 64+ rows), it still agrees with a full recompute."""
    assert len(_HT) == 10
    _append_matches(directive, {c: [104, 105, 106, 130] for c in OHLCV}, seed=100)
    assert N - 130 > 64


@pytest.mark.parametrize("directive", sorted(CASES))
def test_a_frame_whose_columns_are_known_to_miss_rows(directive):
    """Once a frame column remembers it holds an NA, the command skips its in-place run
    and goes to the complete rows straight away — with the same result."""
    df = DataFrame(_mutated("lead_and_interior"))
    first = np.asarray(df.exec(directive, dtype='float64'), float)
    _bit_exact(np.asarray(df.exec(directive, dtype='float64'), float), first, directive)


def _fine(n_bars, missing_periods, missing_fine):
    """`n_bars` 1-minute bars; every fine bar of a 15m period in `missing_periods`, and
    each fine bar in `missing_fine`, has all its inputs missing."""
    n = 15 * n_bars
    x = np.arange(n, dtype=float)
    close = 100.0 + 0.01 * x + 2.0 * np.sin(0.05 * x) + np.sin(0.7 * x)
    cols = dict(open=close - 0.1, high=close + 0.5 + 0.1 * np.cos(x), low=close - 0.6,
                close=close, volume=100.0 + (x % 7))
    cols[PERIOD_COLUMN[0]] = fixture_periods(n_bars, max_period=MAVP_MATRIX_MAX_PERIOD).repeat(15)
    missing = np.zeros(n, dtype=bool)
    for p in missing_periods:
        missing[15 * p:15 * (p + 1)] = True
    missing[list(missing_fine)] = True
    ts = (np.datetime64("2026-01-05") + x.astype("timedelta64[m]")).astype("datetime64[ns]")
    return {name: np.ma.array(values, mask=missing) for name, values in cols.items()}, ts


def _fold_ref(live):
    inputs = {c: live[c].to_masked_array() for c in (*OHLCV, PERIOD_COLUMN[0])}
    return DataFrame(inputs, index=np.asarray(live.index))


# Periods 70, 71 and 85 fold to missing bars: the forming row is missing while each
# forms, and the rollover after each closes a missing bar. Fine bar 15*90+14 (the last
# of period 90) is missing alone.
_MISSING_PERIODS = (70, 71, 85)
_MISSING_FINE = (15 * 90 + 14, 15 * 95 + 3)


@pytest.mark.parametrize("directive", _LIVE)
def test_tf_fold_matches_a_full_recompute(directive):
    n_bars = 110
    cols, ts = _fine(n_bars, _MISSING_PERIODS, _MISSING_FINE)
    live = volas.DataFrame({k: v[:1] for k, v in cols.items()}, index=ts[:1], time_frame="15m")
    live[directive]
    checks = {15 * p + o for p in (60, 70, 71, 72, 85, 86, 90, 91, 95, 109) for o in (0, 7, 14)}
    seen_missing_forming = False
    for i in range(1, len(ts)):
        live.append(volas.DataFrame({k: v[i:i + 1] for k, v in cols.items()}, index=ts[i:i + 1]))
        live.fulfill()
        if i in checks:
            ref = _fold_ref(live)
            seen_missing_forming |= ref["close"].iloc[-1] is volas.NA
            _live_matches(live[directive], ref[directive], f"{directive} i={i}")
    assert seen_missing_forming, "the scenario must fold a missing forming row"
    assert live["close"].isna().sum() >= len(_MISSING_PERIODS)


@pytest.mark.parametrize("directive", _LIVE)
def test_constructed_tf_frame_rolls_over_a_missing_closed_bar(directive):
    """Built from closed bars whose last one is missing, then rolled over."""
    n_closed, n_fine = 90, 40
    x = np.arange(n_closed + n_fine, dtype=float)
    close = 100.0 + 0.2 * x + 3.0 * np.sin(1.1 * x)
    closed_periods = fixture_periods(n_closed, max_period=MAVP_MATRIX_MAX_PERIOD)
    fine_periods = fixture_periods(n_fine // 5, n_closed, max_period=MAVP_MATRIX_MAX_PERIOD)
    periods = np.r_[closed_periods, fine_periods.repeat(5)]
    cols = dict(open=close - 0.3, high=close + 1.0, low=close - 1.0, close=close,
                volume=1000.0 + x)
    cols[PERIOD_COLUMN[0]] = periods
    missing = np.zeros(n_closed + n_fine, dtype=bool)
    missing[[40, 60, 61, n_closed - 1]] = True
    missing[n_closed + 5:n_closed + 10] = True  # second folded period
    cols = {name: np.ma.array(values, mask=missing) for name, values in cols.items()}
    minutes = np.r_[np.arange(n_closed) * 5, 5 * n_closed + np.arange(n_fine)]
    ts = (np.datetime64("2026-01-01") + minutes.astype("timedelta64[m]")).astype("datetime64[ns]")
    live = volas.DataFrame({k: v[:n_closed] for k, v in cols.items()}, index=ts[:n_closed], time_frame="5m")
    live[directive]
    for i in range(n_closed, n_closed + n_fine):
        live.append(volas.DataFrame({k: v[i:i + 1] for k, v in cols.items()}, index=ts[i:i + 1]))
        live.fulfill()
        ref = _fold_ref(live)
        _live_matches(live[directive], ref[directive], f"{directive} i={i}")


# --- an input that cannot be read is an error, never a rerun without it ------------------

BIG = 2**53 + 1  # an int64 with no exact float64: reading it as an indicator input raises
# Every command reading two or more columns, each of its inputs in turn unreadable.
_UNREADABLE = sorted((d, bad) for d, inputs in CASES.items() for bad in inputs if len(set(inputs)) > 1)


def _with_unreadable(bad, missing=(), big=()):
    """`BASE` with `bad` an int64 column holding `BIG` at the rows `big`, and every
    other column NA at the rows `missing`."""
    data = _masked_rows({col: list(missing) for col in BASE if col != bad})
    data[bad] = np.round(BASE[bad] * 100).astype("int64")
    data[bad][list(big)] = BIG
    return data


def _error(fn):
    with pytest.raises(Exception) as info:  # noqa: PT011 - the error is compared, not judged
        fn()
    return info.type, str(info.value)


@pytest.mark.parametrize("directive,bad", _UNREADABLE)
def test_an_unreadable_input_beside_missing_rows_is_the_same_error(directive, bad):
    """Other inputs missing rows change nothing: the command raises the error it raises
    on complete rows, both on first read and after the columns have been scanned."""
    want = _error(lambda: DataFrame(_with_unreadable(bad, big=[7])).exec(directive))
    assert want[0] is volas.errors.PrecisionLossError, want
    for missing in ([0], [100], [N - 1]):
        df = DataFrame(_with_unreadable(bad, missing, big=[7]))
        assert _error(lambda: df.exec(directive)) == want, missing
        assert _error(lambda: df.exec(directive)) == want, f"{missing}, reread"


@pytest.mark.parametrize("bars", [1, 3])
@pytest.mark.parametrize("directive,bad", [(d, b) for d, b in _UNREADABLE if d in _LIVE])
def test_a_refresh_over_an_unreadable_new_row_is_the_same_error(directive, bad, bars):
    """A cached column refreshed over appended rows (the single-row step, the `Vec`
    resume, the full recompute it falls back to) raises the full compute's error."""
    seed = 200
    data = _with_unreadable(bad, missing=[100, seed + 1], big=[seed])
    live = _plain_frame(data, slice(0, seed))
    live[directive]
    want = _error(lambda: _plain_frame(data, slice(0, seed + bars)).exec(directive))
    assert want[0] is volas.errors.PrecisionLossError, want

    def refresh():
        live.append(_plain_frame(data, slice(seed, seed + bars)))
        live[directive]

    assert _error(refresh) == want


def test_recursive_guard_rejects_each_omitted_command(monkeypatch):
    for command in list(RECURSIVE):
        with monkeypatch.context() as patch:
            patch.delitem(RECURSIVE, command)
            with pytest.raises(AssertionError):
                test_every_recursive_command_is_covered()

"""The directive inventory the generators draw from — derived from public metadata.

* Commands: the extension's own registry (``volas_rs._directive_commands``).
* Sub-command / alias tokens and candlestick patterns: validated through the
  directive validator itself (``volas.directive_stringify`` and ``volas.directive_lookback``).
* Argument arity and domains: probed through the validator — the "accepts at most
  N argument(s)" / "argument #i is required" / "argument #i must be ..." messages
  are the spec's ``ArgBound`` rendered, so the generators stay in sync with it.
* Binary operators: validated through ``volas.directive_stringify``.
* Executability: each line is run on a small fixture frame, with explicit numeric
  or boolean operands where the validator requires them.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass

import numpy as np

import volas
import volas_rs

from . import observe

_SUB_TOKENS: tuple[str, ...] = (
    'ah', 'al', 'ama', 'ar', 'base', 'bearish', 'br', 'bullish', 'chikou',
    'conversion', 'd', 'ddd', 'dea', 'dif', 'direction', 'doji', 'down', 'fama',
    'fastd', 'fastk', 'h', 'histogram', 'i', 'inphase', 'j', 'k', 'kijun', 'l',
    'lagging', 'lead', 'leadsine', 'line', 'lower', 'm', 'ma', 'macd', 'mama',
    'max', 'middle', 'midr', 'mids', 'min', 'minus', 'nh', 'nl', 'on', 'p',
    'plus', 'pp', 'q', 'quad', 'quadrature', 'r1', 'r2', 'r3', 's', 's1', 's2',
    's3', 'senkou_a', 'senkou_b', 'signal', 'sine', 'slowd', 'slowk', 'span_a',
    'span_b', 'strongr', 'strongs', 'tenkan', 'trend', 'u', 'up', 'upper',
    'weakr', 'weaks',
)

_CANDLE_PATTERNS: tuple[str, ...] = (
    'doji', 'marubozu', 'closingmarubozu', 'longline', 'shortline', 'highwave',
    'spinningtop', 'dragonflydoji', 'gravestonedoji', 'longleggeddoji',
    'rickshawman', 'belthold', 'hammer', 'hangingman', 'invertedhammer',
    'shootingstar', 'takuri', 'engulfing', 'harami', 'haramicross', 'piercing',
    'darkcloudcover', 'dojistar', 'homingpigeon', 'matchinglow', 'inneck',
    'onneck', 'thrusting', 'kicking', 'kickingbylength', 'separatinglines',
    'counterattack', 'morningstar', 'eveningstar', '3inside', '3outside',
    '3whitesoldiers', '3blackcrows', 'morningdojistar', 'eveningdojistar',
    'abandonedbaby', '2crows', 'upsidegap2crows', 'advanceblock',
    'stalledpattern', 'identical3crows', 'sticksandwich', 'tristar',
    'unique3river', 'gapsidesidewhite', 'tasukigap', '3starsinsouth',
    '3linestrike', 'breakaway', 'ladderbottom', 'concealbabyswall', 'mathold',
    'risefall3methods', 'xsidegap3methods', 'hikkake', 'hikkakemod',
)

_BINARY_OPERATORS: tuple[str, ...] = (
    '<=', '>=', '==', '!=', '//', '\\\\', '><', '\\', '<', '>', '+', '-', '*', '/', '&', '|', '^',
)


@dataclass(frozen=True)
class CommandFixture:
    # The parser exposes positional domains. Keep the fixture names and hints in
    # the order in which those slots appear in the public expression.
    arguments: dict[str, int]
    operands: tuple[str, ...]

    @property
    def series_suffix(self) -> str:
        return '@' + ','.join(self.operands)


COMMAND_FIXTURES = {
    'mavp': CommandFixture(
        arguments={'min_period': 2, 'max_period': 9, 'matype': 0},
        operands=('close', 'periods'),
    ),
}
PERIOD_COLUMN = (COMMAND_FIXTURES['mavp'].operands[1], 'float64')


def fixture_periods(n: int, start: int = 0, *, max_period: int | None = None) -> np.ndarray:
    """Vary the requested period within the inventory fixture's bounds."""
    arguments = COMMAND_FIXTURES['mavp'].arguments
    low, high = arguments['min_period'], arguments['max_period']
    if max_period is not None:
        high = min(high, max_period)
    return (low + np.arange(start, start + n) % (high - low + 1)).astype(np.float64)


@dataclass(frozen=True)
class ArgDomain:
    """One positional argument's legal domain, as the validator states it."""

    kind: str  # 'int' | 'float' | 'choice' | 'str'
    lo: float = 0.0
    hi: float = 0.0
    choices: tuple = ()
    required: bool = False
    fixture_hint: int | None = None


@dataclass
class Line:
    """One output line (``ma``, ``macd.signal``, ``style.doji``) and its arguments."""

    head: str  # the spelling before ':' (command or command.sub)
    canonical: str  # directive_stringify of the default form
    aliases: tuple[str, ...]  # alternative heads that canonicalize the same
    args: tuple[ArgDomain, ...]
    series_suffix: str = ''  # '@...' needed for the line to execute ('' if none)
    executes: bool = True
    kind: str = 'num'  # the output's value kind on the fixture: 'num' | 'bool'
    form: str = ''  # a spelling that executes (the default form when it does)


def commands() -> list[str]:
    return list(volas_rs._directive_commands)


def _sub_tokens() -> list[str]:
    return list(_SUB_TOKENS)


def binary_operators() -> list[str]:
    """Every binary operator spelling accepted by ``volas.directive_stringify``."""
    return [op for op in _BINARY_OPERATORS if _stringify(f'close {op} open') is not None]


def _stringify(form: str) -> str | None:
    return None if _error(form) else volas.directive_stringify(form)


def _error(form: str) -> str:
    # `directive_lookback` binds a bare command exactly as written (a missing
    # required argument is an error), where `directive_stringify` lets a bare name
    # pass as a possible column reference.
    try:
        volas.directive_stringify(form)
        volas.directive_lookback(form)
    except (volas.DirectiveError, ValueError) as e:
        return str(e)
    return ''


_BOUND_PATTERNS = [
    (re.compile(r'must be an integer >= (-?\d+)'), lambda m: ArgDomain('int', int(m[1]), int(m[1]) + 30)),
    (re.compile(r'must be an integer in \[(\d+), (\d+)\]'), lambda m: ArgDomain('int', int(m[1]), int(m[2]))),
    (re.compile(r'must be one of (.*?), got'), lambda m: ArgDomain(
        'choice', choices=tuple(int(x) for x in m[1].split(' / ')))),
    (re.compile(r'must be a finite number >= (-?[\d.]+)'), lambda m: ArgDomain('float', float(m[1]), float(m[1]) + 5)),
    (re.compile(r'must be a finite number > (-?[\d.]+)'), lambda m: ArgDomain('float', float(m[1]) + 1e-3, float(m[1]) + 5)),
    (re.compile(r'must be a number in \[(-?[\d.]+), (-?[\d.]+)\]'), lambda m: ArgDomain('float', float(m[1]), float(m[2]))),
    (re.compile(r'must be a finite number'), lambda m: ArgDomain('float', -5.0, 5.0)),
    (re.compile(r'must be a time-frame label'), lambda m: ArgDomain(
        'str', choices=tuple(str(getattr(volas.TimeFrame, a)) for a in ('m1', 'm5', 'H1', 'D1')))),
]


def _parse_domain(err: str, i: int) -> ArgDomain:
    if f'argument #{i} ' in err:
        for pattern, build in _BOUND_PATTERNS:
            m = pattern.search(err)
            if m:
                return build(m)
    raise AssertionError(f'argument #{i}: unrecognised domain in {err!r}')


def _arity(head: str) -> int:
    err = _error(f"{head}:{','.join(['1'] * 12)}")
    m = re.search(r'accepts at most (\d+) argument', err)
    return int(m[1]) if m else 0


def _args(head: str) -> tuple[ArgDomain, ...]:
    """Each slot's domain and whether it is required, probed left to right with the
    earlier required slots filled (the validator reports the first bad slot)."""
    arity = _arity(head)
    filled = [''] * arity
    out = []
    fixture = COMMAND_FIXTURES.get(head.lower())
    hints = tuple(fixture.arguments.values()) if fixture else ()
    for i in range(arity):
        probe = filled[:i] + ['zz']
        domain = _parse_domain(_error(f"{head}:{','.join(probe)}"), i)
        given = f"{head}:{','.join(filled[:i])}" if any(filled[:i]) else head
        required = _error(given).endswith(f': argument #{i} is required')
        arg = ArgDomain(domain.kind, domain.lo, domain.hi, domain.choices, required,
                        hints[i] if i < len(hints) else None)
        if required:
            filled[i] = sample_value(arg, 5)
        out.append(arg)
    return tuple(out)


def fixture_form(head: str, args: tuple[ArgDomain, ...] | None = None, **overrides: int) -> str:
    """Supply required scalars and operands, with optional named fixture arguments."""
    fixture = COMMAND_FIXTURES.get(head.lower())
    names = tuple(fixture.arguments) if fixture else ()
    if unknown := overrides.keys() - names:
        raise TypeError(f'{head}: unknown fixture arguments {sorted(unknown)}')
    if args is None:
        args = _args(head)
    given = {i: sample_value(arg, 5) for i, arg in enumerate(args) if arg.required}
    given.update({i: str(overrides[name]) for i, name in enumerate(names) if name in overrides})
    vals = [given.get(i, '') for i in range(max(given, default=-1) + 1)]
    form = f"{head}:{','.join(vals)}" if vals else head
    if fixture:
        return form + fixture.series_suffix
    error = _error(form)
    if error.endswith(': series argument #1 is required'):
        return form + '@close,open'
    if head.lower() == 'repeat' and error.endswith(': series argument #0 is required'):
        return form + '@(close > open)'
    return form


def sample_value(domain: ArgDomain, hint: int) -> str:
    """A deterministic in-domain token from the fixture or caller's hint."""
    if domain.fixture_hint is not None:
        hint = domain.fixture_hint
    if domain.kind == 'int':
        lo, hi = int(domain.lo), int(domain.hi)
        return str(min(hi, max(lo, hint)))
    if domain.kind == 'choice':
        return str(domain.choices[hint % len(domain.choices)])
    if domain.kind == 'str':
        return domain.choices[hint % len(domain.choices)]
    lo, hi = domain.lo, domain.hi
    return repr(round(lo + (hi - lo) * ((hint % 7) / 7.0), 4))


def _fixture() -> volas.DataFrame:
    rng = np.random.default_rng(7)
    c = 100 + np.cumsum(rng.standard_normal(80))
    o = c + 0.4 * rng.standard_normal(80)
    return volas.DataFrame({'open': o, 'high': np.maximum(o, c) + rng.uniform(0.1, 1.5, 80),
                            'low': np.minimum(o, c) - rng.uniform(0.1, 1.5, 80), 'close': c,
                            'volume': rng.uniform(1, 100, 80), PERIOD_COLUMN[0]: fixture_periods(80)})


@functools.cache
def lines() -> tuple[Line, ...]:
    """Every output line of the directive language, with its argument domains."""
    tokens = _sub_tokens()
    patterns = _CANDLE_PATTERNS
    heads: dict[str, list[str]] = {}
    registered = commands()
    for cmd in registered:
        candidates = [cmd] + [f'{cmd}.{t}' for t in tokens]
        if cmd == 'style':
            candidates += [f'style.{p}' for p in patterns]
        for head in candidates:
            canon = _stringify(fixture_form(head, _args(head)))
            if canon is None:
                continue
            key = canon.split(':')[0].split('@')[0]
            heads.setdefault(key, []).append(head)
    fixture = _fixture()
    out = []
    for key, spellings in sorted(heads.items()):
        head = key
        args = _args(head)
        complete = fixture_form(head, args)
        form, at, operands = complete.partition('@')
        suffix = at + operands
        line = Line(head=head, canonical=_stringify(complete) or complete,
                    aliases=tuple(sorted(set(spellings) - {head})), args=args,
                    form=form, series_suffix=suffix)
        # The default spelling, else the first argument given explicitly (a revision
        # may not resolve a bare default form), both with the required operands.
        explicit = f'{head}:{sample_value(args[0], 5)}' if args else form
        for spelling in dict.fromkeys((form, explicit)):
            try:
                values = observe.exec_values(fixture, spelling + suffix)
            except Exception:
                continue
            line.form = spelling
            line.kind = 'bool' if values.dtype in (np.bool_, object) else 'num'
            break
        else:
            line.executes = False
        out.append(line)
    missing = set(registered) - {line.head.split('.', 1)[0] for line in out if line.executes}
    if missing:
        raise AssertionError(f'No executable fixture for registered directives: {", ".join(sorted(missing))}')
    return tuple(out)


def executable_lines() -> tuple[Line, ...]:
    return tuple(line for line in lines() if line.executes)


# The recursions by kind (spec::is_recursive): the commands whose value depends on
# every row before, and the TA-Lib MA-type argument slots (a command given one may be
# a recursion whatever its default arguments compute). A slice keeps such a column
# only by its carried states, and a windowed frame refuses them when requested after
# construction; an early jump in the fixture (`unbounded_memory`) does not reveal
# every one.
_RECURSIVE = frozenset({
    'ema', 'smma', 'dema', 'tema', 't3', 'kama', 'macd', 'macdfix', 'kdj', 'rsi', 'crsi',
    'stochrsi', 'cmo', 'trix', 'pvt', 'nvi', 'pvi', 'obv', 'ad', 'adosc', 'mass_index',
    'efi', 'tsi', 'keltner', 'kcw', 'stoch_momentum', 'wad', 'asi', 'supertrend', 'atr',
    'natr', 'plus_dm', 'minus_dm', 'plus_di', 'minus_di', 'dx', 'adx', 'adxr', 'sar',
    'sarext', 'ht_dcperiod', 'ht_dcphase', 'ht_phasor', 'ht_sine', 'ht_trendline',
    'ht_trendmode', 'mama'})
# Keyed by line where the MA type is one line's alone (`stochf.d`; `stochf.k` reads none).
_MATYPE_SLOTS = {'ma': 1, 'apo': 2, 'ppo': 2, 'mavp': 2, 'stochf.d': 2, 'macdext': 1, 'stoch': 2}
_ARGS = re.compile(r'\b([a-z_]+)(\.[a-z_]+)?:([^@\s()]*)')


def _line(table, head, sub):
    """``table``'s entry for the line ``head`` + ``sub`` (its own, else its command's)."""
    return table.get(head + sub, table.get(head))


def recursive(text: str) -> bool:
    """Whether ``text`` reads a recursion by kind: a recursive command, or an MA-type
    argument given to a command that takes one."""
    names = {m.split('.')[0] for m in re.findall(r'[a-z_][a-z_0-9.]*', text.lower())}
    return bool(names & _RECURSIVE) or any(
        _line(_MATYPE_SLOTS, head, sub) is not None and len(args.split(',')) > _line(_MATYPE_SLOTS, head, sub)
        for head, sub, args in _ARGS.findall(text.lower()))


# The MA-type argument slots of each command taking them, and the codes selecting a
# recursive average (spec::is_recursive_matype); an omitted one is SMA (0).
# The (period, MA-type) argument positions of each generic moving average with the
# spec's defaults (spec::is_recursive): an MA type selecting a recursive average makes a
# recursion, except at period 1 (every type is the identity there).
_AVERAGES = {'ma': ((0, 1),), 'apo': ((0, 2), (1, 2)), 'ppo': ((0, 2), (1, 2)), 'mavp': ((1, 2),),
             'stochf.d': ((1, 2),), 'macdext': ((0, 1), (2, 3), (4, 5)), 'stoch': ((1, 2), (3, 4))}
_AVERAGE_DEFAULTS = {'apo': ('12', '26', '0'), 'ppo': ('12', '26', '0'), 'stochf.d': ('5', '3', '0'),
                     'stoch': ('5', '3', '0', '3', '0'), 'macdext': ('12', '0', '26', '0', '9', '0')}
_RECURSIVE_MATYPES = {'1', '3', '4', '6', '7', '8'}


def recursion(text: str) -> bool:
    """Whether a recursion appears anywhere in ``text`` exactly as the engine decides it
    (spec::is_recursive per command): a recursive command, or an MA-type argument that
    selects a recursive average of a period above 1."""
    names = {m.split('.')[0] for m in re.findall(r'[a-z_][a-z_0-9.]*', text.lower())}
    if names & _RECURSIVE:
        return True
    for head, sub, args in _ARGS.findall(text.lower()):
        given = [a.strip() for a in args.split(',')]
        defaults = _line(_AVERAGE_DEFAULTS, head, sub) or ()

        def arg(i):
            if i < len(given) and given[i]:
                return given[i]
            return defaults[i] if i < len(defaults) else '0'

        if any(arg(m) in _RECURSIVE_MATYPES and arg(p) != '1' for p, m in _line(_AVERAGES, head, sub) or ()):
            return True
    return False


# The running accumulators (spec::accumulates: history class 2) — `stochf` only on its
# `.d` line — and the class-3 count (`increase`).
_ACCUMULATORS = frozenset({
    'accbands', 'apo', 'bbi', 'bbw', 'beta', 'bias', 'boll', 'cci', 'cmf', 'cog', 'coppock',
    'correl', 'dkx', 'dma', 'dpo', 'emv', 'hma', 'hv', 'imi', 'kst', 'linearreg',
    'linearreg_angle', 'linearreg_intercept', 'linearreg_slope', 'ma', 'macdext', 'mavp', 'mfi',
    'ppo', 'relative_vigor', 'stddev', 'stoch', 'sum', 'trima', 'tsf', 'ttm_squeeze', 'ultosc',
    'var', 'vr', 'vwma', 'wma', 'wvad'})
_STOCHF_D = re.compile(r'\bstochf\.(d|fastd)\b')


def history_class(text: str) -> int:
    """The highest history class among ``text``'s commands (spec::history_class): 3 for a
    recursion or `increase`, 2 for a running accumulator, else 1."""
    names = {m.split('.')[0] for m in re.findall(r'[a-z_][a-z_0-9.]*', text.lower())}
    if recursion(text) or 'increase' in names:
        return 3
    if names & _ACCUMULATORS or _STOCHF_D.search(text.lower()):
        return 2
    return 1


@functools.cache
def unbounded_memory() -> frozenset[str]:
    """Commands with a line whose output still depends on a row more than its
    lookback behind (recursive / cumulative / positional): a large jump early in the
    fixture changes their output after the warm-up of a cut at that row."""
    base = _fixture()
    cols = {c: np.asarray(base[c], float).copy() for c in base.columns}
    for c in ('open', 'high', 'low', 'close'):
        cols[c][3] *= 1.5
    cols['volume'][3] *= 7
    jumped = volas.DataFrame(cols)
    out = set()
    for line in executable_lines():
        form = line.form + line.series_suffix
        try:
            start = 4 + 2 * volas.directive_lookback(form) + 2
            a = base.exec(form, dtype='float64')[start:]
            b = jumped.exec(form, dtype='float64')[start:]
        except Exception:
            continue
        # A relative 1e-9 slack: running-sum kernels keep a rounding residue of a row
        # that left their window (the open last-ULP drift), which is not memory.
        scale = np.nanmax(np.abs(a), initial=1.0) if np.isfinite(a).any() else 1.0
        if start >= len(base) or not np.allclose(a, b, rtol=0, atol=1e-9 * scale, equal_nan=True):
            out.add(line.head.split('.')[0])
    return frozenset(out)


@functools.cache
def position_valued() -> frozenset[str]:
    """Heads whose output is a row position (it shifts by exactly the dropped rows
    when the same data is computed without its first rows)."""
    fixture = _fixture()
    tail = fixture.iloc[20:]
    out = set()
    for line in executable_lines():
        form = line.form + line.series_suffix
        try:
            full = fixture.exec(form, dtype='float64')[40:]
            cut = tail.exec(form, dtype='float64')[20:]
        except Exception:
            continue
        ok = np.isfinite(full) & np.isfinite(cut)
        if ok.any() and np.array_equal(full[ok] - cut[ok], np.full(ok.sum(), 20.0)):
            out.add(line.head)
    return frozenset(out)

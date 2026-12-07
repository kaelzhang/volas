"""Purpose-built regression tests for seeded name indexing, indexed
name-membership checks, and unified equivalent-spelling lookups."""

from __future__ import annotations

import time
import numpy as np
import pytest

import volas
from volas import DataFrame, read_csv

_MASK64 = (1 << 64) - 1
_FX_SEED = 0x517CC1B727220A95


def _rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & _MASK64


def _fxhash_str(s: str) -> int:
    b = s.encode('ascii')
    h = 0
    i = 0
    while i + 8 <= len(b):
        w = int.from_bytes(b[i : i + 8], 'little')
        h = ((_rotl64(h, 5) ^ w) * _FX_SEED) & _MASK64
        i += 8
    if i + 4 <= len(b):
        w = int.from_bytes(b[i : i + 4], 'little')
        h = ((_rotl64(h, 5) ^ w) * _FX_SEED) & _MASK64
        i += 4
    if i + 2 <= len(b):
        w = int.from_bytes(b[i : i + 2], 'little')
        h = ((_rotl64(h, 5) ^ w) * _FX_SEED) & _MASK64
        i += 2
    if i < len(b):
        h = ((_rotl64(h, 5) ^ b[i]) * _FX_SEED) & _MASK64
    return ((_rotl64(h, 5) ^ 0xFF) * _FX_SEED) & _MASK64


def _fxhash_colliding_names(count: int) -> list[str]:
    """Deterministically build `count` distinct 16-byte printable ASCII names that
    all hash to the exact same 64-bit unseeded FxHash value."""
    target = 0x6161616161616161
    rng = np.random.default_rng(1475)
    # Printable ASCII safe for CSV headers and plain (non-directive) column names.
    safe = bytes(
        c
        for c in range(0x21, 0x7F)
        if chr(c) not in ',"\':@()+-*/<>=! .#'
    )
    safe_arr = np.frombuffer(safe, dtype=np.uint8)
    ok_lut = np.zeros(256, dtype=bool)
    ok_lut[safe_arr] = True

    out: list[str] = []
    seen: set[str] = set()
    while len(out) < count:
        raw = safe_arr[rng.integers(0, len(safe_arr), size=(400_000, 8), dtype=np.uint8)]
        w1 = raw.view(np.uint64).ravel()
        h1 = w1 * np.uint64(_FX_SEED)
        rot = (h1 << np.uint64(5)) | (h1 >> np.uint64(59))
        w2 = rot ^ np.uint64(target)
        b2 = w2.view(np.uint8).reshape(-1, 8)
        mask = ok_lut[b2].all(axis=1)
        for idx in np.nonzero(mask)[0]:
            s = (raw[idx].tobytes() + b2[idx].tobytes()).decode('ascii')
            if s not in seen:
                seen.add(s)
                out.append(s)
                if len(out) >= count:
                    break
    assert len({_fxhash_str(s) for s in out}) == 1
    return out


def _random_names(count: int) -> list[str]:
    rng = np.random.default_rng(1476)
    alpha = np.frombuffer(b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_', dtype=np.uint8)
    raw = alpha[rng.integers(0, len(alpha), size=(count * 2, 15), dtype=np.uint8)]
    out: list[str] = []
    seen: set[str] = set()
    for row in raw:
        s = 'r' + row.tobytes().decode('ascii')
        if s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) >= count:
                break
    return out


def _best_cpu_time(fn, repeats: int = 3) -> float:
    best = float('inf')
    for _ in range(repeats):
        t0 = time.process_time()
        fn()
        dt = time.process_time() - t0
        if dt < best:
            best = dt
    return best


def test_fxhash_colliding_column_names_do_not_degenerate(tmp_path):
    # Python has no internal probe counter; the deterministic probe-count proof lives
    # in `volas_core::seeded_hash::tests::fxhash_colliding_names_do_not_degenerate_seeded_map`.
    # Here we verify end-to-end CPU work on colliding vs random names stays within a
    # generous ratio bound (unfixed base is 6.5x..52x slower at W=4000).
    width = 3000
    colliding = _fxhash_colliding_names(width)
    control = _random_names(width)

    col_dict = {k: [1.0] for k in colliding}
    ctl_dict = {k: [1.0] for k in control}

    t_ctl_new = _best_cpu_time(lambda: DataFrame(ctl_dict))
    t_col_new = _best_cpu_time(lambda: DataFrame(col_dict))
    assert t_col_new <= max(t_ctl_new * 4.0, 0.02), (t_ctl_new, t_col_new)

    df_ctl = DataFrame(ctl_dict)
    df_col = DataFrame(col_dict)
    half_ctl = control[: width // 2]
    half_col = colliding[: width // 2]

    t_ctl_sel = _best_cpu_time(lambda: df_ctl[half_ctl])
    t_col_sel = _best_cpu_time(lambda: df_col[half_col])
    assert t_col_sel <= max(t_ctl_sel * 4.0, 0.02), (t_ctl_sel, t_col_sel)

    p_ctl = tmp_path / 'ctl.csv'
    p_col = tmp_path / 'col.csv'
    row = ','.join(['1.0'] * width)
    p_ctl.write_text(','.join(control) + '\n' + row + '\n')
    p_col.write_text(','.join(colliding) + '\n' + row + '\n')

    t_ctl_csv = _best_cpu_time(lambda: read_csv(str(p_ctl)))
    t_col_csv = _best_cpu_time(lambda: read_csv(str(p_col)))
    assert t_col_csv <= max(t_ctl_csv * 4.0, 0.02), (t_ctl_csv, t_col_csv)

    bar_ctl = {k: 2.0 for k in control}
    bar_col = {k: 2.0 for k in colliding}
    t_ctl_app = _best_cpu_time(lambda: df_ctl.copy().append(bar_ctl))
    t_col_app = _best_cpu_time(lambda: df_col.copy().append(bar_col))
    assert t_col_app <= max(t_ctl_app * 4.0, 0.02), (t_ctl_app, t_col_app)


def test_drop_astype_and_append_scale_linearly_with_width():
    # Unfixed linear Vec scans in drop/astype grew ~3.8x when width doubled from 2500->5000.
    small_w, large_w = 2500, 5000
    small_names = _random_names(small_w)
    large_names = _random_names(large_w)
    df_small = DataFrame({k: [1.0] for k in small_names})
    df_large = DataFrame({k: [1.0] for k in large_names})

    small_drop = small_names[::2]
    large_drop = large_names[::2]
    t_drop_s = _best_cpu_time(lambda: df_small.drop(small_drop, axis=1))
    t_drop_l = _best_cpu_time(lambda: df_large.drop(large_drop, axis=1))
    assert t_drop_l <= max(t_drop_s * 3.0, 0.015), (t_drop_s, t_drop_l)

    small_cast = {k: 'float32' for k in small_drop}
    large_cast = {k: 'float32' for k in large_drop}
    t_cast_s = _best_cpu_time(lambda: df_small.astype(small_cast))
    t_cast_l = _best_cpu_time(lambda: df_large.astype(large_cast))
    assert t_cast_l <= max(t_cast_s * 3.0, 0.015), (t_cast_s, t_cast_l)

    bar_l = {k: 2.0 for k in large_names}
    df_large.append(bar_l)
    assert len(df_large) == 2
    assert df_large[large_names[-1]].to_list() == [1.0, 2.0]

    # Axis-1 drop handles missing labels cleanly for both raise and ignore modes.
    small = DataFrame({'a': [1.0], 'b': [2.0]})
    assert small.drop(['missing'], axis=1, errors='ignore').columns == ['a', 'b']
    with pytest.raises(KeyError, match='missing'):
        small.drop(['missing'], axis=1)


def test_equivalent_directive_spellings_across_all_lookup_entries():
    # Cached directive column: 'ma:2' queried as both 'ma:2' and 'ma: 2'.
    d = DataFrame({'close': [1.0, 3.0, 2.0, 4.0]})
    d['ma:2']

    assert 'ma:2' in d
    assert 'ma: 2' in d
    assert 'ma:5' not in d

    assert d.nlargest(2, 'ma: 2')['close'].to_list() == d.nlargest(2, 'ma:2')['close'].to_list()
    assert d.nsmallest(2, 'ma: 2')['close'].to_list() == d.nsmallest(2, 'ma:2')['close'].to_list()
    assert d.iloc[1]['ma: 2'] == d.iloc[1]['ma:2'] == 2.0

    # Cached columns stay non-data for set_index, astype, and rename.
    with pytest.raises(KeyError, match='ma: 2'):
        d.set_index('ma: 2')
    with pytest.raises(KeyError, match='ma: 2'):
        d.astype({'ma: 2': 'float32'})
    assert d.rename({'ma: 2': 'x'}).columns == ['close']

    # Data column owning directive identity 'ma:2', addressed via 'ma: 2'.
    idx = volas.to_datetime([
        '2024-01-01 00:00',
        '2024-01-01 00:01',
        '2024-01-01 00:02',
        '2024-01-01 00:03',
    ])
    d2_plain = DataFrame({'ma:2': [1.0, 3.0, 2.0, 4.0], 'close': [10.0, 20.0, 30.0, 40.0]})
    assert 'ma: 2' in d2_plain
    assert d2_plain.nlargest(2, 'ma: 2')['close'].to_list() == [40.0, 20.0]
    assert d2_plain.nsmallest(2, 'ma: 2')['close'].to_list() == [10.0, 30.0]
    assert d2_plain.iloc[1]['ma: 2'] == 3.0

    d2 = DataFrame({'ma:2': [1.0, 3.0, 2.0, 4.0], 'close': [10.0, 20.0, 30.0, 40.0]}, index=idx)
    assert 'ma: 2' in d2
    assert d2.iloc[1]['ma: 2'] == 3.0

    renamed = d2.rename({'ma: 2': 'x'})
    assert renamed.columns == ['x', 'close']
    assert renamed['x'].to_list() == [1.0, 3.0, 2.0, 4.0]
    assert d2.rename({'nonexistent': 'x'}).columns == ['ma:2', 'close']

    indexed = DataFrame({'ma:2': [10, 20, 30, 40], 'close': [1.0, 2.0, 3.0, 4.0]}).set_index('ma: 2')
    assert indexed.columns == ['close']
    assert indexed.index.tolist() == [10, 20, 30, 40]
    assert indexed.reset_index().columns == ['ma:2', 'close']

    casted = d2.astype({'ma: 2': 'float32'})
    assert casted.dtypes['ma:2'] == 'float32'
    dt_casted = DataFrame({'ma:2': [1704067200, 1704067260]}).astype({'ma: 2': 'datetime64[s]'})
    assert dt_casted.dtypes['ma:2'] == 'datetime64[ns]'

    cum = d2.cumulate('5m', cumulators={'ma: 2': 'sum'})
    assert cum['ma:2'].to_list() == [10.0]
    with pytest.raises(ValueError, match=r'00:01.*cumulate'):
        DataFrame(d2, time_frame='5m', cumulators={'ma: 2': 'sum'})
    aligned = volas.to_datetime([
        '2024-01-01 00:00', '2024-01-01 00:05', '2024-01-01 00:10', '2024-01-01 00:15',
    ])
    seeded = DataFrame(d2, index=aligned, time_frame='5m', cumulators={'ma: 2': 'sum'})
    seeded.append(DataFrame({'ma:2': [5.0], 'close': [50.0]}, index=volas.to_datetime(['2024-01-01 00:16'])))
    assert seeded['ma:2'].to_list() == [1.0, 3.0, 2.0, 9.0]

    # Conflicting equivalent keys targeting the same physical column raise ValueError.
    with pytest.raises(ValueError, match='conflicting keys'):
        d2.rename({'ma:2': 'x', 'ma: 2': 'y'})
    with pytest.raises(ValueError, match='conflicting keys'):
        d2.astype({'ma:2': 'float32', 'ma: 2': 'float64'})
    with pytest.raises(ValueError, match='conflicting keys'):
        d2.cumulate('5m', cumulators={'ma:2': 'sum', 'ma: 2': 'first'})
    with pytest.raises(ValueError, match='does not exist in the frame'):
        d2.cumulate('5m', cumulators={'missing': 'sum'})


def test_directive_facts_resolves_shadowed_columns():
    import volas_rs

    facts = volas_rs._directive_facts('ema:2@(ma:2)', columns=['close', 'MA:02'])
    assert facts['lookback'] == 1
    assert facts['history_class'] == 3

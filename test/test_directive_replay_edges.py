"""Cache refresh and boundary replay preserve directive values and types."""

import numpy as np
import pytest

from volas import DataFrame
from test.exact import assert_exact
from test.harness.continuation import raw_checkpoint_for


def _state(df):
    return df.__reduce__()[1][0]


def _raw_slice(source, start, columns):
    """Restore the same slice with an explicit raw replay prefix."""
    restore, (state,) = source.iloc[start:].__reduce__()
    entry, = state['computed']
    stop = state['origin']
    rows = [(name, (str(values.dtype), values[:stop - entry['since']], None)) for name, values in columns]
    checkpoint = raw_checkpoint_for(state, entry, stop, rows)
    return restore({
        **state, 'lead': [], 'lead_rows': 0,
        'computed': [{**entry, 'checkpoint': checkpoint}],
    })


@pytest.mark.parametrize('directive', ['-(ema:3 > ema:5)', '-(-(ema:3 > ema:5))',
                                       '-(~(ema:3 > ema:5))', '-(close > ma:5)'])
@pytest.mark.parametrize('close', [21.0, np.nan])
def test_append_preserves_the_nullable_int64_result_of_a_chain(directive, close):
    values = np.arange(1.0, 21.0)
    frame = DataFrame({'close': values})
    assert frame[directive].dtype == 'int64'
    frame.append({'close': close})
    got = frame[directive]
    want = DataFrame({'close': np.r_[values, close]})[directive]
    assert got.dtype == want.dtype == 'int64'
    assert_exact(got.to_numpy(dtype='float64'), want.to_numpy(dtype='float64'))


@pytest.mark.parametrize('period', [1000, np.iinfo(np.uintp).max])
@pytest.mark.parametrize('fastk', [1, 5])
def test_stochrsi_mama_caches_state_without_retaining_inactive_period_rows(period, fastk):
    directive = f'stochrsi.d:14,{fastk},{period},7'
    values = 100.0 + np.sin(np.arange(701) * 0.37)
    frame = DataFrame({'close': values[:-1]})
    frame[directive]
    assert _state(frame)['computed'][0]['state'] is not None
    tail = frame.iloc[600:]
    state = _state(tail)
    # The closest anchor is row 511. Only the rows since it are kept.
    assert state['computed'][0]['checkpoint']['binding']['covered'][1] == 512
    assert len(state['lead'][0][1][1]) == 88
    tail.append({'close': values[-1]})
    want = DataFrame({'close': values})[directive]
    assert_exact(tail[directive].to_numpy(), want.iloc[600:].to_numpy())


def test_nested_slice_replays_from_a_history_that_started_at_nonzero_origin():
    close = 100.0 + np.sin(np.arange(1150) * 0.31)
    values = {'close': close, 'high': close + 1.0, 'low': close - 1.0}
    directive = 'ema:5@(willr:5)'
    parent = DataFrame(values).iloc[511:]
    parent[directive]
    tail = parent.iloc[515:]
    state = _state(tail)
    assert state['computed'][0]['since'] == 511
    # The slice retains the nearby periodic anchor and the inputs its replay reads.
    assert state['computed'][0]['checkpoint']['binding']['covered'][1] == 1024
    assert len(state['lead'][0][1][1]) == 6
    tail.iloc[0, 0] = 101.5
    replaced = {key: value[511:].copy() for key, value in values.items()}
    replaced['close'][515] = 101.5
    want = DataFrame(replaced)[directive].to_numpy()
    assert_exact(tail[directive].to_numpy(), want[515:])


@pytest.mark.parametrize('end', [521, 530, 551, 560])
def test_a_write_replays_raw_checkpoints_of_a_warming_mavp_chain(end):
    directive = 'ma:550@(mavp:2,10,1@close,p)'
    values = 10.0 + np.arange(end)
    periods = np.full(end, 3.0)
    frame = DataFrame({'close': values, 'p': periods})
    frame[directive]
    tail = _raw_slice(frame, 520, [('close', values), ('p', periods)])
    checkpoint = _state(tail)['computed'][0]['checkpoint']
    assert checkpoint['binding']['covered'][1] == 520
    assert checkpoint['kind'] == 'raw'
    assert len(checkpoint['columns'][0][1][1]) == 520
    tail.iloc[0, 0] = 999.0
    values[520] = 999.0
    want = DataFrame({'close': values, 'p': periods})[directive]
    assert_exact(tail[directive].to_numpy(), want.iloc[520:].to_numpy())
    new_close = 10.0 + np.arange(end, end + 40)
    new_periods = np.full(40, 5.0)
    tail.append(DataFrame({'close': new_close, 'p': new_periods}, index=list(range(end, end + 40))))
    want = DataFrame({'close': np.r_[values, new_close], 'p': np.r_[periods, new_periods]})[directive]
    assert_exact(tail[directive].to_numpy(), want.iloc[520:].to_numpy())


def test_replay_of_a_newer_directive_excludes_another_directives_older_lead():
    close = 100.0 + np.sin(np.arange(1130) * 0.31)
    values = {'close': close, 'high': close + 1.0, 'low': close - 1.0}
    directive = 'ema:5@(willr:5)'
    source = DataFrame(values)
    source['ema:1000']
    parent = source.iloc[511:]
    parent[directive]
    prefix = parent.iloc[:17]
    assert len(_state(prefix)['lead'][0][1][1]) == 511
    prefix.append(DataFrame({k: v[528:529] for k, v in values.items()}, index=[528]))
    want = DataFrame({k: v[511:529] for k, v in values.items()})[directive]
    assert_exact(prefix[directive].to_numpy(), want.to_numpy())


def test_raw_warmup_checkpoint_accepts_lossless_widening_and_pickle():
    import pickle

    directive = 'ema:3+wma:600'
    source = DataFrame({'close': list(range(1, 581))})
    source[directive]
    sliced = _raw_slice(source, 550, [('close', np.arange(1, 581, dtype=np.int64))])
    assert _state(sliced)['computed'][0]['checkpoint']['columns']
    sliced['close'] = [100.5] * 30
    sliced.fulfill()
    restored = pickle.loads(pickle.dumps(sliced))
    for _ in range(24):
        restored.append({'close': 101.5})
    expected = DataFrame({'close': [*map(float, range(1, 551)), *([100.5] * 30), *([101.5] * 24)]})
    assert_exact(restored[directive].to_numpy(), expected[directive].to_numpy()[550:])


def test_raw_warmup_checkpoint_refuses_a_nonnumeric_replacement():
    directive = 'ema:3+wma:600'
    source = DataFrame({'close': list(range(1, 581))})
    source[directive]
    sliced = _raw_slice(source, 550, [('close', np.arange(1, 581, dtype=np.int64))])
    assert not _state(sliced)['lead']
    with pytest.raises(TypeError, match='checkpoint'):
        sliced['close'] = ['bad'] * 30
    assert sliced['close'].to_list() == list(range(551, 581))


def test_raw_warmup_checkpoint_with_stateless_operand_crosses_warmup_and_continues():
    directive = 'ema:3+wma:600+hhv:100@close'
    source = DataFrame({'close': list(range(1, 581))})
    source[directive]
    sliced = _raw_slice(source, 550, [('close', np.arange(1, 581, dtype=np.int64))])
    assert _state(sliced)['computed'][0]['checkpoint']['columns']
    sliced['close'] = [100.5] * 30
    sliced.fulfill()
    for _ in range(24):
        sliced.append({'close': 101.5})
    expected = DataFrame({'close': [*map(float, range(1, 551)), *([100.5] * 30), *([101.5] * 24)]})
    assert_exact(sliced[directive].to_numpy(), expected[directive].to_numpy()[550:])
    sliced.append({'close': 102.5})
    expected_next = DataFrame({'close': [*map(float, range(1, 551)), *([100.5] * 30), *([101.5] * 24), 102.5]})
    assert_exact(sliced[directive].to_numpy(), expected_next[directive].to_numpy()[550:])


def test_raw_warmup_checkpoint_survives_anchor_slice_prefix_slice_and_compaction():
    # Advancing past an anchor boundary retains lead rows from the raw checkpoint.
    directive = 'ema:3+wma:600+hhv:600@close'
    seed = [float(i) for i in range(1, 581)]
    tail_vals = [101.5] * 600
    source = DataFrame({'close': seed})
    source[directive]
    sliced = source.iloc[550:]
    sliced.append(DataFrame({'close': tail_vals}, index=list(range(580, 1180))))
    sliced.fulfill()
    far = sliced.iloc[520:]
    far.iloc[0, 0] = 999.0
    full_far = [*seed, *tail_vals]
    full_far[1070] = 999.0
    assert_exact(far[directive].to_numpy(), DataFrame({'close': full_far})[directive].to_numpy()[1070:])

    # A prefix slice recovers its carried states lazily from the raw warm-up checkpoint.
    prefix = sliced.iloc[:60]
    prefix.append(DataFrame({'close': [102.5]}, index=[610]))
    full_prefix = [*seed, *tail_vals[:30], 102.5]
    assert_exact(prefix[directive].to_numpy(), DataFrame({'close': full_prefix})[directive].to_numpy()[550:])

    # Wrapping a raw-checkpoint slice in a windowed frame captures pending across replay and compacts cleanly.
    window_dir = 'ema:3+wma:600'
    src_w = DataFrame({'close': seed})
    src_w[window_dir]
    win = DataFrame(src_w.iloc[550:], window=10, max_lookback=[window_dir])
    pre_compact = [101.5] * 1185
    post_compact = [102.5] * 15
    win.append(DataFrame({'close': pre_compact}, index=list(range(580, 1765))))
    win.fulfill()
    win.append(DataFrame({'close': post_compact}, index=list(range(1765, 1780))))
    win.fulfill()
    win.iloc[0, 0] = 999.0
    full_win = [*seed, *pre_compact, *post_compact]
    full_win[-10] = 999.0
    assert_exact(win[window_dir].to_numpy(), DataFrame({'close': full_win})[window_dir].to_numpy()[-10:])


@pytest.mark.parametrize('matype', [1, 3, 4, 6, 7, 8])
@pytest.mark.parametrize('template', [
    'ma:550@(mavp:2,3,{mt}@(1),(2))',
    'mavp:2,3,{mt}@(ma:550@(1)),(2)',
])
@pytest.mark.parametrize('offset', [0, 100])
def test_zero_column_mavp_chains_continue_across_slice_append_write_window_and_pickle(
    matype, template, offset,
):
    import pickle

    cmd = template.format(mt=matype)
    total = offset + 590
    seed_end = offset + 521
    base = DataFrame({'unused': np.arange(float(total))})
    full = base.iloc[offset:]
    want = full[cmd].to_numpy()[520:]
    assert np.isfinite(want[-1])

    seed = base.iloc[offset:seed_end]
    seed[cmd]
    tail = _raw_slice(seed, 520, [])
    cp = _state(tail)['computed'][0]['checkpoint']
    assert cp['kind'] == 'raw'
    assert cp['binding']['covered'] == (offset, offset + 520)
    assert cp['columns'] == []

    extra = DataFrame(
        {'unused': np.arange(float(seed_end), float(total))},
        index=list(range(seed_end, total)),
    )

    # 1. Direct slice + append.
    direct = tail.copy()
    direct.append(extra)
    assert_exact(direct[cmd].to_numpy(), want)

    # 2. Pickle round-trip + append.
    restored = pickle.loads(pickle.dumps(tail))
    restored.append(extra)
    assert_exact(restored[cmd].to_numpy(), want)

    # 3. Mutating an unrelated column on the slice, reading, then appending still replays cleanly.
    mutated = tail.copy()
    mutated.iloc[0, 0] = -1.0
    assert_exact(mutated[cmd].to_numpy(), want[:1])
    mutated.append(extra)
    assert_exact(mutated[cmd].to_numpy(), want)

    # 4. Wrapping the slice in a windowed frame and appending across compaction.
    if matype == 1 and offset == 0:
        win = DataFrame(tail, window=10, max_lookback=[cmd])
        win.append(extra)
        assert_exact(win[cmd].to_numpy(), want[-10:])


@pytest.mark.parametrize(('directive', 'expected_val'), [
    ('hhv:3@(1)', 1.0),
    ('median:3@(1)', 1.0),
    ('rsv:3@(2),(0),(1)', 50.0),
    ('ema:2@(hhv:3@(1))', 1.0),
    ('mavp:2,3,1@(hhv:3@(1)),(2)', 1.0),
])
def test_zero_data_column_sliced_constant_directives_preserve_lead_across_pickle(directive, expected_val):
    import pickle

    # 8 rows of constant-only directives: slicing to tail or middle, dropping the last
    # raw column, or adding a data column after slicing leaves zero lead columns while
    # still requiring the lead row extent to continue windows and recursive chains.
    source = DataFrame({}, index=list(range(8)))
    source[directive]

    # 1. Tail slice -> pickle round-trip -> append.
    tail = source.iloc[-1:]
    direct_tail = tail.copy()
    restored_tail = pickle.loads(pickle.dumps(tail))
    for frame in (direct_tail, restored_tail):
        frame.append(DataFrame({}, index=[8]))
    expected_two = np.array([expected_val, expected_val], dtype=np.float64)
    assert_exact(direct_tail[directive].to_numpy(), expected_two)
    assert_exact(restored_tail[directive].to_numpy(), expected_two)

    # 2. Middle slice -> pickle round-trip -> append.
    mid = source.iloc[5:7]
    direct_mid = mid.copy()
    restored_mid = pickle.loads(pickle.dumps(mid))
    for frame in (direct_mid, restored_mid):
        frame.append(DataFrame({}, index=[7]))
    expected_three = np.array([expected_val, expected_val, expected_val], dtype=np.float64)
    assert_exact(direct_mid[directive].to_numpy(), expected_three)
    assert_exact(restored_mid[directive].to_numpy(), expected_three)

    # 3. Drop the last raw data column after slicing -> pickle round-trip -> append.
    with_raw = DataFrame({'x': [10.0] * 8})
    with_raw[directive]
    dropped = with_raw.iloc[-1:].drop(['x'], axis=1)
    restored_dropped = pickle.loads(pickle.dumps(dropped))
    restored_dropped.append(DataFrame({}, index=[8]))
    assert_exact(restored_dropped[directive].to_numpy(), expected_two)

    # 4. Data column added after slicing still has an empty lead column list with non-zero extent.
    grown = tail.copy()
    grown['added'] = [42.0]
    restored_grown = pickle.loads(pickle.dumps(grown))
    restored_grown.append(DataFrame({'added': [43.0]}, index=[8]))
    assert_exact(restored_grown[directive].to_numpy(), expected_two)


def test_zero_origin_raw_warmup_checkpoint_guards_inexact_int64_writes():
    import copy
    import pickle
    from volas import Timestamp

    inexact = (1 << 53) + 1
    exact_limit = 1 << 53

    # A raw prefix must match the operand dtype in the checkpoint's bound key.
    base = DataFrame({'x': [1, 2, 3]})
    base['ema:10@x']
    rec, (state,) = base.__reduce_ex__(4)
    history = [('x', ('float64', np.array([1.0, 2.0], dtype=np.float64), None))]
    cache = state['computed'][0]
    cache['checkpoint'] = raw_checkpoint_for(state, cache, 2, history)
    with pytest.raises(ValueError, match=r'"checkpoint\.raw" of the cached column'):
        rec(state)

    base = DataFrame({'x': [1.0, 2.0, 3.0]})
    base['ema:10@x']
    rec, (state,) = base.__reduce_ex__(4)
    cache = state['computed'][0]
    cache['checkpoint'] = raw_checkpoint_for(state, cache, 2, history)
    restored = rec(state)

    # Whole-column replace, cell writes (iat/at/iloc/loc/mask), and new-row append all refuse inexact i64.
    def _set_col(f):
        f['x'] = [inexact, 2, 3]

    def _set_iat(f):
        f.iat[0, 0] = inexact

    def _set_at(f):
        f.at[0, 'x'] = inexact

    def _set_iloc(f):
        f.iloc[0, 0] = inexact

    def _set_loc(f):
        f.loc[0, 'x'] = inexact

    def _set_rowmask(f):
        f.loc[f['x'] == 1, 'x'] = inexact

    def _set_cellmask(f):
        f[(f == 1).fillna(False)] = inexact

    def _append_new(f):
        f.append(DataFrame({'x': [inexact]}))

    for op in (_set_col, _set_iat, _set_at, _set_iloc, _set_loc, _set_rowmask, _set_cellmask, _append_new):
        frame = restored.copy()
        with pytest.raises(ValueError, match=r'9007199254740993 is not exactly representable as (?:float64|F64)'):
            op(frame)
        assert frame['x'].to_list() == [1, 2, 3]
        assert pickle.loads(pickle.dumps(frame)).equals(restored)

    # Exact int64 at 2^53 is still admitted and survives pickle round-trip.
    exact_frame = restored.copy()
    exact_frame.iat[0, 0] = exact_limit
    exact_frame.append(DataFrame({'x': [exact_limit]}))
    assert exact_frame['x'].to_list() == [exact_limit, 2, 3, exact_limit]
    exact_back = pickle.loads(pickle.dumps(exact_frame))
    exact_frame.fulfill()
    exact_back.fulfill()
    assert exact_back.equals(exact_frame)

    # Conversion-path append of integers into two float columns checks x before publishing y.
    mixed = DataFrame({'x': [1.0, 2.0, 3.0], 'y': [1.0, 2.0, 3.0]})
    mixed['ema:10@x']
    rec_m, (st_m,) = mixed.__reduce_ex__(4)
    st_m = copy.deepcopy(st_m)
    cache = st_m['computed'][0]
    cache['checkpoint'] = raw_checkpoint_for(st_m, cache, 2, history)
    rm = rec_m(st_m)
    with pytest.raises(ValueError, match='9007199254740993 is not exactly representable as float64'):
        rm.append(DataFrame({'x': [inexact], 'y': [4]}))
    assert rm['x'].to_list() == [1, 2, 3]

    # Same-label last-row replacement refuses inexact i64.
    labelled = DataFrame({'x': [1.0, 2.0, 3.0]}, index=[10, 20, 30])
    labelled['ema:10@x']
    rec_i, (st_i,) = labelled.__reduce_ex__(4)
    st_i = copy.deepcopy(st_i)
    cache = st_i['computed'][0]
    cache['checkpoint'] = raw_checkpoint_for(st_i, cache, 2, history)
    ri = rec_i(st_i)
    with pytest.raises(ValueError, match='9007199254740993 is not exactly representable as float64'):
        ri.append(DataFrame({'x': [inexact]}, index=[30]))
    assert ri['x'].to_list() == [1, 2, 3]
    assert pickle.loads(pickle.dumps(ri)).equals(ri)

    # time_frame single-bar fold and multi-bar bulk fold both refuse sums crossing 2^53.
    source = DataFrame(
        {'x': [1, 1, 2]},
        index=[Timestamp(f'2024-01-01 09:{minute}:00') for minute in (25, 30, 35)],
        time_frame='5m',
        cumulators={'x': 'sum'},
    )
    source['ema:10@x']
    tf = source.iloc[1:]
    rec_tf, (st_tf,) = tf.__reduce_ex__(4)
    st_tf = copy.deepcopy(st_tf)
    cache = st_tf['computed'][0]
    st_tf['lead'] = [('x', ('float64', np.array([1.0]), None))]
    st_tf_history = [('x', ('int64', np.array([1], dtype=np.int64), None))]
    cache['checkpoint'] = raw_checkpoint_for(st_tf, cache, 1, st_tf_history)
    tfr_single = rec_tf(st_tf)
    with pytest.raises(ValueError, match='9007199254740993 is not exactly representable as float64'):
        tfr_single.append(DataFrame({'x': [(1 << 53) - 1]}, index=[Timestamp('2024-01-01 09:36:00')]))
    assert tfr_single['x'].to_list() == [1, 2]
    assert pickle.loads(pickle.dumps(tfr_single)).equals(tfr_single)

    tfr_batch = rec_tf(st_tf)
    with pytest.raises(ValueError, match='9007199254740993 is not exactly representable as float64'):
        tfr_batch.append(DataFrame(
            {'x': [(1 << 53) - 2, 1]},
            index=[Timestamp('2024-01-01 09:36:00'), Timestamp('2024-01-01 09:37:00')],
        ))
    assert tfr_batch['x'].to_list() == [1, 2]
    assert pickle.loads(pickle.dumps(tfr_batch)).equals(tfr_batch)


def test_windowed_compaction_many_recursive_columns_and_mixed_raw_guard():
    import pickle

    # Many warmed pure-state recursive indicators compact across multiple cycles identically to unbounded.
    directives = [f'ema:2@(close+{i})' for i in range(32)]
    seed = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    appends = [9.0 + i for i in range(12)]
    win = DataFrame({'close': seed}, window=1, max_lookback=directives)
    unbounded = DataFrame({'close': seed})
    for d in directives:
        unbounded[d]
    origin_before = _state(win)['origin']
    for val in appends:
        win.append({'close': val})
        win.fulfill()
        unbounded.append({'close': val})
        unbounded.fulfill()
    snap = _state(win)
    assert snap['origin'] > origin_before
    assert len(snap['computed']) == 32
    assert all(c['checkpoint'] is not None and c['checkpoint']['kind'] == 'state' for c in snap['computed'])
    for d in directives:
        assert_exact(win[d].to_numpy(), unbounded[d].to_numpy()[-1:])

    # Mixed raw warm-up + pure-state checkpoints: removing the pure-state column keeps the raw guard,
    # while dropping the last raw-checkpointed column releases it (also across copy and pickle).
    inexact = (1 << 53) + 1
    src = DataFrame({'close': list(range(1, 581))})
    src['ema:3+wma:600']
    src['ema:2']
    live = src.iloc[550:].copy()
    restore, (payload,) = live.__reduce__()
    raw, typed = payload['computed']
    history = [('close', ('int64', np.arange(1, 551, dtype=np.int64), None))]
    point = raw_checkpoint_for(payload, raw, 550, history)
    mixed = restore({
        **payload, 'lead': [], 'lead_rows': 0,
        'computed': [{**raw, 'checkpoint': point}, typed],
    })
    restored = pickle.loads(pickle.dumps(mixed))
    for frame in (mixed, restored):
        no_ema = frame.drop(['ema:2'], axis=1)
        with pytest.raises(TypeError, match='checkpoint'):
            no_ema['close'] = ['bad'] * 30
        # Clearing the remaining raw-checkpointed column releases the raw-checkpoint guard,
        # while the frame keeps its lead for non-raw columns (drop all cached columns to clear both).
        plain = no_ema.drop(['ema:3+wma:600'], axis=1)
        plain.append(DataFrame({'close': [inexact]}, index=[580]))
        assert plain['close'].to_list()[-1] == inexact




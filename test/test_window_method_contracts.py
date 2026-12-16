"""Rolling, expanding, and exponentially weighted window methods checked against pandas.

The pandas-compatible window methods return results outside the directive cache.
Centered windows can read later rows when assigning results to the center.
Rolling windows take a row count. Time-frame cumulation groups bars by time.

Differential method: every method × window/min_periods/center × NA patterns is
compared against pandas 3 on well-conditioned data. Pinned divergences (volas
deliberately better):
  * kurt — volas computes two-pass central moments; pandas's raw power sums lose
    ~8 digits on offset-heavy data (compared at 1e-6 here, exactness pinned
    separately below).
  * skew/kurt with min_periods < 3 — pandas goes permanently NaN after an inner
    NA gap (a pandas state bug); volas keeps emitting correct values.
  * count/nunique return int64 (native-NA), not pandas's float64.

Cell IDs:  window methods.<entry>.<method>/<params>
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import volas

from test.exact import assert_exact, same_exact

rng = np.random.default_rng(7)
X = rng.normal(0, 1, 300)
X[[5, 50, 51, 120]] = np.nan
Y = rng.normal(0, 1, 300)
Y[[8, 50, 200]] = np.nan

def with_gaps(values):
    return np.ma.array(values, mask=np.isnan(values))


_VDF = volas.DataFrame({"x": with_gaps(X), "y": with_gaps(Y)})
VS, VO = _VDF["x"], _VDF["y"]
PS, PO = pd.Series(X), pd.Series(Y)

METHODS = ["count", "sum", "mean", "median", "min", "max", "var", "std", "sem",
           "skew", "kurt", "nunique", "first", "last"]


def _cmp(a, b, rtol=1e-9):
    a = a.to_numpy(dtype="float64")
    b = np.asarray(b.to_numpy(), dtype=float)
    np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("window,mp", [(7, None), (7, 3), (10, 1), (4, 2), (1, None)])
@pytest.mark.parametrize("m", METHODS)
def test_rolling_differential(m, window, mp, center):
    rtol = 1e-6 if m == "kurt" else 1e-9  # pandas's power-sum kurt noise
    actual = getattr(VS.rolling(window, min_periods=mp, center=center), m)()
    if m == "count":
        count = PS.rolling(window, min_periods=mp, center=center).count()
        expected = count.where(count >= 1)
        assert actual.isna().to_list() == expected.isna().tolist()
    else:
        expected = getattr(PS.rolling(window, min_periods=mp, center=center), m)()
    _cmp(actual, expected, rtol)


@pytest.mark.parametrize("m", METHODS)
def test_expanding_differential(m):
    rtol = 1e-6 if m == "kurt" else 1e-9
    actual = getattr(VS.expanding(3), m)()
    if m == "count":
        count = PS.expanding(3).count()
        expected = count.where(count >= 1)
        assert actual.isna().to_list() == expected.isna().tolist()
    else:
        expected = getattr(PS.expanding(3), m)()
    _cmp(actual, expected, rtol)


@pytest.mark.parametrize("interp", ["linear", "lower", "higher", "nearest", "midpoint"])
@pytest.mark.parametrize("q", [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
@pytest.mark.parametrize("window", [8, 9])  # even + odd (the `nearest` tie axis)
def test_rolling_quantile_differential(q, interp, window):
    _cmp(VS.rolling(window, min_periods=2).quantile(q, interp),
         PS.rolling(window, min_periods=2).quantile(q, interp))


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("pct", [False, True])
@pytest.mark.parametrize("method", ["average", "min", "max"])
def test_rolling_rank_differential(method, pct, ascending):
    _cmp(VS.rolling(9, min_periods=2).rank(method=method, ascending=ascending, pct=pct),
         PS.rolling(9, min_periods=2).rank(method=method, ascending=ascending, pct=pct))


@pytest.mark.parametrize("center", [False, True])
def test_rolling_corr_cov_differential(center):
    _cmp(VS.rolling(15, min_periods=4, center=center).corr(VO),
         PS.rolling(15, min_periods=4, center=center).corr(PO))
    _cmp(VS.rolling(15, min_periods=4, center=center).cov(VO),
         PS.rolling(15, min_periods=4, center=center).cov(PO))


def test_expanding_corr_cov_differential():
    _cmp(VS.expanding(4).corr(VO), PS.expanding(4).corr(PO))
    _cmp(VS.expanding(4).cov(VO), PS.expanding(4).cov(PO))


@pytest.mark.parametrize("ignore_na", [False, True])
@pytest.mark.parametrize("adjust", [True, False])
@pytest.mark.parametrize("decay", [{"span": 10}, {"com": 5}, {"halflife": 4}, {"alpha": 0.3}])
def test_ewm_differential(decay, adjust, ignore_na):
    kw = dict(decay, adjust=adjust, ignore_na=ignore_na, min_periods=3)
    for m in ("mean", "var", "std"):
        _cmp(getattr(VS.ewm(**kw), m)(), getattr(PS.ewm(**kw), m)())
    if adjust:
        _cmp(VS.ewm(**kw).sum(), PS.ewm(**kw).sum())
    _cmp(VS.ewm(**kw).corr(VO), PS.ewm(**kw).corr(PO))
    _cmp(VS.ewm(**kw).cov(VO), PS.ewm(**kw).cov(PO))


def test_ewm_sum_adjust_false_raises():
    with pytest.raises((ValueError, NotImplementedError)):
        VS.ewm(span=10, adjust=False).sum()


def test_ewm_decay_param_exclusivity():
    with pytest.raises(ValueError):
        VS.ewm()                       # none given
    with pytest.raises(ValueError):
        VS.ewm(span=10, alpha=0.5)     # two given
    for bad in ({"com": -1.0}, {"span": 0.5}, {"halflife": 0.0}, {"alpha": 1.5}, {"alpha": 0.0}):
        with pytest.raises(ValueError):
            VS.ewm(**bad)


# Count and nunique return int64. First and last preserve the source dtype.
def test_count_nunique_are_int64():
    assert VS.rolling(5).count().dtype == "int64"
    assert VS.expanding().nunique().dtype == "int64"
    assert VS.rolling(5).count().isna().to_list()[:4] == [True] * 4  # warm-up NA


def test_first_last_preserve_dtype():
    iv = volas.DataFrame({"i": [1, None, 3, 4]})["i"]
    assert iv.rolling(2, min_periods=1).first().dtype == "int64"
    assert iv.rolling(2, min_periods=1).last().to_list()[2] == 3
    assert getattr(VS.rolling(3).first(), "dtype") == "float64"


def test_aggregations_are_float64():
    for m in ("sum", "mean", "median", "var", "std", "sem", "skew", "kurt"):
        assert getattr(volas.DataFrame({"i": [1, 2, 3, 4]})["i"].rolling(2), m)().dtype == "float64"


# --- guards -------------------------------------------------------------------
def test_window_guards():
    with pytest.raises(ValueError):
        VS.rolling(0)
    with pytest.raises(ValueError):
        VS.rolling(-3)
    with pytest.raises(ValueError):
        VS.rolling(5, min_periods=-1)
    with pytest.raises(ValueError):
        VS.rolling(5, min_periods=6)         # min_periods > window (pandas raises)
    with pytest.raises(ValueError):
        VS.expanding(-1)
    with pytest.raises(ValueError):
        VS.rolling(5).quantile(1.5)
    with pytest.raises(ValueError):
        VS.rolling(5).quantile(0.5, "cubic")
    with pytest.raises(ValueError):
        VS.rolling(5).rank(method="dense")   # pandas rolling rank has no 'dense'
    with pytest.raises(TypeError):
        volas.DataFrame({"s": ["a", "b"]})["s"].rolling(2)
    with pytest.raises(ValueError):
        VS.rolling(5).corr(volas.DataFrame({"z": [1.0, 2.0]})["z"])  # length mismatch


def test_frame_window_str_column_errors():
    df = volas.DataFrame({"a": [1.0, 2.0], "s": ["x", "y"]})
    with pytest.raises(TypeError):
        df.rolling(2).mean()


# --- frame variants delegate per column ---------------------------------------
def test_frame_rolling_matches_series():
    df = volas.DataFrame({"a": with_gaps(X), "b": with_gaps(Y)})
    out = df.rolling(7, min_periods=2).mean()
    _cmp(out["a"], PS.rolling(7, min_periods=2).mean())
    _cmp(out["b"], PO.rolling(7, min_periods=2).mean())
    _cmp(df.ewm(span=9).std()["b"], PO.ewm(span=9).std())
    _cmp(df.expanding(2).median()["a"], PS.expanding(2).median())


# --- single source: directive == rolling API, bit-exact ------------------------
@pytest.mark.parametrize("directive,roll", [
    ("median:20", lambda s: s.rolling(20).median()),
    ("quantile:20,0.75", lambda s: s.rolling(20).quantile(0.75)),
    ("rank:20", lambda s: s.rolling(20).rank(pct=True)),
    ("skew:20", lambda s: s.rolling(20).skew()),
    ("kurt:20", lambda s: s.rolling(20).kurt()),
    ("sem:20", lambda s: s.rolling(20).sem()),
])
def test_directive_window_single_source(directive, roll):
    """The six promoted statistics directives and the rolling API share ONE
    kernel — bit-exact on a dense close column (and the directive joins the
    cache + append-refresh, which the rolling API deliberately does not)."""
    arr = {c: 100 + rng.normal(0, 1, 200).cumsum()
           for c in ("open", "high", "low", "close", "volume")}
    df = volas.DataFrame(arr)
    assert same_exact(df[directive].to_numpy(), roll(df["close"]).to_numpy())
    assert volas.directive_lookback(directive) == 19


# --- pinned divergences (volas deliberately better than pandas) ----------------
def test_kurt_exact_on_ill_conditioned_window():
    """volas kurt uses two-pass central moments; pandas's raw power sums lose
    ~8 digits when the window mean dwarfs its spread. Pin volas against the
    closed-form value on exactly such a window."""
    b = np.array([1e6 + 1.0, 1e6 + 2.0, 1e6 + 4.0, 1e6 + 10.0])
    got = volas.DataFrame({"x": b})["x"].rolling(4).kurt().to_list()[-1]
    n, m = 4.0, b.mean()
    m2 = ((b - m) ** 2).mean()
    m4 = ((b - m) ** 4).mean()
    want = ((n + 1) * m4 / m2**2 - 3 * (n - 1)) * (n - 1) / ((n - 2) * (n - 3))
    assert got == pytest.approx(want, rel=1e-12)


def test_skew_survives_na_gap_with_low_min_periods():
    """pandas rolling(3, min_periods=0).skew() goes permanently NaN after an
    inner NA gap (a pandas kernel-state bug); volas keeps emitting the correct
    per-window value. Pin the volas behaviour."""
    got = VS.rolling(3, min_periods=0).skew().to_numpy()
    dense_tail = ~np.isnan(X[-3:])
    assert dense_tail.all() and not np.isnan(got[-1])


# Public method sets after excluding unsupported pandas methods.
def test_window_surface_set_equality():
    """Window surface differential: pandas's window-class member set
    minus the waived members minus pandas's config-echo attributes must EQUAL
    the volas member set — so a pandas addition, a volas addition, or a waiver
    drift all trip this single set equation (no per-name hasattr hunting)."""
    waived = {"apply", "agg", "aggregate", "pipe",   # arbitrary-Python-per-window
              "win_type", "step", "on", "method", "closed"}
    cfg_echo = {"center", "min_periods", "window", "obj", "ndim", "exclusions"}
    pub = lambda o: {m for m in dir(o) if not m.startswith("_")}
    pr = pub(pd.Series(dtype="float64").rolling(2))
    vr = pub(VS.rolling(2))
    assert pr - waived - cfg_echo == vr, (pr - waived - cfg_echo) ^ vr
    pe = pub(pd.Series(dtype="float64").ewm(span=2))
    ve = pub(VS.ewm(span=2))
    ewm_waived = waived | {"online", "times"}
    ewm_cfg = cfg_echo | {"adjust", "alpha", "com", "halflife", "span", "ignore_na"}
    assert pe - ewm_waived - ewm_cfg == ve, (pe - ewm_waived - ewm_cfg) ^ ve


@pytest.mark.parametrize("directive", ["median:20", "quantile:20,0.75", "rank:20",
                                       "skew:20", "kurt:20", "sem:20"])
def test_new_directive_append_refresh_and_entries(directive):
    """The six promoted statistics directives: append+fulfill (probe path)
    equals the batch compute (# equivalence:incremental fold), and the three entries agree
    (df[d] == df.exec(d), lookback consistent — # equivalence:directive entry points)."""
    arr = {c: 100 + rng.normal(0, 1, 120).cumsum()
           for c in ("open", "high", "low", "close", "volume")}
    full = volas.DataFrame(arr)
    want = full[directive].to_numpy()
    assert_exact(full.exec(directive), want)          # directive entry points
    head = volas.DataFrame({c: v[:-1] for c, v in arr.items()})
    _ = head[directive]
    head.append(volas.DataFrame({c: v[-1:] for c, v in arr.items()}))
    head.fulfill()
    assert same_exact(head[directive].to_numpy(), want)  # incremental fold


def test_rolling_rejects_a_time_window_string():
    with pytest.raises(TypeError):
        VS.rolling("5min")


def test_resending_a_preaggregated_seed_applies_the_fold_min_count():
    seed = volas.DataFrame({
        "ts": np.array(["2024-01-01T00:00"], dtype="datetime64[ns]"),
        "volume": [2.0],
    }).set_index("ts")
    live = volas.DataFrame(seed, time_frame="5m", min_count=2)
    assert live["volume"].iat[0] == 2.0

    live.append(seed)
    assert len(live) == 1
    assert live["volume"].iat[0] is volas.NA


def test_first_last_all_dtypes():
    """`first` / `last` gather through Column::take_optional — every dtype arm,
    NA-gap and warm-up included."""
    # str / datetime columns are rejected at the rolling() entry, like pandas
    # ("no numeric types to aggregate") — pinned in test_window_guards.
    df = volas.DataFrame({
        "f": [1.5, None, 3.5], "i": [1, None, 3], "b": [True, None, False],
    })
    df["f32"] = df["f"].astype("float32")
    for col, want_first, want_last in [
        ("f", 1.5, 3.5), ("f32", 1.5, 3.5), ("i", 1, 3), ("b", True, False),
    ]:
        s = df[col]
        first = s.rolling(3, min_periods=1).first()
        last = s.rolling(3, min_periods=1).last()
        assert first.dtype == s.dtype and last.dtype == s.dtype, col
        assert first.to_list()[2] == want_first, col
        assert last.to_list()[2] == want_last, col
        # row 0's window holds only row 0 -> both edges are row 0
        assert first.to_list()[0] == last.to_list()[0]
    # an all-NA window is NA
    allna = volas.DataFrame({"f": [None, None, 1.0]})["f"]
    assert allna.rolling(2, min_periods=1).first().isna().to_list() == [True, True, False]


def test_flat_window_guard_branches():
    """A perfectly flat window: skew/kurt take pandas 3's degenerate values (0 /
    -3), corr against a constant has no variance (NaN); cov with ddof == count is
    NaN."""
    flat = volas.DataFrame({"x": [2.0] * 6, "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    assert flat["x"].rolling(4).skew().to_numpy()[-1] == 0.0
    assert flat["x"].rolling(5).kurt().to_numpy()[-1] == -3.0
    assert np.isnan(flat["y"].rolling(4).corr(flat["x"]).to_numpy()[-1])
    assert np.isnan(flat["y"].rolling(3, min_periods=2).cov(flat["x"], ddof=2).to_numpy()[1])


# --- One-at-a-time parameter coverage --
def test_ddof_negative_is_clean_valueerror():
    """a negative ddof is a clean ValueError, never pyo3's
    unsigned-conversion OverflowError from PyO3."""
    for f in (lambda: VS.rolling(3).var(ddof=-1),
              lambda: VS.rolling(3).std(ddof=-1),
              lambda: VS.rolling(3).sem(ddof=-1),
              lambda: VS.rolling(3).cov(VS, ddof=-1),
              lambda: VS.expanding(2).var(ddof=-1),
              lambda: volas.DataFrame({"a": [1.0, 2.0]}).rolling(2).std(ddof=-1)):
        with pytest.raises(ValueError):
            f()


def test_ewm_decay_must_be_finite():
    """A NaN / infinite decay spelling degenerates to alpha=0 / NaN —
    a frozen or all-NA no-signal column. alpha=0 is rejected, so the
    equivalent spellings must be too (same-guard symmetry, # equivalence:guard symmetry;
    pandas silently accepts span=nan — a pinned volas fail-loud divergence)."""
    for bad in ({"span": float("nan")}, {"span": float("inf")},
                {"com": float("nan")}, {"com": float("inf")},
                {"halflife": float("inf")}, {"halflife": float("nan")}):
        with pytest.raises(ValueError):
            VS.ewm(**bad)


def test_quantile_nan_q_rejected():
    """q=NaN: pandas silently emits an all-NaN column; volas rejects (
    fail-loud, pinned divergence)."""
    with pytest.raises(ValueError):
        VS.rolling(3).quantile(float("nan"))


def test_window_param_irep_and_boundaries():
    """NumPy integers work as window sizes. A window larger than the
    data degrades gracefully to expanding-like (min_periods still gates).
    Boolean window sizes raise TypeError under the integer-argument contract."""
    assert VS.rolling(np.int64(7)).mean().to_list()[6] is not None
    assert VS.rolling(10**9).mean().isna().to_list()[-1]      # min_periods=10^9 never met
    assert not np.isnan(VS.rolling(10**9, min_periods=1).mean().to_numpy()[-1])
    assert VS.rolling(1).mean().to_list()[0] == VS.to_list()[0]
    with pytest.raises(TypeError, match="argument must be an integer"):
        volas.DataFrame({"a": [1.0, 2.0]})["a"].rolling(True).count()


def test_window_and_dt_on_empty_and_allna():
    """Every kernel family handles the empty and the all-NA
    column without panicking and with the right shapes."""
    e = volas.DataFrame({"x": np.array([], dtype=float)})["x"]
    assert len(e.rolling(3).median()) == 0
    assert len(e.ewm(span=2).mean()) == 0
    assert len(e.expanding().nunique()) == 0
    allna = volas.DataFrame({"x": [None] * 4})["x"]
    assert allna.rolling(2).median().isna().to_list() == [True] * 4
    assert allna.rolling(2, min_periods=1).count().to_list() == [volas.NA] * 4
    assert allna.rolling(2, min_periods=0, min_count=0).count().to_list() == [0] * 4
    valid_nan = volas.DataFrame({"x": [float("nan")] * 4})["x"]
    assert valid_nan.rolling(2).median().isnan().to_list() == [False, True, True, True]
    assert valid_nan.rolling(2, min_periods=1).count().to_list()[1:] == [2, 2, 2]
    # dt accessor on empty / all-NaT
    dt_empty = volas.to_datetime(volas.DataFrame({"t": np.array([], dtype="datetime64[ns]")})["t"])
    assert len(dt_empty.dt.year) == 0 and len(dt_empty.dt.floor("D")) == 0
    assert dt_empty.dt.isocalendar().shape == (0, 3)
    nat = volas.to_datetime(volas.DataFrame({"t": [None, None]})["t"])
    assert nat.dt.year.isna().to_list() == [True, True]
    assert nat.dt.day_name().isna().to_list() == [True, True]


def test_frame_window_guard_and_series_parity():
    """A frame-level window aggregation is a BULK read. On a
    stale frame (post-append, pre-fulfill) it must carry the same fulfill
    guard as to_numpy / iloc (# equivalence:guard symmetry), instead of silently
    aggregating the stale cached-directive column as data. And Frame and Series parity: every
    frame window method equals its Series counterpart per column."""
    arr = {c: 100 + rng.normal(0, 1, 60).cumsum()
           for c in ("open", "high", "low", "close", "volume")}
    d = volas.DataFrame({c: v[:-1] for c, v in arr.items()})
    _ = d["ma:5"]
    d.append(volas.DataFrame({c: v[-1:] for c, v in arr.items()}))
    with pytest.raises(ValueError, match="fulfill"):
        d.rolling(3).mean()                      # stale -> guarded
    d.fulfill()
    out = d.rolling(3).mean()                    # fresh -> ok, incl. ma:5 as data
    assert "ma:5" in out.columns and not out.is_computed("ma:5")
    # Frame and Series parity across the FULL frame method set (machine loop, not spot checks)
    df = volas.DataFrame({"a": arr["close"], "b": arr["open"]})
    for m in ("count", "nunique", "sum", "mean", "median", "min", "max",
              "var", "std", "sem", "skew", "kurt", "first", "last"):
        fr = getattr(df.rolling(5, min_periods=2), m)()
        se = getattr(df["a"].rolling(5, min_periods=2), m)()
        assert fr["a"].isna().to_list() == se.isna().to_list(), m
        np.testing.assert_allclose(
            fr["a"].to_numpy(dtype="float64"), se.to_numpy(dtype="float64"),
            rtol=1e-12, equal_nan=True, err_msg=m)
    for m in ("mean", "sum", "var", "std"):
        fr = getattr(df.ewm(span=6), m)()
        se = getattr(df["b"].ewm(span=6), m)()
        np.testing.assert_allclose(
            np.asarray(fr["b"].to_numpy(), float), np.asarray(se.to_numpy(), float),
            rtol=1e-12, equal_nan=True, err_msg=m)


def _v(values):
    return volas.DataFrame({"x": np.asarray(values, dtype=float)})["x"]


def _exact(a, b):
    assert_exact(a.to_numpy(), b.to_numpy())


@pytest.mark.parametrize("entry", ["rolling", "expanding"])
def test_constant_window_moments_match_pandas_exactly(entry):
    # 101.37 is not exactly representable, so a sum/n mean leaves a residue that
    # the deviations must not see: a constant window has zero dispersion exactly.
    x = [101.37] * 20 + [101.0, 102.5, 101.37]
    v, p = _v(x), pd.Series(x)
    vw = v.rolling(20) if entry == "rolling" else v.expanding()
    pw = p.rolling(20) if entry == "rolling" else p.expanding()
    for m in ("var", "std", "sem", "skew", "kurt"):
        got, want = getattr(vw, m)(), getattr(pw, m)()
        _exact(got.iloc[:20], want.iloc[:20])
        _cmp(got, want, 1e-6)
    _exact(vw.corr(v).iloc[:20], pw.corr(p).iloc[:20])
    _exact(vw.cov(v).iloc[:20], pw.cov(p).iloc[:20])


def test_varying_window_whose_dispersion_underflows_keeps_its_moments():
    # not constant, but every squared deviation underflows to 0: skew and kurt do not
    # depend on the window's scale, so they are those of the window scaled into range
    # (pandas 3.0.3 has no scale left there and returns NaN)
    x = [1e-200, 2e-200, 3e-200, 4e-200]
    for m in ("skew", "kurt"):
        got = getattr(_v(x).rolling(4), m)()
        _exact(got, getattr(pd.Series([1.0, 2.0, 3.0, 4.0]).rolling(4), m)())
        assert pd.Series(x).rolling(4).skew().isna().all() and not np.isnan(got.to_list()[-1])


def test_centered_window_memory_is_bounded_by_the_data():
    # a centered window far longer than the data covers the whole series for every
    # label: identical to the smallest such window, and no window-sized padding.
    v, huge = _v([3.0, 1.0, 2.0]), 2 ** 62
    for m in ("count", "nunique", "sum", "mean", "median", "min", "max", "var",
              "std", "sem", "skew", "kurt", "first", "last", "rank"):
        got = getattr(v.rolling(huge, min_periods=1, center=True), m)()
        want = getattr(v.rolling(7, min_periods=1, center=True), m)()
        _cmp(got, want)
    _cmp(v.rolling(huge, min_periods=1, center=True).quantile(0.3),
         v.rolling(7, min_periods=1, center=True).quantile(0.3))
    _cmp(v.rolling(huge, min_periods=1, center=True).corr(v),
         v.rolling(7, min_periods=1, center=True).corr(v))


@pytest.mark.parametrize("window", [2, 3, 4, 5, 9])
def test_centered_rank_ranks_each_window_last_value(window):
    # pandas ranks a window's LAST value. Reference: the clipped centered window of
    # label i is rows [i - window//2, i + window - window//2 - 1] ∩ [0, n).
    back, fwd = window // 2, window - window // 2 - 1
    for x in ([1.0, 2.0, 3.0, 4.0], [5.0, 1.0, 4.0, 2.0, 3.0], [4.0, 3.0, 2.0, 1.0]):
        n = len(x)
        got = _v(x).rolling(window, min_periods=1, center=True).rank().to_list()
        ref = [pd.Series(x[max(0, i - back):min(n, i + fwd + 1)]).rank().iloc[-1]
               for i in range(n)]
        assert got == ref
        # pandas 3.0.3 agrees wherever the window's end is not clipped; at a clipped
        # end it keeps rows that left the window (a rank above the window's count).
        want = pd.Series(x).rolling(window, min_periods=1, center=True).rank().to_list()
        assert got[:n - fwd] == want[:n - fwd]


def test_centered_rank_uses_the_last_value_at_the_clipped_right_edge():
    assert _v([3, 1, 2]).rolling(3, min_periods=1, center=True).rank().to_list() == [1, 2, 2]


def test_nunique_counts_signed_zeros_as_one_value():
    x = [0.0, -0.0, 0.0, -0.0]
    got = _v(x).rolling(2).nunique().to_list()
    assert got == [volas.NA, 1, 1, 1]
    assert _v(x).expanding().nunique().to_list() == [1, 1, 1, 1]


def test_median_and_quantile_of_extreme_finite_values_do_not_overflow():
    x = [-1e308, 1e308, 1e308]
    v = _v(x)
    assert v.rolling(2).median().to_list()[1] == 0.0
    assert v.rolling(2).quantile(0.5).to_list()[1] == 0.0
    assert v.rolling(2).quantile(0.5, interpolation="midpoint").to_list()[1:] == [0.0, 1e308]
    assert v.rolling(2).quantile(0.25).to_list()[1] == -5e307
    assert v.expanding().median().to_list() == [-1e308, 0.0, 1e308]
    # the median:N directive shares the kernel
    assert volas.DataFrame({"close": x})["median:2"].to_list()[1:] == [0.0, 1e308]


def _labelled(values, labels, name="x"):
    return volas.DataFrame({name: values}, index=labels)[name]


@pytest.mark.parametrize("op", [
    lambda s, o: s.rolling(3).corr(o), lambda s, o: s.rolling(3).cov(o),
    lambda s, o: s.expanding().corr(o), lambda s, o: s.expanding().cov(o),
    lambda s, o: s.ewm(alpha=0.5).corr(o), lambda s, o: s.ewm(alpha=0.5).cov(o),
    lambda s, o: s.corr(o), lambda s, o: s.cov(o),
])
def test_pairwise_window_ops_require_the_same_labels(op):
    a = _labelled([1.0, 2.0, 3.0], ["a", "b", "c"])
    b = _labelled([3.0, 2.0, 1.0], ["c", "b", "a"])
    with pytest.raises(ValueError, match="different indexes"):
        op(a, b)
    # the same labels pair up — the index name is not part of the labels
    same = _labelled([3.0, 2.0, 1.0], ["a", "b", "c"], name="y")
    op(a, same)


def test_window_result_carries_name_and_index():
    """a window result keeps the source's name and row correspondence."""
    df = volas.DataFrame({"t": ["2021-01-01", "2021-01-02"], "v": [1.0, 2.0]})
    df["t"] = volas.to_datetime(df["t"])
    s = df.set_index("t")["v"]
    out = s.rolling(2, min_periods=1).mean()
    assert out.name == "v"
    assert list(out.index) == list(s.index)


@pytest.mark.parametrize("method", ["first", "last"])
@pytest.mark.parametrize("on_frame", [False, True])
def test_window_endpoints_propagate_valid_nan_and_preserve_float32(method, on_frame):
    frame = volas.DataFrame({"x": np.array([1, np.nan, 3], dtype=np.float32)})
    operand = frame if on_frame else frame["x"]

    def check(window, expected):
        result = getattr(window, method)()
        result = result["x"] if on_frame else result
        assert result.dtype == "float32"
        for actual, want in zip(result.to_list(), expected, strict=True):
            if want is volas.NA:
                assert actual is volas.NA
            elif np.isnan(want):
                assert actual is not volas.NA and np.isnan(actual)
            else:
                assert actual == want

    check(operand.rolling(2), [volas.NA, np.nan, np.nan])
    check(operand.expanding(), [1.0, np.nan, np.nan])
    check(operand.rolling(2, nan_policy="omit"), [volas.NA] * 3)
    check(operand.expanding(nan_policy="omit"), [1.0, 1.0, 1.0 if method == "first" else 3.0])
    with pytest.raises(ValueError, match="NaN.*row 1"):
        getattr(operand.expanding(min_periods=3, nan_policy="raise"), method)()


@pytest.mark.parametrize("values,q,want", [
    ([-0.0], 0.7, 0x8000000000000000),
    ([0.0, -0.0], 0.5, 0x8000000000000000),
    ([-0.0, 0.0], 1.0, 0),
    ([np.inf], 0.5, 0x7ff0000000000000),
    ([-np.inf, -np.inf], 0.5, 0xfff0000000000000),
    ([-np.inf, np.inf], 0.0, 0xfff0000000000000),
    ([1.0, np.inf], 0.5, 0x7ff0000000000000),
])
def test_scalar_rolling_and_expanding_quantiles_keep_endpoint_bits(values, q, want):
    series = _v(values)
    for result in (
        series.quantile(q),
        series.rolling(len(values)).quantile(q).to_list()[-1],
        series.expanding().quantile(q).to_list()[-1],
    ):
        assert int(np.float64(result).view(np.uint64)) == want

"""Systematic audit — conversion and interchange (boundary): Series.astype, the dtype-conversion grid.

Matrix: source dtype (D=7) × target dtype (7) × NA-state (N=5) = 245 cells.

Expected conversions:
  * numeric×numeric — the N-basis values are integer-valued (1/2/3), so every
    numeric cast is *exact*; outcome is ok, dtype is the target, and NA is
    preserved (native missing values, value `# pandas`-trivial).
  * str(non-numeric "a"/"b"/"c") -> numeric/datetime — pandas raises on the
    unparseable token (`# pandas`); volas must too (a guard, not a crash).
  * <anything> -> str — stringify is defined in outcome (ok, dtype=str) but the
    exact string *format* is a volas design choice; value deferred.
  * numeric -> bool (unambiguous conversion rule) — nonzero -> True (including
    infinity), zero -> False, NA stays NA; valid float NaN raises
    InvalidCastValueError.
  * str -> bool (owner ruling) — no parse policy: raises.
  * datetime <-> numeric (owner-approved disposition) — the exact-ns channels
    are kept (i64 -> datetime epoch-ns and datetime -> i64 exact ns). Float
    epochs use to_datetime. Every lossy/ambiguous pair raises (i32/f32/bool <->
    datetime, datetime -> f64/f32/i32/bool).

Cell IDs:  ASTYPE:<src>-><dst>/N=<n>
"""

from __future__ import annotations

import pytest
import volas

from . import audit_dims as A

_NUMERIC = set(A.NUMERIC)  # f64 f32 i64 i32 bool


def _astype_oracle(src: str, dst: str):
    """Intended outcome of `series(src, n).astype(dst)` — independent of N.

    Returns one of:
      ("ok", dst)        numeric cast, value-preserving, NA-preserving
      ("identity", dst)  src==dst non-op (exact, incl. str/datetime)
      ("stringify",)     ok + dtype=str, value format deferred
      ("boolify",)       numeric -> bool truthiness, NA-preserving
      ("epoch", dir)     i64 <-> datetime via exact epoch nanoseconds
      ("raise", Exc)     a guard rejects the conversion
    """
    if src == dst:
        return ("identity", dst)                         # trivial no-op
    if src in _NUMERIC and dst in _NUMERIC:
        if dst == "bool":
            return ("boolify",)                          # nonzero -> True, NA -> NA
        return ("ok", dst)                               # # pandas exact
    if src == "str" and dst in ("f64", "f32", "i64", "i32"):
        return ("raise", ValueError)                     # "a" unparseable  # pandas
    if src == "str" and dst == "datetime":
        return ("raise", ValueError)                     # "a" not a date   # pandas
    if src == "str" and dst == "bool":
        return ("raise", TypeError)                      # no parse policy (owner)
    if dst == "str":                                     # numeric/bool/datetime -> str
        return ("stringify",)                            # ok+str; format deferred
    if dst == "datetime":
        # The implicit datetime cast accepts exact int64 epoch counts.
        return ("epoch", "to") if src == "i64" else ("raise", TypeError)
    if src == "datetime":
        # datetime -> i64 is the exact ns; NaT -> NA (pandas raises).
        # Every lossy target (f64/f32 quantize past 2^53, i32 overflows, bool
        # is meaningless) raises.
        return ("epoch", "from") if dst == "i64" else ("raise", TypeError)
    return ("raise", TypeError)  # pragma: no cover — no remaining pair


def _ids():
    for s in A.DTYPES:
        for d in A.DTYPES:
            for n in A.NA_STATES:
                yield pytest.param(s, d, n, id=f"{s}->{d}/N={n}")


@pytest.mark.parametrize("src,dst,n", list(_ids()))
def test_astype_matrix(src, dst, n):
    kind = _astype_oracle(src, dst)
    s = A.series(src, n)

    if src in ("f64", "f32") and dst in ("i64", "i32") and n in ("N1", "N2"):
        valid_nan = A._typed(src, [1.0, float("nan"), 3.0] if n == "N1" else [float("nan")] * 3)
        assert valid_nan.isna().to_list() == [False] * 3
        with pytest.raises(ValueError, match="NaN"):
            valid_nan.astype(A._DTYPE_STR[dst])
    if src == "f64" and dst == "datetime":
        with pytest.raises(TypeError, match=r"need int64\)"):
            s.astype(A._DTYPE_STR[dst])
        out = volas.to_datetime(s)
        assert out.dtype == "datetime64[ns]"
        assert out.isna().to_list() == s.isna().to_list()
        assert out.astype("int64").to_list() == [volas.NA if v is volas.NA else int(v) for v in s.to_list()]
        return

    if kind[0] == "raise":
        # str -> numeric/datetime is a PER-VALUE parse guard: an all-NA / empty
        # column has nothing to parse and converts to all-NA instead of raising
        # (documented: blank cells are NA). Every other guard is dtype-level
        # and fires even on an empty column.
        if src == "str" and dst != "bool" and n in ("N2", "N3"):
            pytest.skip("per-value parse guard: nothing to parse in N2/N3")
        with pytest.raises(kind[1]):
            s.astype(A._DTYPE_STR[dst])
        return

    out = s.astype(A._DTYPE_STR[dst])
    assert len(out) == len(s)
    assert out.isna().to_list() == s.isna().to_list(), "NA must be preserved"

    if kind[0] == "stringify":
        assert out.dtype == "str"
        return

    if kind[0] == "boolify":
        # pandas-nullable truthiness (# pandas-nullable / owner ruling): the
        # basis values 1/2/3 (or True/False/True) -> nonzero, NA stays NA.
        assert out.dtype == "bool"
        for sv, ov, m in zip(s.to_list(), out.to_list(), out.isna().to_list()):
            if not m:
                assert ov is (float(sv) != 0.0)
        return

    if kind[0] == "epoch":
        # the exact epoch-ns channel: int64 ns <-> datetime round-trips losslessly.
        if kind[1] == "to":
            assert out.dtype == "datetime64[ns]"
            back = out.astype("int64")
            for sv, bv, m in zip(s.to_list(), back.to_list(), back.isna().to_list()):
                if not m:
                    assert int(bv) == sv
        else:
            assert out.dtype == "int64"
            assert [str(x) for x in out.astype("datetime64[ns]").to_list()] == \
                   [str(x) for x in s.to_list()]         # exact ns round-trip
        return

    # ok / identity: dtype is the target, values are preserved.
    assert out.dtype == A._DTYPE_STR[dst]
    if kind[0] == "identity" and src in ("str", "datetime"):
        assert out.to_list() == s.to_list()             # exact, no numeric coercion
        return
    src_vals, out_vals = s.to_list(), out.to_list()
    mask = out.isna().to_list()
    for sv, ov, m in zip(src_vals, out_vals, mask):
        if not m:
            assert float(ov) == float(sv), f"value drift {sv!r} -> {ov!r}"


def test_astype_oracle_resolved():
    """Every astype cell now has an oracle (owner rulings 2026-06-12) — the
    rejected_no_oracle backlog is EMPTY. A new deferral cannot reappear without
    failing here."""
    kinds = {_astype_oracle(a, b)[0] for a in A.DTYPES for b in A.DTYPES}
    assert kinds == {"identity", "ok", "boolify", "epoch", "raise", "stringify"}

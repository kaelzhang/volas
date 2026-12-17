"""Packed observations and stale state restore within the host admission."""

import os

from test.host_cap import run_capped


def test_pickle_prices_compact_unicode_payload_at_its_widest_character(host_cap_library):
    result = run_capped("""
        import sys

        from volas import DataFrame

        small = 'a' * 30_000
        wide = small + '\U0001f34e'
        assert len(wide.encode()) < cap < sys.getsizeof(wide)
        assert DataFrame({'text': [small]}).__reduce__()[1][0]['columns'][0][1][1] == [small]
        frame = DataFrame({'text': [wide]})
        try:
            frame.__reduce__()
        except MemoryError as error:
            assert 'pickle state bytes' in str(error) and str(cap) in str(error)
        else:
            raise AssertionError('pickle admitted a Unicode object wider than the host cap')
        assert frame.iat[0, 0] == wide
    """, host_cap_library, pages=98_304 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]


def test_packed_observations_restore_without_expanding_gaps(host_cap_library):
    result = run_capped("""
        import volas_rs
        from volas import DataFrame

        name = "median:4"
        frame = DataFrame({"close": [1.0, 2.0, 3.0, 10.0]}, window=1, max_lookback=[name])
        for value in [None] * 14 + [12.0]:
            frame.append(DataFrame({"close": [value]}, dtype="float64"))
            frame[name]
        _, (state,) = frame.__reduce__()
        assert state["version"] == 9
        assert isinstance(state["continuation"], bytes) and len(state["continuation"]) < cap
        assert frame._physical_height < 18
        assert cap == 98_304
        restored = volas_rs._unpickle(state)
        assert restored[name].to_list() == [6.5]
        restored.append(DataFrame({"close": [20.0]}))
        # The four observations after the append are [3, 10, 12, 20].
        assert restored[name].to_list() == [11.0]

        corrupted = bytearray(state["continuation"])
        corrupted[-1] ^= 1
        tampered = dict(state, continuation=bytes(corrupted))
        try:
            volas_rs._unpickle(tampered)
        except ValueError as error:
            assert "malformed live continuation record" in str(error)
        else:
            raise AssertionError("a tampered continuation record was restored")
    """, host_cap_library, pages=98_304 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]


def test_stale_checkpoint_uses_its_original_dtype_key_on_restore(host_cap_library):
    result = run_capped("""
        import numpy as np
        import volas_rs
        from volas import DataFrame

        name = "ema:3"
        frame = DataFrame({"close": np.arange(64.0)}, window=5, max_lookback=[name])
        frame.append(DataFrame({"close": np.arange(64.0, 90.0)}))
        frame[name]
        frame["close"] = np.full(frame.shape[0], 7, dtype=np.int64)
        _, (state,) = frame.__reduce__()
        assert cap == 98_304 and state["version"] == 9
        assert isinstance(state["continuation"], bytes) and frame._physical_height < 90
        assert state["columns"][0][1][0] == "int64"
        try:
            frame.to_numpy()
        except ValueError as error:
            assert "after a column write" in str(error)
        else:
            raise AssertionError("stale frame allowed direct read")
        restored = volas_rs._unpickle(state)
        # The EMA at the last historical close is 81. Each new close is 7.
        assert restored[name].to_list() == [45.0, 26.0, 16.5, 11.75, 9.375]

        other = DataFrame({"close": np.full(5, 7, dtype=np.int64)}, window=5, max_lookback=["wma:3"])
        other["wma:3"]
        _, (foreign,) = other.__reduce__()
        tampered = dict(state, continuation=foreign["continuation"])
        try:
            volas_rs._unpickle(tampered)
        except ValueError as error:
            assert "live continuation does not match" in str(error)
        else:
            raise AssertionError("a checkpoint of another directive was restored")
    """, host_cap_library, pages=98_304 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]


def test_nested_windows_restore_independent_observations_and_coordinates():
    import pickle

    from volas import DataFrame

    name = "median:3@(median:2@close)"
    gap = [None] * 1023
    values = [0.0, *gap, 2.0, *gap, -float("inf"), *gap, float("inf")]
    frame = DataFrame({"close": values}, window=1, max_lookback=[name], nan_policy="omit")
    _, (state,) = frame.__reduce__()
    assert state["version"] == 9 and isinstance(state["continuation"], bytes)
    assert frame._physical_height < len(values)
    restored = pickle.loads(pickle.dumps(frame))
    restored.append(DataFrame({"close": [4.0]}))
    # The first full outer window is [1, -inf, +inf].
    assert restored[name].to_list() == [1.0]
    restored = pickle.loads(pickle.dumps(restored))
    restored.append(DataFrame({"close": [6.0]}))
    # The next outer window is [-inf, +inf, 5].
    assert restored[name].to_list() == [5.0]


def test_pickle_restores_both_non_default_clocks_and_keeps_absolute_endpoints():
    import numpy as np
    import volas_rs
    from volas import DataFrame

    name = "ema:2"
    frame = DataFrame({"close": [2., 4., 8., 16.]}, window=2, max_lookback=[name],
                      ignore_na=False, window_basis="rows", nan_policy="omit")
    frame[name]
    _, (state,) = frame.__reduce__()
    assert state["version"] == 9 and isinstance(state["continuation"], bytes)

    restored = volas_rs._unpickle(state)
    np.testing.assert_allclose(restored[name].to_list(), [19. / 3., 115. / 9.], rtol=1e-15)
    restored.append(DataFrame({"close": [32.]}))
    np.testing.assert_allclose(restored[name].to_list(), [115. / 9., 691. / 27.], rtol=1e-15)
    _, (advanced,) = restored.__reduce__()
    assert advanced["version"] == 9 and isinstance(advanced["continuation"], bytes)
    restored.append(DataFrame({"close": [None]}, dtype="float64"))
    assert np.isnan(restored[name].to_numpy()[-1])


def test_pickle_rejects_tampered_stddev_continuation_and_resumes_exact():
    # Narrow-dispersion sum-vs-samples semantic check is pinned in crates/volas-compute/tests/continuation_decode_kernels.rs.
    import numpy as np
    import pytest
    import volas_rs
    from volas import DataFrame

    frame = DataFrame({"close": [1., 3., 5., 7.]})
    frame["stddev:3"]
    _, (state,) = frame.__reduce__()
    assert state["version"] == 9 and isinstance(state["continuation"], bytes)
    cont = state["continuation"]
    flipped = cont[:-1] + bytes([cont[-1] ^ 0x01])
    for bad_cont, pattern in (
        (flipped, r'invalid volas pickle: malformed live continuation record'),
        (cont[:-1], r'invalid volas pickle: malformed live continuation record'),
        (cont + b'\x00', r'invalid volas pickle: malformed live continuation record'),
        (b'VOLASCT0' + cont[8:], r'invalid volas pickle: unsupported live continuation format'),
    ):
        with pytest.raises(ValueError, match=pattern):
            volas_rs._unpickle(dict(state, continuation=bad_cont))
    with pytest.raises(ValueError, match='format or schema version'):
        volas_rs._unpickle(dict(state, version=8))
    (name, (dtype, vals, mask)), *others = state["columns"]
    altered_vals = vals.copy()
    altered_vals[-1] = 16.0
    with pytest.raises(ValueError, match='live continuation does not match the data'):
        volas_rs._unpickle(dict(state, columns=[(name, (dtype, altered_vals, mask)), *others]))

    restored = volas_rs._unpickle(state)
    restored.append(DataFrame({"close": [9.]}))
    # The population standard deviation of 5, 7, 9 is sqrt(8 / 3).
    np.testing.assert_allclose(restored["stddev:3"].to_list()[-1], np.sqrt(8. / 3.), rtol=1e-15)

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
        assert DataFrame({'text': [small]}).__reduce__()[1][0]['columns'][0][1] == [small]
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
        point = state["computed"][0]["checkpoint"]
        assert point["positions"] == [1, 2, 3]
        assert point["binding"]["covered"] == (1, 10)
        assert cap == 98_304
        restored = volas_rs._unpickle(state)
        assert restored[name].to_list() == [6.5]
        restored.append(DataFrame({"close": [20.0]}))
        # The four observations after the append are [3, 10, 12, 20].
        assert restored[name].to_list() == [11.0]

        invalid = dict(point, positions=[1, 2, 10])
        tampered = dict(state, computed=[dict(state["computed"][0], checkpoint=invalid)])
        try:
            volas_rs._unpickle(tampered)
        except ValueError as error:
            assert "checkpoint" in str(error)
        else:
            raise AssertionError("an observation outside the checkpoint was restored")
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
        cached = state["computed"][0]
        point = cached["checkpoint"]
        proof = point["binding"]
        assert cap == 98_304 and state["origin"] == 83
        assert state["stale_by_write"] and state["columns"][0][0] == "int64"
        assert proof["key"].endswith("7:float64") and proof["covered"] == (0, 83)
        restored = volas_rs._unpickle(state)
        # The EMA at the last historical close is 81. Each new close is 7.
        assert restored[name].to_list() == [45.0, 26.0, 16.5, 11.75, 9.375]

        foreign = dict(proof, key=proof["key"].replace("3:ema", "3:wma", 1))
        tampered = dict(state, computed=[dict(cached, checkpoint=dict(point, binding=foreign))])
        try:
            volas_rs._unpickle(tampered)
        except ValueError as error:
            assert "checkpoint.binding" in str(error)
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
    point = state["computed"][0]["checkpoint"]
    assert len(point["positions"]) <= 4
    [(positions, _)] = point["stages"]
    assert positions == [1024, 2048]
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
    cached, = state["computed"]
    expected_options = {
        "recursive_clock": "positions", "window_clock": "positions", "nan_policy": "omit",
    }
    assert cached["options"] == expected_options
    assert cached["state"]["binding"]["covered"][1] == 4
    assert cached["state"]["binding"]["options"] == expected_options

    restored = volas_rs._unpickle(state)
    np.testing.assert_allclose(restored[name].to_list(), [19. / 3., 115. / 9.], rtol=1e-15)
    restored.append(DataFrame({"close": [32.]}))
    np.testing.assert_allclose(restored[name].to_list(), [115. / 9., 691. / 27.], rtol=1e-15)
    _, (advanced,) = restored.__reduce__()
    end = advanced["computed"][0]["state"]["binding"]
    assert end["covered"][1] == 5
    assert end["options"] == expected_options


def test_pickle_rejects_a_narrow_dispersion_sum_inconsistent_with_its_samples():
    import numpy as np
    import pytest
    import volas_rs
    from volas import DataFrame
    from test.harness.continuation import endpoint_with_words, kernel_words

    frame = DataFrame({"close": [1., 3., 5., 7.]})
    frame["stddev:3"]
    _, (state,) = frame.__reduce__()
    cached, = state["computed"]
    endpoint = cached["state"]
    assert endpoint["binding"]["covered"] == (0, 4)
    words = endpoint["words"].copy()
    body = kernel_words(words)
    # After the seven two-word counters, the first narrow sum has a high
    # word, a low word and an exact bit. Its three samples are 3, 5 and 7.
    np.testing.assert_array_equal(body[14:17].view(np.uint64),
                                  np.array([15., 0., 1.]).view(np.uint64))
    body[14] = 16.
    forged = dict(state, computed=[dict(cached, state=endpoint_with_words(endpoint, words))])
    with pytest.raises(ValueError, match=r'continuation is not its own.*"state"'):
        volas_rs._unpickle(forged)

    restored = volas_rs._unpickle(state)
    restored.append(DataFrame({"close": [9.]}))
    # The population standard deviation of 5, 7, 9 is sqrt(8 / 3).
    np.testing.assert_allclose(restored["stddev:3"].to_list()[-1], np.sqrt(8. / 3.), rtol=1e-15)

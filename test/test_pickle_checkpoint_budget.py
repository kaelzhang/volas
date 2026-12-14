"""Packed observations and stale state restore within the host admission."""

import os

from test.host_cap import run_capped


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

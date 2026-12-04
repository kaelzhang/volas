"""Purpose-built regressions for one directive-identity namespace across data and cached columns."""

import copy
import pickle
import re

import numpy as np
import pytest

import volas as vs
import volas_rs


def _ohlcv(n=3):
    close = np.arange(1.0, n + 1.0)
    return {
        "open": close,
        "high": close + 1.0,
        "low": close - 0.5,
        "close": close,
        "volume": close * 10.0,
    }


@pytest.mark.parametrize(
    ("cached", "alias", "identity"),
    [
        ("1", "1.0", "1"),
        ("1", "01", "1"),
        ("1", " 1 ", "1"),
        ("1", "1.00", "1"),
        ("-1", "-1.0", "-1"),
        ("0", "0.0", "0"),
        ("0", "-0", "0"),
        ("-0.0", "-0.00", "-0.0"),
        ("close + 1", "close + 1", "close+1"),
        ("ma:2", "MA:02", "ma:2"),
    ],
)
def test_assignment_rejects_data_column_colliding_with_cached_identity(cached, alias, identity):
    df = vs.DataFrame({"close": [1.0, 2.0, 3.0]})
    _ = df[cached]
    assert df.columns == ["close", identity]
    assert df.is_computed(identity)
    before = df.to_numpy().copy()

    with pytest.raises(ValueError, match=f"both own directive identity '{re.escape(identity)}'"):
        df[alias] = [10.0, 20.0, 30.0]

    assert df.columns == ["close", identity]
    assert df.is_computed(identity)
    np.testing.assert_array_equal(df.to_numpy(), before)
    # Downstream conversions and row pickling stay valid on the untouched frame.
    assert df.fillna(0.0).columns == ["close", identity]
    assert list(df.to_pandas().columns) == ["close", identity]
    assert pickle.loads(pickle.dumps(df.iloc[0])).to_dict().keys() == {"close", identity}


def test_non_directive_label_does_not_collide_with_cached_scalar():
    df = vs.DataFrame({"close": [1.0, 2.0, 3.0]})
    _ = df["1"]
    # '1e0' is not a valid directive literal, so it owns only its literal label.
    df["1e0"] = [10.0, 20.0, 30.0]
    assert df.columns == ["close", "1", "1e0"]
    assert df.is_computed("1") and not df.is_computed("1e0")
    assert df.fillna(0.0).columns == ["close", "1", "1e0"]


def test_scalar_literal_in_cached_expression_does_not_block_distinct_numeric_column():
    df = vs.DataFrame({"close": [1.0, 2.0, 3.0]})
    _ = df["close + 1"]
    # Data column '1' does not share identity with 'close+1' and does not shadow literal 1.
    df["1"] = [10.0, 20.0, 30.0]
    assert df.columns == ["close", "close+1", "1"]
    assert df.is_computed("close+1")
    assert not df.is_computed("1")
    df.append({"close": 4.0, "1": 40.0})
    np.testing.assert_array_equal(df["close + 1"].to_numpy(), [2.0, 3.0, 4.0, 5.0])
    np.testing.assert_array_equal(df["1"].to_numpy(), [10.0, 20.0, 30.0, 40.0])


def test_overwriting_exact_cached_scalar_column_converts_it_to_data():
    df = vs.DataFrame({"close": [1.0, 2.0, 3.0]})
    _ = df["1"]
    assert df.is_computed("1")
    df["1"] = [10.0, 20.0, 30.0]
    assert not df.is_computed("1")
    np.testing.assert_array_equal(df["1"].to_numpy(), [10.0, 20.0, 30.0])
    assert df.fillna(0.0)["1"].to_list() == [10.0, 20.0, 30.0]


@pytest.mark.parametrize(
    ("data_label", "declared", "identity"),
    [
        ("1.0", "1", "1"),
        ("01", "1", "1"),
        (" 1 ", "1", "1"),
        ("1.00", "1", "1"),
        ("-1.0", "-1", "-1"),
        ("0.0", "0", "0"),
        ("-0", "0", "0"),
        ("-0.00", "-0.0", "-0.0"),
        ("1", "1.0", "1"),
    ],
)
def test_window_declaration_rejects_colliding_data_column_identity(data_label, declared, identity):
    data = {"close": [1.0, 2.0, 3.0], data_label: [10.0, 20.0, 30.0]}
    with pytest.raises(ValueError, match=f"cannot declare '{re.escape(declared)}'"):
        vs.DataFrame(data, window=2, max_lookback=[declared])

    existing = vs.DataFrame(data)
    with pytest.raises(ValueError, match=f"cannot declare '{re.escape(declared)}'"):
        vs.DataFrame(existing, window=2, max_lookback=[declared])


def test_window_declaration_keeps_expression_with_scalar_literal_beside_numeric_data():
    df = vs.DataFrame(
        {"close": [1.0, 2.0, 3.0], "1.0": [10.0, 20.0, 30.0]},
        window=2,
        max_lookback=["close + 1"],
    )
    assert df.columns == ["close", "1.0", "close+1"]
    assert df.is_computed("close+1")
    assert not df.is_computed("1.0")
    np.testing.assert_array_equal(df["close+1"].to_numpy(), [3.0, 4.0])
    assert df.fillna(0.0).columns == ["close", "1.0", "close+1"]


@pytest.mark.parametrize(
    ("cached", "alias", "identity"),
    [
        ("ma:2", "MA:02", "ma:2"),
        ("ma:2", "ma: 2", "ma:2"),
        ("macd", "MACD", "macd"),
        ("close + 1", "close + 1", "close+1"),
        ("-close", "- close", "-close"),
        ("1", "1.0", "1"),
    ],
)
@pytest.mark.parametrize("alias_first", [False, True], ids=["cached-first", "alias-first"])
def test_unpickle_rejects_cached_and_data_column_sharing_identity(cached, alias, identity, alias_first):
    df = vs.DataFrame(_ohlcv(3))
    _ = df[cached]
    _, (state,) = df.__reduce__()
    tampered = copy.deepcopy(state)
    col_entry = ("float64", np.array([10.0, 20.0, 30.0], dtype=np.float64), None)
    if alias_first:
        tampered["names"].insert(0, alias)
        tampered["columns"].insert(0, col_entry)
    else:
        tampered["names"].append(alias)
        tampered["columns"].append(col_entry)
    tampered["computed"][0]["state"] = None
    tampered["computed"][0]["state_before_last"] = None

    with pytest.raises(ValueError, match=f"both own directive identity '{re.escape(identity)}'"):
        volas_rs._unpickle(tampered)


def test_unpickle_rejects_windowed_declared_cached_and_data_collision():
    df = vs.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, window=2, max_lookback=["ema:2"])
    _, (state,) = df.__reduce__()
    tampered = copy.deepcopy(state)
    tampered["names"].append("EMA:02")
    tampered["columns"].append(("float64", np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64), None))
    tampered["computed"][0]["state"] = None
    tampered["computed"][0]["state_before_last"] = None
    tampered["computed"][0]["checkpoint"] = None

    with pytest.raises(ValueError, match="both own directive identity 'ema:2'"):
        volas_rs._unpickle(tampered)


def test_unpickle_rejects_noncanonical_cached_name_colliding_with_data_column():
    df = vs.DataFrame({"close": [1.0, 2.0, 3.0]})
    _ = df["ma:2"]
    _, (state,) = df.__reduce__()
    tampered = copy.deepcopy(state)
    # Rename the computed entry to a non-canonical alias and add a canonical data column.
    idx = tampered["names"].index("ma:2")
    tampered["names"][idx] = "MA:02"
    tampered["computed"][0]["name"] = "MA:02"
    tampered["names"].append("ma:2")
    tampered["columns"].append(("float64", np.array([10.0, 20.0, 30.0], dtype=np.float64), None))
    tampered["computed"][0]["state"] = None
    tampered["computed"][0]["state_before_last"] = None

    with pytest.raises(ValueError, match="both own directive identity 'ma:2'"):
        volas_rs._unpickle(tampered)


def test_rename_and_drop_enforce_one_identity_namespace():
    # Rename drops cached columns, so renaming a data column to '1.0' succeeds when '1' was cached.
    df = vs.DataFrame({"close": [1.0, 2.0, 3.0], "x": [4.0, 5.0, 6.0]})
    _ = df["1"]
    renamed = df.rename(columns={"x": "1.0"})
    assert renamed.columns == ["close", "1.0"]
    assert not renamed.is_computed("1.0")

    # Rename rejects colliding two surviving data columns onto one numeric identity.
    data_df = vs.DataFrame({"close": [1.0, 2.0, 3.0], "1": [7.0, 8.0, 9.0], "x": [4.0, 5.0, 6.0]})
    with pytest.raises(ValueError, match="both own directive identity '1'"):
        data_df.rename(columns={"x": "1.0"})

    # Dropping another column keeps cached '1' and still refuses colliding '1.0'.
    kept = df.drop(["x"], axis=1)
    assert kept.is_computed("1")
    with pytest.raises(ValueError, match="both own directive identity '1'"):
        kept["1.0"] = [10.0, 20.0, 30.0]

    # Dropping cached '1' frees identity '1' for a new data column '1.0'.
    freed = df.drop(["1"], axis=1)
    freed["1.0"] = [10.0, 20.0, 30.0]
    assert freed.columns == ["close", "x", "1.0"]
    assert not freed.is_computed("1.0")
    np.testing.assert_array_equal(freed["1"].to_numpy(), [10.0, 20.0, 30.0])


def test_wide_schema_enforces_computed_and_data_identity_uniqueness():
    # More than 8 columns exercises the map spill path in schema identity validation.
    data = {f"c{i}": [1.0, 2.0, 3.0] for i in range(8)}
    data["close"] = [1.0, 2.0, 3.0]
    df = vs.DataFrame(data)
    _ = df["1"]
    with pytest.raises(ValueError, match="both own directive identity '1'"):
        df["1.0"] = [10.0, 20.0, 30.0]

    _, (state,) = df.__reduce__()
    tampered = copy.deepcopy(state)
    tampered["names"].append("1.0")
    tampered["columns"].append(("float64", np.array([10.0, 20.0, 30.0], dtype=np.float64), None))
    with pytest.raises(ValueError, match="both own directive identity '1'"):
        volas_rs._unpickle(tampered)


def test_distinct_cached_column_before_noncanonical_data_column_survives_pickle_and_drop():
    df = vs.DataFrame({"close": [1.0, 2.0, 3.0], "extra": [4.0, 5.0, 6.0]})
    _ = df["ma:2"]
    df["EMA:02"] = [10.0, 20.0, 30.0]
    assert df.columns == ["close", "extra", "ma:2", "EMA:02"]

    restored = pickle.loads(pickle.dumps(df))
    assert restored.columns == ["close", "extra", "ma:2", "EMA:02"]
    assert restored.is_computed("ma:2") and not restored.is_computed("EMA:02")

    dropped = df.drop(["extra"], axis=1)
    assert dropped.columns == ["close", "ma:2", "EMA:02"]
    assert dropped.is_computed("ma:2") and not dropped.is_computed("EMA:02")



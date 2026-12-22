"""Canonical IANA timezone key enforcement and Timestamp default-zone docstring."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import pickle
import zoneinfo

import numpy as np
import pytest

import volas

from .test_tz_database import local_tzif, run_isolated_case, write_zone


def _is_case_insensitive_volume(directory: Path) -> bool:
    probe = directory / "CaseSensitivityProbe"
    probe.write_bytes(b"")
    try:
        return (directory / "casesensitivityprobe").exists()
    finally:
        probe.unlink()


def _craft_timestamp_pickle(tz_name: str) -> bytes:
    base = volas.Timestamp("2024-01-01 09:00", tz="UTC")
    func, (state,) = base.__reduce__()
    state = dict(state)
    state["tz"] = tz_name
    return pickle.dumps(_Reduced(func, state))


def _craft_frame_pickle(tz_name: str) -> bytes:
    frame = volas.DataFrame(
        {"close": [100.0]},
        index=np.array([1_704_103_200_000_000_000], dtype="datetime64[ns]"),
    ).tz_localize("UTC")
    func, (state,) = frame.__reduce__()
    state = dict(state)
    index = dict(state["index"])
    index["tz"] = tz_name
    state["index"] = index
    return pickle.dumps(_Reduced(func, state))


class _Reduced:
    def __init__(self, func, state):
        self._func = func
        self._state = state

    def __reduce__(self):
        return (self._func, (self._state,))


def _case_aliases_refused_every_entry(directory: str) -> None:
    root = Path(directory)
    csv_path = root / "bars.csv"
    csv_path.write_text("t,close\n2024-01-01 09:00:00,100.0\n", encoding="utf-8")

    naive_df = volas.DataFrame(
        {"close": [100.0]},
        index=np.array([1_704_103_200_000_000_000], dtype="datetime64[ns]"),
    )
    aware_df = naive_df.tz_localize("UTC")
    naive_s = naive_df["close"]
    aware_s = aware_df["close"]
    naive_ts = volas.Timestamp("2024-01-01 09:00")
    aware_ts = volas.Timestamp("2024-01-01 09:00", tz="UTC")

    for alias in ("america/new_york", "AMERICA/NEW_YORK", "America/new_york"):
        # On a case-insensitive TZPATH, stdlib ZoneInfo(alias) succeeds with a
        # non-canonical .key; volas must still reject that keyed tzinfo.
        zi = zoneinfo.ZoneInfo(alias)
        aware_dt = dt.datetime(2024, 1, 1, 9, 0, tzinfo=zi)
        ts_payload = _craft_timestamp_pickle(alias)
        df_payload = _craft_frame_pickle(alias)

        entries = (
            lambda a=alias: volas.Timestamp("2024-01-01 09:00", tz=a),
            lambda a=alias: volas.Timestamp.now(tz=a),
            lambda a=alias: volas.Timestamp.today(tz=a),
            lambda a=alias: naive_ts.tz_localize(a),
            lambda a=alias: aware_ts.tz_convert(a),
            lambda a=alias: aware_ts.astimezone(a),
            lambda a=alias: naive_df.tz_localize(a),
            lambda a=alias: aware_df.tz_convert(a),
            lambda a=alias: naive_s.tz_localize(a),
            lambda a=alias: aware_s.tz_convert(a),
            lambda a=alias: volas.read_csv(csv_path, index_col="t", tz=a),
            lambda a=alias: volas.tz_database(a),
            lambda z=zi: volas.Timestamp("2024-01-01 09:00", tz=z),
            lambda d=aware_dt: volas.Timestamp(d),
            lambda d=aware_dt: volas.DataFrame({"close": [100.0]}, index=[d]),
            lambda p=ts_payload: pickle.loads(p),
            lambda p=df_payload: pickle.loads(p),
        )
        for call in entries:
            with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
                call()

    # Loading N distinct case aliases must leave the Python zone cache unchanged.
    letters = "America/New_York"
    aliases = []
    for mask in range(1, 17):
        chars = list(letters)
        for bit in range(5):
            if mask & (1 << bit):
                chars[bit] = chars[bit].swapcase()
        aliases.append("".join(chars))
    for alias in aliases:
        with pytest.raises(ValueError, match="unknown timezone"):
            volas.Timestamp("2024-01-01 09:00", tz=alias)
        with pytest.raises(ValueError, match="unknown timezone"):
            volas.tz_database(alias)

    # Canonical spelling works unchanged and resolves through the public timezone database.
    canonical = volas.Timestamp("2024-01-01 09:00", tz="America/New_York")
    assert canonical.tz == "America/New_York"
    assert canonical.utcoffset() == dt.timedelta(hours=-5)
    assert canonical.tzinfo is zoneinfo.ZoneInfo("America/New_York")
    assert volas.tz_database("America/New_York") == {
        "source": directory,
        "version": "2026b",
    }
    restored = pickle.loads(pickle.dumps(canonical))
    assert restored == canonical
    assert restored.tz == "America/New_York"
    assert volas.Timestamp("2024-01-01 09:00", tz="America/New_York") == canonical


def test_case_aliases_refused_through_every_entry_on_case_insensitive_volume(tmp_path):
    if not _is_case_insensitive_volume(tmp_path):
        pytest.skip("host volume is case-sensitive")
    write_zone(tmp_path, "America/New_York", local_tzif("America/New_York"), "2026b")
    run_isolated_case(
        "_case_aliases_refused_every_entry",
        str(tmp_path),
        tzpath=[tmp_path],
        module=__name__,
    )


def _case_tzdata_refuses_case_aliases() -> None:
    for alias in ("america/new_york", "America/new_york", "America/NEW_YORK", "utc"):
        with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
            volas.tz_database(alias)
        if alias != "utc":
            with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
                volas.Timestamp("2024-01-01 09:00", tz=alias)

    ny = volas.Timestamp("2024-01-01 09:00", tz="America/New_York")
    assert ny.tz == "America/New_York"
    assert ny.utcoffset() == dt.timedelta(hours=-5)
    assert volas.tz_database("America/New_York")["source"] == "tzdata"
    assert volas.tz_database("UTC")["source"] == "tzdata"
    assert volas.tz_database("America/New_York")["version"] == volas.tz_database("UTC")["version"]


def test_tzdata_package_refuses_case_aliases_on_case_insensitive_volume(tmp_path):
    if not _is_case_insensitive_volume(tmp_path):
        pytest.skip("host volume is case-sensitive")
    run_isolated_case(
        "_case_tzdata_refuses_case_aliases",
        tzpath=[],
        module=__name__,
    )


def _case_exact_segment_tzpath(tz_root: str) -> None:
    for alias in ("america/new_york", "America/new_york", "AMERICA/NEW_YORK", "America", "UTC/x"):
        with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
            volas.tz_database(alias)
        with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
            volas.Timestamp("2024-01-01 09:00", tz=alias)

    assert volas.tz_database("America/New_York") == {
        "source": tz_root,
        "version": "2026b",
    }
    ts = volas.Timestamp("2024-01-01 09:00", tz="America/New_York")
    assert ts.tz == "America/New_York"
    assert ts.utcoffset() == dt.timedelta(hours=-5)


def _case_exact_segment_precedence(canonical_root: str) -> None:
    for alias in ("America/new_york", "AMERICA/NEW_YORK", "America", "UTC/x"):
        with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
            volas.tz_database(alias)
        with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
            volas.Timestamp("2024-01-01 09:00", tz=alias)

    assert volas.tz_database("America/New_York") == {
        "source": canonical_root,
        "version": "2026b",
    }
    ts = volas.Timestamp("2024-01-01 09:00", tz="America/New_York")
    assert ts.tz == "America/New_York"
    assert ts.utcoffset() == dt.timedelta(hours=-5)


def _case_exact_segment_tzdata() -> None:
    for alias in ("america/new_york", "America/new_york", "AMERICA/NEW_YORK", "utc", "America", "UTC/x"):
        with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
            volas.tz_database(alias)
        if alias != "utc":
            with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
                volas.Timestamp("2024-01-01 09:00", tz=alias)

    assert volas.tz_database("America/New_York")["source"] == "tzdata"
    ts = volas.Timestamp("2024-01-01 09:00", tz="America/New_York")
    assert ts.tz == "America/New_York"
    assert ts.utcoffset() == dt.timedelta(hours=-5)


def test_exact_segment_match_rule_is_volume_independent(tmp_path):
    """Verify exact per-segment name matching without relying on filesystem case rules."""
    ny_bytes = local_tzif("America/New_York")
    utc_bytes = local_tzif("UTC")
    decoy_bytes = local_tzif("Etc/GMT-3")

    missing_root = tmp_path / "missing-tz"
    canonical_root = tmp_path / "canonical-tz"
    write_zone(canonical_root, "America/New_York", ny_bytes, "2026b")
    write_zone(canonical_root, "UTC", utc_bytes)

    # Part 1a: TZPATH directory resolution skips missing roots and rejects
    # wrong-case, directory-as-zone, and file-as-directory keys.
    run_isolated_case(
        "_case_exact_segment_tzpath",
        str(canonical_root),
        tzpath=[missing_root, canonical_root],
        module=__name__,
    )

    # Part 1b: A preceding TZPATH root whose segments differ only by case must
    # never shadow the later exact-case match, even on a case-insensitive volume.
    wrong_case_root = tmp_path / "wrong-case-tz"
    write_zone(wrong_case_root, "america/new_york", decoy_bytes, "2025a")
    run_isolated_case(
        "_case_exact_segment_precedence",
        str(canonical_root),
        tzpath=[missing_root, wrong_case_root, canonical_root],
        module=__name__,
    )

    # Part 2: Empty TZPATH falls back to tzdata.zoneinfo with the same exact
    # per-segment rule.
    run_isolated_case(
        "_case_exact_segment_tzdata",
        tzpath=[],
        module=__name__,
    )


def test_timestamp_default_is_naive_and_docstring_matches():
    assert volas.Timestamp("2024-01-01").tz is None
    assert volas.Timestamp(0).tz is None
    assert volas.Timestamp("2024-01-01 09:00+08:00").tz == "+08:00"
    assert volas.Timestamp("2024-01-01", tz="UTC").tz == "UTC"

    doc = volas.Timestamp.__doc__ or ""
    assert "default UTC" not in doc
    assert "resolving to an absolute **UTC** instant" not in doc
    assert "naive" in doc.lower()
    assert "tz='UTC'" in doc
    assert "canonical" in doc.lower()

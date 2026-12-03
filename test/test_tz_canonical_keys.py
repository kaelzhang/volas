"""Canonical IANA timezone key enforcement and Timestamp default-zone docstring."""

from __future__ import annotations

import datetime as dt
import io
from pathlib import Path
import pickle
import zoneinfo

import numpy as np
import pytest

import volas
from volas import _timezone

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

    before_zones = len(_timezone._zones)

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
    assert len(_timezone._zones) == before_zones

    # Canonical spelling works unchanged and populates exactly one cache entry.
    canonical = volas.Timestamp("2024-01-01 09:00", tz="America/New_York")
    assert canonical.tz == "America/New_York"
    assert canonical.utcoffset() == dt.timedelta(hours=-5)
    assert canonical.tzinfo is zoneinfo.ZoneInfo("America/New_York")
    restored = pickle.loads(pickle.dumps(canonical))
    assert restored == canonical
    assert restored.tz == "America/New_York"
    assert len(_timezone._zones) == before_zones + 1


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
    before = len(_timezone._zones)
    for alias in ("america/new_york", "America/new_york", "America/NEW_YORK", "utc"):
        with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
            volas.tz_database(alias)
        if alias != "utc":
            with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
                volas.Timestamp("2024-01-01 09:00", tz=alias)
    assert len(_timezone._zones) == before

    ny = volas.Timestamp("2024-01-01 09:00", tz="America/New_York")
    assert ny.tz == "America/New_York"
    assert volas.tz_database("America/New_York")["source"] == "tzdata"
    assert volas.tz_database("UTC")["source"] == "tzdata"


def test_tzdata_package_refuses_case_aliases_on_case_insensitive_volume(tmp_path):
    if not _is_case_insensitive_volume(tmp_path):
        pytest.skip("host volume is case-sensitive")
    run_isolated_case(
        "_case_tzdata_refuses_case_aliases",
        tzpath=[],
        module=__name__,
    )


def test_exact_segment_match_rule_is_volume_independent(monkeypatch):
    """Verify exact per-segment name matching without relying on filesystem case rules."""
    tzif_bytes = local_tzif("America/New_York")

    # Part 1: TZPATH directory resolution via os.scandir.
    # Synthetic entries use exact canonical names; a case-insensitive open()
    # trap ensures resolution never bypasses exact-case directory matching.
    class FakeDirEntry:
        def __init__(self, name: str, path: str, *, is_dir: bool):
            self.name = name
            self.path = path
            self._is_dir = is_dir

        def is_dir(self, *, follow_symlinks: bool = True) -> bool:
            return self._is_dir

        def is_file(self, *, follow_symlinks: bool = True) -> bool:
            return not self._is_dir

    class FakeScandir:
        def __init__(self, entries):
            self._entries = entries

        def __enter__(self):
            return iter(self._entries)

        def __exit__(self, *exc):
            return False

    tree = {
        "/fake-tz": [
            FakeDirEntry("America", "/fake-tz/America", is_dir=True),
            FakeDirEntry("UTC", "/fake-tz/UTC", is_dir=False),
        ],
        "/fake-tz/America": [
            FakeDirEntry("New_York", "/fake-tz/America/New_York", is_dir=False),
        ],
    }

    def fake_scandir(path):
        if path not in tree:
            raise FileNotFoundError(path)
        return FakeScandir(tree[path])

    opened: list[str] = []

    def fake_open(path, mode="r", *args, **kwargs):
        if path == "/fake-tz/tzdata.zi":
            return io.StringIO("# version 2026b\n")
        opened.append(path)
        if path.lower() == "/fake-tz/america/new_york":
            return io.BytesIO(tzif_bytes)
        raise FileNotFoundError(path)

    monkeypatch.setattr(_timezone.zoneinfo, "TZPATH", ("/missing-tz", "/fake-tz"))
    monkeypatch.setattr(
        _timezone.os.path,
        "isfile",
        lambda path: path.lower() == "/fake-tz/america/new_york",
    )
    monkeypatch.setattr(_timezone.os, "scandir", fake_scandir)
    monkeypatch.setattr(_timezone, "open", fake_open, raising=False)
    monkeypatch.setattr(
        _timezone.resources,
        "files",
        lambda pkg: (_ for _ in ()).throw(ImportError("no tzdata")),
    )

    for alias in ("america/new_york", "America/new_york", "AMERICA/NEW_YORK", "America", "UTC/x"):
        with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
            _timezone._resolve(alias)
    assert opened == []

    data, source, version = _timezone._resolve("America/New_York")
    assert data == tzif_bytes
    assert source == "/fake-tz"
    assert version == "2026b"
    assert opened == ["/fake-tz/America/New_York"]

    # Part 2: tzdata.zoneinfo resource resolution via Traversable.iterdir().
    class FakeNode:
        def __init__(self, name: str, children=None, payload: bytes | None = None):
            self.name = name
            self._children = children
            self._payload = payload

        def is_dir(self) -> bool:
            return self._children is not None

        def is_file(self) -> bool:
            return self._payload is not None

        def iterdir(self):
            return iter(self._children or ())

        def joinpath(self, part: str):
            # Case-insensitive trap: if _resolve used joinpath directly it would match.
            for child in self._children or ():
                if child.name.lower() == part.lower():
                    return child
            raise FileNotFoundError(part)

        def read_bytes(self) -> bytes:
            assert self._payload is not None
            return self._payload

    fake_root = FakeNode(
        "zoneinfo",
        children=[
            FakeNode("America", children=[FakeNode("New_York", payload=tzif_bytes)]),
            FakeNode("UTC", payload=tzif_bytes),
        ],
    )
    monkeypatch.setattr(_timezone.zoneinfo, "TZPATH", ())
    monkeypatch.setattr(_timezone.resources, "files", lambda pkg: fake_root)

    for alias in ("america/new_york", "America/new_york", "AMERICA/NEW_YORK", "utc", "America", "UTC/x"):
        with pytest.raises(ValueError, match=f"unknown timezone '{alias}'"):
            _timezone._resolve(alias)

    data, source, _ = _timezone._resolve("America/New_York")
    assert data == tzif_bytes
    assert source == "tzdata"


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

"""First-use Python data resolution; rule evaluation and key caching are Rust."""

from importlib import resources
import zoneinfo


# Keep the interpreter's standard keyed objects alive for the process lifetime,
# even after ZoneInfo's small strong cache evicts them. Configure sources before
# first use and restart the process to update rules.
_zones: dict[str, zoneinfo.ZoneInfo] = {}


def _exact_resource(parts: list[str]) -> bytes:
    """Read `parts` inside `tzdata.zoneinfo` by exact segment name."""
    current = resources.files("tzdata.zoneinfo")
    for index, part in enumerate(parts):
        last = index == len(parts) - 1
        match = next((entry for entry in current.iterdir() if entry.name == part), None)
        if match is None or not (match.is_file() if last else match.is_dir()):
            raise FileNotFoundError(part)
        current = match
    return current.read_bytes()


def _resolve(key: str) -> tuple[bytes, str, str | None]:
    """Read exactly the first exact-case file under TZPATH, then the tzdata resource."""
    from volas_rs import _read_tzpath

    parts = key.split("/")
    for directory in zoneinfo.TZPATH:
        found = _read_tzpath(directory, key)
        if found is not None:
            data, release = found
            return _zone_data(key, data), directory, release
    try:
        data = _exact_resource(parts)
        import tzdata
    # A key naming no exact-case readable resource — absent, wrong case, a directory
    # of zones ("America"), a file used as a directory — names no zone: never an
    # OSError carrying this machine's paths.
    except (ImportError, OSError):
        raise ValueError(f"unknown timezone {key!r}") from None
    return _zone_data(key, data), "tzdata", getattr(tzdata, "IANA_VERSION", None)


def _zone_data(key: str, data: bytes) -> bytes:
    """The bytes of a zone file: any other file under a search root is no zone."""
    # `tzdata.zi`, `zone.tab`, a package's `__init__.py`, … sit beside the zones.
    if not data.startswith(b"TZif"):
        raise ValueError(f"unknown timezone {key!r}")
    return data


def _pin(key: str) -> zoneinfo.ZoneInfo:
    zone = _zones.get(key)
    if zone is None:
        zone = _zones.setdefault(key, zoneinfo.ZoneInfo(key))
    return zone

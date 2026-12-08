"""Shared reader for the Windows heap calibration used by both test suites."""

import csv
from io import StringIO


METADATA = ('runtime', 'abi', 'allocator', 'route', 'method', 'source')
NUMBERS = ('header', 'bucket', 'first_request', 'last_request', 'request', 'measured', 'expected')
UNCALIBRATED = 'OPEN: independent Windows x64 heap measurements are unavailable'


def load_heap_calibration(source: str) -> list[dict[str, str | int]]:
    reader = csv.DictReader(StringIO(source), delimiter='\t')
    assert tuple(reader.fieldnames or ()) == METADATA + NUMBERS
    rows = []
    for row in reader:
        assert all((row.get(field) or '').strip() for field in METADATA), row
        assert row['abi'] == 'windows-x86_64', row
        rows.append(dict(row, **{field: int(row[field]) for field in NUMBERS}))
    return rows

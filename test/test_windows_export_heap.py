"""Independent Windows heap calibration for Python object export.

Requests are bytes passed to the system allocator, including any wrapper
overhead. Each band records its inclusive request limits and measurements
from the named runtime, allocator route and source.
"""

import csv
import ctypes
import platform
import struct
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from volas import DataFrame


FIXTURE = Path(__file__).with_name('fixtures') / 'windows_export_heap.tsv'
METADATA = ('runtime', 'abi', 'allocator', 'route', 'method', 'source')
NUMBERS = ('header', 'bucket', 'first_request', 'last_request', 'request', 'measured', 'expected')


@pytest.fixture(scope='module')
def heap_calibration():
    with FIXTURE.open(encoding='utf-8', newline='') as source:
        reader = csv.DictReader(source, delimiter='\t')
        assert tuple(reader.fieldnames or ()) == METADATA + NUMBERS
        rows = list(reader)
    if not rows:
        pytest.skip('independent Windows x64 heap measurements are unavailable')
    for row in rows:
        assert all(row.get(field, '').strip() for field in METADATA), row
        assert row['abi'] == 'windows-x86_64', row
    return [dict(row, **{field: int(row[field]) for field in NUMBERS}) for row in rows]


def test_windows_heap_fixture_covers_calibrated_bands(heap_calibration):
    requests = defaultdict(set)
    bands = defaultdict(set)
    for row in heap_calibration:
        measured, expected, request = row['measured'], row['expected'], row['request']
        assert 0 < request <= measured <= expected, row
        assert 10 * expected <= 11 * measured, row
        assert 0 <= row['header'] <= measured and 0 < row['bucket'], row
        first, last = row['first_request'], row['last_request']
        assert first <= request <= last, row
        route = tuple(row[field] for field in METADATA[:4])
        requests[route].add(request)
        bands[route].add((first, last))
    for route, intervals in bands.items():
        for first, last in intervals:
            edges = {boundary + delta for boundary in (first, last) for delta in (-1, 0, 1)}
            assert {request for request in edges if 513 <= request <= 300_000} <= requests[route], route


@pytest.mark.skipif(sys.platform != 'win32', reason='requires the calibrated Windows runtime')
def test_windows_text_object_export_uses_calibrated_charge(heap_calibration):
    if platform.machine().lower() not in {'amd64', 'x86_64'} or struct.calcsize('P') != 8:
        pytest.skip('requires Windows x64')
    allocator_name = ctypes.pythonapi._PyMem_GetCurrentAllocatorName
    allocator_name.argtypes = ()
    allocator_name.restype = ctypes.c_char_p
    name = allocator_name()
    if name is None:
        pytest.skip('the interpreter does not identify its allocator')
    allocator = name.decode('ascii')
    runtime = f'{platform.python_implementation()} {platform.python_version()} / Windows {sys.getwindowsversion().build}'
    # The compact ASCII object request is independent of the estimator.
    object_bytes = 600 - (3 * struct.calcsize('P') if allocator.endswith('_debug') else 0)
    value = 'x' * (object_bytes - sys.getsizeof(''))
    assert sys.getsizeof(value) == object_bytes
    rows = [row for row in heap_calibration if row['runtime'] == runtime and row['allocator'] == allocator
            and row['request'] == 600]
    if not rows:
        pytest.skip(f'no 600-byte object calibration for {runtime}, allocator {allocator}')
    series = DataFrame({'text': [value] * 128})['text']
    pointers = len(series) * struct.calcsize('P')
    lower = pointers + len(series) * min(row['measured'] for row in rows)
    upper = pointers + len(series) * max(row['expected'] for row in rows)
    assert lower <= series._export_plan('to_numpy_object') <= upper
    result = series.to_numpy(dtype=object)
    assert result.tolist() == [value] * len(series)
    assert all(sys.getsizeof(cell) == object_bytes for cell in result)

"""Admission and precision at the Series and Frame window entry points."""

import math
import pickle
from fractions import Fraction

import pytest

from test.host_cap import run_capped
from volas import DataFrame


_SELECTION = """
import numpy as np
import pyarrow as pa
from test.test_arrow_import_budget import _find_exact_cap

n = cap // 8 + 1024
data = np.ones(n, dtype=np.float64)
data[1] = np.nan
missing = np.zeros(n, dtype=bool)
missing[1] = True
# Probe the O(1) borrowed-keepalive + Validity owner overhead across two sizes.
probe_a = pa.array([1.0, None], type=pa.float64())
probe_b = pa.array([1.0] * 127 + [None], type=pa.float64())
overhead_a = _find_exact_cap(
    lambda limit: volas.Series.from_arrow(probe_a, copy=False, max_bytes=limit), 2048
) - 8
overhead_b = _find_exact_cap(
    lambda limit: volas.Series.from_arrow(probe_b, copy=False, max_bytes=limit), 2048
) - 16
assert overhead_a == overhead_b > 0, (overhead_a, overhead_b)
bitmap_bytes = ((n + 63) // 64) * 8 + overhead_a
arrow_data = pa.array(data, mask=missing)
try:
    volas.Series.from_arrow(arrow_data, copy=False, max_bytes=bitmap_bytes - 1)
except ValueError:
    pass
else:
    raise AssertionError("borrowed masked series succeeded below its exact cap")
s = volas.Series.from_arrow(arrow_data, copy=False, max_bytes=bitmap_bytes)
mask = np.arange(n) % 2 == 0
cond = volas.Series.from_arrow(pa.array(mask))
operations = {
    "where": lambda: s.where(cond, 3.0),
    "mask": lambda: s.mask(cond, 3.0),
    "fillna": lambda: s.fillna(3.0),
    "dropna": s.dropna,
}
for name, run in operations.items():
    try:
        run()
    except MemoryError as exc:
        assert "physical memory" in str(exc), (name, exc)
        if name == "dropna":
            assert "drop missing series bytes" in str(exc), exc
        print("REFUSED " + name)
    else:
        print("ACCEPTED " + name)
"""

_FRAME_SELECTION = """
import numpy as np
import pyarrow as pa
from test.test_arrow_import_budget import _find_exact_cap, _stream_directory_bytes

n = cap // 12
values = np.arange(n, dtype=np.float64)
probe_val = np.array([0.0], dtype=np.float64)
probe_table = pa.table({"a": probe_val, "b": probe_val.copy()})
overhead = _find_exact_cap(
    lambda limit: volas.DataFrame.from_arrow(probe_table, copy=False, max_bytes=limit),
    _stream_directory_bytes(2) + 2048,
)
assert _stream_directory_bytes(2) <= overhead <= _stream_directory_bytes(2) + 2 * 512, overhead
df = volas.DataFrame.from_arrow(pa.table({"a": values, "b": values.copy()}), copy=False, max_bytes=overhead)
mask = np.arange(n) % 2 == 0
cond = volas.DataFrame({"a": mask, "b": ~mask})
reversed_cond = volas.DataFrame({"b": ~mask, "a": mask})
for name, run in (("where", df.where), ("mask", df.mask)):
    try:
        run(reversed_cond)
    except ValueError as exc:
        assert "columns must match the frame in the same order" in str(exc), (name, exc)
    else:
        raise AssertionError(f"{name} accepted reversed columns")
    try:
        run(cond)
    except MemoryError as exc:
        assert "physical memory" in str(exc) and "masked frame bytes" in str(exc), (name, exc)
        print("REFUSED " + name)
    else:
        print("ACCEPTED " + name)
"""

_FRAME_FILLNA = """
import numpy as np
import pyarrow as pa
from test.test_arrow_import_budget import _find_exact_cap, _stream_directory_bytes

# One column fits easily inside `cap`, while two columns together exceed `cap`
# when filled under a single shared DataFrame.fillna budget.
n = cap // 12
values = np.arange(n, dtype=np.float64)
mask = np.zeros(n, dtype=bool)
mask[0] = True
bitmap_bytes = ((n + 63) // 64) * 8
col_a = pa.array(values, mask=mask)
col_b = pa.array(values.copy(), mask=mask)
probe_val = np.arange(2, dtype=np.float64)
probe_mask = np.array([True, False], dtype=bool)
probe_a = pa.array(probe_val, mask=probe_mask)
probe_b = pa.array(probe_val.copy(), mask=probe_mask)
overhead_1 = _find_exact_cap(
    lambda limit: volas.DataFrame.from_arrow(pa.table({"a": probe_a}), copy=False, max_bytes=limit),
    8 + _stream_directory_bytes(1) + 2048,
) - 8
assert _stream_directory_bytes(1) <= overhead_1 <= _stream_directory_bytes(1) + 1024, overhead_1
single = volas.DataFrame.from_arrow(pa.table({"a": col_a}), copy=False, max_bytes=bitmap_bytes + overhead_1)
assert single.fillna(0.0)["a"].iloc[0] == 0.0
overhead_2 = _find_exact_cap(
    lambda limit: volas.DataFrame.from_arrow(pa.table({"a": probe_a, "b": probe_b}), copy=False, max_bytes=limit),
    16 + _stream_directory_bytes(2) + 2048,
) - 16
assert _stream_directory_bytes(2) <= overhead_2 <= _stream_directory_bytes(2) + 2 * 1024, overhead_2
pair = volas.DataFrame.from_arrow(
    pa.table({"a": col_a, "b": col_b}),
    copy=False,
    max_bytes=2 * bitmap_bytes + overhead_2,
)
try:
    pair.fillna(0.0)
except MemoryError as exc:
    assert "physical memory" in str(exc), exc
    print("REFUSED fillna")
else:
    print("ACCEPTED fillna")
"""

_WINDOWS = """
import numpy as np
import pyarrow as pa
from test.test_arrow_import_budget import _find_exact_cap, _stream_directory_bytes

n = cap // 16
probe_small = pa.table({"x": np.array([0.0], dtype=np.float64)})
probe_wide = pa.table({"x": np.arange(1024, dtype=np.float64)})
overhead = _find_exact_cap(
    lambda limit: volas.DataFrame.from_arrow(probe_small, copy=False, max_bytes=limit),
    _stream_directory_bytes(1) + 2048,
)
overhead_wide = _find_exact_cap(
    lambda limit: volas.DataFrame.from_arrow(probe_wide, copy=False, max_bytes=limit),
    _stream_directory_bytes(1) + 2048,
)
assert overhead == overhead_wide >= _stream_directory_bytes(1), (overhead, overhead_wide)
full_table = pa.table({"x": np.arange(n, dtype=np.float64)})
try:
    volas.DataFrame.from_arrow(full_table, copy=False, max_bytes=overhead - 1)
except ValueError:
    pass
else:
    raise AssertionError("borrowed frame succeeded below its exact O(1) cap")
df = volas.DataFrame.from_arrow(full_table, copy=False, max_bytes=overhead)
operations = {}
for name, data in (("series", df["x"]), ("frame", df)):
    operations[name + ".median"] = data.expanding().median
    operations[name + ".nunique"] = data.expanding().nunique
    operations[name + ".rank"] = data.rolling(n, min_periods=1, center=True).rank
for name, run in operations.items():
    try:
        run()
    except MemoryError as exc:
        assert "physical memory" in str(exc), (name, exc)
        print("REFUSED " + name)
    else:
        print("ACCEPTED " + name)
"""

_TRANSFORMS = """
import numpy as np
import pyarrow as pa
from test.test_arrow_import_budget import _find_exact_cap

n = cap // 8 + 1024
values = np.full(n, 4.0)
probe_small = pa.array([4.0], type=pa.float64())
probe_wide = pa.array(np.full(1024, 4.0), type=pa.float64())
overhead = _find_exact_cap(
    lambda limit: volas.Series.from_arrow(probe_small, copy=False, max_bytes=limit), 2048
)
overhead_wide = _find_exact_cap(
    lambda limit: volas.Series.from_arrow(probe_wide, copy=False, max_bytes=limit), 2048
)
assert overhead == overhead_wide > 0, (overhead, overhead_wide)
positive_arr = pa.array(values)
try:
    volas.Series.from_arrow(positive_arr, copy=False, max_bytes=overhead - 1)
except ValueError:
    pass
else:
    raise AssertionError("borrowed series succeeded below its exact O(1) cap")
positive = volas.Series.from_arrow(positive_arr, copy=False, max_bytes=overhead)
gapped_values = values.copy()
gapped_values[n // 2] = np.nan
gapped = volas.Series.from_arrow(pa.array(gapped_values), copy=False, max_bytes=overhead)
for name, run in (("interpolate", gapped.interpolate), ("sqrt", positive.sqrt)):
    try:
        run()
    except MemoryError as exc:
        assert "physical memory" in str(exc), (name, exc)
        print("REFUSED " + name)
    else:
        print("ACCEPTED " + name)
"""


def _check_capped(body, refusals, library):
    pytest.importorskip("pyarrow")
    code, stdout, stderr, peak, killed = run_capped(body, library)
    assert code == 0 and not killed, (code, stdout, stderr, peak)
    assert peak < 256 * 1024 * 1024, peak
    assert [line for line in stdout.splitlines() if line.startswith("REFUSED ")] == [
        f"REFUSED {name}" for name in refusals
    ], stdout


def test_series_selection_refuses_before_allocating_results_or_positions(host_cap_library):
    _check_capped(_SELECTION, ("where", "mask", "fillna", "dropna"), host_cap_library)


def test_frame_selection_admits_all_default_missing_results_together(host_cap_library):
    _check_capped(_FRAME_SELECTION, ("where", "mask"), host_cap_library)


def test_frame_fillna_admits_all_columns_under_one_budget(host_cap_library):
    _check_capped(_FRAME_FILLNA, ("fillna",), host_cap_library)


def test_window_admission_includes_order_tables_and_centered_staging(host_cap_library):
    _check_capped(_WINDOWS, (
        "series.median", "series.nunique", "series.rank",
        "frame.median", "frame.nunique", "frame.rank",
    ), host_cap_library)


def test_series_interpolation_and_math_outputs_are_admitted(host_cap_library):
    _check_capped(_TRANSFORMS, ("interpolate", "sqrt"), host_cap_library)


def _deviation_reference(name, values):
    cells = list(map(Fraction, values))
    mean = sum(cells) / len(cells)
    mad = sum(abs(cell - mean) for cell in cells) / len(cells)
    return float(mad if name == "dev" else (cells[-1] - mean) / (Fraction(0.015) * mad))


@pytest.mark.parametrize(
    ("name", "window_size", "outlier"),
    (("dev", 185, math.nextafter(1.0, math.inf)), ("cci", 8000, 2.0)),
)
@pytest.mark.parametrize("scale", (0, 400))
@pytest.mark.parametrize("expired", (False, True))
def test_absolute_deviation_sum_matches_fraction_through_cache_and_pickle(
    name, window_size, outlier, scale, expired
):
    values = [outlier] + [1.0] * (window_size - 1)
    sample = ([3.0] if expired else []) + values
    sample = [math.ldexp(value, scale) for value in sample]
    columns = ("close",) if name == "dev" else ("high", "low", "close")
    command = f"{name}:{window_size}"
    want = _deviation_reference(name, sample[-window_size:])

    frame = DataFrame(dict.fromkeys(columns, sample))
    batch = float(frame.exec(command)[-1])
    cached = float(frame[command].iloc[-1])
    live = DataFrame(dict.fromkeys(columns, sample[:-1]))
    live[command]
    live.append(dict.fromkeys(columns, sample[-1]))
    appended = float(live[command].iloc[-1])
    restored = pickle.loads(pickle.dumps(live))
    roundtripped = float(restored[command].iloc[-1])

    assert abs(batch - want) <= math.ulp(want), (batch.hex(), want.hex())
    assert cached.hex() == appended.hex() == roundtripped.hex() == batch.hex()

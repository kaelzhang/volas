"""Standalone `max_bytes` cap contract for `Series.from_arrow` / `DataFrame.from_arrow`.

Covers `[P4-I1]`:
- Capsule validation refusals under standalone `max_bytes` map to `ValueError`
  (not `MemoryError`) for both single-array and chunked dictionary inputs.
- Single-array `Series.from_arrow` preserves the exact payload `max_bytes`
  contract (`max_bytes=output_bytes - 1` raises `ValueError`, `max_bytes=output_bytes`
  succeeds; see `test_arrow_import_budget.py`).
"""

import pytest

import volas

pa = pytest.importorskip("pyarrow")


def test_series_from_arrow_dictionary_max_bytes_raises_value_error():
    arr = pa.DictionaryArray.from_arrays(
        pa.array([0, 1], type=pa.int32()),
        pa.array(["a", "b"]),
    )
    with pytest.raises(ValueError, match="max_bytes=16"):
        volas.Series.from_arrow(arr, max_bytes=16)
    with pytest.raises(ValueError, match="max_bytes=16"):
        volas.DataFrame.from_arrow(pa.table({"x": arr}), max_bytes=16)


def test_series_from_arrow_chunked_dictionary_max_bytes_raises_value_error():
    arr = pa.DictionaryArray.from_arrays(
        pa.array([0, 1], type=pa.int32()),
        pa.array(["a", "b"]),
    )
    chunked = pa.chunked_array([arr])
    with pytest.raises(ValueError, match="max_bytes=16"):
        volas.Series.from_arrow(chunked, max_bytes=16)
    # 256 B admits the 1-slot `ArrowInput` directory (~160 B) so the cap is hit
    # during dictionary child `ArrayData` validation inside `arrow_input_in`.
    with pytest.raises(ValueError, match="max_bytes=256"):
        volas.Series.from_arrow(chunked, max_bytes=256)


def test_series_from_arrow_single_array_exact_payload_cap_contract():
    n = 1024
    output_bytes = n * 8
    arr = pa.DictionaryArray.from_arrays(
        pa.array([0] * n, type=pa.int32()),
        pa.array([1], type=pa.int64()),
    )

    with pytest.raises(ValueError, match=f"max_bytes={output_bytes - 1}"):
        volas.Series.from_arrow(arr, max_bytes=output_bytes - 1)

    imported = volas.Series.from_arrow(arr, max_bytes=output_bytes)
    assert imported.to_list() == [1] * n

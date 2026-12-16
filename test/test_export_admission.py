"""Shape-driven text and matrix allocations are admitted before writing cells."""

import pytest

from test.test_string_materialization_admission import RSS_LIMIT_BYTES, _run_guarded


@pytest.mark.parametrize("operation", ["df.to_csv()", "df.to_string()"])
def test_bufferless_text_admits_output_against_physical_memory(operation):
    rc, stdout, stderr, peak, killed = _run_guarded(f"""
        import signal
        import pandas as pd

        # Larger than RAM, but small enough for virtual reservation to succeed.
        df = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(HOST_BYTES + 1)))
        signal.setitimer(signal.ITIMER_VIRTUAL, 0.1)
        try:
            {operation}
        except MemoryError as error:
            assert "physical memory" in str(error), str(error)
        else:
            raise AssertionError("expected host admission")
        finally:
            signal.setitimer(signal.ITIMER_VIRTUAL, 0)
    """)
    assert not killed and rc == 0, (operation, rc, stdout, stderr, peak)
    assert peak < RSS_LIMIT_BYTES


@pytest.mark.parametrize(
    ("dtype", "operation", "storage"),
    [
        ("float64", "df.to_numpy()", "matrix"),
        ("datetime64[ns]", "df.to_numpy()", "matrix"),
        ("float64", "df.to_numpy(dtype='float64')", "array"),
        ("float64", "df.to_numpy(dtype='float32')", "array"),
        ("float64", "df.to_numpy(dtype='object')", "array"),
        ("mixed", "df.to_numpy()", "matrix"),
        ("float64", "df.to_masked_array()", "mask"),
        ("float64", "df.to_numpy(na_value=0)", "matrix"),
    ],
)
def test_shared_columns_are_admitted_before_numpy_materialization(dtype, operation, storage):
    rc, stdout, stderr, peak, killed = _run_guarded(f"""
        import signal

        # Reuse one physical column. The mask needs one byte per logical cell;
        # a float32 matrix needs four, and the other matrices need eight.
        itemsize = 1 if {storage!r} == "mask" else (4 if "float32" in {operation!r} else 8)
        height = 2_000_000
        width = HOST_BYTES // (height * itemsize) + 1
        values = np.zeros(height, dtype="float64" if {dtype!r} == "mixed" else {dtype!r})
        if {storage!r} == "mask" or "na_value" in {operation!r}:
            mask = np.zeros(height, dtype=bool)
            mask[0] = True
            values = np.ma.array(values, mask=mask)
        shared = volas.DataFrame({{"x": values}})["x"]
        columns = {{f"c{{j}}": shared for j in range(width)}}
        if {dtype!r} == "mixed":
            columns["c0"] = np.zeros(height, dtype="datetime64[ns]")
        df = volas.DataFrame(columns)
        assert df.shape == (height, width)
        signal.setitimer(signal.ITIMER_VIRTUAL, 0.1)
        try:
            {operation}
        except MemoryError as error:
            assert "physical memory" in str(error) and {storage!r} in str(error), str(error)
        else:
            raise AssertionError("expected host admission")
        finally:
            signal.setitimer(signal.ITIMER_VIRTUAL, 0)
    """)
    assert not killed and rc == 0, (dtype, operation, rc, stdout, stderr, peak)
    assert peak < RSS_LIMIT_BYTES

"""Observe declared cast refusal and the exact input-plus-output budget."""

import numpy as np
import pandas as pd
import pytest
import volas

from test.host_cap import run_capped


def test_declared_ingest_error_precedes_sibling_reads(host_cap_library):
    code, stdout, stderr, peak, killed = run_capped(r"""
        import numpy as np

        class Sibling:
            dtype = np.dtype("int64")
            ndim = 1

            def __init__(self):
                self.length_reads = 0
                self.value_reads = 0

            def __len__(self):
                self.length_reads += 1
                return cap // 8 + 1

            def __getitem__(self, row):
                self.value_reads += 1
                raise AssertionError(f"read sibling value {row}")

        sibling = Sibling()
        flags = np.array([True], dtype="?")
        try:
            volas.DataFrame({"sibling": sibling, "flags": flags}, dtype="datetime64[s]")
        except TypeError as error:
            assert str(error) == "cannot read a bool column as an epoch timestamp (need int64)", str(error)
            assert error.__notes__ == ["column 'flags'"]
        else:
            raise AssertionError("a declared boolean epoch was accepted")
        assert (sibling.length_reads, sibling.value_reads) == (0, 0)

        try:
            volas.DataFrame({"sibling": sibling}, dtype="datetime64[s]")
        except MemoryError as error:
            assert "physical memory" in str(error), str(error)
        else:
            raise AssertionError("the sibling alone exceeded the cap")
        assert sibling.length_reads > 0
        assert sibling.value_reads == 0

        try:
            volas.to_datetime(flags, unit="s")
        except TypeError as error:
            assert str(error) == "cannot read a bool column as an epoch timestamp (need int32 / int64 / float32 / float64)"
        else:
            raise AssertionError("a declared boolean ingestion was accepted")
        print("declared dtype checked before sibling reads")
    """, host_cap_library, pages=1)
    assert not killed, (peak, stdout, stderr)
    assert code == 0, (stdout, stderr)
    assert "declared dtype checked before sibling reads" in stdout


@pytest.mark.parametrize("prefix", [{}, {"accepted": np.array([1], dtype="int64")}], ids=["single", "multiple"])
def test_a_declared_cast_error_names_the_column_using_python_repr(prefix):
    name = "flag's\x01\n"
    with pytest.raises(TypeError) as refused:
        volas.DataFrame({**prefix, name: np.array([True])}, dtype="datetime64[s]")
    assert str(refused.value) == "cannot read a bool column as an epoch timestamp (need int64)"
    assert refused.value.__notes__ == [f"column {name!r}"]


@pytest.mark.parametrize("source", ["dict", "pandas", "pandas-compatible"])
def test_an_unsupported_column_declaration_names_the_spelled_column(source):
    label = ("bad\x01", 3)
    name = str(label)
    data = np.array([1j])

    class CompatibleFrame:
        columns = [label]
        index = pd.RangeIndex(1)

        def __getitem__(self, key):
            assert key == label
            return pd.Series(data)

    with pytest.raises(TypeError) as refused:
        if source == "dict":
            volas.DataFrame({"accepted": [1], name: data})
        elif source == "pandas":
            volas.DataFrame.from_pandas(pd.DataFrame({"accepted": [1], label: data}))
        else:
            volas.DataFrame.from_pandas(CompatibleFrame())
    assert str(refused.value) == "complex values have no volas dtype; take .real / .imag / abs() explicitly"
    assert refused.value.__notes__ == [f"column {name!r}"]


@pytest.mark.parametrize("source", ["dict", "pandas"])
def test_an_error_reading_a_column_dtype_carries_the_column_note(source):
    column = pd.Series(pd.arrays.IntervalArray.from_tuples([(0, 1)]))
    with pytest.raises(TypeError) as refused:
        if source == "dict":
            volas.DataFrame({"interval": column})
        else:
            volas.DataFrame.from_pandas(pd.DataFrame({"interval": column}))
    assert str(refused.value) == "column values must be a 1-D numeric array, a list of numbers, or a list of strings"
    assert refused.value.__notes__ == ["column 'interval'"]


def test_a_duplicate_pandas_column_declaration_names_the_stringified_label():
    frame = pd.DataFrame([[1, 2]], columns=[1, "1"])
    with pytest.raises(ValueError) as refused:
        volas.DataFrame.from_pandas(frame)
    assert str(refused.value) == 'duplicate column name "1" after stringification'
    assert refused.value.__notes__ == ["column '1'"]


def test_numeric_ingest_admits_the_exact_column_layout(host_cap_library):
    code, stdout, stderr, peak, killed = run_capped(r"""
        import numpy as np
        import pytest

        # The source and destination each retain one int64 word per row.
        rows = cap // (2 * np.dtype("int64").itemsize)
        epochs = np.arange(rows, dtype="int64")
        ingested = volas.to_datetime(epochs, unit="s")
        assert ingested.dtype == "datetime64[ns]"
        assert ingested.dt.tz == "UTC"
        np.testing.assert_array_equal(ingested.to_numpy().view("int64"), epochs * 1_000_000_000)

        with pytest.raises(MemoryError, match="cast frame bytes"):
            volas.DataFrame({"time": epochs}, dtype="datetime64[s]")

        # The frame cast also owns one column descriptor, an ordered name,
        # and its shared schema holder while both epoch buffers are live.
        frame_overhead = 96 + 24 + len("time") + 72
        frame_rows = (cap - frame_overhead) // 16
        constructed = volas.DataFrame({"time": epochs[:frame_rows]}, dtype="datetime64[s]")["time"]
        assert constructed.dt.tz == ingested.dt.tz
        np.testing.assert_array_equal(constructed.to_numpy(), ingested.to_numpy()[:frame_rows])
        with pytest.raises(MemoryError):
            volas.DataFrame({"time": epochs[:frame_rows + 1]}, dtype="datetime64[s]")

        try:
            volas.to_datetime(np.arange(rows + 1, dtype="int64"), unit="s")
        except MemoryError as error:
            assert "frame input bytes" in str(error), str(error)
        else:
            raise AssertionError("the source and cast output exceeded the cap")
        print("exact input and output layout admitted")
    """, host_cap_library, pages=1)
    assert not killed, (peak, stdout, stderr)
    assert code == 0, (stdout, stderr)
    assert "exact input and output layout admitted" in stdout


def test_text_datetime_cast_and_ingest_agree_on_values_and_timezone():
    texts = ["2024-01-02 09:30:00", "2024-01-02T09:30:00+05:30", None]
    expected = np.array(
        ["2024-01-02T09:30:00", "2024-01-02T04:00:00", "NaT"], dtype="datetime64[ns]",
    )

    class CountedText:
        def __init__(self):
            self.reads = []

        def __len__(self):
            return len(texts)

        def __getitem__(self, row):
            value = texts[row]
            self.reads.append(row)
            return value

    ingest_input, cast_input = CountedText(), CountedText()
    built = volas.DataFrame({"time": texts})
    for result in [
        volas.to_datetime(ingest_input),
        volas.DataFrame({"time": cast_input}, dtype="datetime64[ns]")["time"],
        built.astype({"time": "datetime64[ns]"})["time"],
    ]:
        assert result.dtype == "datetime64[ns]"
        assert result.dt.tz == "UTC"
        np.testing.assert_array_equal(result.to_numpy().view("int64"), expected.view("int64"))
    assert ingest_input.reads == cast_input.reads == [0, 1, 2]

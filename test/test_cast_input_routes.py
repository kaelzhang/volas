"""Observe declared cast refusal and the exact input-plus-output budget."""

import numpy as np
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
            assert str(error) == "cannot read a bool column as an epoch timestamp (need int64 / float64)", str(error)
            assert error.__notes__ == ['column "flags"']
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


def test_numeric_ingest_admits_the_exact_column_layout(host_cap_library):
    code, stdout, stderr, peak, killed = run_capped(r"""
        import numpy as np

        # The source and destination each retain one int64 word per row.
        rows = cap // (2 * np.dtype("int64").itemsize)
        epochs = np.arange(rows, dtype="int64")
        ingested = volas.to_datetime(epochs, unit="s")
        assert ingested.dtype == "datetime64[ns]"
        assert ingested.dt.tz == "UTC"
        np.testing.assert_array_equal(ingested.to_numpy().view("int64"), epochs * 1_000_000_000)

        constructed = volas.DataFrame({"time": epochs}, dtype="datetime64[s]")["time"]
        assert constructed.dt.tz == ingested.dt.tz
        np.testing.assert_array_equal(constructed.to_numpy(), ingested.to_numpy())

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

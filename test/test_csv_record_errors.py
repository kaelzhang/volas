"""CSV decoding diagnostics and admission through the public reader."""

import os
import tracemalloc

import pytest
import volas


@pytest.mark.parametrize("source", ["file", "fifo"])
def test_epoch_text_errors_are_bounded(tmp_path, request, source):
    if source == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("requires a POSIX FIFO")
        from test.host_cap import run_capped

        library = request.getfixturevalue("host_cap_library")
        code, stdout, stderr, peak, killed = run_capped(r"""
import math
import subprocess
import tempfile

writer_code = r'''
import sys

try:
    with open(sys.argv[1], "wb") as pipe:
        pipe.write(b'ts,mixed\n"3.')
        remaining = int(sys.argv[2])
        while remaining:
            size = min(remaining, 4096)
            pipe.write(b"0" * size)
            remaining -= size
        pipe.write(b'0",-0\n4,1.25\n')
except BrokenPipeError:
    pass
'''

with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, "epoch.csv")
    os.mkfifo(path)
    for digits in (4096, 2 * cap):
        writer = subprocess.Popen([sys.executable, "-c", writer_code, path, str(digits)])
        try:
            if digits < cap:
                frame = volas.read_csv(path, index_col="ts", date_unit="ns")
                assert frame.index.view("i8").tolist() == [3, 4]
                signed_zero, fraction = frame["mixed"].to_numpy()
                assert signed_zero == 0 and math.copysign(1, signed_zero) == -1
                assert fraction == 1.25
            else:
                try:
                    volas.read_csv(path, index_col="ts", date_unit="ns")
                except MemoryError as error:
                    assert "physical memory" in str(error), str(error)
                    print("CSV EPOCH FIELD REFUSED BY HOST CAP")
                else:
                    raise AssertionError("oversized epoch field was accepted")
        finally:
            try:
                assert writer.wait(timeout=10) == 0
            except subprocess.TimeoutExpired:
                writer.kill()
                writer.wait()
                raise
""", library)
        assert not killed, (peak, stdout, stderr)
        assert code == 0, (code, stdout, stderr)
        assert "CSV EPOCH FIELD REFUSED BY HOST CAP" in stdout
        assert peak < 256 * 1024 * 1024
        return

    path = tmp_path / "epoch.csv"
    options = {"index_col": "ts", "date_unit": "ns"}
    for token, error_type, expected in [
        ("\x01🧪" * 100_000 + "SENTINEL", ValueError, r"\u{1}🧪"),
        ("9223372036854775808." + "0" * 100_000, OverflowError, "outside the datetime64[ns] range"),
    ]:
        path.write_text(f'ts,x\n"{token}",1\n', encoding="utf-8")
        tracemalloc.start()
        try:
            with pytest.raises(error_type) as error:
                volas.read_csv(path, **options)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        message = str(error.value)
        message_bytes = len(message.encode("utf-8"))
        assert message_bytes < 512
        assert expected in message
        assert "SENTINEL" not in message
        assert peak < 64 * 1024

    path.write_text(f'ts,x\n"3.{"0" * 100_000}0",1\n', encoding="utf-8")
    assert volas.read_csv(path, **options).index.view("i8").tolist() == [3]
    path.write_text(f'ts,x\n"2.5{"0" * 100_000}1",1\n', encoding="utf-8")
    with pytest.raises(volas.PrecisionLossError):
        volas.read_csv(path, **options)


@pytest.mark.parametrize("line_end", [b"\n", b"\r\n", b"\r"])
def test_csv_structure_errors_name_the_record_and_line(tmp_path, line_end):
    path = tmp_path / "structure.csv"
    bom = b"\xef\xbb\xbf"
    prefix = bom + line_end.join([b"a,b", b'"first', b'last",1', b"", b""])
    for tail, reason in [(b"only one", "found 1 fields, expected 2"), (b"\xff,2", "invalid UTF-8")]:
        path.write_bytes(prefix + tail + line_end)
        with pytest.raises(ValueError) as error:
            volas.read_csv(path)
        message = str(error.value)
        assert "bad CSV record" in message
        assert "record 3 (line 5)" in message
        assert reason in message
        assert len(message.encode("utf-8")) < 512

    path.write_bytes(bom + line_end + b"\xff,b" + line_end + b"1,2" + line_end)
    with pytest.raises(ValueError) as error:
        volas.read_csv(path)
    message = str(error.value)
    assert "bad CSV header" in message
    assert "record 1 (line 2)" in message
    assert "invalid UTF-8" in message
    assert len(message.encode("utf-8")) < 512

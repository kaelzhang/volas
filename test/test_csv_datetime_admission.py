"""Regression tests for bounded datetime errors and streaming CSV admission."""

import os

import pytest
import volas


def test_short_datetime_parse_error_keeps_its_text():
    with pytest.raises(ValueError) as error:
        volas.Timestamp("nonsense")
    assert str(error.value).endswith('could not parse datetime "nonsense"')


@pytest.mark.parametrize("prefix", ["🧪", "\0🧪"])
def test_long_datetime_parse_error_uses_a_bounded_utf8_preview(prefix):
    bad = prefix * 100_000 + "SENTINEL"
    with pytest.raises(ValueError) as error:
        volas.Timestamp(bad)
    message = str(error.value)
    assert message.startswith('could not parse datetime "')
    assert message.endswith('"...')
    assert "SENTINEL" not in message
    assert len(message.encode("utf-8")) < 512
    if "\0" in prefix:
        assert r"\0" in message


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires a POSIX FIFO and host cap")
def test_csv_fifo_refuses_a_field_before_retaining_it(host_cap_library):
    from test.host_cap import run_capped

    code, stdout, stderr, peak, killed = run_capped(r"""
import os
import subprocess
import sys
import tempfile
import volas

writer_code = r'''
import sys

def send(pipe, data):
    remaining = memoryview(data)
    while remaining:
        remaining = remaining[pipe.write(remaining):]

try:
    with open(sys.argv[1], "wb", buffering=0) as pipe:
        send(pipe, b'x\n"')
        chunk = b"a" * 4096
        remaining = 2 * int(sys.argv[2])
        while remaining:
            size = min(remaining, len(chunk))
            send(pipe, chunk[:size])
            remaining -= size
        send(pipe, b'"\n')
except BrokenPipeError:
    pass
'''

with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, "stream.csv")
    os.mkfifo(path)
    writer = subprocess.Popen([sys.executable, "-c", writer_code, path, str(cap)])
    try:
        volas.read_csv(path)
    except MemoryError as error:
        assert "physical memory" in str(error), str(error)
        print("CSV FIELD REFUSED BY HOST CAP")
    else:
        raise AssertionError("the oversized CSV field was accepted")
    finally:
        try:
            assert writer.wait(timeout=10) == 0
        except subprocess.TimeoutExpired:
            writer.kill()
            writer.wait()
            raise
""", host_cap_library)
    assert not killed, (peak, stdout, stderr)
    assert code == 0, (code, stdout, stderr)
    assert "CSV FIELD REFUSED BY HOST CAP" in stdout
    assert peak < 256 * 1024 * 1024

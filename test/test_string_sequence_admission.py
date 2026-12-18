"""Host-memory admission and single-copy materialization for Python string sequences."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

import volas
from test.test_string_materialization_admission import (
    RSS_LIMIT_BYTES,
    _host_memory_bytes,
    _sample_child_rss_or_fail,
)


def _run_child(body: str, rss_limit: int = RSS_LIMIT_BYTES) -> tuple[int, str, str, int, bool]:
    """Run ``body`` in a fresh interpreter with an RSS watchdog."""
    host = _host_memory_bytes()
    cell_len = 1_000_000
    rows = host // cell_len + 100
    script = (
        textwrap.dedent(
            f"""
            import collections, os, resource, sys, tempfile
            import numpy as np
            import volas, volas_rs

            HOST_BYTES = {host}
            CELL_LEN = {cell_len}
            ROWS = {rows}
            if os.name == "posix":
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            """
        )
        + textwrap.dedent(body)
        + textwrap.dedent(
            """
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                peak *= 1024
            print(f"PEAK_RSS={peak}")
            """
        )
    )
    proc = subprocess.Popen(
        [sys.executable, "-B", "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    killed_for_rss = False
    max_observed = 0
    deadline = time.monotonic() + 30.0
    while proc.poll() is None:
        rss = _sample_child_rss_or_fail(proc)
        if rss is None:
            break
        if rss > max_observed:
            max_observed = rss
        if rss > rss_limit:
            killed_for_rss = True
            proc.kill()
            break
        if time.monotonic() > deadline:
            proc.kill()
            break
        time.sleep(0.01)
    stdout, stderr = proc.communicate(timeout=5)
    for line in stdout.splitlines():
        if line.startswith("PEAK_RSS="):
            max_observed = max(max_observed, int(line.split("=", 1)[1]))
    return proc.returncode, stdout, stderr, max_observed, killed_for_rss


@pytest.mark.parametrize(
    ("case_name", "body"),
    [
        pytest.param(
            "aliased_str_list_dataframe",
            """
            big = "A" * CELL_LEN
            try:
                volas.DataFrame({"x": [big] * ROWS})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="aliased_str_list",
        ),
        pytest.param(
            "aliased_optional_str_list_dataframe",
            """
            big = "A" * CELL_LEN
            try:
                volas.DataFrame({"x": [None] + [big] * ROWS})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="aliased_optional_str_list",
        ),
        pytest.param(
            "aliased_na_symbol_str_list_dataframe",
            """
            big = "A" * CELL_LEN
            try:
                volas.DataFrame({"x": [volas.NA] + [big] * ROWS})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="aliased_na_symbol_str_list",
        ),
        pytest.param(
            "aliased_str_tuple_dataframe",
            """
            big = "A" * CELL_LEN
            try:
                volas.DataFrame({"x": (big,) * ROWS})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="aliased_str_tuple",
        ),
        pytest.param(
            "zero_stride_object_str_array_refused_before_tolist",
            """
            # 50M object cells would take 400 MB for tolist() alone and 5 TB expanded.
            arr = np.broadcast_to(np.array(["A" * 100_000], dtype=object), (50_000_000,))
            try:
                volas.DataFrame({"x": arr})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="zero_stride_object_str_array",
        ),
        pytest.param(
            "zero_stride_object_0d_str_array_refused",
            """
            arr = np.broadcast_to(np.array([np.array("A" * 100_000)], dtype=object), (50_000_000,))
            try:
                volas.DataFrame({"x": arr})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="zero_stride_object_0d_str_array",
        ),
        pytest.param(
            "contiguous_aliased_object_str_array_refused",
            """
            big = "A" * CELL_LEN
            arr = np.empty(ROWS, dtype=object)
            arr[:] = big
            try:
                volas.DataFrame({"x": arr})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="contiguous_aliased_object_array",
        ),
        pytest.param(
            "masked_aliased_object_str_array_refused",
            """
            big = "A" * CELL_LEN
            arr = np.empty(ROWS, dtype=object)
            arr[:] = big
            mask = np.zeros(ROWS, dtype=bool)
            mask[0] = True
            try:
                volas.DataFrame({"x": np.ma.array(arr, mask=mask)})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="masked_aliased_object_array",
        ),
        pytest.param(
            "multi_column_aliased_str_lists_refused_before_first_column",
            """
            big = "A" * CELL_LEN
            per_col = ROWS // 3
            lst = [big] * per_col
            try:
                volas.DataFrame({f"c{i}": lst for i in range(4)})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="multi_column_aliased_str_lists",
        ),
        pytest.param(
            "multi_column_zero_stride_object_str_arrays_refused_before_first_column",
            """
            big = "A" * CELL_LEN
            per_col = ROWS // 3
            arr = np.broadcast_to(np.array([big], dtype=object), (per_col,))
            try:
                volas.DataFrame({f"c{i}": arr for i in range(4)})
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="multi_column_zero_stride_object_str",
        ),
        pytest.param(
            "from_pandas_object_aliased_str_column",
            """
            import pandas as pd
            big = "A" * CELL_LEN
            arr = np.empty(ROWS, dtype=object)
            arr[:] = big
            pdf = pd.DataFrame({"x": pd.Series(arr, dtype=object)})
            try:
                volas.DataFrame.from_pandas(pdf)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="from_pandas_object_str",
        ),
        pytest.param(
            "from_pandas_nullable_string_column_dense",
            """
            import pandas as pd
            big = "A" * CELL_LEN
            arr = np.empty(ROWS, dtype=object)
            arr[:] = big
            pdf = pd.DataFrame({"x": pd.Series(pd.array(arr, dtype="string[python]"))})
            try:
                volas.DataFrame.from_pandas(pdf)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="from_pandas_nullable_string_dense",
        ),
        pytest.param(
            "from_pandas_nullable_string_column_with_na",
            """
            import pandas as pd
            big = "A" * CELL_LEN
            arr = np.empty(ROWS + 1, dtype=object)
            arr[0] = pd.NA
            arr[1:] = big
            pdf = pd.DataFrame({"x": pd.Series(pd.array(arr, dtype="string[python]"))})
            try:
                volas.DataFrame.from_pandas(pdf)
            except MemoryError as exc:
                assert "physical memory" in str(exc), str(exc)
            else:
                raise AssertionError("expected MemoryError")
            """,
            id="from_pandas_nullable_string_with_na",
        ),
        pytest.param(
            "aliased_str_list_assignment_index_isin_to_datetime",
            """
            big = "A" * CELL_LEN
            aliased = [big] * ROWS
            df = volas.DataFrame({"a": [1.0]})
            df_s = volas.DataFrame({"s": ["x"]})
            for call in (
                lambda: df.__setitem__("s", aliased),
                lambda: volas.DataFrame({"a": [1.0]}, index=aliased),
                lambda: df_s["s"].isin(aliased),
                lambda: volas.to_datetime(aliased),
            ):
                try:
                    call()
                except MemoryError as exc:
                    assert "physical memory" in str(exc), str(exc)
                else:
                    raise AssertionError("expected MemoryError")
            """,
            id="aliased_str_column_entries",
        ),
        pytest.param(
            "aliased_str_sequence_argument_entries",
            """
            big = "A" * CELL_LEN
            aliased_list = [big] * ROWS
            aliased_tuple = (big,) * ROWS
            aliased_deque = collections.deque([big] * ROWS)
            zero_arr = np.broadcast_to(np.array(["A" * 100_000], dtype=object), (50_000_000,))
            df = volas.DataFrame({"a": [1.0]})
            named = volas.DataFrame({big: [1.0]})

            class AliasedNames:
                def __len__(self):
                    return HOST_BYTES // np.dtype(np.intp).itemsize + 1

                def __getitem__(self, index):
                    assert index == 0, "selector positions must be admitted before reading the remaining labels"
                    return big

            with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
                f.write("a\\n1\\n")
                csv_path = f.name
            try:
                calls = [
                    lambda: df[aliased_list],
                    lambda: df[aliased_tuple],
                    lambda: df[zero_arr],
                    lambda: named.loc[:, AliasedNames()],
                    lambda: df.to_string(columns=aliased_list),
                    lambda: df.to_csv(columns=aliased_list),
                    lambda: df.drop(aliased_list, axis=1),
                    lambda: volas.DataFrame({"a": [1.0]}, columns=aliased_list),
                    lambda: volas.DataFrame({"a": [1.0]}, window=5, max_lookback=aliased_list),
                    lambda: volas.read_csv(csv_path, parse_dates=aliased_list),
                    lambda: volas.read_csv(csv_path, na_values=aliased_list),
                    lambda: volas_rs._directive_facts("ma:3", columns=aliased_list),
                    lambda: df.fill_into(np.zeros((1, 1)), columns=aliased_deque),
                ]
                for idx, call in enumerate(calls):
                    try:
                        call()
                    except MemoryError as exc:
                        assert "physical memory" in str(exc), (idx, str(exc))
                    else:
                        raise AssertionError(f"call {idx} did not raise MemoryError")
            finally:
                os.unlink(csv_path)
            """,
            id="aliased_str_sequence_arguments",
        ),
    ],
)
def test_oversized_aliased_string_sequences_refused_before_copying(case_name, body):
    if "pandas" in body:
        pytest.importorskip("pandas")
    rc, stdout, stderr, peak, killed = _run_child(body)
    assert not killed, f"{case_name} exceeded RSS limit ({peak} bytes): {stderr}"
    assert rc == 0, f"{case_name} failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"
    assert peak < RSS_LIMIT_BYTES, f"{case_name} peak RSS {peak} >= {RSS_LIMIT_BYTES}"


@pytest.mark.parametrize(
    ("case_name", "body"),
    [
        pytest.param(
            "dense_str_list_single_copy",
            """
            big = "A" * 1_000_000
            data = [big] * 120
            before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            df = volas.DataFrame({"s": data})
            after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                before *= 1024
                after *= 1024
            delta = after - before
            assert len(df) == 120 and len(df["s"].iloc[0]) == 1_000_000
            # Single-copy StrBuffer needs ~120 MB; two copies + doubling exceed 240 MB.
            assert delta < 170 * 1024 * 1024, f"double copy detected: RSS delta={delta / (1024 * 1024):.1f} MiB"
            """,
            id="dense_list_single_copy",
        ),
        pytest.param(
            "optional_str_list_single_copy",
            """
            big = "A" * 1_000_000
            data = [None] + [big] * 120
            before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            df = volas.DataFrame({"s": data})
            after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                before *= 1024
                after *= 1024
            delta = after - before
            assert len(df) == 121 and df["s"].iloc[0] is volas.NA and len(df["s"].iloc[1]) == 1_000_000
            assert delta < 170 * 1024 * 1024, f"double copy detected: RSS delta={delta / (1024 * 1024):.1f} MiB"
            """,
            id="optional_list_single_copy",
        ),
        pytest.param(
            "zero_stride_object_str_array_single_copy",
            """
            arr = np.broadcast_to(np.array(["A" * 1_000_000], dtype=object), (120,))
            before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            df = volas.DataFrame({"s": arr})
            after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                before *= 1024
                after *= 1024
            delta = after - before
            assert len(df) == 120 and len(df["s"].iloc[119]) == 1_000_000
            assert delta < 170 * 1024 * 1024, f"double copy detected: RSS delta={delta / (1024 * 1024):.1f} MiB"
            """,
            id="zero_stride_object_single_copy",
        ),
        pytest.param(
            "from_pandas_nullable_string_single_copy",
            """
            import pandas as pd
            big = "A" * 1_000_000
            arr = np.empty(121, dtype=object)
            arr[0] = pd.NA
            arr[1:] = big
            pdf = pd.DataFrame({"s": pd.Series(pd.array(arr, dtype="string[python]"))})
            before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            df = volas.DataFrame.from_pandas(pdf)
            after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                before *= 1024
                after *= 1024
            delta = after - before
            assert len(df) == 121 and df["s"].iloc[0] is volas.NA and len(df["s"].iloc[1]) == 1_000_000
            assert delta < 170 * 1024 * 1024, f"double copy detected: RSS delta={delta / (1024 * 1024):.1f} MiB"
            """,
            id="from_pandas_nullable_single_copy",
        ),
    ],
)
def test_string_column_intake_builds_buffer_in_a_single_copy(case_name, body):
    if "pandas" in body:
        pytest.importorskip("pandas")
    rc, stdout, stderr, peak, killed = _run_child(body, rss_limit=1024 * 1024 * 1024)
    assert not killed, f"{case_name} exceeded RSS watchdog ({peak} bytes): {stderr}"
    assert rc == 0, f"{case_name} failed (rc={rc}): stdout={stdout!r} stderr={stderr!r}"


def test_ordinary_string_sequence_and_scalar_paths_stay_exact():
    # Dense, nullable, NA-symbol, tuple, zero-stride object (str / 0-d str / non-str), and surrogate errors.
    df = volas.DataFrame(
        {
            "dense": ["alpha", "中", ""],
            "opt": [None, "beta", "gamma"],
            "na_sym": [volas.NA, "x", "y"],
            "tup": ("p", "q", "r"),
            "zstr": np.broadcast_to(np.array(["dup"], dtype=object), (3,)),
            "z0d": np.broadcast_to(np.array([np.array("u0")], dtype=object), (3,)),
            "zflt": np.broadcast_to(np.array([2.5], dtype=object), (3,)),
            "nones": [None, None, None],
            "opt_flt": [None, 1.5, 2.5],
        }
    )
    assert df["dense"].to_list() == ["alpha", "中", ""]
    assert df["opt"].to_list() == [volas.NA, "beta", "gamma"]
    assert df["na_sym"].to_list() == [volas.NA, "x", "y"]
    assert df["tup"].to_list() == ["p", "q", "r"]
    assert df["zstr"].to_list() == ["dup", "dup", "dup"]
    assert df["z0d"].to_list() == ["u0", "u0", "u0"]
    assert df["zflt"].to_list() == [2.5, 2.5, 2.5]
    assert df["nones"].dtype == "float64" and df["nones"].isna().all()
    assert df["opt_flt"].dtype == "float64"

    # Mixed and invalid UTF-8 lists preserve exact error kinds.
    with pytest.raises(TypeError):
        volas.DataFrame({"x": ["a", 1]})
    with pytest.raises(TypeError):
        volas.DataFrame({"x": [None, "a", 1]})
    with pytest.raises(UnicodeEncodeError):
        volas.DataFrame({"x": ["\ud800"]})
    with pytest.raises(UnicodeEncodeError):
        volas.DataFrame({"x": [None, "\ud800"]})

    # Scalar writes, broadcasts and typed where replacements on string columns.
    df.iat[0, 0] = "updated"
    assert df["dense"].iloc[0] == "updated"
    with pytest.raises(TypeError, match="expected a string"):
        df.iat[0, 0] = 123
    df["scalar_str"] = "same"
    assert df["scalar_str"].to_list() == ["same", "same", "same"]
    keep = volas.DataFrame({"k": [True, False, True]})["k"]
    assert df["dense"].where(keep, "alt").to_list() == ["updated", "alt", ""]
    with pytest.raises(TypeError, match="fill for a str column must be a string"):
        df["dense"].where(keep, 99)
    with pytest.raises(TypeError, match="non-string scalar"):
        _ = df["dense"] == 99

    # Column selector sequences across list, tuple, empty, small zero-stride object array, and custom sequence.
    assert df[("dense", "opt")].columns == ["dense", "opt"]
    assert df[[]].columns == []
    assert df[()].columns == []
    small_zero = np.broadcast_to(np.array(["dense"], dtype=object), (2,))
    assert "dense" not in df.drop(small_zero, axis=1).columns
    assert df[np.array(["dense", "opt"], dtype=object)].columns == ["dense", "opt"]

    class EmptySeq:
        def __len__(self):
            return 0

        def __getitem__(self, i):
            raise IndexError(i)

    assert df[EmptySeq()].columns == []

    # Nullable pandas string columns (both dense and with NA).
    pd = pytest.importorskip("pandas")
    pdf = pd.DataFrame(
        {
            "dense_s": pd.Series(pd.array(["k1", "k2"], dtype="string[python]")),
            "na_s": pd.Series(pd.array(["k1", pd.NA], dtype="string[python]")),
            "obj_s": pd.Series(["o1", "o2"], dtype=object),
        }
    )
    imported = volas.DataFrame.from_pandas(pdf)
    assert imported["dense_s"].to_list() == ["k1", "k2"]
    assert imported["na_s"].to_list() == ["k1", volas.NA]
    assert imported["obj_s"].to_list() == ["o1", "o2"]

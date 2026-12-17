"""Admission and callbacks at the public pandas input entry points."""

import textwrap

import numpy as np
import pandas as pd
import pytest

import volas
from test.host_cap import run_capped


@pytest.mark.parametrize(("dtype", "target", "width", "bitmap", "missing"), [
    ("Int32", "int32", 4, True, True),
    ("Int64", "int64", 8, True, True),
    ("Float32", "float32", 4, True, True),
    ("Float64", "float64", 8, True, True),
    ("boolean", "bool", 1, True, True),
    ("boolean", "bool", 1, True, False),
], ids=["int32", "int64", "float32", "float64", "masked-bool", "dense-bool"])
def test_masked_native_columns_fit_the_direct_copy_peak(host_cap_library, dtype, target, width, bitmap, missing):
    case = (dtype, target, width, bitmap, missing)
    body = f"dtype, target, width, bitmap, missing = {case!r}\n"
    body += textwrap.dedent("""
        import numpy as np
        import pandas as pd

        def output_bound(rows):
            return rows * width + (((rows + 63) // 64) * 8 if bitmap and missing else 0)

        def last_fitting_rows(metadata):
            payload = cap - metadata
            rows = payload * 8 // (8 * width + (bitmap and missing))
            while output_bound(rows) > payload:
                rows -= 1
            assert metadata + output_bound(rows) <= cap < metadata + output_bound(rows + 1)
            assert cap < metadata + output_bound(rows) + np.dtype(np.intp).itemsize * rows
            if bitmap and not missing:
                assert cap < metadata + output_bound(rows) + ((rows + 63) // 64) * 8
            return rows

        def make(rows):
            native = np.arange(2 * rows, dtype=np.int64).astype(target)
            values = native[1::2][::-1]
            flags = np.zeros(2 * rows, dtype=bool)[::2]
            if rows:
                values[::2] = 0
                if missing:
                    flags[1] = True
            classes = {"Int32": pd.arrays.IntegerArray, "Int64": pd.arrays.IntegerArray,
                       "Float32": pd.arrays.FloatingArray, "Float64": pd.arrays.FloatingArray,
                       "boolean": pd.arrays.BooleanArray}
            return classes[dtype](values, flags, copy=False)

        # Under A.0, every Buffer/Bitmap Arc header and DataFrame directory is
        # charged to the serving budget (a small O(1) constant <= 2048 bytes,
        # independent of row count). Verify each route fits with only payload +
        # constant header overhead (no O(rows) intermediate, no dense bitmap)
        # and refuses at the exact rows + 1 boundary.
        routes = (
            ("dict-array", lambda array: {"v": array}, volas.DataFrame),
            ("dict-series", lambda array: {"v": pd.Series(array, copy=False)}, volas.DataFrame),
            ("from-pandas", lambda array: pd.DataFrame({"v": array}, copy=False),
             volas.DataFrame.from_pandas),
        )
        raw_boundary = last_fitting_rows(0)
        for label, prepare, build in routes:
            lo, hi = last_fitting_rows(2048), raw_boundary + 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                try:
                    build(prepare(make(mid)))["v"]
                except MemoryError:
                    hi = mid
                else:
                    lo = mid
            rows = lo
            overhead = cap - output_bound(rows)
            assert 0 <= overhead <= 2048, (label, dtype, rows, overhead, cap)
            assert cap < output_bound(rows) + overhead + np.dtype(np.intp).itemsize * rows
            if bitmap and not missing:
                assert cap < output_bound(rows) + overhead + ((rows + 63) // 64) * 8
            for n, fits in [(rows, True), (0, True), (rows + 1, False), (raw_boundary + 1, False)]:
                array = make(n)
                source = prepare(array)
                try:
                    result = build(source)["v"]
                except MemoryError:
                    assert not fits, (label, dtype, n, cap, overhead)
                    continue
                assert fits, (label, dtype, n, cap, overhead)
                assert result.dtype == target
                assert len(result) == n
                sample = result.iloc[:3]
                values = sample.to_list()
                if n:
                    assert values[0] == array[0] and values[2] == array[2]
                    if not missing:
                        assert values[1] == array[1]
                assert sample.isna().to_list() == ([False, missing, False] if n else [])
    """)
    code, stdout, stderr, rss, killed = run_capped(body, host_cap_library)
    assert code == 0 and not killed, (code, stdout, stderr, rss)


def test_frame_floor_refuses_before_reading_pandas_column_values(host_cap_library):
    code, stdout, stderr, rss, killed = run_capped(textwrap.dedent("""
        import numpy as np
        import pandas as pd

        class UnreadSeries(pd.Series):
            def to_numpy(self, *args, **kwargs):
                raise AssertionError("column read before frame admission")

        rows = cap // 16 + 1
        values = np.zeros(rows, dtype=np.int64)
        assert values.nbytes <= cap < 2 * values.nbytes
        try:
            volas.DataFrame({"pandas": UnreadSeries(values), "numpy": values})
        except MemoryError as error:
            assert "frame input bytes" in str(error), str(error)
            assert "physical memory" in str(error), str(error)
        else:
            raise AssertionError("the frame's combined buffers exceeded the cap")
    """), host_cap_library, pages=1)
    assert code == 0 and not killed, (code, stdout, stderr, rss)


@pytest.mark.parametrize(("dtype", "values", "target"), [
    ("Int32", [2, None, -3], "int32"),
    ("Int64", [2**61 + 1, None, -3], "int64"),
    ("Float32", [2.5, None, -3.5], "float32"),
    ("Float64", [2.5, None, -3.5], "float64"),
    ("boolean", [True, None, False], "bool"),
])
def test_native_nullable_assignment_preserves_dtype_values_and_missing(dtype, values, target):
    frame = volas.DataFrame({"seed": [0, 0, 0]})
    frame["v"] = pd.Series(pd.array(values, dtype=dtype))
    column = frame["v"]
    assert column.dtype == target
    assert column.isna().to_list() == [False, True, False]
    result = column.to_list()
    assert result[0] == values[0] and result[2] == values[2]


def test_nullable_integer_index_is_preserved():
    index = pd.Index(pd.array([17, 11, 23], dtype="Int32"), name="row")
    frame = pd.DataFrame({"v": [1, 2, 3]}, index=index)
    for result in (volas.DataFrame({"v": frame["v"]}, index=index), volas.DataFrame.from_pandas(frame)):
        assert list(result.index) == [17, 11, 23]
        assert result["v"].to_list() == [1, 2, 3]


def test_nullable_string_index_subclass_uses_public_mask_and_values():
    calls = []
    mask = np.array([False, True, False])

    class PublicIndex(pd.Index):
        def isna(self):
            calls.append("isna")
            return mask

        def tolist(self):
            calls.append("tolist")
            return ["public first", "public middle", "public last"]

    backing = pd.array(["private first", "private middle", "private last"], dtype="string[python]")
    index = PublicIndex._simple_new(backing)
    result = volas.DataFrame({"v": index})["v"]
    assert result.dtype == "str"
    assert result.to_list() == ["public first", volas.NA, "public last"]
    assert result.isna().to_list() == [False, True, False]
    assert calls == ["isna", "tolist"]

    mask[:] = False
    calls.clear()
    result = volas.DataFrame({"v": [1, 2, 3]}, index=index)
    assert list(result.index) == ["public first", "public middle", "public last"]
    assert calls == ["isna", "tolist"]


def test_native_string_array_with_missing_backing_falls_back(monkeypatch):
    # Default pandas string Series (Arrow- or Python-backed) ingests cleanly
    default_series = pd.Series(pd.array(["a", None, "c"], dtype="string"))
    assert volas.DataFrame({"s": default_series})["s"].to_list() == ["a", volas.NA, "c"]

    array = pd.array(["private first", "private last"], dtype="string[python]")
    array_type = type(array)
    getattribute = array_type.__getattribute__
    calls = []

    def without_backing(self, name):
        if self is array and name == "_ndarray":
            raise AttributeError(name)
        return getattribute(self, name)

    def public_values():
        calls.append("tolist")
        return ["public first", "public last"]

    monkeypatch.setattr(array, "tolist", public_values)
    monkeypatch.setattr(array_type, "__getattribute__", without_backing)
    assert not hasattr(array, "_ndarray")
    df = volas.DataFrame({"v": array})
    assert df["v"].to_list() == ["public first", "public last"]
    assert calls == ["tolist"]

    calls.clear()
    df_series = volas.DataFrame({"v": pd.Series(array, copy=False)})
    assert df_series["v"].to_list() == ["public first", "public last"]
    assert calls == ["tolist"]


def test_string_series_subclass_observes_public_callbacks(monkeypatch):
    calls = []

    class PublicSeries(pd.Series):
        def isna(self):
            calls.append("isna")
            return np.array([False, True, False])

        def tolist(self):
            calls.append("tolist")
            return ["public first", "masked by callback", "public last"]

    backing = pd.array(["private first", "private middle", "private last"], dtype="string[python]")
    public = PublicSeries(backing)

    class PublicFrame(pd.DataFrame):
        def __getitem__(self, key):
            assert key == "v"
            return public

    for build in (lambda: volas.DataFrame({"v": public}),
                  lambda: volas.DataFrame.from_pandas(PublicFrame({"v": backing}))):
        calls.clear()
        result = build()["v"]
        assert result.dtype == "str"
        assert result.to_list() == ["public first", volas.NA, "public last"]
        assert result.isna().to_list() == [False, True, False]
        assert calls.count("isna") == calls.count("tolist") == 1

    def unread(*args, **kwargs):
        raise AssertionError("native Python strings should use their checked backing")

    native = pd.Series(pd.array(["native", None, "text"], dtype="string[python]"))
    pdf = pd.DataFrame({"v": native})
    monkeypatch.setattr(pd.Series, "tolist", unread)
    monkeypatch.setattr(pd.Series, "isna", unread)
    for result in (volas.DataFrame({"v": native}), volas.DataFrame.from_pandas(pdf)):
        assert result["v"].to_list() == ["native", volas.NA, "text"]


def test_invalid_index_wins_before_declared_column_or_values():
    calls = []
    float_index = pd.Index([1.5, 2.5])

    class ObservedIndex(pd.Index):
        @property
        def dtype(self):
            calls.append("index dtype")
            return float_index.dtype

        def __len__(self):
            raise AssertionError("index extent read before declaration refusal")

        def tolist(self):
            raise AssertionError("index values read before declaration refusal")

    index = object.__new__(ObservedIndex)

    class ObservedFrame(pd.DataFrame):
        @property
        def index(self):
            return index

        @property
        def dtypes(self):
            calls.append("column dtypes")
            return super().dtypes

        def __getitem__(self, key):
            raise AssertionError(f"column {key!r} fetched before index declaration refusal")

    complex_values = np.array([1 + 2j, 3 + 4j])
    frame = ObservedFrame({"v": complex_values}, index=float_index)
    calls.clear()
    with pytest.raises(TypeError) as dict_error:
        volas.DataFrame({"v": complex_values}, index=index)
    assert calls == ["index dtype"]
    calls.clear()
    with pytest.raises(TypeError) as pandas_error:
        volas.DataFrame.from_pandas(frame)
    assert (type(pandas_error.value), str(pandas_error.value)) == (type(dict_error.value), str(dict_error.value))
    assert "as an index" in str(pandas_error.value)
    assert calls == ["index dtype"]

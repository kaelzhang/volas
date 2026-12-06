"""Text renderers preserve selected values and unambiguous datetime labels."""

import numpy as np
import pandas as pd
import pytest

from volas import DataFrame, Timestamp, to_datetime


@pytest.mark.parametrize("rows", [[], [1]])
@pytest.mark.parametrize("columns", [[], ["a"]])
def test_text_footer_counts_selected_columns(rows, columns):
    df = DataFrame({"a": rows, "b": rows})
    assert df.to_string(columns=columns, show_dimensions=True).endswith(
        f"[{len(rows)} rows x {len(columns)} columns]"
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_truncated_text_infers_decimals_from_displayed_rows(dtype):
    df = DataFrame({"x": np.array([1.5, 1.123456, 1.5], dtype=dtype)})
    for text in (df.to_string(max_rows=2), df["x"].to_string(max_rows=2)):
        cells = [line.split()[-1] for line in text.splitlines() if line.split() and line.split()[0] in {"0", "2"}]
        assert cells == ["1.5", "1.5"]


@pytest.mark.parametrize("hidden", [0, 59])
def test_html_string_cells_keep_leading_whitespace_and_escape(hidden):
    # With 61 rows the last string is rendered after the ellipsis.
    df = DataFrame({"s": ["  <hi> ", *([""] * hidden), "\t&"]})
    html = df._repr_html_()
    assert "<td>  &lt;hi&gt; </td>" in html
    assert "<td>\t&amp;</td>" in html


@pytest.mark.parametrize("entry", ["frame", "series", "csv"])
def test_printf_precision_rejects_a_sign(entry):
    df = DataFrame({"x": [1.234]})
    format_value = {
        "frame": df.to_string,
        "series": df["x"].to_string,
        "csv": df.to_csv,
    }[entry]
    with pytest.raises(ValueError, match="float_format"):
        format_value(float_format="%.+2f")


def test_dst_fold_labels_include_offsets_and_round_trip():
    labels = pd.to_datetime(["2026-11-01 05:30", "2026-11-01 06:30"], utc=True)
    df = DataFrame({"x": [7, 8]}, index=labels.tz_convert("America/New_York"))
    texts = ["2026-11-01 01:30:00-04:00", "2026-11-01 01:30:00-05:00"]
    for display in (repr(df), repr(df["x"]), df.to_string(), df._repr_html_()):
        assert all(text in display for text in texts)
    for i, text in enumerate(texts):
        stamp = df.iloc[i].name
        assert str(stamp) == text
        assert eval(repr(stamp), {"Timestamp": Timestamp}) == stamp
        assert df.loc[text]["x"] == 7 + i


def test_timestamp_millisecond_text_has_pandas_scalar_precision():
    stamp = Timestamp("2024-01-01 00:00:00.5")
    assert str(stamp) == "2024-01-01 00:00:00.500000"
    assert repr(stamp) == "Timestamp('2024-01-01 00:00:00.500000')"


def test_datetime_column_text_uses_one_fractional_precision():
    df = DataFrame({"t": to_datetime(["2024-01-01 00:00:00.5", "2024-01-01 00:00:01"])})
    for text in (repr(df), repr(df["t"]), df._repr_html_(), df.to_csv(index=False)):
        assert "2024-01-01 00:00:00.500" in text
        assert "2024-01-01 00:00:01.000" in text

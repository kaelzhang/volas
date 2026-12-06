"""An index selected from CSV keeps the origin of its header name."""

import pandas as pd
import pytest

from volas import DataFrame, read_csv


@pytest.mark.parametrize("writer", [DataFrame, pd.DataFrame])
@pytest.mark.parametrize("index_col", [0, "Unnamed: 0"])
def test_csv_blank_index_header_round_trips(tmp_path, writer, index_col):
    path = tmp_path / "index.csv"
    path.write_text(writer({"x": [7]}).to_csv(), encoding="utf-8")

    result = read_csv(path, index_col=index_col)

    assert result.to_pandas().index.name is None
    assert result.reset_index().columns == ["index", "x"]
    assert result.to_csv() == ",x\n0,7\n"


@pytest.mark.parametrize(
    ("header", "index_col", "name"),
    [("Unnamed: 0,x", 0, "Unnamed: 0"), (",Unnamed: 0", 0, None), ("0,7", 0, "0")],
)
def test_csv_index_name_tracks_header_origin(tmp_path, header, index_col, name):
    path = tmp_path / "index.csv"
    headerless = header == "0,7"
    path.write_text(header + "\n" + ("" if headerless else "0,7\n"), encoding="utf-8")
    result = read_csv(path, index_col=index_col, header=not headerless)

    assert result.to_pandas().index.name == name

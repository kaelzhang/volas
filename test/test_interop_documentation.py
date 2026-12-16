"""Keep the Chinese interop reference's inline API terms readable."""
from pathlib import Path
import re


GUIDE = Path(__file__).resolve().parents[1] / 'docs' / 'zh-CN' / 'interop.md'


def test_chinese_interop_inline_code_terms_are_separated():
    text = GUIDE.read_text()
    assert not re.search(r'(?<!`)`[^`\n]+``[^`\n]+`(?!`)', text)


def test_chinese_interop_has_one_final_newline():
    text = GUIDE.read_text()
    assert text.endswith('\n') and not text.endswith('\n\n')


def test_arrow_examples_distinguish_default_borrow_and_owned_snapshot():
    root = GUIDE.parents[2]
    for path in (GUIDE, root / 'docs' / 'interop.md', root / 'README.md'):
        text = path.read_text()
        assert "Series.from_arrow(pa_array, name='close', copy=True)" in text, path
        assert not re.search(r"Series\.from_arrow\(pa_array, name='close'\)[^\n]*(?:owned|快照)", text), path


def test_pandas_default_backend_examples_distinguish_int_and_bool_na():
    import numpy as np
    import pandas as pd
    from volas import DataFrame

    frame = DataFrame({'i': [1, None], 'b': [True, None]})
    result = frame.to_pandas()
    assert result['i'].dtype == pd.Int64Dtype()
    assert result['i'].iloc[0] == 1 and result['i'].iloc[1] is pd.NA
    assert result['b'].dtype == pd.BooleanDtype()
    assert result['b'].iloc[0] and result['b'].iloc[1] is pd.NA
    numpy_result = frame.to_pandas(dtype_backend='numpy')
    assert numpy_result['i'].dtype == np.dtype('float64')
    assert numpy_result['i'].iloc[0] == 1 and np.isnan(numpy_result['i'].iloc[1])
    assert numpy_result['b'].dtype == pd.BooleanDtype()
    assert numpy_result['b'].iloc[0] and numpy_result['b'].iloc[1] is pd.NA
    for path in (GUIDE, GUIDE.parents[2] / 'docs' / 'interop.md'):
        lines = path.read_text().splitlines()
        default, = [line for line in lines if line.startswith('pdf = df.to_pandas()') and '#' in line]
        explicit, = [line for line in lines if line.startswith("pdf_numpy = df.to_pandas(dtype_backend='numpy')")]
        assert all(word in default for word in ('Int64', 'boolean', 'pd.NA')), path
        assert all(word in explicit for word in ('int', 'float64', 'NaN')), path


def test_string_default_and_explicit_object_missing_documentation():
    import numpy as np
    from volas import DataFrame, NA

    frame = DataFrame({'text': ['a', None], 'integer': [1, None]})
    series = frame['text']
    assert series.to_numpy().dtype == np.dtype('O')
    assert series.to_numpy()[1] is NA
    assert series.to_numpy(dtype='object')[1] is NA
    assert frame['integer'].to_numpy(dtype='object')[1] is NA
    assert frame.to_numpy(dtype='object')[1, 0] is NA
    assert frame.exec('text')[1] is NA
    assert frame.exec('text', dtype='object')[1] is NA
    for path in (GUIDE, GUIDE.parents[2] / 'docs' / 'interop.md'):
        text = path.read_text()
        for assertion in ("assert text.to_numpy()[1] is NA",
                          "assert text.to_numpy(dtype='object')[1] is NA",
                          "assert integer.to_numpy(dtype='object')[1] is NA"):
            assert assertion in text, path
        block, = [block for block in re.findall(r'```py\n(.*?)```', text, re.S)
                  if "assert text.to_numpy()[1] is NA" in block]
        exec(compile(block, str(path), 'exec'), {})
    series_api = (GUIDE.parents[2] / 'docs' / 'series-api.md').read_text()
    assert 'A bare string export preserves `volas.NA` in its object array.' in series_api
    assert "assert s.to_numpy(dtype='object')[1] is NA" in series_api


def test_explicit_dtype_documentation_preserves_native_valid_values():
    from volas import DataFrame
    import numpy as np

    n = 2**53 + 1
    frame = DataFrame({'x': [n, None]})
    assert frame.to_numpy(dtype='datetime64[ns]').view('i8')[0, 0] == n
    assert frame['x'].to_numpy(dtype='U', na_value='').tolist() == [str(n), '']
    assert frame.exec('x', dtype='timedelta64[ns]').view('i8')[0] == n
    assert np.isnat(frame.to_numpy(dtype='datetime64[ns]')[1, 0])
    english = (GUIDE.parents[2] / 'docs' / 'interop.md').read_text()
    chinese = GUIDE.read_text()
    assert 'explicit non-object Series / `exec` casts start from that' not in english
    assert '显式非 object 转换从各列的上述 NA 模型数组出发' not in chinese

"""Pandas text export follows the running pandas constructor's dtype."""

import sys

import numpy as np
import pandas as pd
import pytest

from volas import DataFrame


@pytest.mark.parametrize('nullable', [False, True], ids=['inferred', 'nullable'])
@pytest.mark.parametrize('infer_string', [False, True])
@pytest.mark.parametrize('labels', [None, ['first', 'second', 'third']], ids=['range-index', 'text-index'])
def test_inferred_text_uses_pandas_actual_dtype(infer_string, labels, nullable):
    cells = ['x', None, 'é']
    frame = DataFrame({'text': cells}, index=labels)
    with pd.option_context('future.infer_string', infer_string):
        dtype = 'string' if nullable else pd.Series(['x']).dtype
        index = pd.RangeIndex(len(cells)) if labels is None else pd.Index(labels)
        expected = pd.Series(cells, dtype=dtype, index=index, name='text')
        backend = 'numpy_nullable' if nullable else 'numpy'
        series = frame['text'].to_pandas(dtype_backend=backend)
        table = frame.to_pandas(dtype_backend=backend)

        for result in (series, table['text']):
            pd.testing.assert_series_equal(result, expected)
            pd.testing.assert_index_equal(result.index, index, exact=True)
            missing = result.iloc[1]
            marker = expected.iloc[1]
            if marker is None or marker is pd.NA:
                assert missing is marker
            else:
                assert isinstance(missing, float) and np.isnan(missing)


@pytest.mark.parametrize('storage', ['python', 'pyarrow'])
def test_nullable_text_keeps_explicit_string_dtype_when_all_missing(storage):
    text = DataFrame({'text': ['x', None, None]})['text'].iloc[1:]
    with pd.option_context('future.infer_string', True, 'mode.string_storage', storage):
        index = pd.RangeIndex(1, 3)
        expected = pd.Series([None, None], dtype='string', index=index, name='text')
        pd.testing.assert_series_equal(text.to_pandas(dtype_backend='numpy_nullable'), expected)
        expected_object = pd.Series([None, None], dtype=object, index=index, name='text')
        pd.testing.assert_series_equal(text.to_pandas(), expected)
        pd.testing.assert_series_equal(text.to_pandas(dtype_backend='numpy'), expected_object)


def test_pandas_exports_when_direct_stringdtype_rejects_na_value(monkeypatch):
    original = pd.StringDtype.__init__

    def legacy_init(self, *args, **kwargs):
        # The public pandas constructors still use the installed implementation.
        # Enforce the older signature on direct calls from the exporter.
        caller = sys._getframe(1).f_globals.get('__name__', '')
        if 'na_value' in kwargs and not caller.startswith('pandas.'):
            raise TypeError("StringDtype() got an unexpected keyword argument 'na_value'")
        return original(self, *args, **kwargs)

    frame = DataFrame({'text': ['x', None], 'integer': [1, 2]}, index=['a', 'b'])
    with pd.option_context('future.infer_string', True):
        expected = pd.DataFrame({'text': ['x', None], 'integer': [1, 2]}, index=['a', 'b'])
        monkeypatch.setattr(pd.StringDtype, '__init__', legacy_init)
        with pytest.raises(TypeError, match='unexpected keyword argument'):
            pd.StringDtype(na_value=np.nan)
        pd.testing.assert_series_equal(frame['integer'].to_pandas(dtype_backend='numpy'), expected['integer'])
        pd.testing.assert_frame_equal(frame.to_pandas(dtype_backend='numpy'), expected)
        nullable = expected.astype({'text': 'string', 'integer': 'Int64'})
        pd.testing.assert_series_equal(frame['integer'].to_pandas(), nullable['integer'])
        pd.testing.assert_frame_equal(frame.to_pandas(), nullable)

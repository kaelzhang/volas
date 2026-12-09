import numpy as np

from test.exact import assert_exact
from test.harness.inventory import _fixture, executable_lines


def test_mavp_hints_and_operands_belong_to_the_inventory():
    line = next(line for line in executable_lines() if line.head == "mavp")
    assert line.series_suffix == "@close,periods"
    assert line.form == "mavp:2,9"

    from test.harness.inventory import COMMAND_FIXTURES, fixture_form, sample_value
    from test.test_infinity_missing import DIRECTIVES, _data
    from test.test_magnitude_robustness import MAGNITUDE_FORMS, _extreme_bars, _scaled
    from test.test_missing_rows import MATYPE, _mutated, _production_lines
    from volas import DataFrame

    production = next(line for line in _production_lines() if line.head == "mavp")
    assert production.form + production.series_suffix == line.form + line.series_suffix
    assert tuple(COMMAND_FIXTURES["mavp"].arguments.items()) == (
        ("min_period", 2), ("max_period", 9), ("matype", 0),
    )
    for entry in (line, production):
        assert tuple(sample_value(arg, 5) for arg in entry.args) == ("2", "9", "0")

    def compare(frame, generated, original, *, require_finite=True):
        actual = frame.exec(generated, dtype="float64")
        expected = frame.exec(original, dtype="float64")
        if require_finite:
            assert np.isfinite(expected).any(), original
        assert_exact(actual, expected, original)

    fixture = _fixture()
    compare(fixture, fixture_form("mavp", min_period=4, max_period=6, matype=2),
            "mavp:4,6,2@close,periods")

    infinite = _data(7)
    infinity_frame = DataFrame(infinite)
    finite_frame = DataFrame({name: np.ma.masked_invalid(values) for name, values in infinite.items()})
    scaled_frames = [DataFrame(_scaled(10, axis)) for axis in ("price", "volume")]
    for matype in range(9):
        original = f"mavp:2,9,{matype}@close,periods"
        assert original in DIRECTIVES
        generated = fixture_form("mavp", matype=matype)
        compare(infinity_frame, generated, original, require_finite=False)
        compare(finite_frame, generated, original)
        for scaled in scaled_frames:
            compare(scaled, generated, original)

    missing_rows = DataFrame(_mutated("lead_and_interior"))
    for matype in (1, 3, 4, 6, 7, 8):
        original = f"mavp:2,8,{matype}@close,periods"
        assert MATYPE[original] == ("close", "periods")
        compare(missing_rows, fixture_form("mavp", max_period=8, matype=matype), original)

    original = "mavp:2,9@close,periods"
    assert original in MAGNITUDE_FORMS
    for regime in ("weighted", "positive", "opposite"):
        normal, _ = _extreme_bars(regime)
        compare(DataFrame(normal), fixture_form("mavp"), original)

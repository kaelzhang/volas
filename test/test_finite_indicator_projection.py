"""Regression tests for the final projection of finite indicators."""

from pathlib import Path
from fractions import Fraction
import math
import sys

from volas import DataFrame


def test_finite_compositions_preserve_subnormal_contributions():
    q = math.ulp(0.0)

    def check(columns, directive, expected):
        expected = float(expected)
        frame = DataFrame(columns)
        assert frame.exec(directive).tolist()[-1] == expected, directive
        assert frame[directive].to_list()[-1] == expected, directive
        split = len(next(iter(columns.values()))) - 1
        live = DataFrame({name: values[:split] for name, values in columns.items()})
        _ = live[directive]
        live.append(DataFrame({name: values[split:] for name, values in columns.items()}, index=[split]))
        live.fulfill()
        assert live[directive].to_list()[-1] == expected, directive

    def mean(values):
        return sum(values) / len(values)

    def wma(values):
        return sum(i * value for i, value in enumerate(values, 1)) / sum(range(1, len(values) + 1))

    normal = math.nextafter(sys.float_info.min, 1.0)
    for scale in (q, 2 * q, normal):
        cols = {"high": [scale] * 2, "low": [0.0] * 2, "close": [0.0] * 2}
        high = Fraction(scale)
        pivot = high / 3
        cdp = high / 4
        for directive, expected in [
            ("pivot_points.r1", 2 * pivot), ("pivot_points.s1", 2 * pivot - high),
            ("pivot_points.r3", high + 2 * pivot), ("pivot_points.s3", 2 * (pivot - high)),
            ("cdp.nh", 2 * cdp), ("cdp.nl", 2 * cdp - high),
            ("mike.weakr:2", 2 * pivot), ("mike.weaks:2", 2 * pivot - high),
        ]:
            check(cols, directive, expected)

        other = [scale if i % 3 == 0 else 0.0 for i in range(30)]
        mid = [(3 * Fraction(scale) + 3 * Fraction(value)) / 6 for value in other]
        dkx = [wma(mid[i - 20:i]) for i in range(20, 31)]
        cols = {"open": other, "high": other, "low": other, "close": [scale] * 30}
        check(cols, "dkx", dkx[-1])
        check(cols, "dkx.ma:5", mean(dkx[-5:]))

        bbi = [x * scale for x in [1] * 12 + [0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1]]
        check({"close": bbi}, "bbi:3,6,12,24", mean([mean(list(map(Fraction, bbi[-p:]))) for p in (3, 6, 12, 24)]))
        trima = [x * scale for x in (1, 0, 0, 1, 2)]
        check({"close": trima}, "trima:5", sum(Fraction(x) * w for x, w in zip(trima, (1, 2, 3, 2, 1))) / 9)

        close = [x * scale for x in (0, 0, 0, 0, 1, 1, 2, 1)]
        exact = list(map(Fraction, close))
        line = [mean(exact[i - 3:i]) - mean(exact[i - 7:i]) for i in (7, 8)]
        signal = mean(line)
        for directive, expected in [
            ("dma:3,7", line[-1]), ("apo:3,7,0", line[-1]), ("dma.ama:3,7,2", signal),
            ("macdext:3,0,7,0", line[-1]), ("macdext.signal:3,0,7,0,2,0", signal),
            ("macdext.histogram:3,0,7,0,2,0", line[-1] - signal),
        ]:
            check({"close": close}, directive, expected)

        close = [scale * (i % 2) if i % 3 else 0.0 for i in range(9)] + [scale]
        exact = list(map(Fraction, close))
        hull = [2 * wma(exact[i - 2:i]) - wma(exact[i - 4:i]) for i in (9, 10)]
        check({"close": close}, "hma:4", wma(hull))
        check({"close": close}, "dpo:4", exact[-4] - mean(exact[-4:]))

    largest = sys.float_info.max
    check({"high": [largest] * 2, "low": [3 * q] * 2, "close": [-largest] * 2},
          "pivot_points.r1", -Fraction(q))


def test_rank_tie_change_is_documented():
    for close, expected in [([2.0] * 5, 1.0), ([1.0, 2.0, 4.0, 5.0, 3.0], 0.6)]:
        result = DataFrame({"close": close}).exec("rank:5").tolist()
        assert result[-1] == expected

    guide = (Path(__file__).resolve().parents[1] / "docs" / "migration-3-to-4.md").read_text()
    assert (
        "`rank:<period>` used average rank for ties in 3.0.4. It now uses the highest tied rank. "
        "A flat five-point window returns 1.0 instead of 0.6, which changes threshold signals such as "
        "`rank:20 > 0.95`."
    ) in " ".join(guide.replace("|", " ").split())

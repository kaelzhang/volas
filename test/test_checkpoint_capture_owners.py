from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
RESUME = ROOT / "crates/volas-directive/src/exec_resume"


def test_checkpoint_capture_prices_the_allocations_at_their_owners():
    planner = (RESUME / "plan.rs").read_text()
    anchors = (RESUME / "anchor_plan.rs").read_text()
    states = (RESUME / "states.rs").read_text()
    pair = (RESUME / "batch/average_pair.rs").read_text()
    batch = (RESUME / "batch.rs").read_text()
    planning = planner + anchors

    violations = []
    for owner, source in [
        ("adx_fallback_layout", planning),
        ("t3_capture_layout", pair),
        ("stochrsi_capture_layout", batch),
        ("stoch_momentum_capture_layout", planning),
    ]:
        if f"{owner}(" not in source:
            violations.append(f"capture planning must call {owner}")
    for pattern, reason in [
        (r"args\[2\]\.as_usize\(\)\s*==\s*8", "literal T3 type check"),
        (r"ScaledState\s*::|size_of::<\(usize, std::ops::Range", "inline kernel layout"),
        (r"\b(?:compact_ma_capture|kernel_row_bytes)\b|\b[45]\s*\*\s*values\b", "inline buffer pricing"),
    ]:
        if re.search(pattern, planning):
            violations.append(reason)

    cache_plan = states.split("fn cache_plan", 1)[1].split("fn scheduled_marks", 1)[0]
    if re.search(r"\.range\s*\(", cache_plan):
        violations.append("scheduled cache builds the general anchor estimate eagerly")
    if not re.search(r"\.unwrap_or_else\(\|\|[^;]*for_(?:grid|periodic)\(", planner + anchors + cache_plan):
        violations.append("scheduled cache must defer the general anchor estimate")
    if re.search(r'(?:cmd|bc)\.name\s*==\s*"adx"', states):
        violations.append("prefix borrowing is selected by the ADX name")

    assert not violations, "\n".join(violations)

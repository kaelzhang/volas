from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
RESUME = ROOT / "crates/volas-directive/src/exec_resume"


def test_checkpoint_capture_prices_the_allocations_at_their_owners():
    planner = (RESUME / "plan.rs").read_text()
    anchors = (RESUME / "anchor_plan.rs").read_text()
    states = (RESUME / "states.rs").read_text()
    recurrence = (RESUME / "recurrence.rs").read_text()
    planning = planner + anchors
    arms = re.split(r"^ {8}(?=\()", recurrence, flags=re.MULTILINE)

    violations = []
    # Every formerly specialized capture now resolves through the typed
    # kernel, whose sizing owns the mathematical state and scratch storage.
    for directive, codec in [
        ("adx", "DirectionalLine::Adx"),
        ("t3", "IndicatorKernel::Tillson"),
        ("stochrsi", "IndicatorKernel::Stochastic"),
        ("stoch_momentum", "IndicatorKernel::StochasticMomentum"),
    ]:
        if not any(f'"{directive}"' in arm and re.search(rf"\b{re.escape(codec)}\b", arm) for arm in arms):
            violations.append(f"capture planning must resolve the typed owner for {directive}")
    for owner, source in [
        ("typed_codec", planner),
        ("typed_codec", anchors),
        ("state_words_for_prefix", anchors),
        ("state_words_for_prefix", planner),
        ("peak_state_bytes_for_prefix", planner),
        ("uniform_capture_bytes", planner),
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
    if "cache_range(" not in cache_plan or not re.search(
        r"if count == 0 \{\s*return Self::default\(\);", anchors,
    ):
        violations.append("scheduled cache must price the requested marks and bypass empty capture")
    if re.search(r'(?:cmd|bc)\.name\s*==\s*"adx"', states):
        violations.append("prefix borrowing is selected by the ADX name")

    assert not violations, "\n".join(violations)

#!/usr/bin/env python3
"""Generate and run the raw Rust admission matrix from public rustdoc JSON.

Produce the input with cargo +nightly rustdoc -p volas-compute --lib --
-Z unstable-options --output-format json --document-hidden-items.
The generated crate runs offline with an allocation guard and one test thread.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import build_config as processes  # noqa: E402


def type_name(spec):
    if spec is None:
        return "()"
    kind, value = next(iter(spec.items()))
    if kind == "borrowed_ref":
        return ("&mut " if value["is_mutable"] else "&") + type_name(value["type"])
    if kind == "array":
        return f"[{type_name(value['type'])}; {value['len']}]"
    if kind == "slice":
        return f"[{type_name(value)}]"
    if kind == "tuple":
        return "(" + ", ".join(map(type_name, value)) + ")"
    if kind == "resolved_path":
        base = value["path"].split("::")[-1]
        args = (value["args"] or {}).get("angle_bracketed", {}).get("args", [])
        types = [type_name(arg["type"]) for arg in args if "lifetime" not in arg]
        return base + ("<" + ", ".join(types) + ">" if types else "")
    if kind == "impl_trait":
        return "impl " + value[0]["trait_bound"]["trait"]["path"].split("::")[-1]
    return value


def raw_functions(document):
    items = document["index"]
    paths = {
        item_id: summary
        for item_id, summary in document["paths"].items()
        if summary["path"][:2] == ["volas_compute", "raw"]
    }
    methods = {}
    for item_id, summary in paths.items():
        kind = summary["kind"]
        if kind not in ("enum", "struct"):
            continue
        path = summary["path"]
        for impl_id in items[item_id]["inner"][kind]["impls"]:
            implementation = items[str(impl_id)]["inner"]["impl"]
            if implementation["trait"]:
                continue
            for method_id in implementation["items"]:
                method = items[str(method_id)]
                if method["visibility"] == "public" and "function" in method["inner"]:
                    methods[str(method_id)] = ("::".join([path[2], path[-1], method["name"]]), method)
    yield from methods.values()
    for item_id, summary in paths.items():
        if summary["kind"] == "function" and item_id not in methods:
            path = summary["path"]
            yield "::".join([path[2], path[-1]]), items[item_id]


ENUM_FIXTURES = {
    "BollLine": "Upper",
    "CdpLine": "Cdp",
    "IchimokuLine": "Tenkan",
    "KdjLine": "J",
    "LinregLine": "Value",
    "MikeLine": "WeakR",
    "PivotLine": "Pp",
    "Style": "Bullish",
}
NUMERIC_PERIOD_EXCEPTIONS = {"origin", "_origin", "row", "from", "i", "ddof", "matype"}

SMOOTHING_CODEC = "indicators::SmoothingCodec::ema(3)"
VOLATILITY_CODEC = "indicators::VolatilityCodec::atr(3)"
# Entries that only run a recursive stage reach their writes under EMA.
RECURSIVE_ONLY = {
    "indicators::MaStage::admits_own",
    "indicators::MaStage::admits_recursive_scale",
    "indicators::MaStage::advance_periods",
    "indicators::MaStage::scale_chained_state",
    "indicators::MaStage::step_over",
    "indicators::MaStage::step_recursive_line",
}
# Total functions without a rejection channel: every extent has a defined
# answer, so the matrix judges only panics, allocation and caller-owned objects.
TOTAL = {
    "indicators::is_recursive_generic_ma",
    "indicators::MaStage::recursive_within_magnitude",
    "indicators::RecursivePpo::needs_wide",  # a predicate over any three lengths
    "indicators::VolatilityCodec::same_binding",
    "smoothing::SmoothingCodec::same_binding",
}
QUERIES_AND_ACTIONS = {
    "indicators::MaStage::initial_width",
    "indicators::MaStage::t3_capture_layout",
    "indicators::adx_fallback_layout",
    "indicators::stoch_momentum_capture_layout",
    "indicators::stochrsi_capture_layout",
    "indicators::wilder_seed_bar",
}
ADMISSION_PREDICATES = {
    "indicators::MaSnapshots::has",
    "indicators::SmoothingState::write_snapshot",
    "smoothing::SmoothingState::write_snapshot",
}
NAN_REJECTS = {"indicators::Momentum::at", "indicators::stoch_fastk_at", "indicators::tr_at"}


def state_capture(name, slots, *parameters):
    args = [*(f"input.prefix({slot})" for slot in slots), *parameters]
    capture = f"indicators::{name}({', '.join(args)})"
    if name in {"cci_state", "cmf_state", "coppock_state", "sum_state", "vr_state"}:
        capture += ".unwrap()"
    return capture


# Each predicate uses the producer for its ordinary stage, periods and options.
# Price inputs are ordered as (open, high, low, close, volume) where applicable.
STATE_PREDICATE_CAPTURES = {
    "accbands_band": ("accbands_band_state", (2, 0), "input.period(0)", "false", "0"),
    "ad": ("ad_final_state", (2, 0, 1, 3)),
    "adosc": ("adosc_final_state", (2, 0, 1, 3), "3", "5"),
    "adxr": ("adxr_final_state", (2, 0, 1), "input.period(0)"),
    "asi": ("asi_final_state", (1, 2, 0, 1), "0.5"),
    "atr": ("atr_final_state", (2, 0, 1), "3"),
    "bbi": ("bbi_state", (0,), "input.period(0)", "input.period(1)", "input.period(2)", "input.period(3)", "0"),
    "beta": ("beta_state", (0, 1), "input.period(0)", "0"),
    "boll_band": ("boll_band_state", (0,), "input.period(0)", "0"),
    "cci": ("cci_state", (2, 0, 1), "input.period(0)", "0"),
    "cmf": ("cmf_state", (2, 0, 1, 3), "input.period(0)", "0"),
    "cog": ("cog_state", (0,), "input.period(0)", "0"),
    "coppock": ("coppock_state", (0,), "input.period(0)", "4", "2", "0"),
    "correl": ("correl_state", (0, 1), "input.period(0)", "0"),
    "crsi": ("crsi_final_state", (0,), "3", "3", "3"),
    "dema": ("dema_final_state", (0,), "3"),
    "di": ("plus_di_final_state", (2, 0, 1), "3"),
    "dkx": ("dkx_state", (0, 1, 2, 3), "Some(input.period(0))", "0"),
    "dm": ("plus_dm_final_state", (2, 0), "3"),
    "dpo": ("dpo_state", (0,), "input.period(0)", "0"),
    "dx": ("dx_final_state", (2, 0, 1), "3"),
    "efi": ("efi_final_state", (0, 1), "3"),
    "ema": ("ema_final_state", (0,), "3"),
    "emv": ("emv_state", (2, 0, 3), "input.period(0)", "0"),
    "hma": ("hma_state", (0,), "input.period(0)", "0"),
    "ht_core": ("ht_core_state", (0,)),
    "ht_dcphase": ("ht_dcphase_state", (0,)),
    "ht_trendline": ("ht_trendline_state", (0,)),
    "ht_trendmode": ("ht_trendmode_state", (0,)),
    "hv": ("hv_state", (0,), "input.period(0)", "0"),
    "imi": ("imi_state", (0, 1), "input.period(0)", "0"),
    "index": ("maxindex_final_state", (0,), "3", "0"),
    "kama": ("kama_final_state", (0,), "3", "0"),
    "kcw": ("kcw_final_state", (1, 2, 0), "3", "3"),
    "kdj": ("kdj_final_state", (2, 0, 1), "3", "3", "3", "0.5", "input.switch"),
    "keltner_band": ("keltner_band_final_state", (1, 2, 0), "3", "3"),
    "kst": ("kst_state", (0,), "0"),
    "linreg": ("linreg_state", (0,), "input.period(0)", "0"),
    "ma": ("ma_state", (0,), "input.period(0)", "input.matype", "0"),
    "macd": ("macd_final_state", (0,), "3", "5"),
    "macd_signal": ("macd_signal_final_state", (0,), "3", "5", "3"),
    "mama": ("mama_state", (0,), "0.5", "0.5"),
    "mass_index": ("mass_index_final_state", (2, 0), "input.period(0)", "0"),
    "mfi": ("mfi_state", (2, 0, 1, 3), "input.period(0)", "0"),
    "natr": ("natr_final_state", (2, 0, 1), "3"),
    "obv": ("obv_final_state", (0, 1)),
    "pvt": ("pvt_final_state", (0, 1)),
    "relative_vigor": ("relative_vigor_state", (1, 2, 0, 1), "input.period(0)", "input.switch", "0"),
    "rsi": ("rsi_final_state", (0,), "3"),
    "sar": ("sar_final_state", (2, 0), "0.5", "0.5"),
    "sarext": ("sarext_final_state", (2, 0), "0.0", "0.0", "0.5", "0.5", "0.5", "0.5", "0.5", "0.5"),
    "smma": ("smma_final_state", (0,), "3"),
    "stoch": ("stoch_state", (2, 0, 1), "3", "&[(input.period(0), input.matype), (input.period(1), input.matype)]", "0"),
    "stoch_momentum": ("stoch_momentum_final_state", (2, 0, 1), "3", "input.period(0)", "Some(input.period(1))"),
    "stochrsi": ("stochrsi_final_state", (0,), "3", "input.period(0)", "input.switch", "input.period(1)", "input.matype", "0"),
    "sum": ("sum_state", (0,), "input.period(0)", "0"),
    "supertrend": ("supertrend_final_state", (2, 0, 1), "3", "0.5"),
    "t3": ("t3_final_state", (0,), "3"),
    "tema": ("tema_final_state", (0,), "3"),
    "trima": ("trima_state", (0,), "input.period(0)", "0"),
    "trix": ("trix_final_state", (0,), "3"),
    "tsi": ("tsi_final_state", (0,), "3", "3"),
    "ultosc": ("ultosc_state", (2, 0, 1), "input.period(0)", "input.period(1)", "input.period(2)", "0"),
    "var": ("var_state", (0,), "input.period(0)", "0"),
    "volume_index": ("nvi_final_state", (0, 1)),
    "vr": ("vr_state", (0, 1), "input.period(0)", "0"),
    "vwma": ("vwma_state", (0, 1), "input.period(0)", "0"),
    "wad": ("wad_final_state", (2, 0, 1)),
    "wvad": ("wvad_state", (1, 2, 0, 1, 3), "input.period(0)", "0"),
}
# State predicates and resumed entries use words captured before the ordinary position.
STATE_SOURCES = {
    **{f"indicators::{name}_state_admits": state_capture(*source)
       for name, source in STATE_PREDICATE_CAPTURES.items()},
    "indicators::dkx_step": state_capture(*STATE_PREDICATE_CAPTURES["dkx"]),
    "indicators::MaStage::admits_own": (
        "{ let stage = input.stage(input.period(0)); let mut words = input.stage_state()?; "
        "words.truncate(stage.state_len() - stage.carried_inputs()); Some(words) }"
    ),
    "indicators::MaStage::admits_state": "input.stage_state()",
    "indicators::MaStage::admits_chained": "input.chained_stage_state()",
    "indicators::MaStage::admits_recursive_scale": "input.chained_stage_state()",
    "indicators::FiniteComposition::admits": "input.projection_state()",
    "indicators::FiniteComposition::step": "input.projection_state()",
    "indicators::RecursivePpo::admits": "indicators::RecursivePpo::new(3, 5, 1)?.state(input.prefix(0), 0)",
    **{f"indicators::{name}": "indicators::ht_core_state(input.prefix(0))" for name in (
        "ht_dcperiod_resume", "ht_dcperiod_resume_one", "ht_phasor_resume")},
    **{f"indicators::{name}": "indicators::ht_dcphase_state(input.prefix(0))" for name in (
        "ht_dcphase_resume", "ht_sine_resume")},
    "indicators::ht_trendline_resume": "indicators::ht_trendline_state(input.prefix(0))",
    "indicators::ht_trendmode_resume": "indicators::ht_trendmode_state(input.prefix(0))",
    **{f"indicators::{name}": "indicators::mama_state(input.prefix(0), 0.5, 0.5)" for name in (
        "mama_resume", "mama_resume_one")},
    **{f"indicators::{name}": (
        "indicators::supertrend_final_state(input.prefix(0), input.prefix(1), input.prefix(2), 3, 0.5)"
    ) for name in ("supertrend_resume", "supertrend_resume_one")},
    # A bound snapshot of the receiver fixture's own codec.
    "indicators::VolatilityCodec::restore_bound": (
        f"{{ let mut words = Vec::new(); {VOLATILITY_CODEC}.snapshot_bound("
        f"{VOLATILITY_CODEC}.capture([input.prefix(0); 3])?, &mut words).ok()?; Some(words) }}"
    ),
    "smoothing::SmoothingCodec::restore_bound": (
        f"{{ let mut words = Vec::new(); {SMOOTHING_CODEC}.snapshot_bound("
        f"{SMOOTHING_CODEC}.capture(input.prefix(0))?, &mut words).ok()?; Some(words) }}"
    ),
}

RECEIVER_FIXTURES = {
    "FiniteComposition": "projection_fixture()",
    "FiniteMeanRecovery": (
        "indicators::FiniteMeanRecovery::try_new_in(indicators::MaStage::new(3, 0).unwrap(), None, 0)"
        ".unwrap().unwrap()"
    ),
    "MaSnapshots": (
        "case.input.snapshot_stage()"
        ".capture_pass(&[1.0; SNAPSHOT_ROWS], 0, &[SNAPSHOT_MARK], None).unwrap().unwrap().1"
    ),
    "Momentum": "indicators::Momentum::Roc",
    "KernelWorkset": "volas_compute::raw::KernelWorkset::values(case.input.len)",
    "RecursivePpo": "indicators::RecursivePpo::new(3, 5, 1).unwrap()",
    "SmoothingCodec": SMOOTHING_CODEC,
    "SmoothingState": f"{SMOOTHING_CODEC}.capture(&[1.0; 8]).unwrap()",
    "VolatilityCodec": VOLATILITY_CODEC,
}
WORKSPACE = (
    "{ let mut plan = volas_core::materialization::MaterializationPlan::new(\"raw probe\", ROWS); "
    "let slot = plan.push_workspace(0, ALLOCATION_LIMIT as u128); "
    "let mut budget = volas_core::materialization::MemoryBudget::with_cap(Some(ALLOCATION_LIMIT as u64)); "
    "plan.admit(&mut budget).unwrap().workspace(slot).unwrap() }"
)


def observation(path, result):
    name = path.split("::")[-1]
    if path in TOTAL:
        return "none"
    if result == "bool":
        if path in ADMISSION_PREDICATES or name == "admits" or name.startswith("admits_") or name.endswith("_state_admits"):
            return "predicate"
        raise ValueError(f"{path} has an unclassified boolean return")
    if path in QUERIES_AND_ACTIONS or (result == "Option<usize>" and name.endswith(("_state_len", "_state_len_for"))):
        return "none"
    if result == "f64" and path in NAN_REJECTS:
        return "nan"
    value = result[len("Result<"):-1] if result.startswith("Result<") else result
    if value.startswith(("Option<", "Vec<")) or value == "(Vec<f64>, Vec<f64>)":
        return "value"
    return "error" if result.startswith("Result<") else "none"


def probe_fields(path, function, fields):
    result = type_name(function["sig"]["output"])
    return fields | {"no_admission"} if observation(path, result) == "none" else fields


def call_for(path, function):
    name = path.split("::")[-1]
    owner = path.split("::")[1] if path.count("::") == 2 else None
    args = []
    bindings = []
    fields = set()
    columns = 0
    periods = 0
    recovery = owner == "FiniteMeanRecovery" and name == "try_new_in"
    receiver = None
    receiver_period = None
    if path in RECURSIVE_ONLY:
        fields.add("matype: 1")
    if path == "indicators::MaStage::t3_capture_layout":
        fields.add("matype: 8")
    if path in TOTAL:
        fields.add("total")
    if path in STATE_SOURCES:
        fields.add(f"seed: Some(|input| {STATE_SOURCES[path]})")

    def period():
        nonlocal periods
        result = f"case.input.period({periods})"
        periods += 1
        return result

    def column():
        nonlocal columns
        result = f"case.input.column({columns})"
        columns += 1
        return result

    # Rustdoc uses canonical definition paths even for re-exported public items.
    target = path.replace("smoothing::", "indicators::", 1) if path.startswith("smoothing::") else path
    if owner == "KernelWorkset":
        target = f"volas_compute::raw::KernelWorkset::{name}"
    for argname, arg_type in function["sig"]["inputs"]:
        kind = type_name(arg_type)
        if kind == "&[f64]" and name == "wide_finite_mean_in":
            # The stage averages a window of its own period.
            arg = f"case.input.window({columns}, {receiver_period})"
            columns += 1
        elif kind == "&[f64]" and argname == "extra" and owner == "MaStage":
            # The encoded plain scale is all zeros, as are KAMA's overflow words.
            arg = f"case.input.zeros({receiver}.recursive_scale_words())"
        elif kind == "&[f64]" and argname == "tail" and owner == "MaStage":
            # The stage's carried inputs, the last of them the row being stepped.
            arg = column()
            arg = f"&{arg}[..{receiver}.carried_inputs().min(case.input.column_len({columns - 1}))]"
        elif kind == "&[f64]" and argname not in {"state", "own", "words", "snapshot", "previous"}:
            arg = column()
        elif kind == "Option<&[f64]>":
            arg = f"case.input.switch.then(|| {column()})"
        elif kind.startswith("[&[f64]; "):
            arg = "[" + ", ".join(column() for _ in range(int(kind.split("; ")[1][:-1]))) + "]"
        elif kind == "&[f64]":
            fields.add("state")
            arg = "case.input.state()"
        elif kind.startswith("&[f64; "):
            if name in {"nvi_resume", "pvi_resume"}:
                if kind != "&[f64; 5]":
                    raise ValueError(f"{path} requires a five-word volume index state, found {kind}")
                arg = "&[1.0, 0.0, 0.0, 1.0, 1.0]"
            else:
                arg = f"&[0.0; {kind.split('; ')[1][:-1]}]"
        elif kind == "&mut [f64]" and name == "finite_ppo_in_place" and argname == "fast":
            fields.add(f"fast: Some({columns})")
            arg = f"&mut case.fast[..case.input.column_len({columns})]"
            columns += 1
        elif kind == "&mut [f64]" and name == "advance_block":
            fields.add("block")
            arg = "&mut case.block[..case.input.output_len()]"
        elif kind == "&mut [f64]" and argname == "next_extra":
            fields.add("next_extra")
            # The ordinary width is the receiver's own scale words.
            words = f"{receiver}.recursive_scale_words()" if owner == "MaStage" else "case.input.width"
            arg = f"&mut case.next_extra[..case.input.extra_width({words})]"
        elif kind == "&mut [f64]":
            fields.add("next")
            arg = "&mut case.next[..case.input.width]"
        elif kind == "&mut Vec<f64>":
            fields.add("out")
            arg = "&mut case.out"
        elif kind in ("&mut S", "&mut impl StateSink"):
            fields.add("marks")
            arg = "&mut case.marks"
        elif kind == "&[usize]":
            fields.add("marks")
            arg = "volas_compute::pass::StateSink::marks(&case.marks)"
        elif kind == "&mut StateWordWriter":
            fields.add("writer")
            arg = "&mut StateWordWriter::new(&mut case.writer, case.input.width).unwrap()"
        elif kind == "usize" and argname in ("from", "row", "i"):
            fields.add("position")
            arg = "case.input.position"
        elif kind == "usize" and argname == "origin":
            fields.add("origin")
            arg = "case.input.origin"
        elif kind == "usize" and owner == "MaStage" and argname in ("n", "rows"):
            arg = "case.input.len"
        elif kind == "usize" and owner == "MaSnapshots" and argname == "end":
            fields.add("boundary")
            arg = "case.input.end"
        elif kind == "usize" and argname not in NUMERIC_PERIOD_EXCEPTIONS:
            arg = period()
        elif kind in ("usize", "i32", "u128"):
            arg = "0"
        elif kind == "Option<usize>":
            if argname == "cursor":
                fields.add("position")
                arg = "Some(case.input.position)"
            else:
                arg = f"Some({period()})"
        elif kind in ("[usize; 3]", "[usize; 4]"):
            length = 3 if kind == "[usize; 3]" else 4
            arg = "[" + ", ".join(period() for _ in range(length)) + "]"
        elif kind == "&[(usize, usize)]":
            fields.add("stages")
            arg = f"&[({period()}, case.input.matype), ({period()}, case.input.matype), (3, 0)][..case.input.stages_len]"
        elif kind == "(usize, T)":
            arg = f"({period()}, 0_u8)"
        elif kind == "NonZeroUsize":
            arg = f"std::num::NonZeroUsize::new({period()}.max(1)).unwrap()"
        elif kind == "bool":
            arg = "case.input.switch"
        elif kind == "f64":
            arg = "0.5"
        elif kind == "[f64; 2]":
            arg = "[0.5, 0.5]"
        elif kind == "[f64; 3]":
            arg = "[1.5, 0.5, 1.0]"
        elif kind == "Option<f64>":
            arg = "Some(0.5)"
        elif kind == "Option<bool>":
            arg = "Some(case.input.switch)"
        elif kind == "Option<InputFact>":
            arg = "case.input.fact()"
        elif kind == "&str":
            arg = '"doji"' if "candle" in name else '"roc"'
        elif kind == "&[Option<bool>]":
            arg = f"case.input.truth({columns})"
            columns += 1
        elif kind == "impl Fn" and owner == "FiniteComposition":
            arg = f"|_, row| {column()}.get(row).copied()"
        elif kind == "impl Fn":
            arg = "|x, _| x" if argname == "project" else "|i| i as f64"
        elif kind == "impl FnOnce" and argname == "wide":
            arg = "|| None"
        elif kind == "impl FnOnce" and name == "measure_finite_composition_work":
            arg = "|| ()"
        elif kind == "&mut [f64; S]":
            arg = "&mut case.cascade"
        elif kind in ("Self", "&Self", "&mut Self"):
            if owner == "MaStage":
                receiver_period = period()
                arg = f"case.input.stage({receiver_period})"
            else:
                arg = RECEIVER_FIXTURES.get(owner)
            if arg is None:
                raise ValueError(f"new receiver {path}")
            if kind == "&mut Self":
                if owner != "FiniteMeanRecovery":
                    raise ValueError(f"new mutable receiver {path}")
                fields.add("mean")
                arg = "case.mean.as_mut().unwrap()"
            if argname == "self":
                receiver = arg
                target = f"{arg}.{name}"
                continue
        elif kind == "MaStage" and recovery:
            fields.add("capped_recovery")
            arg = "case.input.stage(case.input.recovery_period)"
        elif kind == "MaStage":
            arg = f"case.input.stage({period()})"
        elif kind == "Option<MaStage>":
            arg = f"case.input.switch.then(|| case.input.stage({period()}))"
        elif kind == "&mut VolatilityState":
            fields.add("volatility")
            arg = "case.volatility.as_mut().unwrap()"
        elif kind == "VolatilityState":
            arg = "volatility_state()"
        elif kind == "&mut SmoothingState":
            fields.add("smoothing")
            arg = "case.smoothing.as_mut().unwrap()"
        elif kind == "SmoothingState":
            arg = RECEIVER_FIXTURES["SmoothingState"]
        elif kind == "AdmittedWorkspace":
            arg = WORKSPACE
        elif kind == "Option<AdmittedWorkspace>":
            arg = f"case.input.switch.then(|| {WORKSPACE})"
        elif kind == "Option<&AdmittedWorkspace>":
            bindings.append(f"let workspace = case.input.switch.then(|| {WORKSPACE});")
            arg = "workspace.as_ref()"
        elif kind in ENUM_FIXTURES:
            arg = f"indicators::{kind}::{ENUM_FIXTURES[kind]}"
        else:
            raise ValueError(f"{path} has an unhandled argument {argname}: {kind}")
        if argname == "matype":
            arg = "case.input.matype"
        args.append(arg)

    parameters = function["generics"]["params"]
    generic_args = []
    for param in parameters:
        kind = param["kind"]
        if "lifetime" in kind:
            continue
        if "type" in kind:
            generic_args.append("_")
            continue
        const_type = type_name(kind["const"]["type"])
        if const_type == "bool":
            generic_args.append("true")
        elif const_type == "usize" and name.startswith("ema_cascade"):
            generic_args.append("3")
        elif const_type == "usize" and name == "try_stoch_d_default_sma" and param["name"] == "STAGES":
            generic_args.append("2")
        else:
            raise ValueError(f"{path} has an unhandled const generic {param['name']}: {const_type}")
    generic = f"::<{', '.join(generic_args)}>" if any(arg != "_" for arg in generic_args) else ""
    call = f"{target}{generic}({', '.join(args)})"
    result = type_name(function["sig"]["output"])
    verdict = observation(path, result)
    if verdict == "predicate":
        if "state" in fields:
            if path not in STATE_SOURCES:
                raise ValueError(f"{path} has no state capture for its admission predicate")
            fields.add("state_predicate")
        if path == "indicators::volume_index_state_admits":
            fields.add("exact_state_width: Some(5)")
        return columns, periods, fields, f"Some(!{call})"
    if verdict == "error" or (owner == "FiniteMeanRecovery" and name == "try_push"):
        return columns, periods, fields, f"Some({call}.is_err())"
    if verdict == "none":
        return columns, periods, fields, f"{{ let _ = {call}; None }}"
    if verdict == "nan":
        return columns, periods, fields, f"Some({call}.is_nan())"
    if result.startswith("Result<"):
        result = result[len("Result<"):-1]
        if result.startswith("Option<"):
            call = f"{call}.ok().flatten()"
        elif result.startswith("Vec<"):
            call = f"{call}.unwrap_or_default()"
    if result == "Option<Vec<f64>>" and ("state" in name or name.endswith(("_resume", "initial"))):
        fields.add("state_result")
    expression = f"rejection({call})"
    if path == "indicators::candle_pattern_with_input_fact":
        expression = f"case.input.recognize({call})"
        columns = 4
    if bindings:
        expression = "{ " + " ".join([*bindings, expression]) + " }"
    return columns, periods, fields, expression


def generate(document, work, repo):
    matrix = repo / "crates/volas-compute/tests/raw_admission_matrix"
    source = work / "src"
    source.mkdir(parents=True, exist_ok=True)
    manifest = (
        '[package]\nname = "raw-admission-matrix"\nversion = "0.0.0"\nedition = "2024"\n'
        '[workspace]\n[dependencies]\n'
        f'volas-compute = {{ path = {json.dumps(str(repo / "crates/volas-compute"))} }}\n'
        f'volas-core = {{ path = {json.dumps(str(repo / "crates/volas-core"))} }}\n'
    )
    (work / "Cargo.toml").write_text(manifest)
    (source / "lib.rs").write_text("#![cfg(test)]\n" + (matrix / "support.rs").read_text())
    (source / "self_test.rs").write_text((matrix / "self_test.rs").read_text())

    entries = sorted(raw_functions(document))
    names = [path for path, _ in entries]
    if len(set(names)) != len(names) or not names:
        raise ValueError("rustdoc did not provide a unique, nonempty public raw inventory")
    lines = []
    inventory = []
    for path, item in entries:
        function = item["inner"]["function"]
        columns, periods, fields, expression = call_for(path, function)
        fields = probe_fields(path, function, fields)
        settings = [field if ":" in field else f"{field}: true" for field in sorted(fields)]
        settings = ", ".join([f"columns: {columns}", f"periods: {periods}", *settings])
        receiver = "case" if "case." in expression else "_case"
        lines.append(
            f'    p.run("{path}", Shape {{ {settings}, ..Shape::default() }}, |{receiver}| {expression});'
        )
        span = item["span"]
        inventory.append(f"{path}\t{span['filename']}:{span['begin'][0]}\t{settings}")
    (source / "entries.rs").write_text(
        f"const ENTRY_COUNT: usize = {len(names)};\n"
        "fn exercise(p: &mut Probe) {\n" + "\n".join(lines) + "\n}\n"
    )
    (work / "entries.tsv").write_text("entry\tsource\tinputs\n" + "\n".join(inventory) + "\n")
    print(f"Generated calls to {len(names)} public raw functions and methods")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rustdoc_json", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()
    work, repo = args.scratch.resolve(), args.repo.resolve()
    generate(json.loads(args.rustdoc_json.read_text()), work, repo)
    if not args.generate_only:
        return processes.run_child(
            ["cargo", "test", "--offline", "--manifest-path", str(work / "Cargo.toml"),
             "--", "--nocapture", "--test-threads=1"],
            cwd=repo,
        ).returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

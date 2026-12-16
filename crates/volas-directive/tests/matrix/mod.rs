//! Inventory and data classes for the resume-vs-full matrix.
//!
//! Command and subcommand spellings are discovered from the production spec.

use std::collections::{BTreeMap, BTreeSet};

use volas_core::{Column, DataFrame};
use volas_directive::spec::{canon_sub, command_spec, Arg, ArgBound, ArgDefault, CommandSpec, COMMANDS};

#[path = "../support/spec_inventory.rs"]
pub(crate) mod spec_inventory;

/// One output line: its head (`ma`, `macd.signal`, `style.doji`) and argument slots.
pub struct Line {
    pub head: String,
    pub args: Vec<Arg>,
    /// Extra `@series` some lines need to execute (a required second series).
    pub series: &'static str,
}

pub struct ResumeContract {
    pub step_inputs: Option<usize>,
    pub replay_inputs: Option<usize>,
}

/// Expected input prefixes for step and checkpoint replay, by directive variant.
pub fn resume_contracts() -> BTreeMap<&'static str, ResumeContract> {
    include_str!("resume_contracts.txt")
        .lines()
        .map(|line| {
            let (directive, prefixes) = line.split_once('\t').expect("directive and input prefixes");
            let (step, replay) = prefixes.split_once('\t').expect("step and replay input prefixes");
            let prefix = |field: &str| {
                (field != "-").then(|| field.parse::<usize>().expect("input prefix length"))
            };
            (directive, ResumeContract { step_inputs: prefix(step), replay_inputs: prefix(replay) })
        })
        .collect()
}

/// Every distinct output line of the language (aliases collapsed to the canonical sub).
pub fn lines() -> Vec<Line> {
    let mut seen = BTreeSet::new();
    spec_inventory::accepted(COMMANDS, |name, sub| matrix_line(name, sub, command_spec, &mut seen))
}

fn matrix_line(
    cmd: &str,
    sub: Option<&str>,
    spec: impl Fn(&str, Option<&str>) -> Option<CommandSpec>,
    seen: &mut BTreeSet<String>,
) -> Option<Line> {
    let canon = canon_sub(cmd, sub);
    let spec = spec(cmd, canon.as_deref())?;
    let head = match canon {
        Some(sub) => format!("{cmd}.{sub}"),
        None => cmd.to_owned(),
    };
    if !seen.insert(head.clone()) {
        return None;
    }
    let series = match spec.series {
        [_, ""] if cmd == "mavp" => "@close,periods",
        [_, ""] => "@close,open",
        [""] => "@close",
        _ => "",
    };
    Some(Line { head, args: spec.args.to_vec(), series })
}

#[test]
fn catalogue_matrix_executes_a_registered_candle_output() {
    let line = lines().into_iter().find(|line| line.head == "style.doji").expect("registered candle output");
    let fixture = classes(32).remove(0);
    for text in variants(&line) {
        let node = volas_directive::parse(&text).unwrap();
        let output = volas_directive::exec::execute(&fixture.frame, &node, Default::default()).unwrap();
        assert_eq!(output.len(), 32, "{text}");
    }
}

/// Compare the complete typed tail, including validity and NaN payload bits.
pub fn output_diff(got: &Column, want: &Column, rows: std::ops::Range<usize>) -> Option<String> {
    use volas_core::Scalar;

    if got.dtype() != want.dtype() || got.len() != rows.len() || rows.end > want.len() {
        return Some(format!("got {:?}/{} expected {:?} at {rows:?} of {}", got.dtype(), got.len(), want.dtype(), want.len()));
    }
    for (out, row) in rows.enumerate() {
        if got.is_valid(out) != want.is_valid(row) {
            return Some(format!("row {row}: different validity"));
        }
        if !got.is_valid(out) {
            continue;
        }
        let actual = got.numeric_scalar_at(out).unwrap();
        let expected = want.numeric_scalar_at(row).unwrap();
        let equal = match (actual, expected) {
            (Scalar::F64(a), Scalar::F64(b)) => a.to_bits() == b.to_bits(),
            (Scalar::F32(a), Scalar::F32(b)) => a.to_bits() == b.to_bits(),
            _ => actual == expected,
        };
        if !equal {
            return Some(format!("row {row}: {actual:?} != {expected:?}"));
        }
    }
    None
}

#[test]
fn tail_comparison_distinguishes_missing_values_from_valid_nan_and_checks_lengths() {
    let valid_nan = Column::f64(vec![f64::NAN]);
    let missing = Column::na_of(volas_core::DType::F64, 1).unwrap();
    assert!(output_diff(&missing, &valid_nan, 0..1).is_some());
    assert!(output_diff(&Column::f64(Vec::new()), &valid_nan, 0..1).is_some());
    let other_nan = Column::f64(vec![f64::from_bits(0x7ff8_0000_0000_0001)]);
    assert!(output_diff(&other_nan, &valid_nan, 0..1).is_some());
    assert!(output_diff(&valid_nan, &valid_nan, 0..1).is_none());
}

/// An in-domain token for one slot: the default when there is one (`""`), else a
/// value at `period` clamped into the bound.
pub fn token(arg: &Arg, period: usize, keep_default: bool) -> String {
    if keep_default && arg.default != ArgDefault::Required {
        return String::new();
    }
    match arg.bound {
        ArgBound::IntMin(min) => period.max(min).to_string(),
        ArgBound::IntRange(lo, hi) => {
            // A matype selector keeps SMA unless a default says otherwise.
            if hi <= 8 { lo.to_string() } else { period.clamp(lo, hi).to_string() }
        }
        ArgBound::OneOfI64(allowed) => allowed[allowed.len() - 1].to_string(),
        ArgBound::I64Min(min) => (period as i64).max(min).to_string(),
        ArgBound::TimeFrame => "1m".to_string(), // fits the shortest session slot (3)
        _ => match arg.default {
            ArgDefault::Float(f) => format!("{f:?}"),
            _ => "1.0".to_string(),
        },
    }
}

/// The directive variants of a line: all defaults (required slots at 5), and every
/// period slot short (3) so warm-up and runs longer than the lookback both occur.
pub fn variants(line: &Line) -> Vec<String> {
    let mut out = Vec::new();
    for (period, keep) in [(5, true), (3, false)] {
        let toks: Vec<String> = line.args.iter().map(|a| token(a, period, keep)).collect();
        let last = toks.iter().rposition(|t| !t.is_empty());
        let args = match last {
            Some(i) => format!(":{}", toks[..=i].join(",")),
            None => String::new(),
        };
        let text = format!("{}{args}{}", line.head, line.series);
        if !out.contains(&text) {
            out.push(text);
        }
    }
    // Every generic-MA slot, including mixed cascades, must carry its recursion.
    for mt in 0..=8 {
        let args = match line.head.as_str() {
            "apo" | "ppo" => format!("5,10,{mt}"),
            "macdext" => format!("5,{mt},10,{}", (mt + 2) % 9),
            "macdext.signal" | "macdext.histogram" => format!("5,{mt},10,{},4,{}", (mt + 2) % 9, (mt + 7) % 9),
            "mavp" => format!("2,10,{mt}"),
            "stoch.k" | "stoch.d" => format!("5,3,{mt},3,{}", (mt + 3) % 9),
            "stochf.d" => format!("5,3,{mt}"),
            "stochrsi.k" | "stochrsi.d" => format!("14,5,3,{mt}"),
            _ => continue,
        };
        out.push(format!("{}:{args}{}", line.head, line.series));
    }
    if line.head == "crsi" { out.push("crsi:3,2,5".into()); }
    out
}

/// A named data class: OHLCV columns over `n` rows.
pub struct Data {
    pub name: &'static str,
    pub frame: DataFrame,
}

fn frame(o: Vec<f64>, h: Vec<f64>, l: Vec<f64>, c: Vec<f64>, v: Vec<f64>) -> DataFrame {
    let periods = Column::f64((0..c.len()).map(|i| (i % 13) as f64 + 0.25).collect());
    DataFrame::new(
        ["open", "high", "low", "close", "volume", "periods"].iter().map(|s| s.to_string()).collect(),
        vec![Column::f64(o), Column::f64(h), Column::f64(l), Column::f64(c), Column::f64(v), periods],
        None,
    )
    .expect("equal-length columns")
}

/// Open, high, low, close, volume.
type Ohlcv = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// A deterministic pseudo-random walk (xorshift; no RNG dependency).
fn walk(n: usize, seed: u64) -> Ohlcv {
    let mut s = seed | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % 10_000) as f64 / 10_000.0 - 0.5
    };
    let mut close = Vec::with_capacity(n);
    let mut price = 100.0;
    for _ in 0..n {
        price += next() * 2.0;
        close.push(price);
    }
    let open: Vec<f64> = close.iter().map(|c| c + next()).collect();
    let high: Vec<f64> = close.iter().zip(&open).map(|(c, o)| c.max(*o) + next().abs() + 0.1).collect();
    let low: Vec<f64> = close.iter().zip(&open).map(|(c, o)| c.min(*o) - next().abs() - 0.1).collect();
    let volume: Vec<f64> = (0..n).map(|_| 500.0 + next() * 400.0).collect();
    (open, high, low, close, volume)
}

/// The input classes relevant to resume: clean, NaN in one input, leading
/// NaN, ±inf, constant / zero-range / zero-volume runs, extreme and tiny
/// magnitudes, negative prices.
pub fn classes(n: usize) -> Vec<Data> {
    let (o, h, l, c, v) = walk(n, 0x9e37_79b9);
    let mut out = vec![Data { name: "walk", frame: frame(o.clone(), h.clone(), l.clone(), c.clone(), v.clone()) }];
    let mut cc = c.clone();
    cc[n / 2] = f64::NAN;
    out.push(Data { name: "nan-close", frame: frame(o.clone(), h.clone(), l.clone(), cc, v.clone()) });
    let (mut hh, mut vv) = (h.clone(), v.clone());
    hh[n / 3] = f64::NAN;
    vv[2 * n / 3] = f64::NAN;
    out.push(Data { name: "nan-high-volume", frame: frame(o.clone(), hh, l.clone(), c.clone(), vv) });
    let lead = |x: &Vec<f64>| -> Vec<f64> { x.iter().enumerate().map(|(i, &y)| if i < 7 { f64::NAN } else { y }).collect() };
    out.push(Data { name: "leading-nan", frame: frame(lead(&o), lead(&h), lead(&l), lead(&c), lead(&v)) });
    // One whole bar missing early on (inside the warm-up of most lines).
    let gap = |x: &Vec<f64>| -> Vec<f64> { x.iter().enumerate().map(|(i, &y)| if i == 2 { f64::NAN } else { y }).collect() };
    out.push(Data { name: "early-missing-bar", frame: frame(gap(&o), gap(&h), gap(&l), gap(&c), gap(&v)) });
    out.push(Data { name: "early-missing-close", frame: frame(o.clone(), h.clone(), l.clone(), gap(&c), v.clone()) });
    for (name, long) in [("periodic-missing", false), ("long-missing-run", true)] {
        let gap = |x: &Vec<f64>| x.iter().enumerate().map(|(i, &v)|
            if if long { (n / 3..3 * n / 4).contains(&i) } else { i % 7 == 0 } { f64::NAN } else { v }).collect();
        out.push(Data { name, frame: frame(gap(&o), gap(&h), gap(&l), gap(&c), gap(&v)) });
    }
    let (mut ci, mut li) = (c.clone(), l.clone());
    ci[n / 3] = f64::INFINITY;
    li[n / 2] = f64::NEG_INFINITY;
    out.push(Data { name: "inf", frame: frame(o.clone(), h.clone(), li, ci, v.clone()) });
    let flat = |x: &Vec<f64>| -> Vec<f64> {
        x.iter().enumerate().map(|(i, &y)| if (n / 4..n / 2).contains(&i) { 100.0 } else { y }).collect()
    };
    let vz: Vec<f64> = v.iter().enumerate().map(|(i, &y)| if (n / 3..n / 2).contains(&i) { 0.0 } else { y }).collect();
    out.push(Data { name: "constant", frame: frame(flat(&o), flat(&h), flat(&l), flat(&c), vz) });
    let scale = |x: &Vec<f64>, k: f64| -> Vec<f64> { x.iter().map(|y| y / 100.0 * k).collect() };
    out.push(Data { name: "extreme", frame: frame(scale(&o, 1e300), scale(&h, 1e300), scale(&l, 1e300), scale(&c, 1e300), scale(&v, 1e300)) });
    out.push(Data { name: "tiny", frame: frame(scale(&o, 1e-300), scale(&h, 1e-300), scale(&l, 1e-300), scale(&c, 1e-300), v.clone()) });
    let neg = |x: &Vec<f64>| -> Vec<f64> { x.iter().map(|y| y - 200.0).collect() };
    out.push(Data { name: "negative", frame: frame(neg(&o), neg(&h), neg(&l), neg(&c), v.clone()) });
    // Zero prices for the first third (a ratio's zero prior), then the walk.
    let zero = |x: &Vec<f64>| -> Vec<f64> {
        x.iter().enumerate().map(|(i, &y)| if i < n / 3 { 0.0 } else { y }).collect()
    };
    out.push(Data { name: "zero", frame: frame(zero(&o), zero(&h), zero(&l), zero(&c), v) });
    out
}

use std::borrow::Cow;

use volas_core::{Column, DataFrame, VolasError};

use super::{Operands, Read};
use crate::parse;

fn frame() -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0, 3.0])], None).unwrap()
}

#[test]
fn a_read_records_a_finite_fact_only_for_its_pass() {
    let df = frame();
    let ops = Operands::over(&df, &[], 0, vec![Some(Read::prepared(Cow::Owned(vec![1.0, 2.0, 3.0]), None))]);
    ops.f64(0, "close").unwrap();
    assert!(!ops.clean());
    let read = ops.reads().next().unwrap().1;
    assert_eq!(read.known_has_nonfinite(), None);
    assert!(!read.has_nonfinite());
    assert_eq!(read.known_has_nonfinite(), Some(false));
    assert!(ops.all_finite());
    assert!(ops.clean());
    let next = Operands::over(&df, &[], 0, vec![Some(Read::prepared(Cow::Owned(vec![1.0, 2.0, 3.0]), None))]);
    assert_eq!(next.reads().next().unwrap().1.known_has_nonfinite(), None);
}

#[test]
fn a_read_records_a_nonfinite_fact_only_for_its_pass() {
    let df = frame();
    let ops = Operands::over(&df, &[], 0, vec![Some(Read::prepared(Cow::Owned(vec![1.0, f64::INFINITY, 3.0]), None))]);
    ops.f64(0, "close").unwrap();
    let read = ops.reads().next().unwrap().1;
    assert_eq!(read.known_has_nonfinite(), None);
    assert!(read.has_nonfinite());
    assert_eq!(read.known_has_nonfinite(), Some(true));
    assert!(!ops.all_finite());
    assert!(!ops.clean());
    let next = Operands::over(&df, &[], 0, vec![Some(Read::prepared(Cow::Owned(vec![1.0, 2.0, 3.0]), None))]);
    assert_eq!(next.reads().next().unwrap().1.known_has_nonfinite(), None);
}

#[test]
fn narrowed_arithmetic_inputs_learn_their_own_nonzero_lower_bound() {
    use volas_core::missing::InputFact;

    let df = frame();
    let values = [f64::from_bits(1), 1.0, 2.0];
    let ops = Operands::over(&df, &[], 0, vec![Some(Read::prepared(
        Cow::Borrowed(&values), Some(InputFact::Bounded),
    ))]);
    ops.f64(0, "close").unwrap();
    assert_eq!(ops.input_fact_with_floor(), Some(InputFact::Bounded));
    let rows = Operands::window(&df, &[], 1);
    rows.f64(0, "close").unwrap();
    assert_eq!(rows.input_fact_with_floor(), Some(InputFact::WithinBand));
    assert_eq!(df.column("close").unwrap().known_input_fact(), None);
}

/// Every input a rerun hands out is as long as the others; a shorter one is a shape
/// error, never a slice a kernel reads past.
#[test]
fn a_rerun_input_of_another_length_is_an_error() {
    let df = frame();
    let (a, b) = ([1.0, 2.0, 3.0], [1.0, 2.0]);
    let views = vec![Some(Read::prepared(Cow::Borrowed(&a[..]), None)), Some(Read::prepared(Cow::Borrowed(&b[..]), None))];
    let ops = Operands::over(&df, &[], 0, views);
    assert_eq!(ops.f64(0, "close").unwrap().len(), 3);
    let err = ops.f64(1, "close").unwrap_err();
    assert!(matches!(err, VolasError::Shape(ref m) if m.contains("#1 has 2 rows") && m.ends_with("have 3")));
}

/// A rerun reads only what the first run recorded: an unrecorded slot is an internal
/// error, not an empty series.
#[test]
fn a_rerun_reads_only_recorded_inputs() {
    let df = frame();
    let ops = Operands::over(&df, &[], 0, vec![None]);
    assert!(matches!(ops.f64(0, "close"), Err(VolasError::Value(m)) if m.contains("internal error") && m.contains("not read before")));
    assert!(Operands::over(&df, &[], 0, vec![]).f64(3, "close").is_err());
    assert!(Operands::over(&df, &[], 0, vec![]).bool(0).is_err());
}

/// A read that fails is remembered — the record lacks that input — and a later
/// successful read does not clear it.
#[test]
fn a_failed_read_is_remembered() {
    let df = frame();
    let ops = Operands::new(&df, &[]);
    assert!(!ops.failed());
    assert!(matches!(ops.f64(0, "volume"), Err(VolasError::ColumnNotFound(_))));
    assert!(ops.failed());
    assert!(ops.f64(1, "close").is_ok());
    assert!(ops.failed());
}

/// A boolean operand is read once and recorded like a numeric one: its truths as 1 / 0,
/// a missing truth as NaN, and a rerun hands the recorded truths back.
#[test]
fn a_boolean_read_is_recorded() {
    let df = frame();
    let node = parse("repeat:1@(close > 1)").unwrap();
    let crate::types::Node::Command(cmd) = node.node() else { unreachable!() };
    let ops = Operands::new(&df, &cmd.series);
    assert_eq!(ops.bool(0).unwrap(), vec![Some(false), Some(true), Some(true)]);
    assert_eq!(ops.bool(0).unwrap().len(), 3); // the second read takes the record
    let recorded: Vec<_> = ops.reads().map(|(slot, r)| (slot, r.view().to_vec())).collect();
    assert_eq!(recorded, vec![(0, vec![0.0, 1.0, 1.0])]);
    let truths = [1.0, f64::NAN];
    let rerun = Operands::over(&df, &cmd.series, 0, vec![Some(Read::prepared(Cow::Borrowed(&truths[..]), None))]);
    assert_eq!(rerun.bool(0).unwrap(), vec![Some(true), None]);
    assert!(Operands::new(&df, &[]).bool(0).is_err()); // no operand given
}

#[test]
fn a_numeric_boolean_read_accepts_the_full_integer_domain() {
    let df = DataFrame::new(vec!["close".into()], vec![Column::i64_from_options([
        Some(i64::MIN), Some(i64::MAX), Some(0), None,
    ])], None).unwrap();
    let node = parse("repeat:1@close").unwrap();
    let crate::types::Node::Command(cmd) = node.node() else { unreachable!() };
    let ops = Operands::new(&df, &cmd.series);
    let want = vec![Some(true), Some(true), Some(false), None];
    assert_eq!(ops.bool(0).unwrap(), want);
    assert_eq!(ops.bool(0).unwrap(), want);
}

/// A window reads the frame's rows from its start on — converted only there, an `@`
/// operand evaluated over them alone — and keeps their absolute positions.
#[test]
fn a_window_reads_only_its_rows() {
    let n = Column::i64(vec![1, 2, 3, 4]);
    let df = DataFrame::new(vec!["close".into(), "n".into()], vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0]), n], None)
        .unwrap()
        .with_origin(10).unwrap();
    let node = parse("sum:2@(close + n)").unwrap();
    let crate::types::Node::Command(cmd) = node.node() else { unreachable!() };
    let ops = Operands::window(&df, &cmd.series, 2);
    assert_eq!((ops.start(), ops.origin()), (2, 12));
    assert_eq!(&*ops.f64(1, "n").unwrap(), &[3.0, 4.0]);
    assert_eq!(&*ops.f64(2, "close").unwrap(), &[3.0, 4.0]);
    assert_eq!(&*ops.f64(0, "close").unwrap(), &[6.0, 8.0]);
    assert!(ops.reads().all(|(_, r)| !r.has_nonfinite()));
    // a window of a column known to hold a NaN does not know whether it holds one
    let gap = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![f64::NAN, 1.0, 2.0])], None).unwrap();
    assert!(gap.column("close").unwrap().has_nonfinite());
    let ops = Operands::window(&gap, &[], 1);
    assert_eq!(&*ops.f64(0, "close").unwrap(), &[1.0, 2.0]);
    let (_, read) = ops.reads().next().unwrap();
    assert_eq!(read.known_has_nonfinite(), None);
    assert!(!read.has_nonfinite());
    // an int64 past 2^53 inside the window is rejected; outside it, not read
    let big = DataFrame::new(vec!["v".into()], vec![Column::i64(vec![1 << 60, 1, 2])], None).unwrap();
    assert!(Operands::window(&big, &[], 0).f64(0, "v").is_err());
    assert_eq!(&*Operands::window(&big, &[], 1).f64(0, "v").unwrap(), &[1.0, 2.0]);
}

#[test]
fn bound_data_operand_borrows_the_column_and_preserves_missing_facts() {
    let df = frame();
    let bound = crate::bind_frame(&parse("ema:2@close").unwrap(), &|n| df.has_column(n), "ema:2@close").unwrap();
    let crate::types::Node::Command(cmd) = bound.node() else { unreachable!() };
    let ops = Operands::new(&df, &cmd.series);
    assert_eq!(&*ops.f64(0, "close").unwrap(), df.column("close").unwrap().as_f64().unwrap());
    let (_, read) = ops.reads().next().unwrap();
    assert!(matches!(read.values, Cow::Borrowed(_)));
    assert!(std::ptr::eq(read.column.unwrap(), df.column("close").unwrap()));
    let window = Operands::window(&df, &cmd.series, 1);
    assert_eq!(&*window.f64(0, "close").unwrap(), &[2.0, 3.0]);
    let (_, read) = window.reads().next().unwrap();
    assert!(matches!(read.values, Cow::Borrowed(_)));
    assert!(read.column.is_none());
}

/// Repeated batch calls must reuse the input owner's admission fact, rather
/// than treating a freshly owned column as unknown forever.
#[test]
fn price_and_aroon_calls_learn_owned_input_facts() {
    let mut unknown = Vec::new();
    for (command, inputs) in [
        ("avgprice", &["open", "high", "low", "close"][..]),
        ("medprice", &["high", "low"][..]),
        ("typprice", &["high", "low", "close"][..]),
        ("wclprice", &["high", "low", "close"][..]),
        ("cci:14", &["high", "low", "close"][..]),
        ("aroon.up:14", &["high", "low"][..]),
        ("aroon.down:14", &["high", "low"][..]),
    ] {
        let names = ["open", "high", "low", "close"];
        let columns = [0.0, 2.0, -2.0, 0.5].map(|offset| {
            Column::f64((0..32).map(|i| 20.0 + i as f64 + offset).collect())
        });
        let df = DataFrame::new(names.map(str::to_owned).to_vec(), columns.to_vec(), None).unwrap();
        for input in inputs {
            assert_eq!(df.column(input).unwrap().known_has_nonfinite(), None);
        }
        crate::exec::execute(&df, &parse(command).unwrap()).unwrap();
        for input in inputs {
            if df.column(input).unwrap().known_has_nonfinite() != Some(false) {
                unknown.push(format!("{command}: {input}"));
            }
        }
    }
    assert!(unknown.is_empty(), "facts still unknown: {}", unknown.join(", "));
}

#[test]
fn borrowed_nonfinite_rows_have_no_finiteness_guarantee() {
    let df = frame();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let values = [1.0, bad, 3.0];
        let mut slots = [None; super::SLOTS];
        slots[0] = Some(values.as_slice());
        let ops = Operands::borrowed(&df, &[], 0, slots);
        assert_eq!(ops.f64(0, "close").unwrap()[1].to_bits(), bad.to_bits());
        assert_eq!(ops.known_input_fact(), None);
        assert!(!ops.clean(), "{bad:?}");
        assert!(!ops.all_finite(), "{bad:?}");
    }
}

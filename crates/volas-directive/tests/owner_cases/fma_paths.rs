#![cfg(volas_test_work)]
//! The baseline and FMA builds of every kernel compute the same bits.
//!
//! On x86 a kernel declared through `volas_numeric::fma_dispatch!` is compiled for the
//! baseline CPU (its `mul_add` is the platform's `fma`) and for FMA (one instruction),
//! and each call takes the FMA build where the CPU supports it. For every output line
//! of the language, every data class and both a short and a long frame, the full
//! computation, the computation with its carried states, and a resume from a carried
//! state are computed on the build this CPU selects and again inside
//! `volas_numeric::isa::baseline`, and must agree bit for bit. Where the baseline
//! instruction set has FMA (aarch64) there is one build and the two runs coincide.

use crate::fixture_matrix as matrix;

use crate::session_fixtures as session;

use volas_numeric::isa;
use volas_core::{Column, DataFrame, MemoryBudget};
use volas_directive::exec::{execute};
use session::capture;
use volas_directive::parse;
use volas_directive::types::Ast;

/// Every number one directive produces on one frame: its values, its carried states,
/// and the values and states of a resume from the middle of the frame.
fn outputs(df: &DataFrame, node: &Ast) -> Vec<Vec<f64>> {
    let values = |c: &Column| {
        let valid = c.validity_mask(true).unwrap().into_iter().map(|v| f64::from(u8::from(v))).collect();
        let payload = (0..c.len()).filter(|&row| c.is_valid(row)).map(|row| c.get_f64(row)).collect();
        [valid, payload]
    };
    let mut out = Vec::new();
    let options = Default::default();
    let Ok(whole) = execute(df, node, options) else { return out };
    out.extend(values(&whole));
    if let Ok((col, state, before, _)) = crate::owner_cases::PeriodicCapture::new(df, node, options).run(&mut volas_core::MemoryBudget::host_default()) {
        out.extend(values(&col));
        out.extend(state.into_iter().map(|words| words.to_vec()));
        out.extend(before.into_iter().map(|words| words.to_vec()));
    }
    let n = df.height();
    let from = n / 2;
    if let Some(point) = capture(df, node, from, options).unwrap() {
        for rows in [from..n, from..from + 1] {
            if let Some((tail, next)) = {
                let budget = &mut MemoryBudget::host_default();
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(df, &workspace).with_options(options);
                crate::exec_resume::resume::execute_resume_in(frame, node, &point, rows, 0, budget)
            }.unwrap() {
                out.extend(values(&tail));
                out.extend(next.state.iter().map(|words| words.to_vec()));
            }
        }
    }
    out
}

/// The first number that differs between two runs, NaN payloads aside.
fn first_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> Option<String> {
    if a.len() != b.len() {
        return Some(format!("{} outputs != {}", a.len(), b.len()));
    }
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        if x.len() != y.len() {
            return Some(format!("output {k}: length {} != {}", x.len(), y.len()));
        }
        if let Some(i) = x.iter().zip(y).position(|(p, q)| p.to_bits() != q.to_bits() && !(p.is_nan() && q.is_nan())) {
            return Some(format!("output {k} row {i}: {:?} != {:?}", x[i], y[i]));
        }
    }
    None
}

#[test]
fn every_line_computes_the_same_bits_on_the_baseline_and_the_fma_build() {
    let mut fails = Vec::new();
    let mut compared = 0usize;
    let lines = matrix::lines();
    assert!(lines.len() > 200, "the derived inventory shrank to {} lines", lines.len());
    let texts: Vec<String> = lines.iter().flat_map(matrix::variants).collect();
    for rows in [40, 400] {
        for data in &matrix::classes(rows) {
            for text in &texts {
                let node = parse(text).unwrap();
                let selected = outputs(&data.frame, &node);
                let baseline = isa::baseline(|| outputs(&data.frame, &node));
                compared += usize::from(!selected.is_empty());
                if let Some(d) = first_diff(&selected, &baseline) {
                    fails.push(format!("{text} [{} {rows}]: {d}", data.name));
                }
            }
        }
    }
    assert!(compared > 5000, "only {compared} computations compared");
    assert!(fails.is_empty(), "{} difference(s):\n{}", fails.len(), fails[..fails.len().min(30)].join("\n"));
}

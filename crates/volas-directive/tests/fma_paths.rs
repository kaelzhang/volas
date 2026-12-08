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

mod matrix;

use volas_numeric::isa;
use volas_core::{Column, DataFrame};
use volas_directive::exec::{execute, execute_resume, execute_resume_step, execute_with_states, initial_state};
use volas_directive::parse;
use volas_directive::types::Ast;

/// Every number one directive produces on one frame: its values, its carried states,
/// and the values and states of a resume from the middle of the frame.
fn outputs(df: &DataFrame, node: &Ast) -> Vec<Vec<f64>> {
    let values = |c: &Column| match c.as_bool() {
        Some(b) => b.iter().map(|&x| f64::from(u8::from(x))).collect(),
        None => c.to_f64_vec().unwrap(),
    };
    let mut out = Vec::new();
    let Ok(whole) = execute(df, node) else { return out };
    out.push(values(&whole));
    if let Ok((col, state, before)) = execute_with_states(df, node) {
        out.push(values(&col));
        out.extend(state);
        out.extend(before);
    }
    let n = df.height();
    let from = n / 2;
    let head = df.slice_data(0, from).unwrap();
    if let Some(state) = initial_state(&head, node, usize::MAX).unwrap() {
        if let Some((tail, next)) = execute_resume(df, node, &state, from, n, 0).unwrap() {
            out.push(values(&tail));
            out.push(next);
        }
        let mut next = vec![0.0; state.len()];
        if let Some(v) = execute_resume_step(&df.slice_data(0, from + 1).unwrap(), node, &state, (from, 0), &mut next, &mut volas_directive::exec::ResumeScratch::default()).unwrap() {
            out.push(vec![v]);
            out.push(next);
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

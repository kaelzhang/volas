//! Intraday support and resistance levels from the prior bar.
use super::super::trend::finite_linear;

/// Which CDP support/resistance line to emit.
#[derive(Clone, Copy)]
pub enum CdpLine {
    Cdp,
    Ah,
    Nh,
    Nl,
    Al,
}

pub(crate) fn cdp_level(values: [f64; 3], line: CdpLine) -> f64 {
    finite_linear::project_with(values.into_iter().zip(cdp_weights(line)), 4.0, false)
}

fn cdp_weights(line: CdpLine) -> [f64; 3] {
    match line {
        CdpLine::Cdp => [1.0, 1.0, 2.0],
        CdpLine::Ah => [5.0, -3.0, 2.0],
        CdpLine::Nh => [2.0, -2.0, 4.0],
        CdpLine::Nl => [-2.0, 2.0, 4.0],
        CdpLine::Al => [-3.0, 5.0, 2.0],
    }
}

/// Which standard pivot-point level to emit.
#[derive(Clone, Copy)]
pub enum PivotLine {
    Pp,
    R1,
    S1,
    R2,
    S2,
    R3,
    S3,
}

pub(crate) fn pivot_level(values: [f64; 3], line: PivotLine) -> f64 {
    finite_linear::project_with(values.into_iter().zip(pivot_weights(line)), 3.0, false)
}

fn pivot_weights(line: PivotLine) -> [f64; 3] {
    match line {
        PivotLine::Pp => [1.0, 1.0, 1.0],
        PivotLine::R1 => [2.0, -1.0, 2.0],
        PivotLine::S1 => [-1.0, 2.0, 2.0],
        PivotLine::R2 => [4.0, -2.0, 1.0],
        PivotLine::S2 => [-2.0, 4.0, 1.0],
        PivotLine::R3 => [5.0, -4.0, 2.0],
        PivotLine::S3 => [-4.0, 5.0, 2.0],
    }
}

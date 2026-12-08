//! Integer-weighted compositions keep one numerator until final projection.

use volas_numeric::{exact::Csum, wide::{Wide, WideSum}};

pub(crate) fn add_terms(
    sum: &mut WideSum, terms: impl IntoIterator<Item = (f64, f64)>,
) -> Option<()> {
    for (value, weight) in terms {
        if !value.is_finite() {
            return None;
        }
        sum.add_float_product(Wide::of(value), Wide::of(weight));
    }
    Some(())
}

pub(crate) fn project<I>(terms: I, divisor: f64) -> f64
where
    I: IntoIterator<Item = (f64, f64)>,
    I::IntoIter: Clone,
{
    project_with(terms.into_iter(), divisor, false)
}

volas_numeric::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
pub(crate) fn project_with(
    terms: impl Iterator<Item = (f64, f64)> + Clone, divisor: f64, complete: bool,
) -> f64 {
    let mut bounded = Csum::default();
    for (value, weight) in terms.clone() {
        if !complete && !value.is_finite() { return f64::NAN; }
        bounded.add_prod(value, weight);
        if !bounded.is_exact() { break; }
    }
    if bounded.is_exact() {
        return bounded.mean(divisor);
    }
    let mut numerator = WideSum::default();
    match add_terms(&mut numerator, terms) {
        Some(()) => numerator.divided_by(Wide::of(divisor)),
        None => f64::NAN,
    }
}
}

pub(super) fn triangle_weight(index: usize, inner: usize, outer: usize) -> f64 {
    (index + 1).min(inner).min(outer).min(inner + outer - 1 - index) as f64
}

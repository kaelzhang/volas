//! True Strength Index: the signed and absolute momentum EMA cascades.

#[inline(always)]
pub(crate) fn tsi_percent(num: f64, den: f64) -> f64 {
    let product = 100.0 * num;
    if product.is_infinite() {
        volas_numeric::scale::widened([num, den], 0, |[n, d]| 100.0 * n / d)
    } else {
        product / den
    }
}

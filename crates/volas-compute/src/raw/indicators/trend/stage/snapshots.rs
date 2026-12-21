//! NaN-row compaction and restoration for recursive moving-average stages.

use std::borrow::Cow;

use volas_core::budget::{try_alloc_exact_vec, MemoryReservation};
use volas_core::Result;

// A raw composite may feed warm-up NaNs into its next average. Only the
// raw pass needs to compact and restore those positions.
#[derive(Debug)]
pub(super) enum NaNRows {
    /// The raw input has no warm-up rows.
    All,
    /// Leading warm-up rows precede a contiguous suffix.
    After(usize),
    /// Source positions retained after dropping arithmetic NaNs.
    Kept { rows: Vec<usize> },
}

impl NaNRows {
    pub(super) fn try_of(values: &[f64], res: &mut MemoryReservation) -> Result<Self> {
        let first = values.iter().position(|value| !value.is_nan()).unwrap_or(values.len());
        if values[first..].iter().any(|value| value.is_nan()) {
            let indices = (first..values.len()).filter(|&row| !values[row].is_nan());
            let mut rows = try_alloc_exact_vec(indices.clone().count(), res, "stage nan rows")?;
            rows.extend(indices);
            return Ok(Self::Kept { rows });
        }
        Ok(if first == 0 { Self::All } else { Self::After(first) })
    }

    pub(super) fn drop_in(self, res: &mut MemoryReservation) {
        if let Self::Kept { rows } = self {
            crate::buf::drop_vec(rows, res);
        }
    }

    /// Borrow complete slices and gather sparse inputs into admitted storage.
    pub(super) fn try_gather<'a>(
        &self,
        x: &'a [f64],
        res: &mut MemoryReservation,
    ) -> Result<Cow<'a, [f64]>> {
        match self {
            NaNRows::All => Ok(Cow::Borrowed(x)),
            NaNRows::After(start) => Ok(Cow::Borrowed(&x[*start..])),
            NaNRows::Kept { rows } => {
                let mut values = try_alloc_exact_vec(rows.len(), res, "stage gathered values")?;
                values.extend(rows.iter().map(|&i| x[i]));
                Ok(Cow::Owned(values))
            }
        }
    }

    /// Restore values into a full-length admitted output buffer.
    pub(super) fn try_scatter(
        &self,
        n: usize,
        out: Vec<f64>,
        res: &mut MemoryReservation,
    ) -> Result<Vec<f64>> {
        let len = out.len();
        match self {
            NaNRows::All => Ok(out),
            NaNRows::After(start) => {
                let mut full = match crate::buf::alloc_filled(res, n, f64::NAN, "stage scatter") {
                    Ok(full) => full,
                    Err(err) => {
                        crate::buf::drop_vec(out, res);
                        return Err(err);
                    }
                };
                full[*start..*start + len].copy_from_slice(&out);
                crate::buf::drop_vec(out, res);
                Ok(full)
            }
            NaNRows::Kept { rows } => {
                let mut full = match crate::buf::alloc_filled(res, n, f64::NAN, "stage scatter") {
                    Ok(full) => full,
                    Err(err) => {
                        crate::buf::drop_vec(out, res);
                        return Err(err);
                    }
                };
                for (&value, &row) in out.iter().zip(rows.iter()) {
                    full[row] = value;
                }
                crate::buf::drop_vec(out, res);
                Ok(full)
            }
        }
    }
}

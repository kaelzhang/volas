//! NaN-row compaction and restoration for recursive moving-average stages.

use std::borrow::Cow;

use volas_core::materialization::AllocSink;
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
    Kept { rows: Vec<usize>, _owner: volas_core::materialization::AllocationOwner },
}

impl NaNRows {
    pub(super) fn try_of(values: &[f64], workspace: &mut AllocSink<'_, '_>) -> Result<Self> {
        let first = values.iter().position(|value| !value.is_nan()).unwrap_or(values.len());
        if values[first..].iter().any(|value| value.is_nan()) {
            let indices = (first..values.len()).filter(|&row| !values[row].is_nan());
            let (mut rows, owner) = workspace.vec(indices.clone().count())?.into_parts();
            rows.extend(indices);
            return Ok(Self::Kept { rows, _owner: owner });
        }
        Ok(if first == 0 { Self::All } else { Self::After(first) })
    }

    /// Borrow complete slices and gather sparse inputs into admitted storage.
    pub(super) fn try_gather<'a>(
        &self,
        x: &'a [f64],
        workspace: &mut AllocSink<'_, '_>,
    ) -> Result<Cow<'a, [f64]>> {
        match self {
            NaNRows::All => Ok(Cow::Borrowed(x)),
            NaNRows::After(start) => Ok(Cow::Borrowed(&x[*start..])),
            NaNRows::Kept { rows, .. } => {
                let (mut values, _owner) = workspace.vec(rows.len())?.into_parts();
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
        workspace: &mut AllocSink<'_, '_>,
    ) -> Result<Vec<f64>> {
        let len = out.len();
        match self {
            NaNRows::All => Ok(out),
            NaNRows::After(start) => {
                let (mut full, _owner) = crate::buf::alloc_filled_vec(workspace, n, f64::NAN)?;
                full[*start..*start + len].copy_from_slice(&out);
                Ok(full)
            }
            NaNRows::Kept { rows, .. } => {
                let (mut full, _owner) = crate::buf::alloc_filled_vec(workspace, n, f64::NAN)?;
                for (&value, &row) in out.iter().zip(rows.iter()) {
                    full[row] = value;
                }
                Ok(full)
            }
        }
    }
}

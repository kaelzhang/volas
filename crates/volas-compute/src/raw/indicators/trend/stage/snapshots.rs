//! NaN-row compaction and restoration for recursive moving-average stages.

use std::borrow::Cow;

use volas_core::materialization::AdmittedWorkspace;
use volas_core::Result;

// A raw composite may feed warm-up NaNs into its next average. Only the
// raw pass needs to compact and restore those positions.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum NaNRows {
    /// The raw input has no warm-up rows.
    All,
    /// Leading warm-up rows precede a contiguous suffix.
    After(usize),
    /// Source positions retained after dropping arithmetic NaNs.
    Kept(Vec<usize>),
}

impl NaNRows {
    /// Storage of the row map retained by a complete-row pass.
    pub(super) fn allocated_bytes(&self) -> u128 {
        match self {
            Self::All | Self::After(_) => 0,
            Self::Kept(rows) => rows.capacity() as u128 * size_of::<usize>() as u128,
        }
    }

    pub(super) fn try_of(values: &[f64], workspace: &AdmittedWorkspace) -> Result<Self> {
        let first = values.iter().position(|value| !value.is_nan()).unwrap_or(values.len());
        if values[first..].iter().any(|value| value.is_nan()) {
            let indices = (first..values.len()).filter(|&row| !values[row].is_nan());
            let mut rows = workspace.alloc_vec(indices.clone().count(), 0)?;
            rows.extend(indices);
            return Ok(Self::Kept(rows));
        }
        Ok(if first == 0 { Self::All } else { Self::After(first) })
    }

    /// Borrow complete slices and gather sparse inputs into admitted storage.
    pub(super) fn try_gather<'a>(
        &self,
        x: &'a [f64],
        workspace: &AdmittedWorkspace,
    ) -> Result<Cow<'a, [f64]>> {
        match self {
            NaNRows::All => Ok(Cow::Borrowed(x)),
            NaNRows::After(start) => Ok(Cow::Borrowed(&x[*start..])),
            NaNRows::Kept(rows) => {
                let mut values =
                    workspace.alloc_vec(rows.len(), rows.capacity() as u128 * size_of::<usize>() as u128)?;
                values.extend(rows.iter().map(|&i| x[i]));
                Ok(Cow::Owned(values))
            }
        }
    }

    /// Restore values in their existing buffer, allocating only the missing rows.
    pub(super) fn try_scatter(
        &self,
        n: usize,
        mut out: Vec<f64>,
        workspace: &AdmittedWorkspace,
    ) -> Result<Vec<f64>> {
        let len = out.len();
        match self {
            NaNRows::All => {}
            NaNRows::After(start) => {
                crate::admission::reserve_vec(&mut out, n.saturating_sub(len), 0, workspace)?;
                out.resize(n, f64::NAN);
                out.copy_within(..len, *start);
                out[..*start].fill(f64::NAN);
            }
            NaNRows::Kept(rows) => {
                crate::admission::reserve_vec(&mut out, n.saturating_sub(len), 0, workspace)?;
                out.resize(n, f64::NAN);
                let mut end = n;
                for (i, &row) in rows.iter().take(len).enumerate().rev() {
                    out[row + 1..end].fill(f64::NAN);
                    out[row] = out[i];
                    end = row;
                }
                out[..end].fill(f64::NAN);
            }
        }
        Ok(out)
    }
}

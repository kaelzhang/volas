//! Partial-string period row selection on datetime indexes.

use std::ops::Range;

use crate::error::{Result, VolasError};

use super::{Index, IndexKind};

/// Maximum field depth accepted when parsing partial datetime period text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PeriodGranularity {
    /// Year or year-month (`"2024"`, `"2024-01"`).
    YearMonth,
    /// Year down to second (`"2024"` .. `"2024-01-02 03:04:05"`).
    Second,
}

impl PeriodGranularity {
    /// Maximum civil field count accepted by [`crate::Tz::period_of_text`].
    #[inline]
    pub const fn max_fields(self) -> usize {
        match self {
            Self::YearMonth => 2,
            Self::Second => 6,
        }
    }
}

/// Row selection returned by [`Index::period_rows`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PeriodRows {
    /// Contiguous half-open row range relative to the searched window.
    Range(Range<usize>),
    /// Non-contiguous row positions relative to the searched window.
    Positions(Vec<usize>),
}

impl Index {
    /// Resolve rows within `rows` (a half-open range into `self`) whose datetime
    /// label falls in the partial-string period `text` up to `granularity`.
    ///
    /// Returns `Ok(None)` when `self` is not a datetime index or `text` is not a
    /// period at `granularity`; returns `Err(VolasError::Key(_))` when the period
    /// matches zero rows. Uses binary search returning [`PeriodRows::Range`] when
    /// the index is monotonic.
    #[doc(hidden)]
    pub fn period_rows(
        &self,
        text: &str,
        granularity: PeriodGranularity,
        rows: Range<usize>,
    ) -> Result<Option<PeriodRows>> {
        crate::bounds::check_range(rows.start, rows.end, self.len(), "period_rows range")?;
        let IndexKind::Datetime(labels, tz) = self.kind() else {
            return Ok(None);
        };
        let Some((lo, hi)) = tz.period_of_text(text, granularity)? else {
            return Ok(None);
        };
        let slice = &labels.as_slice()[rows.start..rows.end];
        if self.order.increasing {
            let start = slice.partition_point(|&ns| ns < lo);
            let end = slice.partition_point(|&ns| ns < hi);
            if start == end {
                return Err(VolasError::Key(format!("label {text:?} not found")));
            }
            Ok(Some(PeriodRows::Range(start..end)))
        } else if self.order.decreasing {
            let start = slice.partition_point(|&ns| ns >= hi);
            let end = slice.partition_point(|&ns| ns >= lo);
            if start == end {
                return Err(VolasError::Key(format!("label {text:?} not found")));
            }
            Ok(Some(PeriodRows::Range(start..end)))
        } else {
            let count = slice.iter().filter(|&&ns| ns >= lo && ns < hi).count();
            if count == 0 {
                return Err(VolasError::Key(format!("label {text:?} not found")));
            }
            let mut budget = crate::MemoryBudget::unbounded();
            let mut scope = budget.scope();
            let mut sink = scope.sink("datetime label positions");
            let mut positions = sink.vec::<usize>(count)?;
            for (i, &ns) in slice.iter().enumerate() {
                if ns >= lo && ns < hi {
                    positions.try_push(i, &mut sink)?;
                }
            }
            drop(sink);
            scope.commit();
            Ok(Some(PeriodRows::Positions(positions.into_parts().0)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{datetime::parse_ns, Tz};

    #[test]
    fn period_rows_uses_binary_search_on_monotonic_datetime_index() {
        let stamps = vec![
            parse_ns("2023-12-31 23:00:00").unwrap(),
            parse_ns("2024-01-01 00:00:00").unwrap(),
            parse_ns("2024-01-15 12:00:00").unwrap(),
            parse_ns("2024-02-01 00:00:00").unwrap(),
        ];
        let idx = Index::new(None, IndexKind::Datetime(stamps.into(), Tz::Utc)).unwrap();
        assert_eq!(
            idx.period_rows("2024-01", PeriodGranularity::YearMonth, 0..4).unwrap(),
            Some(PeriodRows::Range(1..3))
        );
        assert_eq!(
            idx.period_rows("2024-01", PeriodGranularity::YearMonth, 1..4).unwrap(),
            Some(PeriodRows::Range(0..2))
        );
        assert_eq!(
            idx.period_rows("2024-01-15", PeriodGranularity::YearMonth, 0..4).unwrap(),
            None
        );
        assert_eq!(
            idx.period_rows("2024-01-15", PeriodGranularity::Second, 0..4).unwrap(),
            Some(PeriodRows::Range(2..3))
        );
        assert!(matches!(
            idx.period_rows("2025", PeriodGranularity::YearMonth, 0..4),
            Err(VolasError::Key(_))
        ));
        let int_idx = Index::new(None, IndexKind::Range { start: 0, len: 3 }).unwrap();
        assert_eq!(
            int_idx.period_rows("2024", PeriodGranularity::YearMonth, 0..3).unwrap(),
            None
        );
    }
}

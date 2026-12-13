//! Typed aggregators for cumulation (replaces stock-pandas's Python callables).

use std::collections::HashMap;

use volas_core::{
    Column, CombineOp, DType, DataFrame, Index, IndexKind, ReductionOptions, Result, Tz, VolasError,
};

/// A column aggregator over a period's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Agg {
    /// First participating value.
    First,
    /// Maximum (numeric / datetime).
    Max,
    /// Minimum (numeric / datetime).
    Min,
    /// Last participating value.
    Last,
    /// Sum (numeric).
    Sum,
    /// Number of valid source cells, returned as I64.
    Count,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AggSpecSnapshot {
    pub default: Agg,
    pub ohlcv_defaults: bool,
    pub by_name: Vec<(String, Agg)>,
    pub options: ReductionOptions,
}

impl Agg {
    /// Parse an aggregator name (`first` / `max` / `min` / `last` / `sum` / `count`).
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Value`] if `s` is not a supported aggregator name.
    pub fn from_name(s: &str) -> Result<Agg> {
        Ok(match s {
            "first" => Agg::First,
            "max" => Agg::Max,
            "min" => Agg::Min,
            "last" => Agg::Last,
            "sum" => Agg::Sum,
            "count" => Agg::Count,
            _ => return Err(VolasError::Value(format!("unknown aggregator '{s}'"))),
        })
    }

    /// The aggregator's name, as [`from_name`](Self::from_name) reads it.
    pub fn name(&self) -> &'static str {
        self.as_combine_op().name()
    }

    /// The core fold operation for this aggregator.
    pub fn as_combine_op(&self) -> CombineOp {
        match self {
            Agg::First => CombineOp::Keep,
            Agg::Last => CombineOp::Replace,
            Agg::Max => CombineOp::Max,
            Agg::Min => CombineOp::Min,
            Agg::Sum => CombineOp::Sum,
            Agg::Count => CombineOp::Count,
        }
    }

    /// Reduce the values at `kept` positions of `col` to a one-row column.
    ///
    /// # Errors
    ///
    /// Returns an error if any index in `kept` is out of bounds, the column dtype does not
    /// support this aggregator, a NaN policy rejects input, or reduction overflows.
    pub fn reduce(&self, col: &Column, kept: &[usize], options: ReductionOptions) -> Result<Column> {
        col.reduce_selection(self.as_combine_op(), kept, options)
    }
}

/// Per-column aggregator assignment, with a default for unlisted columns.
#[derive(Clone, Debug)]
pub struct AggSpec {
    default: Agg,
    ohlcv_defaults: bool,
    // Effective assignments keep folding to a single map lookup. The OHLCV
    // baseline is independent of the column identities in this map.
    by_name: HashMap<String, Agg>,
    options: ReductionOptions,
}

const OHLCV_DEFAULTS: [(&str, Agg); 5] = [
    ("open", Agg::First), ("high", Agg::Max), ("low", Agg::Min),
    ("close", Agg::Last), ("volume", Agg::Sum),
];

impl AggSpec {
    /// The participation rules for this spec.
    pub fn reduction_options(&self) -> ReductionOptions {
        self.options
    }

    /// Set the participation rules for this spec.
    pub fn with_reduction_options(self, options: ReductionOptions) -> Self {
        Self { options, ..self }
    }

    /// The OHLCV defaults: open=first, high=max, low=min, close=last, volume=sum;
    /// every other column falls back to `last`.
    pub fn ohlcv() -> Self {
        let mut by_name = HashMap::new();
        for (name, agg) in OHLCV_DEFAULTS {
            by_name.insert(name.to_string(), agg);
        }
        AggSpec {
            default: Agg::Last,
            ohlcv_defaults: true,
            by_name,
            options: ReductionOptions::default(),
        }
    }

    /// A literal spec with a default aggregator and per-column overrides.
    pub fn new(default: Agg, by_name: impl IntoIterator<Item = (String, Agg)>) -> Self {
        AggSpec {
            default,
            ohlcv_defaults: false,
            by_name: by_name.into_iter().collect(),
            options: ReductionOptions::default(),
        }
    }

    /// Restore the snapshot returned by [`assignments`](Self::assignments).
    /// An OHLCV snapshot must include an effective assignment for each OHLCV name.
    #[doc(hidden)]
    pub fn from_assignments(snapshot: AggSpecSnapshot) -> Result<Self> {
        let AggSpecSnapshot { default, ohlcv_defaults, by_name, options } = snapshot;
        let by_name: HashMap<_, _> = by_name.into_iter().collect();
        if ohlcv_defaults {
            for (name, _) in OHLCV_DEFAULTS {
                if !by_name.contains_key(name) {
                    return Err(VolasError::Value(format!("aggregation spec: missing OHLCV assignment for {name:?}")));
                }
            }
        }
        Ok(AggSpec { default, ohlcv_defaults, by_name, options })
    }

    /// The complete snapshot: the fallback aggregator, whether removed OHLCV names
    /// revert to the OHLCV baseline, assignments sorted by name, and reduction options.
    #[doc(hidden)]
    pub fn assignments(&self) -> AggSpecSnapshot {
        let mut by_name: Vec<(String, Agg)> = self.by_name.iter().map(|(name, agg)| (name.clone(), *agg)).collect();
        by_name.sort_by(|a, b| a.0.cmp(&b.0));
        AggSpecSnapshot {
            default: self.default,
            ohlcv_defaults: self.ohlcv_defaults,
            by_name,
            options: self.options,
        }
    }

    /// Override (or add) a column's aggregator.
    pub fn set(&mut self, name: impl Into<String>, agg: Agg) {
        self.by_name.insert(name.into(), agg);
    }

    /// Output dtype of aggregating a column with `name` and `raw` dtype.
    pub(crate) fn result_dtype(&self, name: &str, raw: DType) -> DType {
        self.op_for(name).result_dtype(raw)
    }

    /// Project a 0-row raw frame to its aggregated output dtypes.
    pub(crate) fn empty_aggregate_frame(&self, source: &DataFrame) -> Result<DataFrame> {
        let columns = source
            .names()
            .iter()
            .zip(source.columns())
            .map(|(name, column)| {
                let dtype = self.result_dtype(name, column.dtype());
                if dtype == column.dtype() {
                    Ok(column.clone())
                } else {
                    Column::na_of(dtype, 0)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        DataFrame::new(
            source.names().to_vec(),
            columns,
            Some((**source.index()).clone()),
        )
    }

    /// Build a 0-row aggregated frame matching `source`'s schema on `(tz, index_name)`.
    pub(crate) fn empty_aggregate_frame_on(
        &self,
        source: &DataFrame,
        tz: &Tz,
        index_name: Option<&str>,
    ) -> Result<DataFrame> {
        let columns = source
            .names()
            .iter()
            .zip(source.columns())
            .map(|(name, column)| Column::na_of(self.result_dtype(name, column.dtype()), 0))
            .collect::<Result<Vec<_>>>()?;
        let index = Index::new(
            index_name.map(str::to_owned),
            IndexKind::Datetime(Vec::new().into(), tz.clone()),
        )?;
        DataFrame::new(source.names().to_vec(), columns, Some(index))
    }

    /// Column names with assignments other than the built-in OHLCV baseline.
    /// In a literal spec, every named assignment is an override.
    #[doc(hidden)]
    pub fn override_names(&self) -> impl Iterator<Item = &str> {
        self.by_name.iter().filter_map(|(name, &agg)| {
            if self.ohlcv_defaults && OHLCV_DEFAULTS.contains(&(name.as_str(), agg)) {
                None
            } else {
                Some(name.as_str())
            }
        })
    }

    /// This spec for columns renamed by `mapping` (old name -> new name): each renamed
    /// column keeps the aggregator it had under its old name.
    #[doc(hidden)]
    pub fn renamed(&self, mapping: &HashMap<String, String>) -> AggSpec {
        let mut spec = self.clone();
        spec.retain_overrides(|name| !mapping.contains_key(name));
        for (old, new) in mapping {
            spec.set(new.clone(), self.agg_for(old));
        }
        spec
    }

    /// Keep per-column assignments for data columns that survive a projection.
    #[doc(hidden)]
    pub fn retain_columns(&mut self, frame: &DataFrame) {
        self.retain_overrides(|name| frame.has_column(name));
    }

    fn retain_overrides(&mut self, mut keep: impl FnMut(&str) -> bool) {
        self.by_name.retain(|name, agg| {
            if keep(name) {
                return true;
            }
            if self.ohlcv_defaults {
                if let Some((_, baseline)) = OHLCV_DEFAULTS.iter().find(|(key, _)| *key == name) {
                    *agg = *baseline;
                    return true;
                }
            }
            false
        });
    }

    /// The aggregator for a column (the default if unset).
    pub fn agg_for(&self, name: &str) -> Agg {
        self.by_name.get(name).copied().unwrap_or(self.default)
    }

    /// The core combine operation for a column.
    #[doc(hidden)]
    pub fn op_for(&self, name: &str) -> CombineOp {
        self.agg_for(name).as_combine_op()
    }

    /// Whether both specs assign the same effective aggregator to every given
    /// data column and use the same reduction options.
    #[doc(hidden)]
    pub fn equivalent_for(&self, other: &Self, names: &[String]) -> bool {
        self.options == other.options
            && names.iter().all(|name| self.agg_for(name) == other.agg_for(name))
    }

    /// Check every column of `df` against the support table
    /// ([`CombineOp::supports`]) before any period is aggregated — a frame whose
    /// spec asks for, say, the `max` of a `str` column is rejected up front, by
    /// `cumulate` and by a `time_frame` frame's construction alike.
    #[doc(hidden)]
    pub fn check(&self, df: &DataFrame) -> Result<()> {
        for (name, col) in df.names().iter().zip(df.columns()) {
            let op = self.op_for(name);
            if !op.supports(col.dtype()) {
                return Err(VolasError::DType(format!(
                    "aggregation spec: cannot {} the {} column {name:?}",
                    op.name(),
                    col.dtype()
                )));
            }
        }
        Ok(())
    }
}

impl Default for AggSpec {
    fn default() -> Self {
        AggSpec::ohlcv()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_defaults_and_overrides() {
        let mut spec = AggSpec::ohlcv();
        assert_eq!(spec.agg_for("open"), Agg::First);
        assert_eq!(spec.agg_for("volume"), Agg::Sum);
        assert_eq!(spec.agg_for("anything"), Agg::Last);
        spec.set("volume", Agg::Last);
        assert_eq!(spec.agg_for("volume"), Agg::Last);
    }

    #[test]
    fn assignments_round_trip_preserves_rename_and_projection() {
        let names = ["open", "high", "low", "close", "volume", "custom"];
        for baseline in [AggSpec::ohlcv(), AggSpec::new(Agg::First, [])] {
            for agg in [Agg::First, Agg::Max, Agg::Min, Agg::Last, Agg::Sum] {
                let mut original = baseline.clone();
                for name in names {
                    original.set(name, agg);
                }
                let restored = AggSpec::from_assignments(original.assignments()).unwrap();
                assert_eq!(restored.assignments(), original.assignments());
                for dropped in names {
                    let mapping = HashMap::from([(dropped.to_owned(), "renamed".to_owned())]);
                    let kept = names.into_iter().filter(|&name| name != dropped);
                    let frame = DataFrame::new(
                        kept.map(str::to_owned).collect(), vec![Column::f64(vec![0.]); names.len() - 1], None,
                    ).unwrap();
                    let (mut original_projected, mut restored_projected) = (original.clone(), restored.clone());
                    original_projected.retain_columns(&frame);
                    restored_projected.retain_columns(&frame);
                    for name in names.into_iter().chain(["renamed", "unlisted"]) {
                        assert_eq!(restored_projected.agg_for(name), original_projected.agg_for(name), "project {dropped}: {name}");
                    }
                    let (original_renamed, restored_renamed) = (original.renamed(&mapping), restored.renamed(&mapping));
                    for name in names.into_iter().chain(["renamed", "unlisted"]) {
                        assert_eq!(restored_renamed.agg_for(name), original_renamed.agg_for(name), "rename {dropped}: {name}");
                    }
                }
            }
        }
    }

    #[test]
    fn reduce_numeric_and_first_last() {
        let col = Column::f64(vec![3.0, 1.0, 4.0, 1.0]);
        let kept = [0, 1, 2, 3];
        assert_eq!(
            Agg::First.reduce(&col, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![3.0])
        );
        assert_eq!(
            Agg::Last.reduce(&col, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![1.0])
        );
        assert_eq!(
            Agg::Max.reduce(&col, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![4.0])
        );
        assert_eq!(
            Agg::Min.reduce(&col, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![1.0])
        );
        assert_eq!(
            Agg::Sum.reduce(&col, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![9.0])
        );
    }

    #[test]
    fn an_integer_sum_never_wraps() {
        let col = Column::i64(vec![i64::MAX, 1]);
        let err = Agg::Sum.reduce(&col, &[0, 1], ReductionOptions::default()).unwrap_err();
        assert!(matches!(err, VolasError::Overflow(_)), "{err}");
        assert_eq!(Agg::Sum.reduce(&col, &[0], ReductionOptions::default()).unwrap(), Column::i64(vec![i64::MAX]));
    }

    #[test]
    fn as_combine_op_maps_each_aggregator() {
        assert_eq!(Agg::First.as_combine_op(), CombineOp::Keep);
        assert_eq!(Agg::Last.as_combine_op(), CombineOp::Replace);
        assert_eq!(Agg::Max.as_combine_op(), CombineOp::Max);
        assert_eq!(Agg::Min.as_combine_op(), CombineOp::Min);
        assert_eq!(Agg::Sum.as_combine_op(), CombineOp::Sum);
    }

    #[test]
    fn sum_on_string_errors() {
        let col = Column::str(vec!["a".into(), "b".into()]);
        assert!(Agg::Sum.reduce(&col, &[0, 1], ReductionOptions::default()).is_err());
        // first/last still work on strings
        assert_eq!(
            Agg::First.reduce(&col, &[0, 1], ReductionOptions::default()).unwrap(),
            Column::str(vec!["a".into()])
        );
    }

    #[test]
    fn from_name_parses_all_and_rejects_unknown() {
        assert_eq!(Agg::from_name("first").unwrap(), Agg::First);
        assert_eq!(Agg::from_name("max").unwrap(), Agg::Max);
        assert_eq!(Agg::from_name("min").unwrap(), Agg::Min);
        assert_eq!(Agg::from_name("last").unwrap(), Agg::Last);
        assert_eq!(Agg::from_name("sum").unwrap(), Agg::Sum);
        assert!(Agg::from_name("median").is_err());
    }

    #[test]
    fn reduce_over_i64_and_datetime_columns() {
        let ints = Column::i64(vec![3, 1, 4, 1]);
        assert_eq!(
            Agg::Max.reduce(&ints, &[0, 1, 2, 3], ReductionOptions::default()).unwrap(),
            Column::i64(vec![4])
        );
        assert_eq!(
            Agg::Min.reduce(&ints, &[0, 1, 2, 3], ReductionOptions::default()).unwrap(),
            Column::i64(vec![1])
        );
        assert_eq!(
            Agg::Sum.reduce(&ints, &[0, 1, 2, 3], ReductionOptions::default()).unwrap(),
            Column::i64(vec![9])
        );

        // Datetime max/min stay in the datetime dtype.
        let ts = Column::datetime(vec![100, 500, 200]).unwrap();
        assert_eq!(
            Agg::Max.reduce(&ts, &[0, 1, 2], ReductionOptions::default()).unwrap(),
            Column::datetime(vec![500]).unwrap()
        );
        assert_eq!(
            Agg::Min.reduce(&ts, &[0, 1, 2], ReductionOptions::default()).unwrap(),
            Column::datetime(vec![100]).unwrap()
        );

        // Sum on a bool column is a dtype error (hits the fallback arm).
        let flags = Column::bool(vec![true, false]);
        assert!(Agg::Sum.reduce(&flags, &[0, 1], ReductionOptions::default()).is_err());
    }

    #[test]
    fn reductions_skip_na_and_propagate_valid_nan() {
        use volas_core::Validity;
        let all = [0, 1, 2];
        // Default propagation keeps the NaN valid for every aggregate.
        let f = Column::f64(vec![1.0, f64::NAN, 3.0]);
        for agg in [Agg::First, Agg::Last, Agg::Max, Agg::Min, Agg::Sum] {
            let out = agg.reduce(&f, &all, ReductionOptions::default()).unwrap();
            assert!(out.is_valid(0) && out.get_f64(0).is_nan(), "{agg:?}");
        }
        assert_eq!(Agg::First.reduce(&f, &[0, 2], ReductionOptions::default()).unwrap(), Column::f64(vec![1.0]));
        assert_eq!(Agg::Last.reduce(&f, &[0, 2], ReductionOptions::default()).unwrap(), Column::f64(vec![3.0]));
        let s = Column::str_from_options([Some("a".into()), None]);
        assert_eq!(Agg::First.reduce(&s, &[0, 1], ReductionOptions::default()).unwrap(), Column::str(vec!["a".into()]));
        assert!(!Agg::First.reduce(&s, &[1], ReductionOptions::default()).unwrap().is_valid(0));
        let nan = Column::f64(vec![f64::NAN]);
        let out = Agg::Max.reduce(&nan, &[0], ReductionOptions::default()).unwrap();
        assert!(out.is_valid(0) && out.get_f64(0).is_nan(), "all NaN");
        // NA payload does not participate, and the integer dtype is preserved.
        let ints = Column::i64_with(vec![-5, 999, 2], Validity::from_valid_iter(3, [true, false, true]).unwrap()).unwrap();
        for (agg, expected) in [(Agg::Max, 2), (Agg::Min, -5), (Agg::Sum, -3)] {
            let out = agg.reduce(&ints, &all, ReductionOptions::default()).unwrap();
            assert_eq!(out, Column::i64(vec![expected]), "{agg:?}");
        }
        assert_eq!(Agg::Max.reduce(&ints, &[0, 2], ReductionOptions::default()).unwrap(), Column::i64(vec![2]));
        assert_eq!(Agg::Sum.reduce(&Column::f32(vec![1.5, 2.0]), &[0, 1], ReductionOptions::default()).unwrap(), Column::f32(vec![3.5]));
        assert_eq!(Agg::Min.reduce(&Column::i32(vec![4, -2]), &[0, 1], ReductionOptions::default()).unwrap(), Column::i32(vec![-2]));
        // the support table: a datetime has no sum
        let ts = Column::datetime(vec![100, 500]).unwrap();
        assert!(Agg::Sum.reduce(&ts, &[0, 1], ReductionOptions::default()).is_err());
    }

    #[test]
    fn a_spec_is_checked_against_the_frame_up_front() {
        let df = DataFrame::new(
            vec!["close".into(), "sym".into()],
            vec![Column::f64(vec![1.0]), Column::str(vec!["a".into()])],
            None,
        )
        .unwrap();
        let mut spec = AggSpec::ohlcv();
        spec.check(&df).unwrap(); // `sym` falls back to `last`
        spec.set("sym", Agg::Max);
        assert_eq!(
            spec.check(&df).unwrap_err(),
            VolasError::DType("aggregation spec: cannot max the str column \"sym\"".into())
        );
    }

    #[test]
    fn the_batch_reduce_is_the_fold() {
        use crate::{Cumulator, TimeFrame};
        use volas_core::{Index, IndexKind, Tz, Validity};
        let cols = [
            Column::f64(vec![2.0, f64::NAN, 7.0, 1.0]),
            Column::f64(vec![2.0, 9.0, 7.0, 1.0]),
            Column::f32(vec![2.0, 9.0, 7.0, 1.0]),
            Column::i64_with(vec![2, 0, 7, 1], Validity::from_valid_iter(4, [true, false, true, true]).unwrap()).unwrap(),
            Column::i32(vec![2, 9, 7, 1]),
            Column::datetime_with(vec![2, 9, 0, 1],
                Validity::from_valid_iter(4, [true, true, false, true]).unwrap()).unwrap(),
        ];
        let one_row = |col: &Column, r: usize| {
            DataFrame::new(
                vec!["v".into()],
                vec![col.take(&[r]).unwrap()],
                Some(Index::new(None, IndexKind::Datetime(vec![r as i64].into(), Tz::Utc)).unwrap()),
            )
            .unwrap()
        };
        for col in &cols {
            for agg in [Agg::First, Agg::Last, Agg::Max, Agg::Min, Agg::Sum] {
                let batch = agg.reduce(col, &[0, 1, 2, 3], ReductionOptions::default());
                let mut budget = volas_core::MemoryBudget::host_default();
                let folded = (0..4).try_fold(
                    Cumulator::new(TimeFrame::Sec1, AggSpec::new(agg, [])),
                    |mut cum, r| {
                        cum.append(&one_row(col, r), &mut budget)?;
                        Ok::<_, VolasError>(cum)
                    },
                );
                match batch {
                    Ok(b) => {
                        let fold = folded
                            .expect("fold should succeed")
                            .last(&mut budget)
                            .unwrap()
                            .unwrap()
                            .columns()[0]
                            .clone();
                        assert!(b.equals(&fold), "{agg:?} {}", col.dtype());
                    }
                    Err(_) => assert!(folded.is_err(), "{agg:?} {}", col.dtype()),
                }
            }
        }
    }

    #[test]
    fn default_spec_and_max_min_dtype_errors() {
        assert_eq!(AggSpec::default().agg_for("open"), Agg::First);
        // Max / Min on a non-numeric column hit the dtype-error path (exercises name()).
        let flags = Column::bool(vec![true, false]);
        assert!(Agg::Max.reduce(&flags, &[0, 1], ReductionOptions::default()).is_err());
        assert!(Agg::Min.reduce(&flags, &[0, 1], ReductionOptions::default()).is_err());
    }
}

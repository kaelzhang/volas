//! Typed aggregators for cumulation (replaces stock-pandas's Python callables).

use std::sync::Arc;

use volas_core::materialization::{AdmittedArc, AllocationOwner, BudgetScope};
use volas_core::{
    Column, CombineOp, DType, DataFrame, MemoryBudget, ReductionOptions, Result, VolasError,
};

use crate::error::TimeError;

/// Per-column aggregator assignment, with a default for unlisted columns.
#[derive(Clone, Debug)]
pub struct AggSpec {
    pub(crate) default: CombineOp,
    pub(crate) ohlcv_defaults: bool,
    overrides: Overrides,
    pub(crate) options: ReductionOptions,
}

#[derive(Clone, Debug)]
enum Overrides {
    Unadmitted(Arc<Vec<(String, CombineOp)>>),
    Admitted(AdmittedArc<AdmittedOverrides>),
}

#[derive(Debug)]
pub(crate) struct AdmittedOverrides {
    entries: Vec<(String, CombineOp, AllocationOwner)>,
    vec_owner: AllocationOwner,
}

impl AdmittedOverrides {
    pub(crate) fn from_pairs<'a>(
        pairs: impl ExactSizeIterator<Item = (&'a str, CombineOp)>,
        scope: &mut BudgetScope<'_>,
    ) -> Result<AdmittedArc<Self>> {
        let mut sink = scope.sink("aggregation overrides");
        let mut entries = sink.vec::<(String, CombineOp, AllocationOwner)>(pairs.len())?;
        for (name, op) in pairs {
            let mut owned = sink.string(name.len())?;
            owned.try_push_str(name, &mut sink)?;
            let (key, key_owner) = owned.into_parts();
            entries.try_push((key, op, key_owner), &mut sink)?;
        }
        let (entries, vec_owner) = entries.into_parts();
        sink.arc(Self { entries, vec_owner })
    }

    fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        self.vec_owner.admit_in(scope)?;
        for (_, _, key_owner) in &self.entries {
            key_owner.admit_in(scope)?;
        }
        Ok(())
    }
}

impl Overrides {
    fn empty() -> Self {
        Self::Unadmitted(Arc::new(Vec::new()))
    }

    fn len(&self) -> usize {
        match self {
            Self::Unadmitted(entries) => entries.len(),
            Self::Admitted(admitted) => admitted.entries.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get(&self, name: &str) -> Option<CombineOp> {
        match self {
            Self::Unadmitted(entries) => entries
                .binary_search_by(|(k, _)| k.as_str().cmp(name))
                .ok()
                .map(|i| entries[i].1),
            Self::Admitted(admitted) => admitted
                .entries
                .binary_search_by(|(k, _, _)| k.as_str().cmp(name))
                .ok()
                .map(|i| admitted.entries[i].1),
        }
    }

    fn iter(&self) -> OverridesIter<'_> {
        match self {
            Self::Unadmitted(entries) => OverridesIter::Unadmitted(entries.iter()),
            Self::Admitted(admitted) => OverridesIter::Admitted(admitted.entries.iter()),
        }
    }

    fn as_mutable_vec(&mut self) -> &mut Vec<(String, CombineOp)> {
        if let Self::Admitted(admitted) = self {
            let entries: Vec<(String, CombineOp)> = admitted
                .entries
                .iter()
                .map(|(k, op, _)| (k.clone(), *op))
                .collect();
            *self = Self::Unadmitted(Arc::new(entries));
        }
        let Self::Unadmitted(arc) = self else {
            unreachable!("converted to Unadmitted");
        };
        Arc::make_mut(arc)
    }

    fn insert(&mut self, name: String, op: CombineOp) {
        let entries = self.as_mutable_vec();
        match entries.binary_search_by(|(k, _)| k.as_str().cmp(name.as_str())) {
            Ok(idx) => entries[idx].1 = op,
            Err(idx) => entries.insert(idx, (name, op)),
        }
    }

    fn remove(&mut self, name: &str) {
        if self.get(name).is_none() {
            return;
        }
        let entries = self.as_mutable_vec();
        if let Ok(idx) = entries.binary_search_by(|(k, _)| k.as_str().cmp(name)) {
            entries.remove(idx);
        }
    }
}

pub(crate) enum OverridesIter<'a> {
    Unadmitted(std::slice::Iter<'a, (String, CombineOp)>),
    Admitted(std::slice::Iter<'a, (String, CombineOp, AllocationOwner)>),
}

impl<'a> Iterator for OverridesIter<'a> {
    type Item = (&'a str, CombineOp);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Unadmitted(iter) => iter.next().map(|(k, op)| (k.as_str(), *op)),
            Self::Admitted(iter) => iter.next().map(|(k, op, _)| (k.as_str(), *op)),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Unadmitted(iter) => iter.size_hint(),
            Self::Admitted(iter) => iter.size_hint(),
        }
    }
}

impl ExactSizeIterator for OverridesIter<'_> {}

const OHLCV_DEFAULTS: [(&str, CombineOp); 5] = [
    ("open", CombineOp::Keep), ("high", CombineOp::Max), ("low", CombineOp::Min),
    ("close", CombineOp::Replace), ("volume", CombineOp::Sum),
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
        Self {
            default: CombineOp::Replace,
            ohlcv_defaults: true,
            overrides: Overrides::empty(),
            options: ReductionOptions::default(),
        }
    }

    /// A literal spec with a default aggregator and per-column overrides.
    pub fn new(default: CombineOp, by_name: impl IntoIterator<Item = (String, CombineOp)>) -> Self {
        let mut overrides = Overrides::empty();
        for (name, op) in by_name {
            overrides.insert(name, op);
        }
        AggSpec {
            default,
            ohlcv_defaults: false,
            overrides,
            options: ReductionOptions::default(),
        }
    }

    /// Override (or add) a column's aggregator.
    pub fn set(&mut self, name: impl Into<String>, op: CombineOp) {
        self.overrides.insert(name.into(), op);
    }

    pub(crate) fn overrides_len(&self) -> usize {
        self.overrides.len()
    }

    pub(crate) fn sorted_overrides(&self) -> OverridesIter<'_> {
        self.overrides.iter()
    }

    pub(crate) fn from_admitted_overrides(
        default: CombineOp,
        ohlcv_defaults: bool,
        options: ReductionOptions,
        admitted: AdmittedArc<AdmittedOverrides>,
    ) -> Self {
        Self {
            default,
            ohlcv_defaults,
            overrides: Overrides::Admitted(admitted),
            options,
        }
    }

    /// Return a clone of this spec whose override storage is admitted on `scope`.
    pub(crate) fn admitted_in(&self, scope: &mut BudgetScope<'_>) -> Result<Self> {
        let overrides = match &self.overrides {
            Overrides::Admitted(admitted) => {
                admitted.owner().admit_in(scope)?;
                admitted.admit_in(scope)?;
                Overrides::Admitted(admitted.clone())
            }
            Overrides::Unadmitted(entries) if entries.is_empty() => Overrides::empty(),
            Overrides::Unadmitted(entries) => {
                let pairs = entries.iter().map(|(k, op)| (k.as_str(), *op));
                Overrides::Admitted(AdmittedOverrides::from_pairs(pairs, scope)?)
            }
        };
        Ok(Self {
            default: self.default,
            ohlcv_defaults: self.ohlcv_defaults,
            overrides,
            options: self.options,
        })
    }

    pub(crate) fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        match &self.overrides {
            Overrides::Admitted(admitted) => {
                admitted.owner().admit_in(scope)?;
                admitted.admit_in(scope)
            }
            Overrides::Unadmitted(entries) if entries.is_empty() => Ok(()),
            Overrides::Unadmitted(entries) => {
                let pairs = entries.iter().map(|(k, op)| (k.as_str(), *op));
                let _ = AdmittedOverrides::from_pairs(pairs, scope)?;
                Ok(())
            }
        }
    }

    /// Output dtype of aggregating a column with `name` and `raw` dtype.
    pub(crate) fn result_dtype(&self, name: &str, raw: DType) -> DType {
        self.op_for(name).result_dtype(raw)
    }

    /// Project a 0-row raw frame to its aggregated output dtypes.
    pub(crate) fn empty_aggregate_frame(
        &self,
        source: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        self.retype_empty_frame(source, source, budget)
    }

    /// Retype a 0-row `target` frame using the raw input column dtypes from `raw_schema`.
    pub(crate) fn retype_empty_frame(
        &self,
        raw_schema: &DataFrame,
        target: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let mut output = target.try_clone_in_budget(budget)?;
        for (name, column) in raw_schema.names().iter().zip(raw_schema.columns()) {
            let dtype = self.result_dtype(name, column.dtype());
            if dtype != column.dtype() {
                output.set_column_in_budget(name, Column::na_of(dtype, 0)?, budget)?;
            }
        }
        let mut scope = budget.scope();
        output.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok(output)
    }

    /// Explicit per-column assignments.
    #[doc(hidden)]
    pub fn override_names(&self) -> impl Iterator<Item = &str> {
        self.overrides.iter().map(|(name, _)| name)
    }

    /// Preserve the source operation for each column the data rename changed.
    pub(crate) fn renamed(&self, before: &[String], after: &[String]) -> AggSpec {
        let changed = || before.iter().zip(after).filter(|(old, new)| old != new);
        let mut spec = self.clone();
        for (old, _) in changed() {
            spec.overrides.remove(old);
        }
        for (old, new) in changed() {
            spec.set(new.clone(), self.op_for(old));
        }
        spec
    }

    /// Keep per-column assignments for data columns that survive a projection.
    #[doc(hidden)]
    pub fn retain_columns(&mut self, frame: &DataFrame) {
        self.retain_overrides(|name| frame.has_column(name));
    }

    fn retain_overrides(&mut self, keep: impl Fn(&str) -> bool) {
        if !self.overrides.is_empty() && self.overrides.iter().any(|(name, _)| !keep(name)) {
            self.overrides.as_mutable_vec().retain(|(name, _)| keep(name));
        }
    }

    /// The aggregator for a column (the default if unset).
    pub fn op_for(&self, name: &str) -> CombineOp {
        self.overrides.get(name).unwrap_or_else(|| {
            if self.ohlcv_defaults {
                OHLCV_DEFAULTS.into_iter().find_map(|(key, op)| (key == name).then_some(op))
                    .unwrap_or(self.default)
            } else {
                self.default
            }
        })
    }

    /// Whether both specs assign the same effective aggregator to every given
    /// data column and use the same reduction options.
    #[doc(hidden)]
    pub fn equivalent_for(&self, other: &Self, names: &[String]) -> bool {
        self.options == other.options
            && names.iter().all(|name| self.op_for(name) == other.op_for(name))
    }

    /// Check every column of `df` against the support table
    /// ([`CombineOp::supports`]) before any period is aggregated — a frame whose
    /// spec asks for, say, the `max` of a `str` column is rejected up front, by
    /// `cumulate` and by a `time_frame` frame's construction alike.
    #[doc(hidden)]
    pub fn check(&self, frame: &DataFrame) -> std::result::Result<(), TimeError> {
        if let Some(name) = self.override_names().filter(|&name| !frame.has_column(name)).min() {
            return Err(TimeError::MissingOverrideColumn { column: name.to_owned() });
        }
        for (name, col) in frame.names().iter().zip(frame.columns()) {
            check_aggregation_dtype(self.op_for(name), name, col.dtype())?;
        }
        Ok(())
    }
}

pub(crate) fn check_aggregation_dtype(op: CombineOp, name: &str, dtype: DType) -> Result<()> {
    if !op.supports(dtype) {
        return Err(VolasError::DType(format!(
            "aggregation spec: cannot {} the {dtype} column {name:?}",
            op.name()
        )));
    }
    Ok(())
}

pub(crate) fn check_display_dtype(
    op: CombineOp,
    name: &str,
    raw: DType,
    display: DType,
) -> Result<()> {
    check_aggregation_dtype(op, name, raw)?;
    let expected = op.result_dtype(raw);
    if display != expected {
        return Err(VolasError::DType(format!(
            "aggregation spec: {} column {name:?} requires {expected}, got {display}",
            op.name()
        )));
    }
    Ok(())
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
        assert_eq!(spec.op_for("open"), CombineOp::Keep);
        assert_eq!(spec.op_for("volume"), CombineOp::Sum);
        assert_eq!(spec.op_for("anything"), CombineOp::Replace);
        spec.set("volume", CombineOp::Replace);
        assert_eq!(spec.op_for("volume"), CombineOp::Replace);
    }

    #[test]
    fn reduce_numeric_and_first_last() {
        let col = Column::f64(vec![3.0, 1.0, 4.0, 1.0]);
        let kept = [0, 1, 2, 3];
        assert_eq!(
            col.reduce_selection(CombineOp::Keep, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![3.0])
        );
        assert_eq!(
            col.reduce_selection(CombineOp::Replace, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![1.0])
        );
        assert_eq!(
            col.reduce_selection(CombineOp::Max, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![4.0])
        );
        assert_eq!(
            col.reduce_selection(CombineOp::Min, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![1.0])
        );
        assert_eq!(
            col.reduce_selection(CombineOp::Sum, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![9.0])
        );
    }

    #[test]
    fn an_integer_sum_never_wraps() {
        let col = Column::i64(vec![i64::MAX, 1]);
        let err = col.reduce_selection(CombineOp::Sum, &[0, 1], ReductionOptions::default()).unwrap_err();
        assert!(matches!(err, VolasError::Overflow(_)), "{err}");
        assert_eq!(col.reduce_selection(CombineOp::Sum, &[0], ReductionOptions::default()).unwrap(), Column::i64(vec![i64::MAX]));
    }

    #[test]
    fn sum_on_string_errors() {
        let col = Column::str(vec!["a".into(), "b".into()]);
        assert!(col.reduce_selection(CombineOp::Sum, &[0, 1], ReductionOptions::default()).is_err());
        // first/last still work on strings
        assert_eq!(
            col.reduce_selection(CombineOp::Keep, &[0, 1], ReductionOptions::default()).unwrap(),
            Column::str(vec!["a".into()])
        );
    }

    #[test]
    fn from_name_parses_all_and_rejects_unknown() {
        assert_eq!(CombineOp::from_name("first").unwrap(), CombineOp::Keep);
        assert_eq!(CombineOp::from_name("max").unwrap(), CombineOp::Max);
        assert_eq!(CombineOp::from_name("min").unwrap(), CombineOp::Min);
        assert_eq!(CombineOp::from_name("last").unwrap(), CombineOp::Replace);
        assert_eq!(CombineOp::from_name("sum").unwrap(), CombineOp::Sum);
        assert_eq!(CombineOp::from_name("count").unwrap(), CombineOp::Count);
        assert!(CombineOp::from_name("median").is_err());
    }

    #[test]
    fn reduce_over_i64_and_datetime_columns() {
        let ints = Column::i64(vec![3, 1, 4, 1]);
        assert_eq!(
            ints.reduce_selection(CombineOp::Max, &[0, 1, 2, 3], ReductionOptions::default()).unwrap(),
            Column::i64(vec![4])
        );
        assert_eq!(
            ints.reduce_selection(CombineOp::Min, &[0, 1, 2, 3], ReductionOptions::default()).unwrap(),
            Column::i64(vec![1])
        );
        assert_eq!(
            ints.reduce_selection(CombineOp::Sum, &[0, 1, 2, 3], ReductionOptions::default()).unwrap(),
            Column::i64(vec![9])
        );

        // Datetime max/min stay in the datetime dtype.
        let ts = Column::datetime(vec![100, 500, 200]).unwrap();
        assert_eq!(
            ts.reduce_selection(CombineOp::Max, &[0, 1, 2], ReductionOptions::default()).unwrap(),
            Column::datetime(vec![500]).unwrap()
        );
        assert_eq!(
            ts.reduce_selection(CombineOp::Min, &[0, 1, 2], ReductionOptions::default()).unwrap(),
            Column::datetime(vec![100]).unwrap()
        );

        // Sum on a bool column is a dtype error (hits the fallback arm).
        let flags = Column::bool(vec![true, false]);
        assert!(flags.reduce_selection(CombineOp::Sum, &[0, 1], ReductionOptions::default()).is_err());
    }

    #[test]
    fn reductions_skip_na_and_propagate_valid_nan() {
        use volas_core::Validity;
        let all = [0, 1, 2];
        // Default propagation keeps the NaN valid for every aggregate.
        let f = Column::f64(vec![1.0, f64::NAN, 3.0]);
        for agg in [CombineOp::Keep, CombineOp::Replace, CombineOp::Max, CombineOp::Min, CombineOp::Sum] {
            let out = f.reduce_selection(agg, &all, ReductionOptions::default()).unwrap();
            assert!(out.is_valid(0) && out.get_f64(0).is_nan(), "{agg:?}");
        }
        assert_eq!(f.reduce_selection(CombineOp::Keep, &[0, 2], ReductionOptions::default()).unwrap(), Column::f64(vec![1.0]));
        assert_eq!(f.reduce_selection(CombineOp::Replace, &[0, 2], ReductionOptions::default()).unwrap(), Column::f64(vec![3.0]));
        let s = Column::str_from_options([Some("a".into()), None]);
        assert_eq!(s.reduce_selection(CombineOp::Keep, &[0, 1], ReductionOptions::default()).unwrap(), Column::str(vec!["a".into()]));
        assert!(!s.reduce_selection(CombineOp::Keep, &[1], ReductionOptions::default()).unwrap().is_valid(0));
        let nan = Column::f64(vec![f64::NAN]);
        let out = nan.reduce_selection(CombineOp::Max, &[0], ReductionOptions::default()).unwrap();
        assert!(out.is_valid(0) && out.get_f64(0).is_nan(), "all NaN");
        // NA payload does not participate, and the integer dtype is preserved.
        let ints = Column::i64_with(vec![-5, 999, 2], Validity::from_valid_iter(3, [true, false, true]).unwrap()).unwrap();
        for (agg, expected) in [(CombineOp::Max, 2), (CombineOp::Min, -5), (CombineOp::Sum, -3)] {
            let out = ints.reduce_selection(agg, &all, ReductionOptions::default()).unwrap();
            assert_eq!(out, Column::i64(vec![expected]), "{agg:?}");
        }
        assert_eq!(ints.reduce_selection(CombineOp::Max, &[0, 2], ReductionOptions::default()).unwrap(), Column::i64(vec![2]));
        assert_eq!(Column::f32(vec![1.5, 2.0]).reduce_selection(CombineOp::Sum, &[0, 1], ReductionOptions::default()).unwrap(), Column::f32(vec![3.5]));
        assert_eq!(Column::i32(vec![4, -2]).reduce_selection(CombineOp::Min, &[0, 1], ReductionOptions::default()).unwrap(), Column::i32(vec![-2]));
        // the support table: a datetime has no sum
        let ts = Column::datetime(vec![100, 500]).unwrap();
        assert!(ts.reduce_selection(CombineOp::Sum, &[0, 1], ReductionOptions::default()).is_err());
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
        spec.set("sym", CombineOp::Max);
        assert!(matches!(
            spec.check(&df).unwrap_err(),
            TimeError::Core(VolasError::DType(msg)) if msg == "aggregation spec: cannot max the str column \"sym\""
        ));
    }

    #[test]
    fn batch_reductions_and_fine_ticks_apply_each_aggregator() {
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
        let expected = [
            [f64::NAN; 5],
            [2., 1., 9., 1., 19.],
            [2., 1., 9., 1., 19.],
            [2., 1., 7., 1., 10.],
            [2., 1., 9., 1., 19.],
            [2., 1., 9., 1., 0.],
        ];
        for (source, (col, count)) in cols.iter().zip([4, 4, 4, 3, 4, 3]).enumerate() {
            for (operation, agg) in [CombineOp::Keep, CombineOp::Replace, CombineOp::Max, CombineOp::Min, CombineOp::Sum, CombineOp::Count].into_iter().enumerate() {
                let batch = col.reduce_selection(agg, &[0, 1, 2, 3], ReductionOptions::default());
                let mut budget = volas_core::MemoryBudget::unbounded();
                let folded = (0..4).try_fold(
                    Cumulator::new(TimeFrame::Sec1, AggSpec::new(agg, [])),
                    |mut cum, r| {
                        cum.append(&one_row(col, r), &mut budget)?;
                        Ok::<_, TimeError>(cum)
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
                        if agg == CombineOp::Count {
                            assert_eq!(b.as_i64().unwrap(), [count]);
                            assert_eq!(fold.as_i64().unwrap(), [count]);
                            for output in [&b, &fold] {
                                assert_eq!(output.dtype(), DType::I64);
                                assert!(output.is_valid(0));
                            }
                        } else {
                            assert_ne!((col.dtype(), agg), (DType::Datetime, CombineOp::Sum));
                            let value = expected[source][operation];
                            for output in [&b, &fold] {
                                assert_eq!(output.dtype(), col.dtype());
                                assert!(output.is_valid(0));
                                if col.dtype() == DType::Datetime {
                                    assert_eq!(output.as_datetime().unwrap(), [value as i64]);
                                } else if value.is_nan() {
                                    assert!(output.get_f64(0).is_nan());
                                } else {
                                    assert_eq!(output.get_f64(0), value);
                                }
                            }
                        }
                    }
                    Err(error) => {
                        assert_eq!((col.dtype(), agg), (DType::Datetime, CombineOp::Sum));
                        assert!(matches!(error, VolasError::DType(_)));
                        assert!(matches!(folded, Err(TimeError::Core(VolasError::DType(_)))), "{agg:?} {}", col.dtype());
                    }
                }
            }
        }
    }

    #[test]
    fn default_spec_and_max_min_dtype_errors() {
        assert_eq!(AggSpec::default().op_for("open"), CombineOp::Keep);
        // Max / Min on a non-numeric column hit the dtype-error path (exercises name()).
        let flags = Column::bool(vec![true, false]);
        assert!(flags.reduce_selection(CombineOp::Max, &[0, 1], ReductionOptions::default()).is_err());
        assert!(flags.reduce_selection(CombineOp::Min, &[0, 1], ReductionOptions::default()).is_err());
    }
}

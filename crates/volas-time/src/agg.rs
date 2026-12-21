//! Typed aggregators for cumulation (replaces stock-pandas's Python callables).

use std::sync::Arc;

use volas_core::budget::{
    try_alloc_exact_string, try_alloc_exact_vec, MemoryBudget, MemoryReservation, OwnerDescriptor,
    TrackedHandle,
};
use volas_core::{
    Buffer, Column, CombineOp, DType, DataFrame, ReductionOptions, Result, StrBuffer, Validity,
    VolasError,
};

use crate::error::TimeError;

pub(crate) fn empty_column(dtype: DType, res: &mut MemoryReservation) -> Result<Column> {
    match dtype {
        DType::F64 => Column::from_f64_buffer(Buffer::empty(), Validity::dense()),
        DType::F32 => Column::from_f32_buffer(Buffer::empty(), Validity::dense()),
        DType::I64 => Column::from_i64_buffer(Buffer::empty(), Validity::dense()),
        DType::I32 => Column::from_i32_buffer(Buffer::empty(), Validity::dense()),
        DType::Bool => Column::from_bool_buffer(Buffer::empty(), Validity::dense()),
        DType::Datetime => Column::from_datetime_buffer(Buffer::empty(), Validity::dense()),
        DType::Utf8 => {
            let buf = StrBuffer::try_empty_cells_funded(0, res)?;
            Column::from_str_buffer(buf, Validity::dense())
        }
    }
}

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
    Admitted(TrackedHandle<AdmittedOverrides>),
}

#[derive(Debug)]
pub(crate) struct AdmittedOverrides {
    entries: Vec<(String, CombineOp)>,
}

impl AdmittedOverrides {
    pub(crate) fn from_pairs<'a>(
        pairs: impl ExactSizeIterator<Item = (&'a str, CombineOp)>,
        budget: &MemoryBudget,
    ) -> Result<TrackedHandle<Self>> {
        let mut res = budget.try_reserve(0, "aggregation overrides")?;
        let mut entries =
            try_alloc_exact_vec::<(String, CombineOp)>(pairs.len(), &mut res, "aggregation overrides")?;
        for (name, op) in pairs {
            let mut key = try_alloc_exact_string(name.len(), &mut res, "aggregation overrides")?;
            key.push_str(name);
            entries.push((key, op));
        }
        let chargeable = res.logical_bytes();
        TrackedHandle::try_new(Self { entries }, res, chargeable, "aggregation overrides")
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
                .binary_search_by(|(k, _)| k.as_str().cmp(name))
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
                .map(|(k, op)| (k.clone(), *op))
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
    Admitted(std::slice::Iter<'a, (String, CombineOp)>),
}

impl<'a> Iterator for OverridesIter<'a> {
    type Item = (&'a str, CombineOp);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Unadmitted(iter) | Self::Admitted(iter) => {
                iter.next().map(|(k, op)| (k.as_str(), *op))
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Unadmitted(iter) | Self::Admitted(iter) => iter.size_hint(),
        }
    }
}

impl ExactSizeIterator for OverridesIter<'_> {}

const OHLCV_DEFAULTS: [(&str, CombineOp); 5] = [
    ("open", CombineOp::Keep),
    ("high", CombineOp::Max),
    ("low", CombineOp::Min),
    ("close", CombineOp::Replace),
    ("volume", CombineOp::Sum),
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
        admitted: TrackedHandle<AdmittedOverrides>,
    ) -> Self {
        Self {
            default,
            ohlcv_defaults,
            overrides: Overrides::Admitted(admitted),
            options,
        }
    }

    /// Return a clone of this spec whose override storage is tracked on `budget`.
    pub(crate) fn admitted_on(&self, budget: &MemoryBudget) -> Result<Self> {
        let overrides = match &self.overrides {
            Overrides::Admitted(admitted) => Overrides::Admitted(admitted.clone()),
            Overrides::Unadmitted(entries) if entries.is_empty() => Overrides::empty(),
            Overrides::Unadmitted(entries) => {
                let pairs = entries.iter().map(|(k, op)| (k.as_str(), *op));
                Overrides::Admitted(AdmittedOverrides::from_pairs(pairs, budget)?)
            }
        };
        Ok(Self {
            default: self.default,
            ohlcv_defaults: self.ohlcv_defaults,
            overrides,
            options: self.options,
        })
    }

    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        if let Overrides::Admitted(admitted) = &self.overrides {
            out.try_reserve(1)
                .map_err(|_| VolasError::allocator_failure(1, "aggregation overrides"))?;
            out.push(admitted.descriptor());
        }
        Ok(())
    }

    /// Output dtype of aggregating a column with `name` and `raw` dtype.
    pub(crate) fn result_dtype(&self, name: &str, raw: DType) -> DType {
        self.op_for(name).result_dtype(raw)
    }

    /// Project a 0-row raw frame to its aggregated output dtypes.
    pub(crate) fn empty_aggregate_frame(
        &self,
        source: &DataFrame,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        self.retype_empty_frame(source, source, budget)
    }

    /// Retype a 0-row `target` frame using the raw input column dtypes from `raw_schema`.
    pub(crate) fn retype_empty_frame(
        &self,
        raw_schema: &DataFrame,
        target: &DataFrame,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        let mut output = target.try_clone_funded(budget)?;
        for (name, column) in raw_schema.names().iter().zip(raw_schema.columns()) {
            let dtype = self.result_dtype(name, column.dtype());
            if dtype != column.dtype() {
                let mut res = budget.try_reserve(0, "empty retyped column")?;
                let empty = empty_column(dtype, &mut res)?;
                drop(res);
                output.set_column_funded(name, empty, budget)?;
            }
        }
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
                OHLCV_DEFAULTS
                    .into_iter()
                    .find_map(|(key, op)| (key == name).then_some(op))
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
            && names
                .iter()
                .all(|name| self.op_for(name) == other.op_for(name))
    }

    /// Check every column of `df` against the support table
    /// ([`CombineOp::supports`]) before any period is aggregated — a frame whose
    /// spec asks for, say, the `max` of a `str` column is rejected up front, by
    /// `cumulate` and by a `time_frame` frame's construction alike.
    #[doc(hidden)]
    pub fn check(&self, frame: &DataFrame) -> std::result::Result<(), TimeError> {
        if let Some(name) = self
            .override_names()
            .filter(|&name| !frame.has_column(name))
            .min()
        {
            return Err(TimeError::MissingOverrideColumn {
                column: name.to_owned(),
            });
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

    fn reduce_sel(
        col: &Column,
        op: CombineOp,
        kept: &[usize],
        options: ReductionOptions,
    ) -> Result<Column> {
        col.reduce_selection_funded(op, kept, options, &MemoryBudget::tracked())
    }

    #[test]
    fn reduce_numeric_and_first_last() {
        let col = Column::f64(vec![3.0, 1.0, 4.0, 1.0]);
        let kept = [0, 1, 2, 3];
        assert_eq!(
            reduce_sel(&col, CombineOp::Keep, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![3.0])
        );
        assert_eq!(
            reduce_sel(&col, CombineOp::Replace, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![1.0])
        );
        assert_eq!(
            reduce_sel(&col, CombineOp::Max, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![4.0])
        );
        assert_eq!(
            reduce_sel(&col, CombineOp::Min, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![1.0])
        );
        assert_eq!(
            reduce_sel(&col, CombineOp::Sum, &kept, ReductionOptions::default()).unwrap(),
            Column::f64(vec![9.0])
        );
    }

    #[test]
    fn an_integer_sum_never_wraps() {
        let col = Column::i64(vec![i64::MAX, 1]);
        let err =
            reduce_sel(&col, CombineOp::Sum, &[0, 1], ReductionOptions::default()).unwrap_err();
        assert!(matches!(err, VolasError::Overflow(_)), "{err}");
        assert_eq!(
            reduce_sel(&col, CombineOp::Sum, &[0], ReductionOptions::default()).unwrap(),
            Column::i64(vec![i64::MAX])
        );
    }

    #[test]
    fn sum_on_string_errors() {
        let col = Column::str(vec!["a".into(), "b".into()]);
        assert!(reduce_sel(&col, CombineOp::Sum, &[0, 1], ReductionOptions::default()).is_err());
        // first/last still work on strings
        assert_eq!(
            reduce_sel(&col, CombineOp::Keep, &[0, 1], ReductionOptions::default()).unwrap(),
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
            reduce_sel(&ints, CombineOp::Max, &[0, 1, 2, 3], ReductionOptions::default()).unwrap(),
            Column::i64(vec![4])
        );
        assert_eq!(
            reduce_sel(&ints, CombineOp::Min, &[0, 1, 2, 3], ReductionOptions::default()).unwrap(),
            Column::i64(vec![1])
        );
        assert_eq!(
            reduce_sel(&ints, CombineOp::Sum, &[0, 1, 2, 3], ReductionOptions::default()).unwrap(),
            Column::i64(vec![9])
        );

        // Datetime max/min stay in the datetime dtype.
        let ts = Column::datetime(vec![100, 500, 200]).unwrap();
        assert_eq!(
            reduce_sel(&ts, CombineOp::Max, &[0, 1, 2], ReductionOptions::default()).unwrap(),
            Column::datetime(vec![500]).unwrap()
        );
        assert_eq!(
            reduce_sel(&ts, CombineOp::Min, &[0, 1, 2], ReductionOptions::default()).unwrap(),
            Column::datetime(vec![100]).unwrap()
        );

        // Sum on a bool column is a dtype error (hits the fallback arm).
        let flags = Column::bool(vec![true, false]);
        assert!(reduce_sel(&flags, CombineOp::Sum, &[0, 1], ReductionOptions::default()).is_err());
    }

    #[test]
    fn reductions_skip_na_and_propagate_valid_nan() {
        use volas_core::Validity;
        let all = [0, 1, 2];
        // Default propagation keeps the NaN valid for every aggregate.
        let f = Column::f64(vec![1.0, f64::NAN, 3.0]);
        for agg in [
            CombineOp::Keep,
            CombineOp::Replace,
            CombineOp::Max,
            CombineOp::Min,
            CombineOp::Sum,
        ] {
            let out = reduce_sel(&f, agg, &all, ReductionOptions::default()).unwrap();
            assert!(out.is_valid(0) && out.get_f64(0).is_nan(), "{agg:?}");
        }
        assert_eq!(
            reduce_sel(&f, CombineOp::Keep, &[0, 2], ReductionOptions::default()).unwrap(),
            Column::f64(vec![1.0])
        );
        assert_eq!(
            reduce_sel(&f, CombineOp::Replace, &[0, 2], ReductionOptions::default()).unwrap(),
            Column::f64(vec![3.0])
        );
        let s = Column::str_with(
            vec!["a".into(), String::new()],
            Validity::from_valid_iter(2, [true, false]).unwrap(),
        )
        .unwrap();
        assert_eq!(
            reduce_sel(&s, CombineOp::Keep, &[0, 1], ReductionOptions::default()).unwrap(),
            Column::str(vec!["a".into()])
        );
        assert!(!reduce_sel(&s, CombineOp::Keep, &[1], ReductionOptions::default())
            .unwrap()
            .is_valid(0));
        let nan = Column::f64(vec![f64::NAN]);
        let out = reduce_sel(&nan, CombineOp::Max, &[0], ReductionOptions::default()).unwrap();
        assert!(out.is_valid(0) && out.get_f64(0).is_nan(), "all NaN");
        // NA payload does not participate, and the integer dtype is preserved.
        let ints = Column::i64_with(
            vec![-5, 999, 2],
            Validity::from_valid_iter(3, [true, false, true]).unwrap(),
        )
        .unwrap();
        for (agg, expected) in [
            (CombineOp::Max, 2),
            (CombineOp::Min, -5),
            (CombineOp::Sum, -3),
        ] {
            let out = reduce_sel(&ints, agg, &all, ReductionOptions::default()).unwrap();
            assert_eq!(out, Column::i64(vec![expected]), "{agg:?}");
        }
        assert_eq!(
            reduce_sel(&ints, CombineOp::Max, &[0, 2], ReductionOptions::default()).unwrap(),
            Column::i64(vec![2])
        );
        assert_eq!(
            reduce_sel(
                &Column::f32(vec![1.5, 2.0]),
                CombineOp::Sum,
                &[0, 1],
                ReductionOptions::default()
            )
            .unwrap(),
            Column::f32(vec![3.5])
        );
        assert_eq!(
            reduce_sel(
                &Column::i32(vec![4, -2]),
                CombineOp::Min,
                &[0, 1],
                ReductionOptions::default()
            )
            .unwrap(),
            Column::i32(vec![-2])
        );
        // the support table: a datetime has no sum
        let ts = Column::datetime(vec![100, 500]).unwrap();
        assert!(reduce_sel(&ts, CombineOp::Sum, &[0, 1], ReductionOptions::default()).is_err());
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
            Column::i64_with(
                vec![2, 0, 7, 1],
                Validity::from_valid_iter(4, [true, false, true, true]).unwrap(),
            )
            .unwrap(),
            Column::i32(vec![2, 9, 7, 1]),
            Column::datetime_with(
                vec![2, 9, 0, 1],
                Validity::from_valid_iter(4, [true, true, false, true]).unwrap(),
            )
            .unwrap(),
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
            for (operation, agg) in [
                CombineOp::Keep,
                CombineOp::Replace,
                CombineOp::Max,
                CombineOp::Min,
                CombineOp::Sum,
                CombineOp::Count,
            ]
            .into_iter()
            .enumerate()
            {
                let batch = reduce_sel(col, agg, &[0, 1, 2, 3], ReductionOptions::default());
                let mut budget = MemoryBudget::tracked();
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
                        assert!(
                            matches!(folded, Err(TimeError::Core(VolasError::DType(_)))),
                            "{agg:?} {}",
                            col.dtype()
                        );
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
        assert!(reduce_sel(&flags, CombineOp::Max, &[0, 1], ReductionOptions::default()).is_err());
        assert!(reduce_sel(&flags, CombineOp::Min, &[0, 1], ReductionOptions::default()).is_err());
    }
}

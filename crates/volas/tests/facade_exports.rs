//! Verify that every public `volas-core`, `volas-compute`, and `volas-time` type
//! referenced in signatures of facade-re-exported items is reachable through `volas::`.

use std::any::type_name;

fn name<T: ?Sized>() -> &'static str {
    type_name::<T>()
}

#[test]
fn facade_reexports_all_signature_types() {
    let names = [
        // Core types re-exported at the facade root
        name::<volas::AdmittedPlan>(),
        name::<volas::AdmittedWorkspace>(),
        name::<volas::ArithOp>(),
        name::<volas::BinOp>(),
        name::<volas::Bitmap>(),
        name::<volas::BitmapView<'static>>(),
        name::<volas::BoolOp>(),
        name::<volas::BoolReduction>(),
        name::<volas::BudgetScope<'static>>(),
        name::<volas::Buffer<f64>>(),
        name::<volas::CastTarget<'static>>(),
        name::<volas::CellKey<'static>>(),
        name::<volas::CellReplacement<'static, fn(usize) -> bool>>(),
        name::<volas::CellWrite>(),
        name::<volas::CellWrites<'static>>(),
        name::<volas::Civil>(),
        name::<volas::ClipBound>(),
        name::<volas::Clock>(),
        name::<volas::CmpOp>(),
        name::<volas::Column>(),
        name::<volas::ColumnIdentity>(),
        name::<volas::ColumnOp>(),
        name::<volas::ColumnOpPlan>(),
        name::<volas::ColumnView<'static>>(),
        name::<volas::CombineOp>(),
        name::<volas::DType>(),
        name::<volas::DataFrame>(),
        name::<volas::DatetimeField>(),
        name::<volas::DatetimeName>(),
        name::<volas::DatetimePredicate>(),
        name::<volas::DuplicateKeep>(),
        name::<volas::FloatFacts>(),
        name::<volas::FloatNaNMode>(),
        name::<volas::FoldPlan<'static, 'static>>(),
        name::<volas::FrameSlicePlan<'static>>(),
        name::<volas::Index>(),
        name::<volas::IndexKind>(),
        name::<volas::IndicatorOptions>(),
        name::<volas::InputFact>(),
        name::<volas::IntBound>(),
        name::<volas::IoFailure>(),
        name::<volas::Label>(),
        name::<volas::Lifetime>(),
        name::<volas::LosslessCast<'static>>(),
        name::<volas::MaterializationPlan>(),
        name::<volas::MemoryBudget>(),
        name::<volas::NanPolicy>(),
        name::<volas::NumericSlice>(),
        name::<volas::Operand<'static>>(),
        name::<volas::Placement>(),
        name::<volas::PlanSlot>(),
        name::<volas::QuantileInterpolation>(),
        name::<volas::RangeLabels>(),
        name::<volas::RankMethod>(),
        name::<volas::Reduction>(),
        name::<volas::ReductionOptions>(),
        name::<volas::Replacement>(),
        name::<volas::Result<()>>(),
        name::<volas::Rounding>(),
        name::<volas::RowGroups>(),
        name::<volas::RowStride>(),
        name::<volas::Scalar>(),
        name::<volas::Series>(),
        name::<volas::SliceBound>(),
        name::<volas::SliceMode>(),
        name::<volas::SortOptions>(),
        name::<volas::StrBuffer>(),
        name::<volas::Tz>(),
        name::<volas::TzCursor<'static>>(),
        name::<volas::LiveFrame>(),
        name::<volas::CachedColumn>(),
        name::<volas::ResolvedColumn>(),
        name::<volas::UnaryOp>(),
        name::<volas::Validity>(),
        name::<volas::ValueConflict>(),
        name::<volas::VolasError>(),
        name::<volas::ZoneRules>(),
        // Directive types reachable through volas::directive
        {
            fn _check<T: volas::directive::Render>() {}
            let _ = _check::<volas::directive::Ast>;
            "volas::directive::Render"
        },
        // Time types reachable through volas::time
        name::<volas::time::Agg>(),
        name::<volas::time::AggSpec>(),
        name::<volas::time::AggSpecSnapshot>(),
        name::<volas::time::Cumulator>(),
        name::<volas::time::FoldOutcome>(),
        name::<volas::time::FormingBar>(),
        name::<volas::time::FormingBarSnapshot<'static>>(),
        name::<volas::time::RestoredOpenMeta<'static>>(),
        name::<volas::time::Span>(),
        name::<volas::time::TimeFrame>(),
        // Compute types reachable through volas::compute
        name::<volas::compute::indicators::BollLine>(),
        name::<volas::compute::indicators::CdpLine>(),
        name::<volas::compute::indicators::IchimokuLine>(),
        name::<volas::compute::indicators::KdjLine>(),
        name::<volas::compute::indicators::LinregLine>(),
        name::<volas::compute::indicators::MikeLine>(),
        name::<volas::compute::indicators::Momentum>(),
        name::<volas::compute::indicators::PivotLine>(),
        name::<volas::compute::window::EwmMetric>(),
        name::<volas::compute::window::WindowMetric>(),
        name::<volas::compute::window::WindowRequest>(),
    ];
    assert!(names.iter().all(|n| !n.is_empty()));

    // Trait bound checks for volas::ColumnExport and volas::Element
    fn accepts_column_export<E: volas::ColumnExport>(_col: volas::Column, _export: E) {}
    let _ = accepts_column_export::<DummyExport>;
    fn accepts_element<E: volas::Element>() {}
    accepts_element::<f64>();
    accepts_element::<i64>();
}

struct DummyExport;

impl volas::ColumnExport for DummyExport {
    type Output = ();
    fn f64(self, _: volas::Buffer<f64>, _: &volas::Validity) {}
    fn f32(self, _: volas::Buffer<f32>, _: &volas::Validity) {}
    fn i64(self, _: volas::Buffer<i64>, _: &volas::Validity) {}
    fn i32(self, _: volas::Buffer<i32>, _: &volas::Validity) {}
    fn bool(self, _: volas::Buffer<bool>, _: &volas::Validity) {}
    fn str(self, _: &volas::StrBuffer, _: &volas::Validity) {}
    fn datetime(self, _: volas::Buffer<i64>, _: &volas::Validity) {}
}

#[test]
fn facade_column_reduce_bool_is_callable() {
    let col = volas::Column::bool_from_options([Some(false), None, Some(true)]);
    assert_eq!(col.reduce_bool(volas::BoolReduction::Any, true), volas::Scalar::Bool(true));
    assert_eq!(col.reduce_bool(volas::BoolReduction::All, true), volas::Scalar::Bool(false));
    assert_eq!(col.reduce_bool(volas::BoolReduction::All, false), volas::Scalar::Bool(false));
}

use std::ptr::NonNull;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi, to_ffi};
use arrow_array::{Array, BooleanArray, Int64Array, UInt64Array};
use arrow_buffer::{Buffer, ScalarBuffer};
use volas_arrow::{ArrowColumnImport, ArrowInput, BudgetImportOptions, column_to_c_data_in};
use volas_core::{Column, ColumnView, FloatNaNMode, MemoryBudget, Validity, VolasError};

const BORROW: BudgetImportOptions = BudgetImportOptions { copy: false, nan_to_na: FloatNaNMode::Preserve };

fn take(array: &impl Array) -> ArrowInput {
    let (mut raw, schema) = to_ffi(&array.to_data()).unwrap();
    // SAFETY: both are live C Data handles exported from this array.
    unsafe {
        ArrowInput::from_c_capsules(
            (&mut raw as *mut FFI_ArrowArray).cast(),
            (&schema as *const FFI_ArrowSchema).cast(),
        )
    }.unwrap()
}

fn import(input: ArrowInput, options: BudgetImportOptions, budget: &mut MemoryBudget) -> Column {
    let mut scope = budget.scope();
    let mut chunks = ArrowColumnImport::new(options, &scope);
    chunks.push(input).unwrap();
    let column = chunks.finish(&mut scope).unwrap();
    scope.commit();
    column
}

#[test]
fn chunked_unsigned_membership_preserves_integer_precision_and_missingness() {
    let boundary = 1u64 << 63;
    let mut budget = MemoryBudget::host_default();
    let targets = Column::f64_with(
        vec![boundary as f64, (boundary + 2048) as f64, (u64::MAX as u128 + 1) as f64, 0.0, f64::NAN],
        Validity::from_valid_iter(5, [true, true, true, false, true]).unwrap(),
    ).unwrap();

    // Inexact wide unsigned integers outside i64 must return PrecisionLoss (locked A.0/A.2 contract).
    {
        let mut scope = budget.scope();
        let mut chunks = ArrowColumnImport::new(BORROW, &scope);
        chunks.push(take(&UInt64Array::from(vec![Some(boundary + 1), None]))).unwrap();
        chunks.push(take(&UInt64Array::from(vec![Some(boundary + 2048), Some(u64::MAX)]))).unwrap();
        let err = chunks.with_membership(&mut scope, |inputs, budget| targets.isin_many(inputs, budget)).unwrap_err();
        assert!(matches!(err, VolasError::PrecisionLoss(_)), "expected PrecisionLoss, got {err:?}");
    }

    // Exact binary64 unsigned integers and missing values match without narrowing.
    let mut scope = budget.scope();
    let mut chunks = ArrowColumnImport::new(BORROW, &scope);
    chunks.push(take(&UInt64Array::from(vec![Some(boundary + 2048), None]))).unwrap();
    chunks.push(take(&UInt64Array::from(vec![Some(u64::MAX - 2047)]))).unwrap();
    let matches = chunks.with_membership(&mut scope, |inputs, budget| targets.isin_many(inputs, budget)).unwrap();

    assert_eq!(matches.as_bool().unwrap(), [false, true, false, true, false]);
    assert_eq!(matches.null_count(), 0);
    scope.commit();
}

struct Producer {
    values: [i64; 3],
    releases: Arc<AtomicUsize>,
}

impl Drop for Producer {
    fn drop(&mut self) {
        self.releases.fetch_add(1, Ordering::Relaxed);
    }
}

fn producer_buffer(releases: &Arc<AtomicUsize>) -> Buffer {
    let owner = Arc::new(Producer { values: [10, 20, 30], releases: releases.clone() });
    let pointer = NonNull::from(&owner.values[0]).cast::<u8>();
    // SAFETY: the Arrow owner contains all three initialized immutable values.
    unsafe { Buffer::from_custom_allocation(pointer, size_of::<[i64; 3]>(), owner) }
}

fn producer_input(releases: &Arc<AtomicUsize>) -> ArrowInput {
    take(&Int64Array::new(ScalarBuffer::new(producer_buffer(releases), 0, 3), None))
}

#[test]
fn numeric_view_retains_the_producer_and_its_debit() {
    let releases = Arc::new(AtomicUsize::new(0));
    let mut budget = MemoryBudget::host_default();
    let column = import(producer_input(&releases), BORROW, &mut budget);
    let ColumnView::I64(values, _) = column.view() else { panic!("expected Arrow int64") };
    assert!(values.is_borrowed());
    let view = column.clone();
    drop(column);
    assert_eq!(releases.load(Ordering::Relaxed), 0);
    assert!(budget.committed() >= size_of::<[i64; 3]>() as u128);
    assert_eq!(view.as_i64().unwrap(), &[10, 20, 30]);
    drop(view);
    assert_eq!(releases.load(Ordering::Relaxed), 1);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn copied_input_can_release_its_producer_independently() {
    let releases = Arc::new(AtomicUsize::new(0));
    let mut budget = MemoryBudget::host_default();
    let column = import(producer_input(&releases), BudgetImportOptions { copy: true, ..BORROW }, &mut budget);
    assert_eq!(releases.load(Ordering::Relaxed), 1);
    let ColumnView::I64(values, _) = column.view() else { panic!("expected copied int64") };
    assert!(!values.is_borrowed());
    assert_eq!(values.as_slice(), &[10, 20, 30]);
}

#[test]
fn a_refused_later_chunk_releases_each_producer_once() {
    let releases = Arc::new(AtomicUsize::new(0));
    let mut budget = MemoryBudget::host_default();
    let before = budget.committed();
    {
        let scope = budget.scope();
        let mut chunks = ArrowColumnImport::new(BORROW, &scope);
        chunks.push(producer_input(&releases)).unwrap();
        let bad = take(&UInt64Array::new(ScalarBuffer::new(producer_buffer(&releases), 0, 3), None));
        assert!(matches!(chunks.push(bad), Err(VolasError::DType(_))));
        assert_eq!(releases.load(Ordering::Relaxed), 1);
    }
    assert_eq!(releases.load(Ordering::Relaxed), 2);
    assert_eq!(budget.committed(), before);
}

#[test]
fn bitmap_export_refusal_preserves_budget_and_existing_c_data() {
    let mut budget = MemoryBudget::with_cap(Some(4096));
    let dense = Column::bool(vec![true, false]);
    let (earlier, schema) = column_to_c_data_in(&dense, &mut budget).unwrap();
    let before = budget.committed();
    let nullable = Column::bool_with(
        vec![true; 65_536], Validity::from_valid_iter(65_536, (0..65_536).map(|row| row != 1)).unwrap(),
    ).unwrap();
    let failure = column_to_c_data_in(&nullable, &mut budget);
    assert!(matches!(failure, Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), before);
    assert!(nullable.is_valid(0) && !nullable.is_valid(1));
    // SAFETY: the earlier export still owns its schema and array buffers.
    let data = unsafe { from_ffi(earlier, &schema) }.unwrap();
    let array = BooleanArray::from(data);
    assert!(array.value(0));
    assert!(!array.value(1));
    drop(array);
    drop(schema);
    assert_eq!(budget.committed(), 0);
    let mut roomy = MemoryBudget::host_default();
    let (array, schema) = column_to_c_data_in(&nullable, &mut roomy).unwrap();
    assert!(roomy.committed() >= 65_536 / 8);
    drop((array, schema));
    assert_eq!(roomy.committed(), 0);
}

//! Regression tests for position-vector admission under a tight `MemoryBudget`:
//! selected row positions stay charged for their entire lifetime until the
//! derived frame is built and the position buffer is dropped.

use std::mem::size_of;

use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
use volas_directive::live::{LiveFrame, RowSelection};

#[test]
fn positions_stay_charged_until_derived_frame_is_built() {
    const ROWS: usize = 256;
    const COUNT: usize = ROWS / 2;
    let pos_bytes = (COUNT * size_of::<usize>()) as u128;

    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..ROWS).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let live = LiveFrame::new(df).unwrap();

    // Measure peak bytes required to hold admitted positions while deriving the sub-frame.
    let mut ample = MemoryBudget::host_default();
    let ws = ample.workspace("selected row positions");
    let mut sample_positions = ws.vec::<usize>(COUNT).unwrap();
    for row in (0..ROWS).step_by(2) {
        sample_positions.try_push(row, &ws).unwrap();
    }
    let sample_derived = {
        let mut scope = ample.scope();
        scope.mark_transient();
        let out = live
            .select_rows(RowSelection::Positions(sample_positions.as_slice()), &mut scope)
            .unwrap();
        scope.commit();
        out
    };
    let derive_peak = ample.report().peak_committed_bytes;
    assert!(derive_peak > pos_bytes);
    drop(sample_positions);
    drop(sample_derived);
    assert_eq!(ample.report().committed_bytes, 0);

    // Under a tight cap equal to `derive_peak`, positions stay charged until dropped:
    // a concurrent allocation exceeding the remaining headroom is refused while live.
    let mut tight = MemoryBudget::with_cap(Some(derive_peak as u64));
    let ws = tight.workspace("selected row positions");
    let mut positions = ws.vec::<usize>(COUNT).unwrap();
    for row in (0..ROWS).step_by(2) {
        positions.try_push(row, &ws).unwrap();
    }
    let charged_positions = tight.report().committed_bytes;
    assert_eq!(charged_positions, pos_bytes);

    let headroom = (derive_peak - charged_positions) as usize;
    let err = tight
        .workspace("concurrent scratch")
        .vec::<u8>(headroom + 1)
        .unwrap_err();
    assert!(
        matches!(err, VolasError::Memory(_)),
        "expected Memory refusal while positions are live, got {err:?}"
    );
    assert_eq!(tight.report().committed_bytes, pos_bytes);

    let derived = {
        let mut scope = tight.scope();
        scope.mark_transient();
        let out = live
            .select_rows(RowSelection::Positions(positions.as_slice()), &mut scope)
            .unwrap();
        scope.commit();
        out
    };
    assert_eq!(derived.visible_view().height(), COUNT);

    // Positions remain charged until explicitly dropped after derivation.
    let live_with_positions = tight.report().committed_bytes;
    assert!(live_with_positions >= pos_bytes);
    let err_after_derive = tight
        .workspace("concurrent scratch")
        .vec::<u8>(headroom + 1)
        .unwrap_err();
    assert!(
        matches!(err_after_derive, VolasError::Memory(_)),
        "expected Memory refusal while positions remain live, got {err_after_derive:?}"
    );

    drop(positions);
    assert_eq!(tight.report().committed_bytes, live_with_positions - pos_bytes);

    drop(derived);
    assert_eq!(tight.report().committed_bytes, 0);

    // Once both positions and derived frame are dropped, the full cap is available again.
    let reclaimed = tight
        .workspace("concurrent scratch")
        .vec::<u8>(derive_peak as usize)
        .unwrap();
    drop(reclaimed);
    assert_eq!(tight.report().committed_bytes, 0);
}

#[test]
fn admitted_batch_positions_stay_charged_until_drop() {
    const COUNT: usize = 64;
    let pos_bytes = (COUNT * size_of::<usize>()) as u128;

    let tight = MemoryBudget::with_cap(Some(pos_bytes as u64));
    let ws = tight.workspace("position batch");
    let mut batch = ws.admit_batch(COUNT, pos_bytes).unwrap();
    let mut positions = batch
        .take_vec::<usize>(COUNT, "selected row positions")
        .unwrap();
    for i in 0..COUNT {
        positions.try_push(i, &ws).unwrap();
    }
    drop(batch);

    assert_eq!(tight.report().committed_bytes, pos_bytes);
    let err = tight.workspace("concurrent scratch").vec::<u8>(1).unwrap_err();
    assert!(
        matches!(err, VolasError::Memory(_)),
        "expected Memory refusal while batch-carved positions are live, got {err:?}"
    );

    drop(positions);
    assert_eq!(tight.report().committed_bytes, 0);
    let scratch = tight.workspace("concurrent scratch").vec::<u8>(1).unwrap();
    drop(scratch);
    assert_eq!(tight.report().committed_bytes, 0);
}

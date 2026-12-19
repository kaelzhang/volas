//! Resident storage and account rollback across budget ceilings.

#[path = "support/allocation.rs"]
mod allocation;
mod support;
use support::capped_budget;

use volas_core::{Column, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{AggSpec, Cumulator, FormingBar, TimeFrame};

const SEC: i64 = 1_000_000_000;
const MIN: i64 = 60 * SEC;

fn ohlcv_bars(ts: &[i64]) -> DataFrame {
    let n = ts.len();
    let vals = |base: f64| (0..n).map(|i| base + i as f64).collect::<Vec<f64>>();
    DataFrame::new(
        vec![
            "open".into(),
            "high".into(),
            "low".into(),
            "close".into(),
            "volume".into(),
        ],
        vec![
            Column::f64(vals(10.0)),
            Column::f64(vals(15.0)),
            Column::f64(vals(5.0)),
            Column::f64(vals(12.0)),
            Column::f64(vals(100.0)),
        ],
        Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

#[test]
fn resident_heap_bounded_by_committed_after_doubling_appends() {
    // Fixed constant slack for small non-column metadata shells (Arc headers, HashMap, Vec shells).
    const SHELL_SLACK: u128 = 8192;
    // 1026 rows forces geometric capacity doubling to 2048 elements across 5 f64 columns + 1 i64 index.
    let expected_doubled_floor: u128 = 6 * 2048 * 8;

    let ((fb, fb_handle, _fb_budget), fb_heap) = allocation::measure_net_live(|| {
        let (handle, mut budget) = capped_budget(1 << 24);
        let mut fb =
            FormingBar::from_bars(ohlcv_bars(&[0]), TimeFrame::Day1, AggSpec::ohlcv(), &mut budget)
                .unwrap();
        for i in 1..1026_i64 {
            let bar = ohlcv_bars(&[i * SEC]);
            fb.fold_bar(&bar, 0, &mut budget).unwrap();
            drop(bar);
        }
        (fb, handle, budget)
    });
    assert!(
        fb_handle.committed() >= expected_doubled_floor,
        "FormingBar committed ({}) must reflect doubled capacity (>= {expected_doubled_floor})",
        fb_handle.committed()
    );
    assert!(
        fb_heap <= fb_handle.committed() + SHELL_SLACK,
        "FormingBar resident heap ({fb_heap}) must not exceed committed ({}) + {SHELL_SLACK}",
        fb_handle.committed()
    );
    drop(fb);
    assert_eq!(fb_handle.committed(), 0);

    let ((cum, cum_handle, _cum_budget), cum_heap) = allocation::measure_net_live(|| {
        let (handle, mut budget) = capped_budget(1 << 24);
        let mut cum = Cumulator::new(TimeFrame::Min1, AggSpec::ohlcv());
        for i in 0..1027_i64 {
            let bar = ohlcv_bars(&[i * MIN]);
            cum.append(&bar, &mut budget).unwrap();
            drop(bar);
        }
        (cum, handle, budget)
    });
    assert!(
        cum_handle.committed() >= expected_doubled_floor,
        "Cumulator committed ({}) must reflect doubled closed capacity (>= {expected_doubled_floor})",
        cum_handle.committed()
    );
    assert!(
        cum_heap <= cum_handle.committed() + SHELL_SLACK,
        "Cumulator resident heap ({cum_heap}) must not exceed committed ({}) + {SHELL_SLACK}",
        cum_handle.committed()
    );
    drop(cum);
    assert_eq!(cum_handle.committed(), 0);
}

#[test]
fn multi_object_shared_cap_rejects_before_resident_heap_exceeds_cap() {
    const CAP: u64 = 600_000;
    const SHELL_SLACK: u128 = 8_192;

    let ((admitted, handle, _budget, rejected), resident_heap) = allocation::measure_net_live(|| {
        let (handle, mut budget) = capped_budget(CAP);
        let mut bars: Vec<FormingBar> = Vec::new();
        let mut rejected = false;
        'outer: for _ in 0..8 {
            let seed = ohlcv_bars(&[0]);
            let mut fb = match FormingBar::from_bars(
                seed,
                TimeFrame::Day1,
                AggSpec::ohlcv(),
                &mut budget,
            ) {
                Ok(fb) => fb,
                Err(volas_time::TimeError::Core(VolasError::Memory(_))) => {
                    rejected = true;
                    break 'outer;
                }
                Err(other) => panic!("unexpected error: {other:?}"),
            };
            for i in 1..1026_i64 {
                let step = ohlcv_bars(&[i * SEC]);
                match fb.fold_bar(&step, 0, &mut budget) {
                    Ok(_) => {}
                    Err(volas_time::TimeError::Core(VolasError::Memory(_))) => {
                        drop(step);
                        drop(fb);
                        rejected = true;
                        break 'outer;
                    }
                    Err(other) => panic!("unexpected error: {other:?}"),
                }
                drop(step);
            }
            bars.push(fb);
        }
        (bars, handle, budget, rejected)
    });

    assert!(
        rejected,
        "8 doubled FormingBars (~100 KB each) must be rejected under {CAP}-byte shared cap"
    );
    assert!(
        handle.committed() <= u128::from(CAP),
        "committed ({}) must stay within cap ({CAP})",
        handle.committed()
    );
    assert!(
        resident_heap <= u128::from(CAP) + SHELL_SLACK,
        "resident heap ({resident_heap}) must stay bounded by cap ({CAP}) + {SHELL_SLACK}"
    );
    drop(admitted);
    assert_eq!(handle.committed(), 0);
}

//! Fixed-width validity after live head compaction.

use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame};
use volas_directive::{LiveFrame, parse};

fn prices(rows: usize) -> DataFrame {
    DataFrame::new(
        vec!["close".to_owned()],
        vec![Column::f64((0..rows).map(|i| 10.0 + i as f64).collect())],
        None,
    )
    .unwrap()
}

fn assert_present_tail(live: &LiveFrame, name: &str, from: usize, average: bool) {
    let column = live.frame().column(name).unwrap();
    let cloned = column.clone();
    assert_eq!(column.null_count(), 0);
    assert_eq!(cloned.null_count(), 0);
    for row in 0..live.height() {
        let expected = (from + row) as f64 + if average { 9.5 } else { 10.0 };
        assert!(column.is_valid(row) && column.validity().is_valid(row));
        assert!(cloned.is_valid(row));
        assert_eq!(column.get_f64(row).to_bits(), expected.to_bits());
        assert_eq!(cloned.get_f64(row).to_bits(), expected.to_bits());
    }
}

#[test]
fn bounded_identity_compaction_keeps_every_value_present() {
    let mut budget = MemoryBudget::tracked();
    let live = LiveFrame::bounded(prices(512), 128, &["close + 0"], Default::default(), &mut budget)
        .unwrap();
    assert!(live.origin() > 0);
    assert_eq!(live.origin() + live.height(), 512);
    let name = live.frame().names().last().unwrap();
    assert_present_tail(&live, name, live.origin(), false);
}

#[test]
fn second_compaction_keeps_full_words_of_a_previously_nullable_cache() {
    let mut budget = MemoryBudget::tracked();
    let mut live = LiveFrame::new(prices(100)).unwrap();
    live.install_computed("average", (*parse("ma:2").unwrap()).clone(), Default::default(), &mut budget)
        .unwrap();
    assert!(!live.frame().column("average").unwrap().is_valid(0));
    live.compact_to(90, &mut budget).unwrap();
    assert_present_tail(&live, "average", 10, true);
    live.compact_to(79, &mut budget).unwrap();
    assert_present_tail(&live, "average", 21, true);
    assert!(live.frame().equals(live.try_clone(&mut budget).unwrap().frame()));
}

//! Unit tests for physical frame record serialization (`encode_record_funded` / `decode_record_funded`).

use super::DataFrame;
use crate::{Column, Index, IndexKind, MemoryBudget, Tz};

#[test]
fn named_timezone_record_preserves_the_immutable_rules_and_provenance() {
    let bytes = crate::tz::tests_tzif::fixture(0, &[], &[(3600, false, 0)], b"ONE\0", "");
    let zone = Tz::from_tzif("Test/Record", bytes, "fixture".into(), Some("2026b".into())).unwrap();
    let index = Index::new(Some("time".into()), IndexKind::Datetime(vec![0, 1].into(), zone.clone())).unwrap();
    let frame = DataFrame::new(vec!["flag".into()], vec![Column::bool(vec![true, false])], Some(index)).unwrap();
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "timezone record").unwrap();
    let mut record = Vec::new();
    frame.encode_record_funded(&mut record, &mut res).unwrap();
    let recovered = DataFrame::decode_record_funded(&record, &MemoryBudget::tracked()).unwrap();
    drop(record);
    drop(res);

    assert!(recovered.equals(&frame));
    assert_eq!(recovered.index().name(), Some("time"));
    assert_eq!(recovered.index().tz().offset_secs_at(0), 3600);
    let Tz::Named(actual) = recovered.index().tz() else { panic!("named timezone") };
    let Tz::Named(expected) = zone else { panic!("named timezone fixture") };
    assert_eq!(actual.bytes(), expected.bytes());
    assert_eq!(actual.source(), "fixture");
    assert_eq!(actual.version(), Some("2026b"));
}

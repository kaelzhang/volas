use volas_core::index::SharedIndex;
use volas_core::materialization::{AllocLayout, BufferLayout, Utf8BufferLayout, ValidityLayout, VecLayout};
use volas_core::{
    BudgetLedgerHandle, Column, ColumnView, DType, Element, Index, IndexKind, MemoryBudget, Series,
    StrBuffer, Tz, UnaryOp, VolasError,
};

fn buffer_bytes<T: Element>(n: usize) -> u128 { BufferLayout::<T>::new(n).exact_bytes().unwrap() }
fn utf8_buffer_bytes(rows: usize, payload: usize) -> u128 { Utf8BufferLayout::new(rows, payload).exact_bytes().unwrap() }
fn validity_bytes(n: usize) -> u128 { ValidityLayout::new(n).exact_bytes().unwrap() }
fn vec_bytes<T>(n: usize) -> u128 { VecLayout::<T>::new(n).exact_bytes().unwrap() }

#[test]
fn column_admission_exposes_named_operations() {
    let values = Column::i32(vec![3, 4, 5]);
    let op = UnaryOp::Shift { n: 1 };
    let short_h = BudgetLedgerHandle::with_cap(0);
    let mut short = short_h.open_budget();
    assert!(matches!(
        values.unary_in_budget(op, &mut short),
        Err(VolasError::Memory(message)) if message.message.contains("shifted values")
    ));
    assert_eq!(short_h.committed(), 0);

    let peak = (buffer_bytes::<i32>(3) + validity_bytes(3)) as u64;
    let too_small_h = BudgetLedgerHandle::with_cap(peak - 1);
    let mut too_small = too_small_h.open_budget();
    assert!(matches!(values.unary_in_budget(op, &mut too_small), Err(VolasError::Memory(_))));
    assert_eq!(too_small_h.committed(), 0);

    let exact_h = BudgetLedgerHandle::with_cap(peak);
    let mut exact = exact_h.open_budget();
    let output = values.unary_in_budget(op, &mut exact).unwrap();
    let ColumnView::I32(values, _) = output.view() else {
        panic!("shift must preserve int32");
    };
    assert_eq!(&values.as_slice()[1..], &[3, 4]);
    assert_eq!(output.validity_mask(true).unwrap(), [false, true, true]);
    assert_eq!(exact_h.committed(), u128::from(peak));
}

#[test]
fn series_drop_and_index_take_share_label_layout() {
    let name = || Some("labels".into());
    let zone = Tz::fixed(19_800).unwrap();
    let labels = ["élan", "", "日"];
    let text = StrBuffer::try_from_slices(labels.into_iter()).unwrap();
    let indexes = [
        Index::new(name(), IndexKind::Range { start: 10, len: 3 }).unwrap(),
        Index::integer_range(name(), 10, -2, 3).unwrap(),
        Index::new(name(), IndexKind::Int64(vec![10, -4, 7].into())).unwrap(),
        Index::new(name(), IndexKind::Str(text)).unwrap(),
        Index::new(name(), IndexKind::Datetime(vec![1, 10, 20].into(), zone.clone())).unwrap(),
    ];
    let wide = (1i64 << 53) + 1;
    for index in indexes {
        assert!(matches!(
            index.take_in_budget(&[0, 0], &mut MemoryBudget::tracked()),
            Err(VolasError::Value(message)) if message.contains("duplicate labels")
        ));
        assert!(matches!(
            index.take_in_budget(&[3], &mut MemoryBudget::tracked()),
            Err(VolasError::Index(message)) if message.contains("out of bounds")
        ));
        if matches!(index.kind(), IndexKind::Datetime(..)) {
            assert!(matches!(
                index.take_in_budget(&[1, 0], &mut MemoryBudget::tracked()),
                Err(VolasError::Value(message)) if message.contains("strictly increasing")
            ));
        }

        let index = SharedIndex::try_new(index).unwrap();
        let expected_values = [wide, -4, 7];
        for positions in [&[1, 2][..], &[0, 2], &[], &[0, 1, 2]] {
            let data = Column::i64_from_options(
                expected_values.iter().enumerate().map(|(i, &v)| positions.contains(&i).then_some(v)),
            );
            let series = Series::new(Some("values".into()), data, index.clone()).unwrap();
            let gathered = index.take_in_budget(positions, &mut MemoryBudget::tracked()).unwrap();
            let index_bytes = match index.kind() {
                IndexKind::Str(_) => {
                    (positions.len() + 1) * size_of::<i64>()
                        + positions.iter().map(|&i| labels[i].len()).sum::<usize>()
                }
                _ => positions.len() * size_of::<i64>(),
            };
            assert_eq!(gathered.slice_bytes(0, positions.len()), index_bytes as u128);

            let data_bytes = positions.len() * size_of::<i64>();
            let unchanged = positions.len() == series.len();
            let index_admitted = match index.kind() {
                IndexKind::Str(_) => {
                    let payload = positions.iter().map(|&i| labels[i].len()).sum::<usize>();
                    utf8_buffer_bytes(positions.len(), payload)
                }
                _ => buffer_bytes::<i64>(positions.len()),
            };
            let name_bytes = index.name().map_or(0, |n| n.len() as u128);
            let committed_expected = if unchanged {
                0
            } else {
                buffer_bytes::<i64>(positions.len()) + index_admitted + SharedIndex::BYTES + name_bytes
            };
            let peak = if unchanged {
                0
            } else {
                (committed_expected + vec_bytes::<usize>(positions.len())) as usize
            };
            if peak > 0 {
                let short_h = BudgetLedgerHandle::with_cap(peak as u64 - 1);
                let mut short = short_h.open_budget();
                assert!(matches!(series.drop_missing(&mut short), Err(VolasError::Memory(_))));
                assert_eq!(short_h.committed(), 0);
            }
            let exact_h = BudgetLedgerHandle::with_cap(peak as u64);
            let mut exact = exact_h.open_budget();
            let out = series.drop_missing(&mut exact).unwrap();
            assert_eq!(out.name(), series.name());
            assert_eq!(out.index().name(), index.name());
            assert!(out.index().label_eq(&gathered));
            for (row, &position) in positions.iter().enumerate() {
                assert_eq!(out.index().label_at(row), index.label_at(position));
            }
            if matches!(index.kind(), IndexKind::Datetime(..)) {
                assert!(matches!(out.index().kind(), IndexKind::Datetime(_, tz) if tz == &zone));
            }
            let expected = positions.iter().map(|&i| expected_values[i]).collect::<Vec<_>>();
            assert_eq!(out.data().dtype(), DType::I64);
            assert_eq!(out.data().as_i64().unwrap(), expected.as_slice());
            assert!(!out.data().has_missing());
            assert_eq!(out.data().storage_bytes(), data_bytes as u128);
            if unchanged {
                assert!(out.index().ptr_eq(&index));
                match (index.kind(), out.index().kind()) {
                    (IndexKind::Int64(before), IndexKind::Int64(after))
                    | (IndexKind::Datetime(before, _), IndexKind::Datetime(after, _)) => {
                        assert_eq!(before.as_ptr(), after.as_ptr());
                    }
                    (IndexKind::Str(before), IndexKind::Str(after)) => {
                        assert_eq!(before.buffers().0.as_ptr(), after.buffers().0.as_ptr());
                        assert_eq!(before.buffers().1.as_ptr(), after.buffers().1.as_ptr());
                    }
                    (IndexKind::Range { .. } | IndexKind::IntRange(_), _) => {}
                    _ => panic!("an unchanged selection keeps the index kind"),
                }
                assert_eq!(out.data().storage_identity(), series.data().storage_identity());
                assert_eq!(exact_h.committed(), 0);
            } else {
                assert_eq!(out.index().slice_bytes(0, out.len()), index_bytes as u128);
                assert_eq!(exact_h.committed(), committed_expected);
            }
        }
    }
}

#[test]
fn tz_localize_in_budget_charges_exact_single_buffer_and_frees_on_drop() {
    let n = 64usize;
    let stamps: Vec<i64> = (0..n).map(|i| 1_700_000_000_000_000_000 + (i as i64) * 1_000_000_000).collect();
    let naive = Index::new(None, IndexKind::Datetime(stamps.into(), Tz::Naive)).unwrap();
    let target = Tz::Offset(7200);
    let exact = buffer_bytes::<i64>(n);

    let short_h = BudgetLedgerHandle::with_cap((exact - 1) as u64);
    let mut short = short_h.open_budget();
    assert!(matches!(
        naive.tz_localize_in_budget(Some(target.clone()), &mut short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short_h.committed(), 0);

    let exact_h = BudgetLedgerHandle::with_cap(exact as u64);
    let mut exact_budget = exact_h.open_budget();
    let localized = naive.tz_localize_in_budget(Some(target), &mut exact_budget).unwrap();
    assert_eq!(exact_h.committed(), exact);
    assert_eq!(exact_h.report().peak_committed_bytes, exact);
    assert_eq!(localized.len(), n);
    drop(localized);
    assert_eq!(exact_h.committed(), 0);
}

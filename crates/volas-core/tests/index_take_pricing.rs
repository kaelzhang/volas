use volas_core::index::SharedIndex;
use volas_core::{
    Column, ColumnView, DType, Element, Index, IndexKind, MemoryBudget, Series, StrBuffer, Tz,
    UnaryOp, VolasError,
};

fn buffer_bytes<T: Element>(n: usize) -> u64 {
    (n * size_of::<T>()) as u64
}
fn utf8_buffer_bytes(rows: usize, payload: usize) -> u64 {
    ((rows + 1) * size_of::<i64>() + payload) as u64
}
fn vec_bytes<T>(n: usize) -> u64 {
    (n * size_of::<T>()) as u64
}

#[test]
fn column_admission_exposes_named_operations() {
    let values = Column::i32(vec![3, 4, 5]);
    let op = UnaryOp::Shift { n: 1 };
    let short = MemoryBudget::with_cap_and_quantum(0, 1);
    assert!(matches!(
        values.unary_funded(op, &short),
        Err(VolasError::Memory(message)) if message.message.contains("shifted values")
    ));
    assert_eq!(short.report().reserved_bytes, 0);

    // Shift by +1 on a dense 3-row column yields a leading-prefix validity mask (0 bitmap bytes).
    let peak = buffer_bytes::<i32>(3);
    let too_small = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
    assert!(matches!(values.unary_funded(op, &too_small), Err(VolasError::Memory(_))));
    assert_eq!(too_small.report().reserved_bytes, 0);

    let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
    let output = values.unary_funded(op, &exact).unwrap();
    let ColumnView::I32(values, _) = output.view() else {
        panic!("shift must preserve int32");
    };
    assert_eq!(&values.as_slice()[1..], &[3, 4]);
    assert_eq!(output.validity_mask(true).unwrap(), [false, true, true]);
    assert_eq!(exact.report().reserved_bytes, peak);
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
    let tracked = MemoryBudget::tracked();
    for index in indexes {
        assert!(matches!(
            index.take_funded(&[0, 0], &tracked),
            Err(VolasError::Value(message)) if message.contains("duplicate labels")
        ));
        assert!(matches!(
            index.take_funded(&[3], &tracked),
            Err(VolasError::Index(message)) if message.contains("out of bounds")
        ));
        if matches!(index.kind(), IndexKind::Datetime(..)) {
            assert!(matches!(
                index.take_funded(&[1, 0], &tracked),
                Err(VolasError::Value(message)) if message.contains("strictly increasing")
            ));
        }

        let index = SharedIndex::try_new(index).unwrap();
        let expected_values = [wide, -4, 7];
        for positions in [&[1, 2][..], &[0, 2], &[], &[0, 1, 2]] {
            let data = Column::i64_from_options(
                expected_values.iter().enumerate().map(|(i, &v)| positions.contains(&i).then_some(v)),
            );
            let mut series = Series::new(Some("values".into()), data, index.clone()).unwrap();
            let gathered = index.take_funded(positions, &tracked).unwrap();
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
            let name_bytes = index.name().map_or(0, |n| n.len() as u64);
            let committed_expected = if unchanged {
                0
            } else {
                buffer_bytes::<i64>(positions.len()) + index_admitted + name_bytes
            };
            let peak = if unchanged {
                0
            } else {
                committed_expected + vec_bytes::<usize>(positions.len())
            };
            if unchanged {
                let exact = MemoryBudget::tracked_with_quantum(1);
                series.admit_on(&exact, "pre-admit").unwrap();
                let before = exact.report().reserved_bytes;
                exact.reset_peak();
                let out = series.drop_missing_funded(&exact).unwrap();
                assert_eq!(out.name(), series.name());
                assert_eq!(out.index().name(), index.name());
                assert!(out.index().label_eq(&gathered));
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
                assert_eq!(exact.report().reserved_bytes, before);
                assert_eq!(exact.report().peak_reserved_bytes, before);
                continue;
            }
            if peak > 0 {
                let short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
                assert!(matches!(series.drop_missing_funded(&short), Err(VolasError::Memory(_))));
                assert_eq!(short.report().reserved_bytes, 0);
            }
            let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
            let out = series.drop_missing_funded(&exact).unwrap();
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
            assert_eq!(out.index().slice_bytes(0, out.len()), index_bytes as u128);
            assert_eq!(exact.report().reserved_bytes, committed_expected);
            drop(out);
            assert_eq!(exact.report().reserved_bytes, 0);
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

    let short = MemoryBudget::with_cap_and_quantum(exact - 1, 1);
    assert!(matches!(
        naive.tz_localize_funded(Some(target.clone()), &short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.report().reserved_bytes, 0);

    let exact_budget = MemoryBudget::with_cap_and_quantum(exact, 1);
    let localized = naive.tz_localize_funded(Some(target), &exact_budget).unwrap();
    assert_eq!(exact_budget.report().reserved_bytes, exact);
    assert_eq!(exact_budget.report().peak_reserved_bytes, exact);
    assert_eq!(localized.len(), n);
    drop(localized);
    assert_eq!(exact_budget.report().reserved_bytes, 0);
}

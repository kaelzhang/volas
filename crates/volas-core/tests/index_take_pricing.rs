use volas_core::index::SharedIndex;

use volas_core::{Column, ColumnView, DType, Index, IndexKind, MemoryBudget, Series, StrBuffer, Tz, UnaryOp, VolasError};

#[test]
fn column_admission_exposes_named_operations() {
    let values = Column::i32(vec![3, 4, 5]);
    let op = UnaryOp::Shift { n: 1 };
    let mut short = MemoryBudget::with_cap(Some(0));
    assert!(matches!(
        values.unary_in_budget(op, &mut short),
        Err(VolasError::Memory(message)) if message.message.contains("shifted values")
    ));
    assert_eq!(short.committed(), 0);

    let mut probe = MemoryBudget::host_default();
    let probe_out = values.unary_in_budget(op, &mut probe).unwrap();
    let peak = probe.report().peak_committed_bytes as u64;
    assert_eq!(probe.report().committed_bytes, u128::from(peak));
    assert!(u128::from(peak) >= probe_out.allocated_bytes());
    drop(probe_out);
    let mut probe4 = MemoryBudget::host_default();
    let _out4 = Column::i32(vec![3, 4, 5, 6]).unary_in_budget(op, &mut probe4).unwrap();
    assert_eq!(probe4.report().peak_committed_bytes - u128::from(peak), size_of::<i32>() as u128);
    let mut exact = MemoryBudget::with_cap(Some(peak));
    let output = values.unary_in_budget(op, &mut exact).unwrap();
    let ColumnView::I32(values, _) = output.view() else {
        panic!("shift must preserve int32");
    };
    assert_eq!(&values.as_slice()[1..], &[3, 4]);
    assert_eq!(output.validity_mask(true).unwrap(), [false, true, true]);
    assert_eq!(exact.committed(), u128::from(peak));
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
            index.take(&[0, 0]),
            Err(VolasError::Value(message)) if message.contains("duplicate labels")
        ));
        assert!(matches!(
            index.take(&[3]),
            Err(VolasError::Index(message)) if message.contains("out of bounds")
        ));
        if matches!(index.kind(), IndexKind::Datetime(..)) {
            assert!(matches!(
                index.take(&[1, 0]),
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
            let gathered = index.take(positions).unwrap();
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
            let mut probe = MemoryBudget::host_default();
            let _probe_out = series.drop_missing(&mut probe).unwrap();
            let probe_committed = probe.report().committed_bytes;
            let peak = if unchanged {
                assert_eq!(probe.report().peak_committed_bytes, 0);
                0
            } else {
                let p = probe.report().peak_committed_bytes as usize;
                let min_peak = data_bytes + index_bytes + std::mem::size_of_val(positions);
                assert!(p >= min_peak, "peak {p} < min {min_peak}");
                assert!(p <= min_peak + 1024, "peak {p} unexpectedly far above {min_peak}");
                p
            };
            drop(_probe_out);
            if peak > 0 {
                let mut short = MemoryBudget::with_cap(Some(peak as u64 - 1));
                assert!(matches!(series.drop_missing(&mut short), Err(VolasError::Memory(_))));
                assert_eq!(short.committed(), 0);
            }
            let mut exact = MemoryBudget::with_cap(Some(peak as u64));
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
                assert_eq!(exact.committed(), 0);
            } else {
                assert_eq!(out.index().slice_bytes(0, out.len()), index_bytes as u128);
                assert_eq!(exact.committed(), probe_committed);
                assert!(exact.committed() >= (data_bytes + index_bytes) as u128);
                assert!(exact.committed() <= (data_bytes + index_bytes) as u128 + 1024);
            }
        }
    }
}

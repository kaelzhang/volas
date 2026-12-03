//! Host-memory admission for string buffers, columns, indexes, writes and strftime.

use volas_core::{
    datetime::{Strftime, NAT},
    host_memory, CellWrite, CmpOp, Column, CombineOp, DataFrame, Index, IndexKind,
    RowGroups, StrBuffer, StrBufferBuilder, Tz, Validity, VolasError,
};

fn oversized_rows(cell_len: usize) -> usize {
    (host_memory() / cell_len as u64 + 2) as usize
}

#[test]
fn strbuf_builders_admit_total_bytes_before_allocating() {
    let over = u128::from(host_memory()) + 1;
    assert!(matches!(
        StrBufferBuilder::try_with_total(1, over),
        Err(VolasError::Memory(m)) if m.contains("physical memory")
    ));
    assert!(matches!(
        StrBufferBuilder::try_with_total(usize::MAX, 0),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        StrBufferBuilder::try_with_capacities(1, (host_memory() as usize).saturating_add(1)),
        Err(VolasError::Memory(_))
    ));

    let big = "a".repeat(16_000_000);
    let rows = oversized_rows(big.len());
    assert!(matches!(
        StrBuffer::try_from_slices(std::iter::repeat_n(big.as_str(), rows)),
        Err(VolasError::Memory(m)) if m.contains("physical memory")
    ));

    let mut b = StrBufferBuilder::try_with_total(2, 4).unwrap();
    b.try_push("ab").unwrap();
    b.try_push("cd").unwrap();
    assert_eq!(b.finish(), StrBuffer::from_vec(vec!["ab".into(), "cd".into()]));
}

#[test]
fn column_string_gather_optional_fill_and_scatter_admit_total_bytes() {
    let big = "z".repeat(16_000_000);
    let rows = oversized_rows(big.len());
    let single = Column::str(vec![big.clone()]);

    // take / take_optional / RowGroups::reduce
    let repeated = vec![0usize; rows];
    assert!(matches!(single.take(&repeated), Err(VolasError::Memory(_))));
    let opt = vec![Some(0usize); rows];
    assert!(matches!(single.take_optional(&opt), Err(VolasError::Memory(_))));
    let groups: Vec<Vec<usize>> = (0..rows).map(|_| vec![0]).collect();
    assert!(matches!(
        RowGroups::new(&groups, 1).unwrap().reduce(&single, CombineOp::Keep),
        Err((0, VolasError::Memory(_)))
    ));
    let small = Column::str(vec!["a".into(), "bb".into()]);
    let one_group = [vec![0, 1]];
    let spared = RowGroups::new(&one_group, 2).unwrap().reduce_with_spare(&small, CombineOp::Replace, 0, 8).unwrap();
    assert!(spared.equals(&Column::str(vec!["bb".into()])));

    // Column::select on DType::Utf8 (present left, present right, missing)
    let lhs = Column::str_from_options([Some("L".into()), None, Some("keep".into())]);
    let rhs = Column::str_from_options([Some("R".into()), Some("fill".into()), None]);
    let picked = lhs.select(&[true, true, false], &rhs, volas_core::DType::Utf8).unwrap();
    assert!(picked.is_valid(0) && !picked.is_valid(1) && !picked.is_valid(2));
    let picked2 = lhs.select(&[false, false, true], &rhs, volas_core::DType::Utf8).unwrap();
    assert!(picked2.equals(&Column::str(vec!["R".into(), "fill".into(), "keep".into()])));

    // fill_dir (ffill)
    let mut vals = Vec::with_capacity(rows);
    vals.push(big.clone());
    vals.resize(rows, String::new());
    let valid = Validity::from_valid_iter(rows, (0..rows).map(|i| i == 0));
    let holey = Column::str_with(vals, valid).unwrap();
    assert!(matches!(holey.fill_dir(true), Err(VolasError::Memory(_))));

    // scatter atomicity
    let mut target = Column::str(vec![String::new(); rows]);
    let positions: Vec<usize> = (0..rows).collect();
    assert!(matches!(target.scatter(&positions, &single), Err(VolasError::Memory(_))));
    assert_eq!(target.len(), rows);

    // cummax
    let mut cum_vals = Vec::with_capacity(rows);
    cum_vals.push(big.clone());
    cum_vals.resize(rows, "a".into());
    let cum_col = Column::str(cum_vals);
    assert!(matches!(cum_col.cummax(), Err(VolasError::Memory(_))));

    // select_str_scalar: 1 slot succeeds, all slots refused
    let keep_most: Vec<bool> = (0..rows).map(|i| i != 1).collect();
    let one = holey.select_str_scalar(&keep_most, &big).unwrap();
    assert!(one.is_valid(0) && one.is_valid(1) && !one.is_valid(2));
    let keep_none = vec![false; rows];
    assert!(matches!(
        holey.select_str_scalar(&keep_none, &big),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        holey.select_str_scalar(&[true], &big),
        Err(VolasError::Shape(_))
    ));
    assert!(matches!(
        Column::i64(vec![1]).select_str_scalar(&[false], "x"),
        Err(VolasError::DType(_))
    ));
}

#[test]
fn compare_str_scalar_and_check_writes_string_atomicity() {
    let col = Column::str_from_options([Some("b".into()), None, Some("a".into())]);
    let eq = col.compare_str_scalar("a", CmpOp::Eq).unwrap();
    assert_eq!(eq.as_bool().unwrap(), &[false, false, true]);
    let ne = col.compare_str_scalar("a", CmpOp::Ne).unwrap();
    assert_eq!(ne.as_bool().unwrap(), &[true, true, false]);
    assert!(matches!(
        Column::i64(vec![1]).compare_str_scalar("a", CmpOp::Eq),
        Err(VolasError::DType(_))
    ));

    // Multiple writes to the same Str column in one batch + data_row_after + land.
    let mut df = DataFrame::new(
        vec!["s".into(), "x".into()],
        vec![Column::str(vec!["a".into(), "b".into()]), Column::f64(vec![1.0, 2.0])],
        None,
    )
    .unwrap();
    let batch = df
        .check_writes(vec![
            CellWrite { col: 0, rows: vec![0, 1], values: Column::str(vec!["p".into()]) },
            CellWrite { col: 0, rows: vec![1], values: Column::str(vec!["q".into()]) },
        ])
        .unwrap();
    let after = batch.data_row_after(1);
    assert!(after.column("s").unwrap().equals(&Column::str(vec!["q".into()])));
    batch.land();
    assert!(df.column("s").unwrap().equals(&Column::str(vec!["p".into(), "q".into()])));

    // Multi-column batch refusal leaves the frame unchanged.
    let big = "a".repeat(16_000_000);
    let rows = oversized_rows(big.len());
    let mut wide = DataFrame::new(
        vec!["x".into(), "s".into()],
        vec![Column::f64(vec![1.0; rows]), Column::str(vec![String::new(); rows])],
        None,
    )
    .unwrap();
    let all_rows: Vec<usize> = (0..rows).collect();
    let err = wide.check_writes(vec![
        CellWrite { col: 0, rows: vec![0], values: Column::f64(vec![9.0]) },
        CellWrite { col: 1, rows: all_rows, values: Column::str(vec![big]) },
    ]);
    assert!(matches!(err, Err(VolasError::Memory(_))));
    assert_eq!(wide.column("x").unwrap().get_f64(0), 1.0);
}

#[test]
fn index_take_rejects_duplicate_and_misordered_positions_before_materializing() {
    let big = "a".repeat(16_000_000);
    let rows = oversized_rows(big.len());
    let str_idx = Index::new(None, IndexKind::Str(StrBuffer::from_vec(vec![big]))).unwrap();
    assert!(matches!(
        str_idx.take(&vec![0; rows]),
        Err(VolasError::Value(m)) if m.contains("duplicate")
    ));

    // Unordered unique and unordered duplicate positions (within domain length).
    let str3 = Index::new(None, IndexKind::Str(StrBuffer::from_vec(vec!["a".into(), "b".into(), "c".into()]))).unwrap();
    assert_eq!(str3.take(&[2, 0, 1]).unwrap().len(), 3);
    assert!(matches!(str3.take(&[2, 0, 2]), Err(VolasError::Value(m)) if m.contains("duplicate")));

    let int3 = Index::new(None, IndexKind::Int64(vec![10, 20, 30].into())).unwrap();
    assert_eq!(int3.take(&[2, 0, 1]).unwrap().to_i64_labels().unwrap(), vec![30, 10, 20]);
    assert!(matches!(int3.take(&[2, 0, 2]), Err(VolasError::Value(m)) if m.contains("duplicate")));

    let dt3 = Index::new(None, IndexKind::Datetime(vec![10, 20, 30].into(), Tz::Utc)).unwrap();
    assert!(matches!(dt3.take(&[1, 1]), Err(VolasError::Value(m)) if m.contains("duplicate")));
    assert!(matches!(dt3.take(&[2, 0]), Err(VolasError::Value(m)) if m.contains("strictly increasing")));
}

#[test]
fn strftime_min_output_bytes_is_sound_across_format_tokens() {
    let specs = [
        "%+", "%Y-%m-%d %H:%M:%S", "%a %A %b %B %h %p %P",
        "%f %.f %.3f %.6f %.9f %-f %0f", "%z %Z", "%-Y %-m %-d %j %G %C %y %g %V %U %W %q %w %u %s",
    ];
    let mut out = String::new();
    for fmt in specs {
        let f = Strftime::new(fmt);
        let min = f.min_output_bytes().unwrap();
        for ns in [0i64, 1_704_067_200_123_456_789] {
            f.format_into(ns, &Tz::DATETIME_COLUMN, &mut out).unwrap();
            assert!(out.len() as u128 >= min, "{fmt}: {} < {min} ({out:?})", out.len());
        }
    }
    let f = Strftime::new("%Y");
    f.format_into(NAT, &Tz::DATETIME_COLUMN, &mut out).unwrap();
    assert_eq!(out, "NaT");
    assert!(Strftime::new("%Q").min_output_bytes().is_none());
}

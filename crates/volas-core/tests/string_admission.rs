//! Host-memory admission for string buffers, columns, indexes, writes and strftime.

#[path = "support/optional_gather.rs"]
mod optional_gather;
use optional_gather::gather_positions;

use volas_core::budget::try_alloc_exact_string;
use volas_core::{
    datetime::{Strftime, NAT},
    host_memory, CellWrite, CmpOp, Column, CombineOp, DataFrame, Index, IndexKind, MemoryBudget,
    Operand, RowGroups, StrBuffer, StrBufferBuilder, Tz, Validity, VolasError,
};

use volas_core::column::selection::{Keep, Replacement, Selection};

#[test]
fn frame_extreme_quote_matches_non_default_column_outputs() {
    use volas_core::{NanPolicy, Reduction, ReductionOptions};

    let init_budget = MemoryBudget::tracked_with_quantum(1);
    let mut init_res = init_budget.try_reserve(0, "str").unwrap();
    let text = Column::str_from_options_funded(
        [Some("a long key"), Some("b"), None, Some("c")].into_iter(),
        &mut init_res,
    )
    .unwrap();
    let float = Column::f64(vec![1.0, f64::NAN, 2.0, 3.0]);
    let columns = [text.clone(), text, float];
    for options in [
        ReductionOptions::default(),
        ReductionOptions {
            min_count: 2,
            nan_policy: NanPolicy::Omit,
            ..Default::default()
        },
        ReductionOptions {
            skipna: false,
            ..Default::default()
        },
    ] {
        for operation in [Reduction::Min, Reduction::Max] {
            let budget = MemoryBudget::tracked_with_quantum(1);
            let mut total_storage = 0u128;
            let bytes: u128 = columns
                .iter()
                .map(|column| {
                    let before = budget.report().reserved_bytes;
                    let out = column
                        .cumulatively_reduce_funded(operation, options, &budget)
                        .unwrap();
                    let charged = u128::from(budget.report().reserved_bytes.saturating_sub(before));
                    let mask_words = if out.has_missing() {
                        out.len().div_ceil(64) as u128 * 8
                    } else {
                        0
                    };
                    let min_payload = out.storage_bytes() - mask_words;
                    assert!(
                        charged >= min_payload,
                        "{options:?} {operation:?}: charged {charged} < storage {min_payload}"
                    );
                    total_storage += min_payload;
                    drop(out);
                    charged
                })
                .sum();
            assert_eq!(budget.report().reserved_bytes, 0, "{options:?} {operation:?}");
            assert!(bytes >= total_storage, "{options:?} {operation:?}");
            // Pin per-row accounting via differential run on float column (+4 f64 rows = +32 bytes).
            let float_wide = Column::f64(vec![1.0, f64::NAN, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
            let b4 = MemoryBudget::tracked_with_quantum(1);
            let o4 = columns[2].cumulatively_reduce_funded(operation, options, &b4).unwrap();
            let c4 = b4.report().reserved_bytes;
            let b8 = MemoryBudget::tracked_with_quantum(1);
            let o8 = float_wide.cumulatively_reduce_funded(operation, options, &b8).unwrap();
            let c8 = b8.report().reserved_bytes;
            assert_eq!(c8 - c4, 4 * size_of::<f64>() as u64, "{options:?} {operation:?}");
            assert_eq!(o8.storage_bytes() - o4.storage_bytes(), 4 * size_of::<f64>() as u128);
            drop((o4, o8));
        }
    }
}

fn select(
    source: &Column,
    condition: &[bool],
    replacement: Replacement<'_>,
) -> volas_core::Result<Column> {
    let values = Column::bool(condition.to_vec());
    let budget = MemoryBudget::tracked_with_quantum(1);
    Selection::new(
        source,
        Keep::Condition {
            values: &values,
            keep_on_true: true,
        },
        replacement,
    )?
    .execute(&budget)
}

fn oversized_rows(cell_len: usize) -> usize {
    (host_memory() / cell_len as u64 + 2) as usize
}

#[test]
fn strbuf_builders_admit_total_bytes_before_allocating() {
    let over = u128::from(host_memory()) + 1;
    assert!(matches!(
        StrBufferBuilder::try_with_total(1, over),
        Err(VolasError::Memory(m)) if m.message.contains("physical memory")
    ));
    assert!(matches!(
        StrBufferBuilder::try_with_total(usize::MAX, 0),
        Err(VolasError::Overflow(_))
    ));
    assert!(matches!(
        StrBufferBuilder::try_with_capacities(1, (host_memory() as usize).saturating_add(1)),
        Err(VolasError::Memory(_))
    ));

    let big = "a".repeat(16_000_000);
    let rows = oversized_rows(big.len());
    assert!(matches!(
        StrBufferBuilder::try_with_total(rows, (rows as u128).saturating_mul(big.len() as u128)),
        Err(VolasError::Memory(m)) if m.message.contains("physical memory")
    ));

    let mut b = StrBufferBuilder::try_with_total(2, 4).unwrap();
    b.try_push("ab").unwrap();
    b.try_push("cd").unwrap();
    assert_eq!(
        b.finish(),
        StrBuffer::from_vec(vec!["ab".into(), "cd".into()])
    );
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
    assert!(matches!(
        gather_positions(&single, &opt),
        Err(VolasError::Memory(_))
    ));
    let groups: Vec<Vec<usize>> = (0..rows).map(|_| vec![0]).collect();
    assert!(matches!(
        RowGroups::new(&groups, 1)
            .unwrap()
            .reduce(&single, CombineOp::Keep),
        Err((0, VolasError::Memory(_)))
    ));
    let small = Column::str(vec!["a".into(), "bb".into()]);
    let one_group = [vec![0, 1]];
    let spared = RowGroups::new(&one_group, 2)
        .unwrap()
        .reduce_with_spare(&small, CombineOp::Replace, 0, 8)
        .unwrap();
    assert!(spared.equals(&Column::str(vec!["bb".into()])));

    // Column::select on DType::Utf8 (present left, present right, missing)
    let str_budget = MemoryBudget::tracked_with_quantum(1);
    let mut str_res = str_budget.try_reserve(0, "str").unwrap();
    let lhs = Column::str_from_options_funded([Some("L"), None, Some("keep")].into_iter(), &mut str_res).unwrap();
    let rhs = Column::str_from_options_funded([Some("R"), Some("fill"), None].into_iter(), &mut str_res).unwrap();
    let picked = select(&lhs, &[true, true, false], Replacement::Aligned(&rhs)).unwrap();
    assert!(picked.is_valid(0) && !picked.is_valid(1) && !picked.is_valid(2));
    let picked2 = select(&lhs, &[false, false, true], Replacement::Aligned(&rhs)).unwrap();
    assert!(picked2.equals(&Column::str(vec!["R".into(), "fill".into(), "keep".into()])));

    // fill_dir (ffill)
    let mut vals = Vec::with_capacity(rows);
    vals.push(big.clone());
    vals.resize(rows, String::new());
    let valid = Validity::from_valid_iter(rows, (0..rows).map(|i| i == 0)).unwrap();
    let holey = Column::str_with(vals, valid).unwrap();
    assert!(matches!(holey.fill_dir(true), Err(VolasError::Memory(_))));

    // scatter atomicity
    let mut target = Column::str(vec![String::new(); rows]);
    let positions: Vec<usize> = (0..rows).collect();
    assert!(matches!(
        target.scatter_funded(&positions, &single, &MemoryBudget::tracked()),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(target.len(), rows);

    // cummax
    let mut cum_vals = Vec::with_capacity(rows);
    cum_vals.push(big.clone());
    cum_vals.resize(rows, "a".into());
    let cum_col = Column::str(cum_vals);
    assert!(matches!(cum_col.cummax(), Err(VolasError::Memory(_))));

    // select_str_scalar: 1 slot succeeds, all slots refused
    let keep_most: Vec<bool> = (0..rows).map(|i| i != 1).collect();
    let one = select(&holey, &keep_most, Replacement::Text(&big)).unwrap();
    assert!(one.is_valid(0) && one.is_valid(1) && !one.is_valid(2));
    let keep_none = vec![false; rows];
    assert!(matches!(
        select(&holey, &keep_none, Replacement::Text(&big)),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        select(&holey, &[true], Replacement::Text(&big)),
        Err(VolasError::Shape(_))
    ));
    assert!(matches!(
        select(&Column::i64(vec![1]), &[false], Replacement::Text("x")),
        Err(VolasError::DType(_))
    ));
    assert!(matches!(
        select(
            &Column::i64(vec![1, 2]),
            &[false, true],
            Replacement::Text("x")
        ),
        Err(VolasError::DType(_))
    ));
}

#[test]
fn selection_rejects_cross_domain_replacements_regardless_of_mask() {
    let text = Column::str(vec!["x".into()]);
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut res = budget.try_reserve(0, "str").unwrap();
    let text_na = Column::str_from_options_funded([None].into_iter(), &mut res).unwrap();
    let int_col = Column::i64(vec![1]);
    let dt_col = Column::datetime(vec![1]).unwrap();

    let non_text_sources = [
        Column::i64(vec![1]),
        Column::i32(vec![1]),
        Column::f64(vec![1.0]),
        Column::f32(vec![1.0]),
        Column::bool(vec![true]),
        Column::datetime(vec![1]).unwrap(),
    ];
    for mask in [&[false][..], &[true][..]] {
        for source in &non_text_sources {
            assert!(matches!(
                select(source, mask, Replacement::Text("x")),
                Err(VolasError::DType(_))
            ));
            assert!(matches!(
                select(source, mask, Replacement::Cell(&text)),
                Err(VolasError::DType(_))
            ));
            assert!(matches!(
                select(source, mask, Replacement::Aligned(&text)),
                Err(VolasError::DType(_))
            ));
            assert!(matches!(
                select(source, mask, Replacement::Aligned(&text_na)),
                Err(VolasError::DType(_))
            ));
        }
        assert!(matches!(
            select(&text, mask, Replacement::Cell(&int_col)),
            Err(VolasError::DType(_))
        ));
        assert!(matches!(
            select(&text, mask, Replacement::Aligned(&int_col)),
            Err(VolasError::DType(_))
        ));
        assert!(matches!(
            select(&dt_col, mask, Replacement::Cell(&int_col)),
            Err(VolasError::DType(_))
        ));
        assert!(matches!(
            select(&dt_col, mask, Replacement::Aligned(&int_col)),
            Err(VolasError::DType(_))
        ));
        assert!(matches!(
            select(&int_col, mask, Replacement::Cell(&dt_col)),
            Err(VolasError::DType(_))
        ));
        assert!(matches!(
            select(&int_col, mask, Replacement::Aligned(&dt_col)),
            Err(VolasError::DType(_))
        ));
    }
}

#[test]
fn compare_str_scalar_and_stage_cell_writes_string_atomicity() {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut res = budget.try_reserve(0, "str").unwrap();
    let col = Column::str_from_options_funded([Some("b"), None, Some("a")].into_iter(), &mut res).unwrap();
    let scalar_a = Column::str(vec!["a".into()]);
    let eq = col.compare_funded(Operand::Cell { cell: &scalar_a, reflected: false }, CmpOp::Eq, &budget).unwrap();
    assert_eq!(eq.as_bool().unwrap(), &[false, false, true]);
    let ne = col.compare_funded(Operand::Cell { cell: &scalar_a, reflected: false }, CmpOp::Ne, &budget).unwrap();
    assert_eq!(
        ne,
        Column::bool_from_options([Some(true), None, Some(false)])
    );
    assert!(!eq.is_valid(1));
    assert!(matches!(
        Column::i64(vec![1]).compare_funded(Operand::Cell { cell: &scalar_a, reflected: false }, CmpOp::Eq, &budget),
        Err(VolasError::DType(_))
    ));

    // Multiple writes to the same string column keep the final cell value.
    let mut df = DataFrame::new(
        vec!["s".into(), "x".into()],
        vec![
            Column::str(vec!["a".into(), "b".into()]),
            Column::f64(vec![1.0, 2.0]),
        ],
        None,
    )
    .unwrap();
    let batch = df
        .stage_cell_writes_funded(&[
            CellWrite {
                col: 0,
                rows: vec![0, 1],
                values: Column::str(vec!["p".into()]),
            },
            CellWrite {
                col: 0,
                rows: vec![1],
                values: Column::str(vec!["q".into()]),
            },
        ], &MemoryBudget::tracked())
        .unwrap();
    batch.land();
    let after = df.slice_rows_funded(1, 2, volas_core::SliceMode::ReadOnly, &MemoryBudget::tracked()).unwrap();
    assert!(after
        .column("s")
        .unwrap()
        .equals(&Column::str(vec!["q".into()])));
    assert!(df
        .column("s")
        .unwrap()
        .equals(&Column::str(vec!["p".into(), "q".into()])));

    // Multi-column batch refusal leaves the frame unchanged.
    let big = "a".repeat(16_000_000);
    let rows = oversized_rows(big.len());
    let mut wide = DataFrame::new(
        vec!["x".into(), "s".into()],
        vec![
            Column::f64(vec![1.0; rows]),
            Column::str(vec![String::new(); rows]),
        ],
        None,
    )
    .unwrap();
    let all_rows: Vec<usize> = (0..rows).collect();
    let err = wide.stage_cell_writes_funded(&[
        CellWrite {
            col: 0,
            rows: vec![0],
            values: Column::f64(vec![9.0]),
        },
        CellWrite {
            col: 1,
            rows: all_rows,
            values: Column::str(vec![big]),
        },
    ], &MemoryBudget::tracked());
    assert!(matches!(err, Err(VolasError::Memory(_))));
    assert_eq!(wide.column("x").unwrap().get_f64(0), 1.0);
}

#[test]
fn index_take_rejects_duplicate_and_misordered_positions_before_materializing() {
    let big = "a".repeat(16_000_000);
    let rows = oversized_rows(big.len());
    let str_idx = Index::new(None, IndexKind::Str(StrBuffer::from_vec(vec![big]))).unwrap();
    let budget = MemoryBudget::tracked_with_quantum(1);
    assert!(matches!(
        str_idx.take_funded(&vec![0; rows], &budget),
        Err(VolasError::Value(m)) if m.contains("duplicate")
    ));

    // Unordered unique and unordered duplicate positions (within domain length).
    let str3 = Index::new(
        None,
        IndexKind::Str(StrBuffer::from_vec(vec![
            "a".into(),
            "b".into(),
            "c".into(),
        ])),
    )
    .unwrap();
    assert_eq!(str3.take_funded(&[2, 0, 1], &budget).unwrap().len(), 3);
    assert!(matches!(str3.take_funded(&[2, 0, 2], &budget), Err(VolasError::Value(m)) if m.contains("duplicate")));

    let int3 = Index::new(None, IndexKind::Int64(vec![10, 20, 30].into())).unwrap();
    let mut lbl_res = budget.try_reserve(0, "test").unwrap();
    assert_eq!(
        int3.take_funded(&[2, 0, 1], &budget).unwrap().to_i64_labels_funded(&mut lbl_res).unwrap(),
        &[30, 10, 20]
    );
    assert!(matches!(int3.take_funded(&[2, 0, 2], &budget), Err(VolasError::Value(m)) if m.contains("duplicate")));

    let dt3 = Index::new(None, IndexKind::Datetime(vec![10, 20, 30].into(), Tz::Utc)).unwrap();
    assert!(matches!(dt3.take_funded(&[1, 1], &budget), Err(VolasError::Value(m)) if m.contains("duplicate")));
    assert!(
        matches!(dt3.take_funded(&[2, 0], &budget), Err(VolasError::Value(m)) if m.contains("strictly increasing"))
    );
}

#[test]
fn strftime_output_matches_the_exact_admitted_size_for_each_format() {
    let specs = [
        "%+",
        "%Y-%m-%d %H:%M:%S",
        "%a %A %b %B %h %p %P",
        "%f %.f %.3f %.6f %.9f %-f %0f",
        "%z %Z",
        "%-Y %-m %-d %j %G %C %y %g %V %U %W %q %w %u %s",
    ];
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut ws = budget.try_reserve(0, "strftime").unwrap();
    let mut out = try_alloc_exact_string(64, &mut ws, "strftime").unwrap();
    for fmt in specs {
        let f = Strftime::new_funded(fmt, &mut ws).unwrap();
        for ns in [0i64, 1_704_067_200_123_456_789] {
            f.format_into_funded(ns, &Tz::DATETIME_COLUMN, &mut out, &mut ws).unwrap();
            assert_eq!(
                out.len() as u128, f.output_bytes(ns, &Tz::DATETIME_COLUMN).unwrap(),
                "{fmt}: {:?}", out.as_str(),
            );
        }
    }
    let f = Strftime::new_funded("%Y", &mut ws).unwrap();
    f.format_into_funded(NAT, &Tz::DATETIME_COLUMN, &mut out, &mut ws).unwrap();
    assert_eq!(out.as_str(), "NaT");
    assert!(Strftime::new_funded("%Q", &mut ws).is_err());
    drop(out);
    drop(f);
    drop(ws);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn strftime_output_bytes_is_exact_and_admits_variable_directives() {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut ws = budget.try_reserve(0, "strftime").unwrap();
    let fixed_specs = [
        "%F %T",
        "%Y-%m-%d %H:%M:%S %C %y %G %g %a %b %h %p %P %w %u %q %.3f %.6f %.9f %f %0f %e %k %l %% %n %t",
        "%-Y %-G %-C",
    ];
    for fmt in fixed_specs {
        assert!(
            Strftime::new_funded(fmt, &mut ws).unwrap().is_fixed_width(),
            "expected fixed-width: {fmt}"
        );
    }
    let var_specs = [
        "%.f", "%-f", "%z", "%:z", "%::z", "%:::z", "%Z", "%B", "%A", "%+", "%s", "%-m", "%-d",
        "%-H", "%-I", "%-M", "%-S", "%-j", "%-V", "%-U", "%-W", "%-y", "%-g", "%-e", "%-k", "%-l",
    ];
    for fmt in var_specs {
        assert!(
            !Strftime::new_funded(fmt, &mut ws).unwrap().is_fixed_width(),
            "expected variable-width: {fmt}"
        );
    }

    let zones = [
        Tz::Naive,
        Tz::Utc,
        Tz::Offset(0),
        Tz::Offset(3600),
        Tz::Offset(-18_000),
        Tz::Offset(5 * 3600 + 30 * 60),
        Tz::Offset(3661),
        Tz::parse("America/New_York").unwrap(),
        Tz::parse("Asia/Shanghai").unwrap(),
    ];
    let stamps = [
        NAT,
        0,
        -1_000_000_000,
        -1,
        1_704_067_200_000_000_000, // 2024-01-01 00:00:00
        1_704_067_200_120_000_000, // millis
        1_704_067_200_123_450_000, // micros
        1_704_067_200_123_456_789, // nanos
        1_715_778_605_000_000_000, // May (3-char month), mid-day, single-digit sec
        1_726_358_400_000_000_000, // September (9-char month), Saturday
        946_684_800_000_000_000,   // 2000-01-01 (single-digit %y = 0)
    ];
    let combined = "%+ | %Y-%m-%d %H:%M:%S %.f %-f %z %:z %::z %:::z %Z %B %A %s \
                    %-m %-d %-H %-I %-M %-S %-j %-V %-U %-W %-y %-g %-e %-k %-l";
    let compiled = Strftime::new_funded(combined, &mut ws).unwrap();
    let mut out = try_alloc_exact_string(128, &mut ws, "strftime").unwrap();
    for tz in &zones {
        for &ns in &stamps {
            let exact = compiled.output_bytes(ns, tz).unwrap();
            compiled.format_into_funded(ns, tz, &mut out, &mut ws).unwrap();
            assert_eq!(out.len() as u128, exact, "tz={tz:?} ns={ns} out={:?}", out.as_str());
        }
    }
    for fmt in fixed_specs.into_iter().chain(var_specs) {
        let f = Strftime::new_funded(fmt, &mut ws).unwrap();
        for &ns in &[NAT, 0, 1_704_067_200_123_456_789] {
            let exact = f.output_bytes(ns, &zones[7]).unwrap();
            f.format_into_funded(ns, &zones[7], &mut out, &mut ws).unwrap();
            assert_eq!(out.len() as u128, exact, "fmt={fmt} ns={ns} out={:?}", out.as_str());
        }
    }
    assert!(Strftime::new_funded("%Q", &mut ws).is_err());
    assert!(Strftime::new_funded("%#z", &mut ws).is_err());
    drop(out);
    drop(compiled);
    drop(ws);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn shared_frame_ops_slice_shift_cast_and_writes_admit_total_bytes() {
    use volas_core::{
        index::RowStride, DType, SliceMode,
    };

    // ColumnIdentity distinguishes inline Bitmap bits for <= 64 rows.
    let m1 = Column::i64_with(
        vec![1, 2],
        Validity::from_valid_iter(2, [true, false]).unwrap(),
    )
    .unwrap();
    let m2 = Column::i64_with(
        vec![1, 2],
        Validity::from_valid_iter(2, [false, true]).unwrap(),
    )
    .unwrap();
    assert_ne!(m1.storage_identity(), m2.storage_identity());
    assert_eq!(m1.storage_identity(), m1.clone().storage_identity());

    // Exact byte estimators across dtypes and shift / fill / cummax / cast.
    let s_budget = MemoryBudget::tracked_with_quantum(1);
    let mut s_res = s_budget.try_reserve(0, "str").unwrap();
    let s = Column::str_from_options_funded([Some("alpha"), None, Some("beta")].into_iter(), &mut s_res).unwrap();
    assert_eq!(s.shift(1).unwrap().storage_bytes(), 4 * 8 + 5 + 8);
    assert_eq!(s.shift(-1).unwrap().storage_bytes(), 4 * 8 + 4 + 8);
    assert_eq!(s.shift(0).unwrap().storage_bytes(), 4 * 8 + 9 + 8);
    assert_eq!(s.shift(5).unwrap().storage_bytes(), 4 * 8); // Validity::Prefix(3) uses 0 bitmap bytes
    assert_eq!(s.slice_in_budget(0, 3, &MemoryBudget::tracked()).unwrap().storage_bytes(), s.slice_bytes(0, 3));
    assert_eq!(s.slice_in_budget(1, 3, &MemoryBudget::tracked()).unwrap().storage_bytes(), 3 * 8 + 4); // Validity::Prefix(1) uses 0 bitmap bytes
    assert_eq!(s.fill_dir(true).unwrap().storage_bytes(), 4 * 8 + 14);
    assert_eq!(s.fill_dir(false).unwrap().storage_bytes(), 4 * 8 + 13);
    assert_eq!(s.cummax().unwrap().storage_bytes(), 4 * 8 + 9 + 8);
    assert_eq!(s.cummin().unwrap().storage_bytes(), 4 * 8 + 10 + 8);
    assert_eq!(s.take(&[0, 1]).unwrap().storage_bytes(), 3 * 8 + 5 + 8);
    assert_eq!(s.take(&[1, 0]).unwrap().storage_bytes(), 3 * 8 + 5); // Validity::Prefix(1) uses 0 bitmap bytes
    assert_eq!(s.take(&[2, 0]).unwrap().storage_bytes(), 3 * 8 + 9);
    assert_eq!(Column::f64(vec![0.0; 10]).storage_bytes(), 80);
    assert_eq!(Column::f32(vec![0.0; 10]).storage_bytes(), 40);
    assert_eq!(Column::bool(vec![false; 10]).storage_bytes(), 10);
    assert!(Column::str(vec!["x".into(); 10]).storage_bytes() > 80);

    // Streaming Column::cast(DType::Utf8) across every dtype + missing cells.
    let f_cast = Column::f64_with(
        vec![1.5, f64::NAN, 0.0],
        Validity::from_valid_iter(3, [true, true, false]).unwrap(),
    )
    .unwrap()
    .astype(volas_core::CastTarget::DType(DType::Utf8))
    .unwrap();
    assert!(f_cast.is_valid(0) && f_cast.is_valid(1) && !f_cast.is_valid(2));
    assert_eq!(f_cast.str_at(1), Some("NaN"));
    assert_eq!(f_cast.str_at(0).unwrap(), "1.5");
    let i_cast = m1
        .astype(volas_core::CastTarget::DType(DType::Utf8))
        .unwrap();
    assert!(i_cast.is_valid(0) && !i_cast.is_valid(1));
    assert_eq!(i_cast.str_at(0).unwrap(), "1");
    let b_cast = Column::bool_with(
        vec![true, false],
        Validity::from_valid_iter(2, [true, false]).unwrap(),
    )
    .unwrap()
    .astype(volas_core::CastTarget::DType(DType::Utf8))
    .unwrap();
    assert_eq!(b_cast.str_at(0).unwrap(), "True");
    assert!(!b_cast.is_valid(1));
    let dt_cast = {
        let values = vec![0, NAT];
        let valid = volas_core::Validity::from_valid_iter(
            values.len(),
            values.iter().map(|&value| value != i64::MIN),
        )
        .unwrap();
        Column::datetime_with(values, valid).unwrap()
    }
    .astype(volas_core::CastTarget::DType(DType::Utf8))
    .unwrap();
    assert!(dt_cast.is_valid(0) && !dt_cast.is_valid(1));
    assert_eq!(
        s.astype(volas_core::CastTarget::DType(DType::Utf8))
            .unwrap(),
        s
    );

    // Oversized shared-column DataFrame operations refuse before allocating.
    let big = "x".repeat(4_000_000);
    let cols_n = ((host_memory() / (2 * big.len() as u64)) + 4) as usize;
    let shared = Column::str(vec![big.clone(); 3]);
    let names: Vec<String> = (0..cols_n).map(|j| format!("c{j}")).collect();
    let cols: Vec<Column> = vec![shared; cols_n];
    let total_bytes: u128 = cols.iter().map(Column::storage_bytes).sum();
    assert!(total_bytes > u128::from(host_memory()));
    assert!(matches!(
        MemoryBudget::tracked().try_reserve(total_bytes, "shared frame").map(|_| ()),
        Err(VolasError::Memory(_))
    ));

    let mut df = DataFrame::new(names.clone(), cols, None).unwrap();
    let tracked_ro = MemoryBudget::tracked();
    assert!(matches!(
        df.slice_rows_funded(0, 2, SliceMode::ReadOnly, &tracked_ro),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tracked_ro.report().reserved_bytes, 0);
    let tracked_live = MemoryBudget::tracked();
    assert!(matches!(
        df.slice_rows_funded(0, 2, SliceMode::LiveAppend, &tracked_live),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tracked_live.report().reserved_bytes, 0);
    let tracked_ro2 = MemoryBudget::tracked();
    assert!(matches!(
        df.slice_rows_funded(1, 3, SliceMode::ReadOnly, &tracked_ro2),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tracked_ro2.report().reserved_bytes, 0);
    let tracked_live2 = MemoryBudget::tracked();
    assert!(matches!(
        df.slice_rows_funded(1, 3, SliceMode::LiveAppend, &tracked_live2),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tracked_live2.report().reserved_bytes, 0);
    assert!(matches!(df.take_funded(&[1, 0], &MemoryBudget::tracked()), Err(VolasError::Memory(_))));
    assert!(matches!(
        df.take_data_stride_funded(RowStride::new(1, 2, -1), &MemoryBudget::tracked()),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        df.project_funded(&names, 0, 2, &MemoryBudget::tracked()),
        Err(VolasError::Memory(_))
    ));

    // Multi-column stage_cell_writes_funded on shared columns refuses before rebuilding any column.
    let one = Column::str(vec!["y".into()]);
    let writes: Vec<CellWrite> = (0..cols_n)
        .map(|col| CellWrite {
            col,
            rows: vec![0],
            values: one.clone(),
        })
        .collect();
    assert!(matches!(
        df.stage_cell_writes_funded(&writes, &MemoryBudget::tracked()),
        Err(VolasError::Memory(_))
    ));

    // Multi-row unsorted duplicate stage_cell_writes_funded on a small Str column preserves exact last-write-wins.
    let mut small = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["aa".into(), "bbb".into(), "cccc".into()])],
        None,
    )
    .unwrap();
    let batch = small
        .stage_cell_writes_funded(&[CellWrite {
            col: 0,
            rows: vec![2, 0, 2],
            values: Column::str(vec!["first".into(), "zero".into(), "last".into()]),
        }], &MemoryBudget::tracked())
        .unwrap();
    batch.land();
    assert!(small.column("s").unwrap().equals(&Column::str(vec![
        "zero".into(),
        "bbb".into(),
        "last".into()
    ])));
}

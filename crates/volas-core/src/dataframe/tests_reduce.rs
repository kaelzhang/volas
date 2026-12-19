use crate::column::reduce::{Reduction, ReductionOptions};
use crate::column::{Column, Scalar};
use crate::dataframe::DataFrame;
use crate::dtype::DType;
use crate::error::VolasError;
use crate::index::{Index, IndexKind};
use crate::materialization::MemoryBudget;
use crate::missing::NanPolicy;
use crate::tz::Tz;
use crate::validity::Validity;

fn nullable_f64(items: &[Option<f64>]) -> Column {
    let values: Vec<f64> = items.iter().map(|v| v.unwrap_or(0.0)).collect();
    let validity = Validity::from_valid_iter(items.len(), items.iter().map(Option::is_some)).unwrap();
    Column::f64_with(values, validity).unwrap()
}

fn i64_at(col: &Column, i: usize) -> Option<i64> {
    col.is_valid(i).then(|| col.as_i64().unwrap()[i])
}

fn f64_at(col: &Column, i: usize) -> Option<f64> {
    col.is_valid(i).then(|| col.as_f64().unwrap()[i])
}

fn dt_at(col: &Column, i: usize) -> Option<i64> {
    col.is_valid(i).then(|| col.as_datetime().unwrap()[i])
}

#[test]
fn reduce_all_skips_non_numeric_and_releases_transient_budget() {
    let df = DataFrame::new(
        vec!["a".into(), "b".into(), "s".into(), "flag".into()],
        vec![
            Column::i64(vec![1, 2]),
            Column::f64(vec![3.0, 4.0]),
            Column::str(vec!["x".into(), "y".into()]),
            Column::bool(vec![true, false]),
        ],
        None,
    )
    .unwrap();
    let mut budget = MemoryBudget::tracked();
    let sum = df.reduce_all(Reduction::Sum, ReductionOptions::default(), &mut budget).unwrap();
    assert_eq!(sum, Scalar::F64(11.0));
    assert_eq!(budget.shared_handle().unwrap().committed(), 0);

    let all_nan = DataFrame::new(vec!["a".into()], vec![Column::f64(vec![f64::NAN, f64::NAN])], None).unwrap();
    let prop = all_nan.reduce_all(Reduction::Sum, ReductionOptions::default(), &mut budget).unwrap();
    assert!(matches!(prop, Scalar::F64(v) if v.is_nan()));
    let omit = all_nan
        .reduce_all(
            Reduction::Sum,
            ReductionOptions { skipna: true, min_count: 1, nan_policy: NanPolicy::Omit },
            &mut budget,
        )
        .unwrap();
    assert_eq!(omit, Scalar::NA(DType::F64));

    let empty = DataFrame::new(vec!["a".into()], vec![Column::i64(vec![])], None).unwrap();
    let empty_sum = empty
        .reduce_all(
            Reduction::Sum,
            ReductionOptions { skipna: true, min_count: 0, nan_policy: NanPolicy::Propagate },
            &mut budget,
        )
        .unwrap();
    assert_eq!(empty_sum, Scalar::F64(0.0));

    let mut tight = MemoryBudget::with_cap(8);
    assert!(matches!(
        df.reduce_all(Reduction::Sum, ReductionOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.shared_handle().unwrap().committed(), 0);
}

#[test]
fn idx_extreme_preserves_index_dtype_handles_ties_na_and_empty() {
    let mut budget = MemoryBudget::tracked();
    // Ties return the FIRST occurrence's label; all-NA returns NA; str columns participate.
    let df_int = DataFrame::new(
        vec!["tie".into(), "all_na".into(), "all_nan".into(), "text".into()],
        vec![
            Column::i64(vec![5, 10, 10, 5]),
            nullable_f64(&[None, None, None, None]),
            Column::f64(vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN]),
            Column::str(vec!["b".into(), "a".into(), "c".into(), "c".into()]),
        ],
        Some(Index::new(None, IndexKind::Int64(vec![100, 200, 300, 400].into())).unwrap()),
    )
    .unwrap();

    let omit = ReductionOptions { skipna: true, min_count: 1, nan_policy: NanPolicy::Omit };
    let imax = df_int.idx_extreme(true, omit, &mut budget).unwrap();
    assert_eq!(imax.dtype(), DType::I64);
    assert_eq!(imax.index().label_at(0).as_str(), Some("tie"));
    assert_eq!(i64_at(imax.data(), 0), Some(200));
    assert_eq!(i64_at(imax.data(), 1), None);
    assert_eq!(i64_at(imax.data(), 2), None);
    assert_eq!(i64_at(imax.data(), 3), Some(300));

    let imin = df_int.idx_extreme(false, omit, &mut budget).unwrap();
    assert_eq!(i64_at(imin.data(), 0), Some(100));
    assert_eq!(i64_at(imin.data(), 3), Some(200));

    // Datetime index preserves exact epoch nanoseconds.
    let ts = vec![1_609_459_200_000_000_000i64, 1_609_545_600_000_000_000];
    let df_dt = DataFrame::new(
        vec!["v".into()],
        vec![Column::f64(vec![1.0, 9.0])],
        Some(Index::new(None, IndexKind::Datetime(ts.clone().into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let dt_max = df_dt.idx_extreme(true, ReductionOptions::default(), &mut budget).unwrap();
    assert_eq!(dt_max.dtype(), DType::Datetime);
    assert_eq!(dt_at(dt_max.data(), 0), Some(ts[1]));

    // String index preserves string labels.
    let df_str = DataFrame::new(
        vec!["v".into()],
        vec![nullable_f64(&[Some(3.0), None, Some(1.0)])],
        Some(Index::new(None, IndexKind::Str(vec!["r0".into(), "r1".into(), "r2".into()].into())).unwrap()),
    )
    .unwrap();
    let str_min = df_str.idx_extreme(false, ReductionOptions::default(), &mut budget).unwrap();
    assert_eq!(str_min.dtype(), DType::Utf8);
    assert_eq!(str_min.data().str_at(0), Some("r2"));

    // Empty frame returns all-NA labels.
    let empty = DataFrame::new(vec!["a".into()], vec![Column::f64(vec![])], None).unwrap();
    let empty_max = empty.idx_extreme(true, ReductionOptions::default(), &mut budget).unwrap();
    assert_eq!(empty_max.len(), 1);
    assert_eq!(i64_at(empty_max.data(), 0), None);

    // Tight budget rolls back.
    let mut tight = MemoryBudget::with_cap(8);
    assert!(matches!(
        df_int.idx_extreme(true, ReductionOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.shared_handle().unwrap().committed(), 0);
}

#[test]
fn pairwise_computes_corr_cov_skips_non_numeric_and_handles_edges() {
    let mut budget = MemoryBudget::tracked();
    let df = DataFrame::new(
        vec!["a".into(), "b".into(), "s".into(), "c".into()],
        vec![
            Column::f64(vec![1.0, 2.0, 3.0]),
            Column::f64(vec![2.0, 4.0, 6.0]),
            Column::str(vec!["x".into(), "y".into(), "z".into()]),
            Column::f64(vec![5.0, 5.0, 5.0]),
        ],
        None,
    )
    .unwrap();

    let corr = df.pairwise(Reduction::Corr, ReductionOptions::default(), &mut budget).unwrap();
    assert_eq!(corr.names(), &["a", "b", "c"]);
    assert_eq!(corr.height(), 3);
    assert_eq!(f64_at(corr.column("a").unwrap(), 0), Some(1.0));
    assert_eq!(f64_at(corr.column("a").unwrap(), 1), Some(1.0));
    assert!(f64_at(corr.column("c").unwrap(), 2).unwrap().is_nan());

    let cov = df.pairwise(Reduction::Cov { ddof: 1 }, ReductionOptions::default(), &mut budget).unwrap();
    assert_eq!(f64_at(cov.column("a").unwrap(), 0), Some(1.0));
    assert_eq!(f64_at(cov.column("b").unwrap(), 0), Some(2.0));
    assert_eq!(f64_at(cov.column("c").unwrap(), 2), Some(0.0));

    // Non-numeric-only frame yields a 0x0 frame.
    let str_only = DataFrame::new(vec!["s".into()], vec![Column::str(vec!["a".into()])], None).unwrap();
    let empty_corr = str_only.pairwise(Reduction::Corr, ReductionOptions::default(), &mut budget).unwrap();
    assert_eq!(empty_corr.width(), 0);
    assert_eq!(empty_corr.height(), 0);

    // Non-paired reduction is rejected.
    assert!(matches!(
        df.pairwise(Reduction::Sum, ReductionOptions::default(), &mut budget),
        Err(VolasError::Shape(_))
    ));

    // Tight budget rolls back.
    let mut tight = MemoryBudget::with_cap(8);
    assert!(matches!(
        df.pairwise(Reduction::Corr, ReductionOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.shared_handle().unwrap().committed(), 0);
}

#[test]
fn nunique_handles_mixed_dtypes_zeros_nan_empty_shared_and_budget() {
    let mut budget = MemoryBudget::tracked();
    let shared = nullable_f64(&[Some(0.0), Some(-0.0), None, Some(f64::NAN), Some(f64::NAN), Some(1.0)]);
    let df = DataFrame::new(
        vec!["f1".into(), "f2".into(), "s".into(), "all_na".into()],
        vec![
            shared.clone(),
            shared,
            Column::str(vec!["a".into(), "b".into(), "a".into(), "c".into(), "b".into(), "a".into()]),
            nullable_f64(&[None, None, None, None, None, None]),
        ],
        None,
    )
    .unwrap();

    let out = df.nunique(&mut budget).unwrap();
    assert_eq!(out.dtype(), DType::I64);
    assert_eq!(out.data().as_i64(), Some(&[3, 3, 3, 0][..]));
    assert_eq!(out.index().label_at(0).as_str(), Some("f1"));
    assert_eq!(out.index().label_at(3).as_str(), Some("all_na"));

    let empty = DataFrame::new(vec!["a".into()], vec![Column::i64(vec![])], None).unwrap();
    assert_eq!(empty.nunique(&mut budget).unwrap().data().as_i64(), Some(&[0][..]));

    let mut tight = MemoryBudget::with_cap(8);
    assert!(matches!(df.nunique(&mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.shared_handle().unwrap().committed(), 0);
}

#[test]
fn nunique_and_pairwise_admit_cache_and_column_vec_within_budget() {
    // 64 distinct empty i64 columns: persistent output is only counts + str index,
    // so capping the budget at the committed persistent size must reject the
    // transient SeededHashMap cache.
    let width = 64usize;
    let names: Vec<String> = (0..width).map(|i| format!("c{i:02}")).collect();
    let cols: Vec<Column> = (0..width).map(|_| Column::i64(vec![])).collect();
    let df = DataFrame::new(names, cols, None).unwrap();

    let mut measure = MemoryBudget::tracked();
    let _ = df.nunique(&mut measure).unwrap();
    let persistent = u64::try_from(measure.shared_handle().unwrap().committed()).unwrap();
    let mut exact = MemoryBudget::with_cap(persistent);
    assert!(
        matches!(df.nunique(&mut exact), Err(VolasError::Memory(_))),
        "nunique must reject when budget has no room for the identity cache (persistent={persistent})"
    );
    assert_eq!(exact.shared_handle().unwrap().committed(), 0);

    // Pairwise on a 16-column numeric frame must also account for the outer Vec<Column>
    // inside the caller's MemoryBudget and avoid unbounded() fallback.
    let pwidth = 16usize;
    let pnames: Vec<String> = (0..pwidth).map(|i| format!("p{i:02}")).collect();
    let pcols: Vec<Column> = (0..pwidth).map(|i| Column::f64(vec![1.0 + i as f64, 2.0 + i as f64])).collect();
    let pdf = DataFrame::new(pnames, pcols, None).unwrap();
    let mut pmeasure = MemoryBudget::tracked();
    let _ = pdf.pairwise(Reduction::Corr, ReductionOptions::default(), &mut pmeasure).unwrap();
    let ppersistent = u64::try_from(pmeasure.shared_handle().unwrap().committed()).unwrap();
    // Cap 1 byte below committed: must fail cleanly and roll back.
    let mut ptight = MemoryBudget::with_cap(ppersistent.saturating_sub(1));
    assert!(matches!(
        pdf.pairwise(Reduction::Corr, ReductionOptions::default(), &mut ptight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(ptight.shared_handle().unwrap().committed(), 0);
}

#[test]
fn row_duplicated_admits_column_dedup_set_and_key_cols() {
    let width = 1024usize;
    let names: Vec<String> = (0..width).map(|i| format!("c{i:04}")).collect();
    let cols: Vec<Column> = (0..width).map(|_| Column::i64(vec![1])).collect();
    let df = DataFrame::new(names, cols, None).unwrap();

    let mut tight = MemoryBudget::with_cap(1024);
    assert!(
        matches!(
            df.row_duplicated(None, crate::DuplicateKeep::First, &mut tight),
            Err(VolasError::Memory(_))
        ),
        "row_duplicated must reject when budget cannot fit seen set and key_cols"
    );
    assert_eq!(tight.shared_handle().unwrap().committed(), 0);
}

#[test]
fn idx_extreme_accounts_for_live_positions_during_label_materialization() {
    let width = 256usize;
    let names: Vec<String> = (0..width).map(|i| format!("c{i:03}")).collect();
    let cols: Vec<Column> = (0..width).map(|_| Column::i64(vec![1])).collect();
    let df = DataFrame::new(names, cols, None).unwrap();

    let mut measure = MemoryBudget::tracked();
    let _ = df.idx_extreme(true, ReductionOptions::default(), &mut measure).unwrap();
    let persistent = u64::try_from(measure.shared_handle().unwrap().committed()).unwrap();
    let mut exact = MemoryBudget::with_cap(persistent);
    assert!(
        matches!(
            df.idx_extreme(true, ReductionOptions::default(), &mut exact),
            Err(VolasError::Memory(_))
        ),
        "idx_extreme must reject when budget fits persistent output ({persistent}) but not positions + labels peak"
    );
    assert_eq!(exact.shared_handle().unwrap().committed(), 0);
}

#[test]
fn pairwise_accounts_for_live_scratch_and_names_peak() {
    let width = 16usize;
    let names: Vec<String> = (0..width).map(|i| format!("p{i:02}")).collect();
    let cols: Vec<Column> = (0..width).map(|i| Column::f64(vec![1.0 + i as f64, 2.0 + i as f64])).collect();
    let df = DataFrame::new(names, cols, None).unwrap();

    let mut measure = MemoryBudget::tracked();
    let _ = df.pairwise(Reduction::Corr, ReductionOptions::default(), &mut measure).unwrap();
    let persistent = u64::try_from(measure.shared_handle().unwrap().committed()).unwrap();
    let mut exact = MemoryBudget::with_cap(persistent);
    assert!(
        matches!(
            df.pairwise(Reduction::Corr, ReductionOptions::default(), &mut exact),
            Err(VolasError::Memory(_))
        ),
        "pairwise must reject when budget fits persistent output ({persistent}) but not live scratch peak"
    );
    assert_eq!(exact.shared_handle().unwrap().committed(), 0);
}

#[test]
fn nunique_accounts_for_live_cache_during_column_nunique() {
    let width = 64usize;
    let rows = 64usize;
    let names: Vec<String> = (0..width).map(|i| format!("c{i:02}")).collect();
    let cols: Vec<Column> = (0..width)
        .map(|c| Column::i64((0..rows).map(|r| (c * rows + r) as i64).collect()))
        .collect();
    let df = DataFrame::new(names, cols, None).unwrap();

    // Budget fits counts + cache peak (and counts + single column nunique separately),
    // but NOT counts + resident cache + column nunique simultaneously.
    let counts_bytes = (width as u64) * 8;
    let cache_bytes = u64::try_from(
        crate::materialization::hashmap_table_bytes::<crate::ColumnIdentity, i64>(width)
    ).unwrap();
    let cap = counts_bytes + cache_bytes + 64;
    let mut tight = MemoryBudget::with_cap(cap);
    assert!(
        matches!(df.nunique(&mut tight), Err(VolasError::Memory(_))),
        "nunique must reject when resident cache + column nunique table exceeds budget ({cap})"
    );
    assert_eq!(tight.shared_handle().unwrap().committed(), 0);
}

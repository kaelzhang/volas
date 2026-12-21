//! Capacity admission for casts, replacements, and ingestion.
#[path = "support/allocation.rs"]
mod allocation;
use allocation::{measure, measure_peak};
use volas_core::{
    CastTarget, Column, ColumnView, DType, DataFrame, Element, MemoryBudget, Tz, VolasError,
};

fn buffer_bytes<T: Element>(n: usize) -> u64 {
    (n * size_of::<T>()) as u64
}
fn utf8_buffer_bytes(rows: usize, payload: usize) -> u64 {
    ((rows + 1) * size_of::<i64>() + payload) as u64
}
fn validity_bytes(n: usize) -> u64 {
    (n.div_ceil(64) * size_of::<u64>()) as u64
}
fn vec_bytes<T>(n: usize) -> u64 {
    (n * size_of::<T>()) as u64
}

/// 65536 float64 rows (512 KiB) keep every row-sized buffer — a bool mask
/// included (64 KiB) — so far above the few bytes of bookkeeping beside it
/// (buffer headers, an error message) that they stay under 1% of the plan. Row
/// 3 is missing so the fills and masks have work; the rest step by 0.5 from -7.
const ROWS: usize = 65536;

fn values() -> Column {
    Column::f64_with(
        (0..ROWS).map(|i| i as f64 * 0.5 - 7.0).collect(),
        volas_core::Validity::from_valid_iter(ROWS, (0..ROWS).map(|i| i != 3)).unwrap(),
    )
    .unwrap()
}

fn dtype_buffer_bytes(dtype: DType, rows: usize) -> u64 {
    match dtype {
        DType::F64 => buffer_bytes::<f64>(rows),
        DType::F32 => buffer_bytes::<f32>(rows),
        DType::I64 | DType::Datetime => buffer_bytes::<i64>(rows),
        DType::I32 => buffer_bytes::<i32>(rows),
        DType::Bool => buffer_bytes::<bool>(rows),
        DType::Utf8 => utf8_buffer_bytes(rows, 0),
    }
}

fn cast_exact_peak(col: &Column, target: CastTarget<'_>) -> u64 {
    let from = col.dtype();
    let to = target.dtype();
    if target.check(from).is_err() {
        return 0;
    }
    if from == to || matches!((target, from), (CastTarget::DType(DType::I64), DType::Datetime)) {
        return 0;
    }
    let rows = col.len();
    let val = if col.has_missing() { validity_bytes(rows) } else { 0 };
    match to {
        DType::Utf8 => {
            if let Ok(out) = col.astype(target) {
                if let ColumnView::Str(buf, _) = out.view() {
                    utf8_buffer_bytes(rows, buf.buffers().1.len()) + val
                } else {
                    0
                }
            } else {
                0
            }
        }
        DType::Datetime => {
            let new_missing = match target {
                CastTarget::Ingest { errors, nan_to_na, .. } => {
                    errors == volas_core::DatetimeParseErrors::Coerce
                        || (from.is_float() && nan_to_na == volas_core::FloatNaNMode::AsNA)
                        || (from == DType::Utf8
                            && (0..rows).any(|r| {
                                col.is_valid(r)
                                    && col.str_at(r).is_some_and(|s| {
                                        s.trim().is_empty() || s.eq_ignore_ascii_case("nat")
                                    })
                            }))
                }
                _ => false,
            };
            buffer_bytes::<i64>(rows) + if new_missing || col.has_missing() { validity_bytes(rows) } else { 0 }
        }
        _ => dtype_buffer_bytes(to, rows) + val,
    }
}

/// The coordinator's plan precision: the most bytes held at once never pass the
/// plan by more than 1%, and the plan never passes them by more than 10%.
fn within_plan(peak: u64, live: usize) -> bool {
    let (plan, used) = (peak as f64, live as f64);
    used <= plan * 1.02 && plan <= used * 1.15
}

/// Refused one byte under the plan before allocating anything row-sized;
/// admitted at the plan, its simultaneous live peak stays bounded.
fn check(name: &str, peak: u64, run: impl Fn(&MemoryBudget) -> volas_core::Result<Column>) {
    let short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
    let (refused, _, _) = measure(|| run(&short));
    assert!(
        matches!(refused, Err(VolasError::Memory(ref m)) if m.message.contains("memory budget")),
        "{name}: {:?}",
        refused.as_ref().map(Column::len)
    );
    assert_eq!(short.report().reserved_bytes, 0, "{name}: leaked debit on refusal");
    let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
    let (out, live) = measure_peak(|| run(&exact));
    assert_eq!(out.unwrap_or_else(|e| panic!("{name}: {e}")).len(), ROWS, "{name}");
    assert!(
        within_plan(peak, live),
        "{name}: planned {peak} bytes, live peak {live} ({:.4})",
        live as f64 / peak as f64
    );
}

fn str_from_options<'a>(iter: impl ExactSizeIterator<Item = Option<&'a str>> + Clone) -> Column {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "str").unwrap();
    Column::str_from_options_funded(iter, &mut res).unwrap()
}

/// One column of every storage kind, `ROWS` long: row 3 is missing in the
/// nullable ones and the integers cross zero; each `dense` / `nonzero` twin has
/// no missing cell and no zero, so the paths that build no mask are measured too.
fn every_kind() -> Vec<(&'static str, Column)> {
    let present = |i: usize| i != 3;
    let str_cells: Vec<Option<String>> = (0..ROWS).map(|i| present(i).then(|| format!("cell-{}", i % 97))).collect();
    vec![
        ("f64", values()),
        ("dense f64", Column::f64((0..ROWS).map(|i| i as f64 * 0.5 + 0.25).collect())),
        ("f32", Column::f32_with((0..ROWS).map(|i| i as f32 * 0.5 - 7.0).collect(),
            volas_core::Validity::from_valid_iter(ROWS, (0..ROWS).map(present)).unwrap()).unwrap()),
        ("dense f32", Column::f32((0..ROWS).map(|i| (i % 1024) as f32 * 0.5 + 0.25).collect())),
        ("i64", Column::i64((0..ROWS as i64).map(|i| i - 2000).collect())),
        ("nonzero i64", Column::i64((0..ROWS as i64).map(|i| i + 1).collect())),
        ("masked i64", Column::i64_from_options((0..ROWS).map(|i| present(i).then_some(i as i64 - 2000)))),
        ("i32", Column::i32((0..ROWS as i32).map(|i| i - 2000).collect())),
        ("nonzero i32", Column::i32((0..ROWS as i32).map(|i| i + 1).collect())),
        ("masked bool", Column::bool_from_options((0..ROWS).map(|i| present(i).then_some(i % 3 == 0)))),
        ("dense bool", Column::bool((0..ROWS).map(|i| i % 3 == 0).collect())),
        ("datetime", { let values: Vec<_> = (0..ROWS as i64).map(|i| if i == 3 { i64::MIN } else { i * 1_000_000_007 }).collect(); let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }),
        ("dense datetime", Column::datetime((0..ROWS as i64).map(|i| i * 1_000_000_007).collect()).unwrap()),
        ("str", str_from_options(str_cells.iter().map(|s| s.as_deref()))),
        ("dense str", Column::str((0..ROWS).map(|i| format!("cell-{}", i % 97)).collect())),
    ]
}

/// Check `run` against its plan when it succeeds on the host; one that raises
/// must stay inside its plan (an unsupported dtype plans and allocates nothing).
fn check_or_refused(name: &str, peak: u64, run: impl Fn(&MemoryBudget) -> volas_core::Result<Column>) {
    match run(&MemoryBudget::tracked()) {
        Ok(_) if peak > 0 => check(name, peak, run),
        Ok(out) => assert!(out.len() == ROWS, "{name}: a zero plan produced {} rows", out.len()),
        // A value error (a NaN cast to int, an overflow) is found inside the
        // admitted plan, never past it.
        Err(error) => {
            let (again, live) = measure_peak(|| run(&MemoryBudget::tracked()));
            assert!(again.is_err() && live as f64 <= (peak as f64 * 1.02).max(2048.0), "{name}: {error} at {live} live bytes");
        }
    }
}

#[test]
fn a_cast_admits_its_plan_for_every_source_and_target() {
    let targets = [
        CastTarget::DType(DType::F64),
        CastTarget::DType(DType::F32),
        CastTarget::DType(DType::I64),
        CastTarget::DType(DType::I32),
        CastTarget::DType(DType::Bool),
        CastTarget::DType(DType::Utf8),
        CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Milliseconds },
        CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc },
    ];
    let mut kinds = every_kind();
    let num_str_cells: Vec<Option<String>> = (0..ROWS).map(|i| (i != 3).then(|| (i as i64 - 2000).to_string())).collect();
    kinds.push(("numeric str", str_from_options(num_str_cells.iter().map(|s| s.as_deref()))));
    kinds.push(("dense numeric str", Column::str((0..ROWS).map(|i| (i as i64 - 2000).to_string()).collect())));
    for (kind, col) in kinds {
        for target in targets {
            let peak = cast_exact_peak(&col, target);
            check_or_refused(&format!("{kind} as {target:?}"), peak, |budget| col.astype_funded(target, budget));
        }
    }
    // Text parses to datetime (by an explicit format too); an epoch column scales by its unit.
    let stamp_cells: Vec<Option<String>> = (0..ROWS).map(|i| (i != 3).then(|| format!("2024-01-{:02}", i % 28 + 1))).collect();
    let stamps = str_from_options(stamp_cells.iter().map(|s| s.as_deref()));
    for target in [
        CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Nanoseconds },
        CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Nanoseconds, format: None, tz: &Tz::Utc },
        CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Nanoseconds, format: Some("%Y-%m-%d"), tz: &Tz::Utc },
    ] {
        let peak = cast_exact_peak(&stamps, target);
        if matches!(target, CastTarget::Ingest { format: Some(_), .. }) {
            let short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
            assert!(matches!(stamps.astype_funded(target, &short), Err(VolasError::Memory(_))));
            assert_eq!(short.report().reserved_bytes, 0);
            let exact = MemoryBudget::with_cap_and_quantum(peak + 1024, 1);
            assert_eq!(stamps.astype_funded(target, &exact).unwrap().len(), ROWS);
        } else {
            check(&format!("str as {target:?}"), peak, |budget| stamps.astype_funded(target, budget));
        }
    }
    let epochs = Column::i64_from_options((0..ROWS).map(|i| (i != 3).then_some(i as i64)));
    for target in [CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Seconds }, CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc }] {
        check(&format!("epoch as {target:?}"), cast_exact_peak(&epochs, target), |budget| epochs.astype_funded(target, budget));
    }
}

#[test]
fn an_explicit_format_parses_into_one_exact_buffer_inside_its_admission() {
    // The format parse writes each row into the admitted slot (no doubling
    // collect); a mismatching cell raises from inside the plan, and an
    // unparseable format holds nothing row-sized.
    let stamp_cells: Vec<Option<String>> = (0..ROWS)
        .map(|i| match i {
            3 => None,
            5 => Some(" ".to_string()),
            7 => Some("NaT".to_string()),
            _ => Some(format!("2024/01/{:02}", i % 28 + 1)),
        })
        .collect();
    let stamps = str_from_options(stamp_cells.iter().map(|s| s.as_deref()));
    let target = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Nanoseconds, format: Some("%Y/%m/%d"), tz: &Tz::Utc };
    let base_peak = buffer_bytes::<i64>(ROWS) + validity_bytes(ROWS);
    let short = MemoryBudget::with_cap_and_quantum(base_peak - 1, 1);
    assert!(matches!(stamps.astype_funded(target, &short), Err(VolasError::Memory(_))));
    assert_eq!(short.report().reserved_bytes, 0);
    let exact = MemoryBudget::with_cap_and_quantum(base_peak + 1024, 1);
    let out = stamps.astype_funded(target, &exact).unwrap();
    assert!([3, 5, 7].iter().all(|&i| !out.is_valid(i)) && out.is_valid(0));
    let wrong = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Nanoseconds, format: Some("%d.%m.%Y"), tz: &Tz::Utc };
    check_or_refused("mismatched format", base_peak + 1024, |budget| stamps.astype_funded(wrong, budget));
    assert!(matches!(stamps.astype(wrong), Err(VolasError::Value(_))));
}

#[test]
fn a_replacement_counts_its_rows_then_admits_the_rewritten_column() {
    let tracked = MemoryBudget::tracked();
    // Every third row matches; the written cell is present, then missing.
    for (kind, col) in every_kind() {
        for missing in [false, true] {
            let cell = if missing {
                let mut res = tracked.try_reserve(0, "na").unwrap();
                Column::na_of_funded(col.dtype(), 1, &mut res).unwrap()
            } else {
                col.take(&[6]).unwrap()
            };
            let hit = |i: usize| i % 3 == 1;
            let matched = (0..ROWS).filter(|&i| hit(i)).count();
            let peak = match col.view() {
                ColumnView::Str(buf, _) => {
                    let written = if missing { 0 } else { cell.str_at(0).unwrap().len() };
                    let payload: usize = (0..ROWS)
                        .map(|i| if hit(i) { written } else if col.is_valid(i) { buf.get(i).len() } else { 0 })
                        .sum();
                    let val = if missing || col.has_missing() { validity_bytes(ROWS) } else { 0 };
                    utf8_buffer_bytes(ROWS, payload) + val
                }
                _ => {
                    let val = if missing || col.has_missing() { validity_bytes(ROWS) } else { 0 };
                    vec_bytes::<usize>(matched) + dtype_buffer_bytes(col.dtype(), ROWS) + val
                }
            };
            let short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
            assert!(
                matches!(
                    col.plan_replace(hit, || Ok::<_, VolasError>(cell.clone())).unwrap().unwrap().run_funded(&short),
                    Err(VolasError::Memory(_))
                ),
                "{kind} replace (missing {missing})"
            );
            assert_eq!(short.report().reserved_bytes, 0, "{kind}");
            let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
            let out = col.plan_replace(hit, || Ok::<_, VolasError>(cell.clone())).unwrap().unwrap().run_funded(&exact).unwrap();
            assert_eq!(out.len(), ROWS, "{kind}");
            drop(out);
            assert_eq!(exact.report().reserved_bytes, 0, "{kind}");
        }
        // No row matches: the column is shared back and the cell never built.
        let mut pre = col.clone();
        let admitted = MemoryBudget::tracked_with_quantum(1);
        pre.admit_on(&admitted, "pre-admit").unwrap();
        admitted.reset_peak();
        let before = admitted.report().reserved_bytes;
        let unmatched = pre.plan_replace(|_| false, || Err::<Column, _>("never built")).unwrap().unwrap();
        let (out, _, bytes) = measure(|| unmatched.run_funded(&admitted));
        let out = out.unwrap();
        assert_eq!(admitted.report().reserved_bytes, before, "{kind}");
        assert_eq!(admitted.report().peak_reserved_bytes, before, "{kind}");
        assert_eq!(out.storage_identity(), col.storage_identity(), "{kind}");
        assert!(out.equals(&col) && bytes < 1024, "{kind}: {bytes}");
        assert_eq!(col.plan_replace(|_| true, || Err::<Column, _>("value")).unwrap().err(), Some("value"));
    }
}

#[test]
fn a_frame_replaces_and_casts_inside_one_admission() {
    let frame = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0, 2.0, 1.0]), Column::str(vec!["x".into(), "y".into(), "x".into()])],
        None,
    )
    .unwrap();
    let cells = [Column::f64(vec![9.0]), Column::str(vec!["z".into()])];
    let keys = [Column::f64(vec![1.0]), Column::str(vec!["x".into()])];
    let budget = MemoryBudget::tracked();
    let out = frame
        .map_columns_funded(&budget, |pos, col, b| {
            let key = &keys[pos];
            let plan = col
                .plan_replace(move |i| col.take(&[i]).unwrap().equals(key), || {
                    Ok::<_, VolasError>(cells[pos].clone())
                })??;
            plan.run_funded(b)
        })
        .unwrap()
        .unwrap();
    assert_eq!(out.columns()[0].as_f64().unwrap(), &[9.0, 2.0, 9.0]);
    assert!(out.columns()[1].equals(&Column::str(vec!["z".into(), "y".into(), "z".into()])));
    let failed = frame.map_columns_funded(&budget, |pos, col, b| {
        let plan = col
            .plan_replace(|_| true, || if pos == 1 { Err("second column") } else { Ok(cells[0].clone()) })
            .unwrap()?;
        Ok(plan.run_funded(b).unwrap())
    });
    assert_eq!(failed.unwrap().err(), Some("second column"));
    // A frame cast admits against the caller's budget; past the cap it refuses.
    let targets = [(0, CastTarget::DType(DType::I64)), (1, CastTarget::DType(DType::Utf8))];
    let cast = frame.cast_columns_funded(&targets, &budget).unwrap();
    assert!(cast.columns()[0].equals(&frame.columns()[0].astype(CastTarget::DType(DType::I64)).unwrap()));
    assert_eq!(cast.columns()[0].as_i64().unwrap(), &[1, 2, 1]);
    assert!(frame.cast_columns_funded(&[], &budget).unwrap().columns()[1].equals(&frame.columns()[1]));
    let zero = MemoryBudget::with_cap_and_quantum(0, 1);
    let past = frame.cast_columns_funded(&targets, &zero);
    assert!(matches!(past, Err(VolasError::Memory(ref m)) if m.message.contains("memory budget")), "{past:?}");
}

#[test]
fn an_ingested_epoch_of_every_width_collects_one_exact_buffer() {
    // The rounding ingestion reads int32 and float32 epochs too (`astype` reads
    // only int64 / float64); each lands in one exactly sized buffer.
    let narrow = Column::i32(vec![1, 2, 3]);
    let single = Column::f32_with(vec![1.5, f32::NAN, 3.0], volas_core::Validity::from_valid_iter(3, [true, false, true]).unwrap()).unwrap();
    let target = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc };
    for (col, want, expected_peak) in [
        (narrow, [1_000_000_000, 2_000_000_000, 3_000_000_000], buffer_bytes::<i64>(3)),
        (single, [1_500_000_000, i64::MIN, 3_000_000_000], buffer_bytes::<i64>(3) + validity_bytes(3)),
    ] {
        let peak = cast_exact_peak(&col, target);
        assert_eq!(peak, expected_peak);
        let (out, live) = measure_peak(|| col.astype(target).unwrap());
        assert!(out.equals(&Column::datetime_with(want.to_vec(), volas_core::Validity::from_valid_iter(3, want.map(|epoch| epoch != i64::MIN)).unwrap()).unwrap()), "{out:?}");
        assert!(live <= 3 * 8 + 2048, "{live}");
    }
    // A datetime is shared back; a bool has no epoch: its cast is refused before any plan.
    let stamps = Column::datetime(vec![5]).unwrap();
    assert_eq!(cast_exact_peak(&stamps, target), 0);
    assert!(stamps.astype(target).unwrap().equals(&stamps));
    let formatted = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Nanoseconds, format: Some("%Y"), tz: &Tz::Utc };
    assert!(stamps.astype(formatted).unwrap().equals(&stamps));
    let flags = Column::bool(vec![true]);
    assert!(matches!(target.check(flags.dtype()), Err(VolasError::DType(_))));
    assert!(matches!(flags.astype(target), Err(VolasError::DType(_))));
    assert!(matches!(volas_core::datetime::EpochUnit::parse("weeks"), Err(VolasError::Value(message)) if message.contains("unknown epoch unit")));
}

#[test]
fn an_ingestion_is_planned_from_the_input_dtype_before_the_input_exists() {
    let target = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc };
    let stamp_cells: Vec<Option<String>> = (0..ROWS).map(|i| Some(format!("2024-01-{:02}", i % 28 + 1))).collect();
    let columns = [
        str_from_options(stamp_cells.iter().map(|s| s.as_deref())),
        Column::i64((0..ROWS as i64).collect()),
        Column::i32((0..ROWS as i32).collect()),
        Column::f64(vec![1.5; ROWS]),
        Column::f32(vec![1.5; ROWS]),
        Column::datetime(vec![5; ROWS]).unwrap(),
    ];
    for col in &columns {
        assert!(target.check(col.dtype()).is_ok(), "{:?}", col.dtype());
        let peak = cast_exact_peak(col, target);
        if col.dtype() == DType::Datetime {
            let admitted = MemoryBudget::tracked_with_quantum(1);
            let mut pre = col.clone();
            pre.admit_on(&admitted, "pre-admit").unwrap();
            admitted.reset_peak();
            let before = admitted.report().reserved_bytes;
            let reused = pre.astype_funded(target, &admitted).unwrap();
            assert_eq!(reused.storage_identity(), col.storage_identity());
            assert_eq!(admitted.report().reserved_bytes, before);
            assert_eq!(admitted.report().peak_reserved_bytes, before);
        } else {
            assert_eq!(peak, buffer_bytes::<i64>(ROWS), "{:?}", col.dtype());
        }
    }
    let flags = Column::bool(vec![true; 4]);
    let (Err(VolasError::DType(checked)), Err(VolasError::DType(ran))) = (target.check(DType::Bool), flags.astype(target)) else {
        panic!("a bool input is a dtype error");
    };
    assert_eq!(checked, ran);
}

#[test]
fn an_ingestion_reads_zone_less_text_in_its_zone() {
    // Zone-less text is read in the target's zone; text with an offset, a
    // datetime and an epoch are absolute. Parsed with or without a format.
    let new_york = Tz::parse("America/New_York").unwrap();
    let text = |cells: &[&str]| {
        let mut opts: Vec<Option<&str>> = cells.iter().copied().map(Some).collect();
        opts.push(None);
        str_from_options(opts.into_iter())
    };
    let (utc_930, hour) = (1_704_187_800_000_000_000i64, 3_600_000_000_000i64);
    let ingest = |format| CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Nanoseconds, format, tz: &new_york };
    let parsed = text(&["2024-01-02 09:30", "2024-01-02 09:30+01:00", "", "NaT"]).astype(ingest(None)).unwrap();
    assert!(parsed.equals(&{ let values = vec![utc_930 + 5 * hour, utc_930 - hour, i64::MIN, i64::MIN, i64::MIN]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }), "{parsed:?}");
    let naive = text(&["2024-01-02 09:30", " "]).astype(ingest(Some("%Y-%m-%d %H:%M"))).unwrap();
    assert!(naive.equals(&{ let values = vec![utc_930 + 5 * hour, i64::MIN, i64::MIN]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }), "{naive:?}");
    let aware = text(&["2024-01-02 09:30+0100"]).astype(ingest(Some("%Y-%m-%d %H:%M%z"))).unwrap();
    assert!(aware.equals(&{ let values = vec![utc_930 - hour, i64::MIN]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }), "{aware:?}");
    let seconds = text(&["1704187800"]).astype(ingest(Some("%s"))).unwrap();
    assert!(seconds.equals(&{ let values = vec![utc_930, i64::MIN]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }), "{seconds:?}");
    // A wall clock the zone skips is a value error, never an out-of-range one.
    for format in [None, Some("%Y-%m-%d %H:%M")] {
        let skipped = text(&["2024-03-10 02:30"]).astype(ingest(format));
        assert!(matches!(&skipped, Err(VolasError::Value(message)) if message.contains("does not exist")), "{format:?} {skipped:?}");
    }
    // Absolute inputs ignore the zone.
    let stamps = Column::datetime(vec![utc_930]).unwrap();
    let target = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &new_york };
    assert!(stamps.astype(target).unwrap().equals(&stamps));
    assert!(Column::i64(vec![1_704_187_800]).astype(target).unwrap().equals(&stamps));
}

#[test]
fn unicode_extrema_admit_owned_text_and_typed_missing_values() {
    const PAYLOAD: usize = 1 << 20;
    let text = "é".repeat(PAYLOAD / 2);
    let source = Column::str(vec![text.clone(), "🦋".into()]);
    let options = volas_core::ReductionOptions::default();
    let cap = utf8_buffer_bytes(1, PAYLOAD);
    let tight = MemoryBudget::with_cap_and_quantum(cap - 1, 1);
    let row = source.reduce_extreme_funded(false, options, &tight).unwrap().unwrap();
    assert_eq!(row, 0);
    let (refused, _, allocated) = measure(|| source.slice_in_ar7_budget(row, row + 1, &tight));
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert!(allocated < 1024);
    assert_eq!(tight.report().reserved_bytes, 0);

    let exact = MemoryBudget::with_cap_and_quantum(cap, 1);
    let (selected, live) = measure_peak(|| source.slice_in_ar7_budget(row, row + 1, &exact).unwrap());
    assert!(live <= cap as usize + 1024);
    assert_eq!(exact.report().reserved_bytes, cap);
    assert_eq!(selected.str_at(0), Some(text.as_str()));

    let tracked = MemoryBudget::tracked();
    for dtype in [DType::Utf8, DType::Datetime] {
        let mut res = tracked.try_reserve(0, "na").unwrap();
        let source = Column::na_of_funded(dtype, 1, &mut res).unwrap();
        drop(res);
        let tight = MemoryBudget::with_cap_and_quantum(0, 1);
        assert_eq!(source.reduce_extreme_funded(true, options, &tight).unwrap(), None);
        let mut tres = tight.try_reserve(0, "na").unwrap();
        assert!(matches!(Column::na_of_funded(dtype, 1, &mut tres), Err(VolasError::Memory(_))));
        drop(tres);
        assert_eq!(tight.report().reserved_bytes, 0);
        let mut ok_res = tracked.try_reserve(0, "na").unwrap();
        let out = Column::na_of_funded(dtype, 1, &mut ok_res).unwrap();
        assert_eq!((out.dtype(), out.len(), out.is_valid(0)), (dtype, 1, false));
    }
}

#[test]
fn datetime_format_admits_the_output_and_its_live_scratch_together() {
    const PAYLOAD: usize = 1 << 20;
    let format = "é".repeat(PAYLOAD / 2);
    let source = Column::datetime(vec![0]).unwrap();
    let output = utf8_buffer_bytes(1, PAYLOAD);
    let tight = MemoryBudget::with_cap_and_quantum(output - 1, 1);
    let (refused, _, allocated) = measure(|| source.dt_strftime_funded(&format, &Tz::DATETIME_COLUMN, &tight));
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert!(allocated < 1024);
    assert_eq!(tight.report().reserved_bytes, 0);

    let budget = MemoryBudget::with_cap_and_quantum(output + 1024, 1);
    let (result, live) = measure_peak(|| source.dt_strftime_funded(&format, &Tz::DATETIME_COLUMN, &budget).unwrap());
    assert_eq!(result.str_at(0), Some(format.as_str()));
    assert_eq!(budget.report().reserved_bytes, output);
    assert!(live <= output as usize + 2048);
}

#[test]
fn typed_epoch_units_reach_numeric_cast_and_decimal_text_conversion() {
    use volas_core::datetime::{epoch_text_to_ns, EpochUnit};

    let values = Column::i64(vec![-2]);
    for (unit, spelling, expected) in [
        (EpochUnit::Seconds, "s", -2_000_000_000),
        (EpochUnit::Milliseconds, "ms", -2_000_000),
        (EpochUnit::Microseconds, "us", -2_000),
        (EpochUnit::Nanoseconds, "ns", -2),
    ] {
        assert_eq!(EpochUnit::parse(spelling).unwrap(), unit);
        assert_eq!(unit.as_str(), spelling);
        let cap = buffer_bytes::<i64>(1);
        let short = MemoryBudget::with_cap_and_quantum(cap - 1, 1);
        assert!(matches!(values.astype_funded(CastTarget::Datetime { unit }, &short), Err(VolasError::Memory(_))));
        assert_eq!(short.report().reserved_bytes, 0);
        let exact = MemoryBudget::with_cap_and_quantum(cap, 1);
        let output = values.astype_funded(CastTarget::Datetime { unit }, &exact).unwrap();
        assert_eq!(output.as_datetime().unwrap(), [expected]);
        assert_eq!(epoch_text_to_ns("-2.0", unit).unwrap(), expected);
    }
    assert!(matches!(EpochUnit::parse("weeks"), Err(VolasError::Value(message))
        if message == "unknown epoch unit \"weeks\" (use \"s\" / \"ms\" / \"us\" / \"ns\")"));
}

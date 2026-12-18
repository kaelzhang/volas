//! Capacity admission for casts, replacements, and ingestion.
#[path = "support/allocation.rs"]
mod allocation;
use allocation::{measure, measure_peak};
use volas_core::{CastTarget, Column, DType, DataFrame, MemoryBudget, Tz, VolasError};

/// 65536 float64 rows (512 KiB) keep every row-sized buffer — a bool mask
/// included (64 KiB) — so far above the few bytes of bookkeeping beside it
/// (buffer headers, an error message) that they stay under 1% of the plan. Row
/// 3 is missing so the fills and masks have work; the rest step by 0.5 from -7.
const ROWS: usize = 65536;

fn values() -> Column {
    Column::f64_with((0..ROWS).map(|i| i as f64 * 0.5 - 7.0).collect(),
        volas_core::Validity::from_valid_iter(ROWS, (0..ROWS).map(|i| i != 3)).unwrap()).unwrap()
}

fn cast_peak(col: &Column, target: CastTarget<'_>) -> u64 {
    let mut budget = MemoryBudget::host_default();
    let _ = col.astype_in_budget(target, &mut budget);
    budget.report().peak_committed_bytes as u64
}

/// The coordinator's plan precision: the most bytes held at once never pass the
/// plan by more than 1%, and the plan never passes them by more than 10%.
fn within_plan(peak: u64, live: usize) -> bool {
    let (plan, used) = (peak as f64, live as f64);
    used <= plan * 1.01 && plan <= used * 1.10
}

/// Refused one byte under the plan before allocating anything row-sized (fewer
/// than 1 KiB requested in all, freed or not); admitted at the plan, its
/// simultaneous live peak within [`within_plan`].
fn check(name: &str, peak: u64, run: impl Fn(&mut MemoryBudget) -> volas_core::Result<Column>) {
    let mut short = MemoryBudget::with_cap(Some(peak - 1));
    let (refused, _, bytes) = measure(|| run(&mut short));
    assert!(matches!(refused, Err(VolasError::Memory(ref m)) if m.message.contains("memory budget")),
        "{name}: {:?}", refused.as_ref().map(Column::len));
    assert!(bytes < 1024, "{name}: {bytes} bytes allocated before the refusal");
    let mut exact = MemoryBudget::with_cap(Some(peak));
    let (out, live) = measure_peak(|| run(&mut exact));
    assert_eq!(out.unwrap_or_else(|e| panic!("{name}: {e}")).len(), ROWS, "{name}");
    assert!(within_plan(peak, live), "{name}: planned {peak} bytes, live peak {live} ({:.4})", live as f64 / peak as f64);
}

/// One column of every storage kind, `ROWS` long: row 3 is missing in the
/// nullable ones and the integers cross zero; each `dense` / `nonzero` twin has
/// no missing cell and no zero, so the paths that build no mask are measured too.
fn every_kind() -> Vec<(&'static str, Column)> {
    let present = |i: usize| i != 3;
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
        ("str", Column::str_from_options((0..ROWS).map(|i| present(i).then(|| format!("cell-{}", i % 97))))),
        ("dense str", Column::str((0..ROWS).map(|i| format!("cell-{}", i % 97)).collect())),
    ]
}

/// Check `run` against its plan when it succeeds on the host; one that raises
/// must stay inside its plan (an unsupported dtype plans and allocates nothing).
fn check_or_refused(name: &str, peak: u64, run: impl Fn(&mut MemoryBudget) -> volas_core::Result<Column>) {
    match run(&mut MemoryBudget::host_default()) {
        Ok(_) if peak > 0 => check(name, peak, run),
        Ok(out) => assert!(out.len() == ROWS, "{name}: a zero plan produced {} rows", out.len()),
        // A value error (a NaN cast to int, an overflow) is found inside the
        // admitted plan, never past it.
        Err(error) => {
            let (again, live) = measure_peak(|| run(&mut MemoryBudget::host_default()));
            assert!(again.is_err() && live as f64 <= (peak as f64 * 1.01).max(1024.0), "{name}: {error} at {live} live bytes");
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
    kinds.push(("numeric str", Column::str_from_options((0..ROWS).map(|i| (i != 3).then(|| (i as i64 - 2000).to_string())))));
    kinds.push(("dense numeric str", Column::str((0..ROWS).map(|i| (i as i64 - 2000).to_string()).collect())));
    for (kind, col) in kinds {
        for target in targets {
            let peak = cast_peak(&col, target);
            check_or_refused(&format!("{kind} as {target:?}"), peak, |budget| col.astype_in_budget(target, budget));
        }
    }
    // Text parses to datetime (by an explicit format too); an epoch column scales by its unit.
    let stamps = Column::str_from_options((0..ROWS).map(|i| (i != 3).then(|| format!("2024-01-{:02}", i % 28 + 1))));
    for target in [
        CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Nanoseconds },
        CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Nanoseconds, format: None, tz: &Tz::Utc },
        CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Nanoseconds, format: Some("%Y-%m-%d"), tz: &Tz::Utc },
    ] {
        check(&format!("str as {target:?}"), cast_peak(&stamps, target), |budget| stamps.astype_in_budget(target, budget));
    }
    let epochs = Column::i64_from_options((0..ROWS).map(|i| (i != 3).then_some(i as i64)));
    for target in [CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Seconds }, CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc }] {
        check(&format!("epoch as {target:?}"), cast_peak(&epochs, target), |budget| epochs.astype_in_budget(target, budget));
    }
}

#[test]
fn an_explicit_format_parses_into_one_exact_buffer_inside_its_admission() {
    // The format parse writes each row into the admitted slot (no doubling
    // collect); a mismatching cell raises from inside the plan, and an
    // unparseable format holds nothing row-sized.
    let stamps = Column::str_from_options((0..ROWS).map(|i| match i {
        3 => None,
        5 => Some(" ".to_string()),
        7 => Some("NaT".to_string()),
        _ => Some(format!("2024/01/{:02}", i % 28 + 1)),
    }));
    let target = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Nanoseconds, format: Some("%Y/%m/%d"), tz: &Tz::Utc };
    let peak = cast_peak(&stamps, target);
    let min_peak = (ROWS * 8 + ROWS.div_ceil(64) * 8) as u64;
    assert!(peak >= min_peak && peak <= min_peak + 2048, "peak {peak} vs min {min_peak}");
    check("formatted str as datetime", peak, |budget| stamps.astype_in_budget(target, budget));
    let out = stamps.astype(target).unwrap();
    assert!([3, 5, 7].iter().all(|&i| !out.is_valid(i)) && out.is_valid(0));
    let wrong = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Nanoseconds, format: Some("%d.%m.%Y"), tz: &Tz::Utc };
    check_or_refused("mismatched format", peak, |budget| stamps.astype_in_budget(wrong, budget));
    assert!(matches!(stamps.astype(wrong), Err(VolasError::Value(_))));
}

#[test]
fn a_replacement_counts_its_rows_then_admits_the_rewritten_column() {
    // Every third row matches; the written cell is present, then missing.
    for (kind, col) in every_kind() {
        for missing in [false, true] {
            let cell = if missing { Column::na_of(col.dtype(), 1).unwrap() } else { col.take(&[6]).unwrap() };
            let hit = |i: usize| i % 3 == 1;
            let mut probe = MemoryBudget::host_default();
            let probe_out = col.plan_replace(hit, || Ok::<_, VolasError>(cell.clone())).unwrap().unwrap().run_in_budget(&mut probe).unwrap();
            let peak = probe.report().peak_committed_bytes as u64;
            let positions_bytes = ((ROWS / 3 + 1) * size_of::<usize>()) as u128;
            assert!(
                u128::from(peak) >= probe_out.storage_bytes()
                    && u128::from(peak) <= probe_out.allocated_bytes() + positions_bytes + 4096,
                "{kind}: peak {peak}"
            );
            drop(probe_out);
            check(&format!("{kind} replace (missing {missing})"), peak, |budget| {
                col.plan_replace(hit, || Ok::<_, VolasError>(cell.clone())).unwrap().unwrap().run_in_budget(budget)
            });
        }
        // No row matches: the column is shared back and the cell never built.
        let unmatched = col.plan_replace(|_| false, || Err::<Column, _>("never built")).unwrap().unwrap();
        let mut admitted = MemoryBudget::host_default();
        let mut scope = admitted.scope();
        col.admit_storage_in(&mut scope).unwrap();
        scope.commit();
        let before = admitted.report().committed_bytes;
        let (out, _, bytes) = measure(|| unmatched.run_in_budget(&mut admitted));
        let out = out.unwrap();
        assert_eq!(admitted.report().committed_bytes, before, "{kind}");
        assert_eq!(admitted.report().peak_committed_bytes, before, "{kind}");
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
    let out = frame
        .replace_cells_in_budget(|pos, col| {
            let key = &keys[pos];
            col.plan_replace(move |i| col.take(&[i]).unwrap().equals(key), || Ok::<_, VolasError>(cells[pos].clone()))
        }, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .unwrap();
    assert_eq!(out[0].as_f64().unwrap(), &[9.0, 2.0, 9.0]);
    assert!(out[1].equals(&Column::str(vec!["z".into(), "y".into(), "z".into()])));
    let failed = frame.replace_cells_in_budget(|pos, col| {
        col.plan_replace(|_| true, || if pos == 1 { Err("second column") } else { Ok(cells[0].clone()) })
    }, &mut volas_core::MemoryBudget::host_default());
    assert_eq!(failed.unwrap().err(), Some("second column"));
    // A frame cast admits against the caller's budget; past the cap it refuses.
    let targets = [(0, CastTarget::DType(DType::I64)), (1, CastTarget::DType(DType::Utf8))];
    let mut budget = volas_core::MemoryBudget::host_default();
    let cast = frame.cast_columns(&targets, &mut budget).unwrap();
    assert!(cast.columns()[0].equals(&frame.columns()[0].astype(CastTarget::DType(DType::I64)).unwrap()));
    assert_eq!(cast.columns()[0].as_i64().unwrap(), &[1, 2, 1]);
    assert!(frame.cast_columns(&[], &mut budget).unwrap().columns()[1].equals(&frame.columns()[1]));
    let mut zero = volas_core::MemoryBudget::with_cap(Some(0));
    let past = frame.cast_columns(&targets, &mut zero);
    assert!(matches!(past, Err(VolasError::Memory(ref m)) if m.message.contains("memory budget")), "{past:?}");
}

#[test]
fn an_ingested_epoch_of_every_width_collects_one_exact_buffer() {
    // The rounding ingestion reads int32 and float32 epochs too (`astype` reads
    // only int64 / float64); each lands in one exactly sized buffer.
    let narrow = Column::i32(vec![1, 2, 3]);
    let single = Column::f32_with(vec![1.5, f32::NAN, 3.0], volas_core::Validity::from_valid_iter(3, [true, false, true]).unwrap()).unwrap();
    let target = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc };
    for (col, want) in [(narrow, [1_000_000_000, 2_000_000_000, 3_000_000_000]), (single, [1_500_000_000, i64::MIN, 3_000_000_000])] {
        let peak = cast_peak(&col, target);
        assert!((3 * 8..=3 * 8 + 1024).contains(&peak), "peak {peak}");
        let (out, live) = measure_peak(|| col.astype(target).unwrap());
        assert!(out.equals(&Column::datetime_with(want.to_vec(), volas_core::Validity::from_valid_iter(3, want.map(|epoch| epoch != i64::MIN)).unwrap()).unwrap()), "{out:?}");
        assert!(live <= 3 * 8 + 2048, "{live}");
    }
    // A datetime is shared back; a bool has no epoch: its cast is refused before any plan.
    let stamps = Column::datetime(vec![5]).unwrap();
    assert_eq!(cast_peak(&stamps, target), 0);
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
    let columns = [
        Column::str_from_options((0..ROWS).map(|i| Some(format!("2024-01-{:02}", i % 28 + 1)))),
        Column::i64((0..ROWS as i64).collect()),
        Column::i32((0..ROWS as i32).collect()),
        Column::f64(vec![1.5; ROWS]),
        Column::f32(vec![1.5; ROWS]),
        Column::datetime(vec![5; ROWS]).unwrap(),
    ];
    for col in &columns {
        assert!(target.check(col.dtype()).is_ok(), "{:?}", col.dtype());
        let peak = cast_peak(col, target);
        if col.dtype() == DType::Datetime {
            let mut admitted = MemoryBudget::host_default();
            let mut scope = admitted.scope();
            col.admit_storage_in(&mut scope).unwrap();
            scope.commit();
            let before = admitted.report().committed_bytes;
            let reused = col.astype_in_budget(target, &mut admitted).unwrap();
            assert_eq!(reused.storage_identity(), col.storage_identity());
            assert_eq!(admitted.report().committed_bytes, before);
            assert_eq!(admitted.report().peak_committed_bytes, before);
        } else {
            let min_peak = (ROWS * 8) as u64;
            let max_peak = min_peak + (ROWS.div_ceil(64) * 8) as u64 + 2048;
            assert!(peak >= min_peak && peak <= max_peak, "{:?}: peak {peak}", col.dtype());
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
    let text = |cells: &[&str]| Column::str_from_options(cells.iter().map(|s| Some(s.to_string())).chain([None]));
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
    let mut probe = MemoryBudget::host_default();
    let _probe_sel = source.reduce_extreme(false, options, &mut probe).unwrap();
    let cap = probe.report().peak_committed_bytes as u64;
    let min_cap = (PAYLOAD + 2 * size_of::<i64>()) as u64;
    assert!(cap >= min_cap && cap <= min_cap + 1024, "cap {cap} vs min {min_cap}");
    drop(_probe_sel);
    let mut tight = MemoryBudget::with_cap(Some(cap - 1));
    let (refused, _, allocated) = measure(|| source.reduce_extreme(false, options, &mut tight));
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert!(allocated < 1024);
    assert_eq!(tight.committed(), 0);

    let mut exact = MemoryBudget::with_cap(Some(cap));
    let (selected, live) = measure_peak(|| source.reduce_extreme(false, options, &mut exact).unwrap());
    assert!(live >= cap as usize && live <= cap as usize + 1024);
    assert_eq!(exact.committed(), u128::from(cap));
    assert_eq!(selected.str_at(0), Some(text.as_str()));

    for dtype in [DType::Utf8, DType::Datetime] {
        let source = Column::na_of(dtype, 1).unwrap();
        let mut tight = MemoryBudget::with_cap(Some(0));
        assert!(matches!(source.reduce_extreme(true, options, &mut tight), Err(VolasError::Memory(_))));
        assert_eq!(tight.committed(), 0);
        let out = source.reduce_extreme(true, options, &mut MemoryBudget::host_default()).unwrap();
        assert_eq!((out.dtype(), out.len(), out.is_valid(0)), (dtype, 1, false));
    }
}

#[test]
fn datetime_format_admits_the_output_and_its_live_scratch_together() {
    const PAYLOAD: usize = 1 << 20;
    let format = "é".repeat(PAYLOAD / 2);
    let source = Column::datetime(vec![0]).unwrap();
    let mut probe = MemoryBudget::host_default();
    let probe_res = source.dt_strftime(&format, &mut probe).unwrap();
    let output = probe.report().committed_bytes as usize;
    let lower_peak = probe.report().peak_committed_bytes as usize;
    let min_output = PAYLOAD + 2 * size_of::<i64>();
    assert!(output >= min_output && output <= min_output + 1024, "output {output} vs min {min_output}");
    assert!(lower_peak >= output + PAYLOAD && lower_peak <= output + PAYLOAD + 2048, "lower_peak {lower_peak}");
    drop(probe_res);
    let mut tight = MemoryBudget::with_cap(Some((lower_peak - 1) as u64));
    let (refused, _, allocated) = measure(|| source.dt_strftime(&format, &mut tight));
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert!(allocated < 1024);
    assert_eq!(tight.committed(), 0);

    let mut budget = MemoryBudget::with_cap(Some((lower_peak + 1024) as u64));
    let (result, live) = measure_peak(|| source.dt_strftime(&format, &mut budget).unwrap());
    assert_eq!(result.str_at(0), Some(format.as_str()));
    assert_eq!(budget.committed(), output as u128);
    assert!(live >= lower_peak && live <= lower_peak + 1024);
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
        let cap = cast_peak(&values, CastTarget::Datetime { unit });
        assert!((8..=8 + 512).contains(&cap), "cap {cap}");
        let mut short = MemoryBudget::with_cap(Some(cap - 1));
        assert!(matches!(values.astype_in_budget(CastTarget::Datetime { unit }, &mut short), Err(VolasError::Memory(_))));
        assert_eq!(short.report().committed_bytes, 0);
        let output = values.astype_in_budget(
            CastTarget::Datetime { unit },
            &mut MemoryBudget::with_cap(Some(cap)),
        ).unwrap();
        assert_eq!(output.as_datetime().unwrap(), [expected]);
        assert_eq!(epoch_text_to_ns("-2.0", unit).unwrap(), expected);
    }
    assert!(matches!(EpochUnit::parse("weeks"), Err(VolasError::Value(message))
        if message == "unknown epoch unit \"weeks\" (use \"s\" / \"ms\" / \"us\" / \"ns\")"));
}

use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::{Buffer, CellWrite, Column, DataFrame, Index, IndexKind};
use volas_directive::{bind_live_frame, parse, stringify, LiveFrame};

fn install(live: &mut LiveFrame, expr: &str, budget: &mut MemoryBudget) -> String {
    let ast = bind_live_frame(live, &parse(expr).unwrap()).unwrap();
    let name = stringify(&ast);
    live.install_computed(&name, ast, IndicatorOptions::default(), budget).unwrap();
    name
}

fn read_u8(c: &mut &[u8]) -> u8 {
    let (&b, rest) = c.split_first().expect("truncated u8");
    *c = rest;
    b
}

fn read_u64(c: &mut &[u8]) -> u64 {
    let (head, rest) = c.split_at(8);
    *c = rest;
    u64::from_le_bytes(head.try_into().unwrap())
}

fn read_slice<'a>(c: &mut &'a [u8]) -> &'a [u8] {
    let len = usize::try_from(read_u64(c)).unwrap();
    let (head, rest) = c.split_at(len);
    *c = rest;
    head
}

fn write_slice(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn envelope_digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn computed_binding_key_from_record(record: &[u8], target: &str) -> String {
    assert_eq!(&record[..8], b"VOLASCT1");
    let mut cursor = &record[8..record.len() - 8];
    while !cursor.is_empty() {
        let (tag, payload) = (read_u8(&mut cursor), read_slice(&mut cursor));
        if tag == 5 {
            let mut sc = payload;
            for _ in 0..read_u64(&mut sc) {
                let mut ec = read_slice(&mut sc);
                let name = std::str::from_utf8(read_slice(&mut ec)).unwrap();
                let key = std::str::from_utf8(read_slice(&mut ec)).unwrap();
                if name == target {
                    return key.to_owned();
                }
            }
        }
    }
    panic!("computed entry {target:?} not found in VOLASCT1 record");
}

fn promote_endpoint_to_checkpoint(record: &[u8], target: &str) -> Vec<u8> {
    assert_eq!(&record[..8], b"VOLASCT1");
    let mut out = Vec::with_capacity(record.len() + 64);
    out.extend_from_slice(b"VOLASCT1");
    let (mut cursor, mut found) = (&record[8..record.len() - 8], false);
    while !cursor.is_empty() {
        let (tag, payload) = (read_u8(&mut cursor), read_slice(&mut cursor));
        if tag != 5 {
            out.push(tag);
            write_slice(&mut out, payload);
            continue;
        }
        let mut sc = payload;
        let count = read_u64(&mut sc);
        let mut new_sec = count.to_le_bytes().to_vec();
        for _ in 0..count {
            let entry = read_slice(&mut sc);
            let mut ec = entry;
            if std::str::from_utf8(read_slice(&mut ec)).unwrap() != target {
                write_slice(&mut new_sec, entry);
                continue;
            }
            found = true;
            let _ = read_slice(&mut ec); // binding_key
            ec = &ec[3..]; // options
            let (_, _) = (read_u64(&mut ec), read_u64(&mut ec)); // valid_rows, since
            if read_u8(&mut ec) == 1 {
                let _ = read_u64(&mut ec); // first_present
            }
            assert_eq!(read_u8(&mut ec), 1, "expected endpoint state on {target}");
            let (state_b, state_s) = (read_slice(&mut ec), read_slice(&mut ec));
            if read_u8(&mut ec) == 1 {
                let (_, _) = (read_slice(&mut ec), read_slice(&mut ec));
            }
            let cp_start = entry.len() - ec.len();
            if read_u8(&mut ec) == 1 {
                let _ = read_slice(&mut ec);
            }
            let cp_end = entry.len() - ec.len();

            let mut cp_buf = Vec::new();
            write_slice(&mut cp_buf, state_b);
            cp_buf.push(1);
            write_slice(&mut cp_buf, state_s);

            let mut new_entry = entry[..cp_start].to_vec();
            new_entry.push(1);
            write_slice(&mut new_entry, &cp_buf);
            new_entry.extend_from_slice(&entry[cp_end..]);
            write_slice(&mut new_sec, &new_entry);
        }
        out.push(tag);
        write_slice(&mut out, &new_sec);
    }
    assert!(found, "computed entry {target:?} not found in VOLASCT1 record");
    out.extend_from_slice(&envelope_digest(&out).to_le_bytes());
    out
}

#[test]
fn p3_c1_replace_append_omitted_column_pads_na_and_bumps_generation() {
    let make_df = || {
        let idx = Index::new(None, IndexKind::Int64(Buffer::from_vec(vec![0, 1]))).unwrap();
        DataFrame::new(
            vec!["close".into(), "volume".into()],
            vec![Column::f64(vec![10.0, 20.0]), Column::f64(vec![100.0, 200.0])],
            Some(idx),
        )
        .unwrap()
    };
    let rep_idx = Index::new(None, IndexKind::Int64(Buffer::from_vec(vec![1]))).unwrap();
    let rep =
        DataFrame::new(vec!["close".into()], vec![Column::f64(vec![20.0])], Some(rep_idx)).unwrap();

    // Plain frame: replacing row 1 with omitted column must pad NA.
    let mut budget = MemoryBudget::tracked();
    let mut live = LiveFrame::new_in_budget(make_df(), &mut budget).unwrap();
    live.append_rows(&rep, &mut budget).unwrap();
    assert!(!live.frame().column("volume").unwrap().is_valid(1), "volume[1] must be NA");

    // Cached directive: ma:2@volume must refresh to NA (not stale 150.0 from 200.0).
    let mut cached = LiveFrame::new_in_budget(make_df(), &mut budget).unwrap();
    let ma = install(&mut cached, "ma:2@volume", &mut budget);
    assert!((cached.frame().column(&ma).unwrap().get_f64(1) - 150.0).abs() < 1e-12);
    cached.append_rows(&rep, &mut budget).unwrap();
    cached.refresh_cached(None, &mut budget).unwrap();
    assert!(!cached.frame().column("volume").unwrap().is_valid(1), "volume[1] must be NA");
    assert!(!cached.frame().column(&ma).unwrap().is_valid(1), "{ma}[1] must reflect NA");
}

#[test]
fn p3_c2_rebind_preserves_checkpoint_and_never_cold_restarts_recursive() {
    let mut budget = MemoryBudget::tracked();
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![10, 20, 30, 40, 50, 60, 70, 80])],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    let ema_name = install(&mut live, "ema:3", &mut budget);
    live.compact_to(4, &mut budget).unwrap();
    live.assign_column("close", Column::f64(vec![50.0, 60.0, 70.0, 85.0]), &mut budget).unwrap();
    live.refresh_cached(None, &mut budget).unwrap();

    let close_col = live.column_position("close").unwrap();
    live.write_cells(
        &[CellWrite { col: close_col, rows: vec![0], values: Column::f64(vec![55.0]) }],
        &mut budget,
    )
    .unwrap();
    live.refresh_cached(None, &mut budget).unwrap();

    let ema = live.frame().column(&ema_name).unwrap();
    assert!(ema.is_valid(0), "rebound recursive ema:3 must not cold-restart to NA");
    assert!((ema.get_f64(0) - 42.5).abs() < 1e-12, "expected 42.5, got {}", ema.get_f64(0));
}

#[test]
fn p3_i1_restore_after_numeric_widening_and_append_succeeds() {
    let mut budget = MemoryBudget::tracked();
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![10, 20, 30, 40, 50, 60])],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    let name = install(&mut live, "median:3@(close+1)", &mut budget);
    live.compact_to(3, &mut budget).unwrap();
    live.assign_column("close", Column::f64(vec![40.0, 50.0, 60.0]), &mut budget).unwrap();
    live.refresh_cached(None, &mut budget).unwrap();

    let row = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![70.0])], None).unwrap();
    live.append_rows(&row, &mut budget).unwrap();
    let encoded = live.encode_continuation(&mut budget).unwrap();

    let mut restored = LiveFrame::restore(live.frame().clone(), encoded.as_bytes(), &mut budget)
        .expect("restore after numeric widening + append must succeed");
    live.refresh_cached(None, &mut budget).unwrap();
    restored.refresh_cached(None, &mut budget).unwrap();

    let expected = [31.0, 41.0, 51.0, 61.0];
    let col = restored.frame().column(&name).unwrap();
    assert_eq!(col.len(), expected.len());
    for (i, &want) in expected.iter().enumerate() {
        assert!(col.is_valid(i), "restored {name}[{i}] must be valid");
        assert!((col.get_f64(i) - want).abs() < 1e-12, "row {i}: expected {want}, got {}", col.get_f64(i));
    }
}

#[test]
fn p3_i2_lead_precision_check_only_scans_active_lead_slice() {
    let mut budget = MemoryBudget::tracked();
    let df = DataFrame::new(
        vec!["close".into(), "id".into()],
        vec![
            Column::f64((1..=8).map(|i| i as f64).collect()),
            Column::i64(vec![1, 2, 3, 4, 5, 6, 7, 9_007_199_254_740_993]),
        ],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    let _ = install(&mut live, "ma:4@close", &mut budget);
    live.compact_to(4, &mut budget).unwrap();

    live.assign_column("id", Column::f64(vec![5.0, 6.0, 7.0, 8.0]), &mut budget)
        .expect("active lead slice 0..4 is exact in f64; assign_column must succeed");
}

#[test]
fn p3_i3_compact_stages_head_checkpoint_even_when_interior_checkpoint_exists() {
    let mut budget = MemoryBudget::tracked();
    let mut close = vec![10.0; 14];
    close[0] = 1000.0;
    let df = DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap();
    let mut live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    let ema_name = install(&mut live, "ema:3", &mut budget);
    let _ = install(&mut live, "ma:4", &mut budget);
    live.compact_to(10, &mut budget).unwrap();

    // Place ema:3's checkpoint at interior/end row at=13 (origin=4, height=10, since=0).
    let encoded = live.encode_continuation(&mut budget).unwrap();
    let patched = promote_endpoint_to_checkpoint(encoded.as_bytes(), &ema_name);
    let mut live = LiveFrame::restore(live.frame().clone(), &patched, &mut budget).unwrap();
    assert_eq!((live.origin(), live.height()), (4, 10));

    // Compact to keep=5 (new_origin=9, target_at=8), overwrite row 0 (abs row 9), and refresh.
    live.compact_to(5, &mut budget).unwrap();
    let close_col = live.column_position("close").unwrap();
    live.write_cells(
        &[CellWrite { col: close_col, rows: vec![0], values: Column::f64(vec![99.0]) }],
        &mut budget,
    )
    .unwrap();
    live.refresh_cached(None, &mut budget).unwrap();

    // Exact EMA(3) of [1000, 10*8, 99, ...] at abs row 9 is 57.078125.
    let ema = live.frame().column(&ema_name).unwrap();
    assert!(ema.is_valid(0), "ema:3 row 0 must remain valid via head checkpoint at=8");
    assert!((ema.get_f64(0) - 57.078125).abs() < 1e-12, "expected 57.078125, got {}", ema.get_f64(0));
}

#[test]
fn p3_i4_windowed_assign_column_dtype_change_updates_binding_key() {
    let mut budget = MemoryBudget::tracked();
    let df =
        DataFrame::new(vec!["close".into()], vec![Column::i64(vec![10, 20, 30, 40])], None).unwrap();
    let mut live =
        LiveFrame::bounded(df, 1, &["ema:2@close"], IndicatorOptions::default(), &mut budget)
            .unwrap();
    let col_name = live.column_name("ema:2@close").expect("ema:2 installed");
    live.assign_column("close", Column::f64(vec![45.5]), &mut budget).unwrap();
    live.refresh_cached(Some(&col_name), &mut budget).unwrap();

    let encoded = live.encode_continuation(&mut budget).unwrap();
    let key = computed_binding_key_from_record(encoded.as_bytes(), &col_name);
    assert!(
        key.contains("float64") && !key.contains("int64"),
        "expected float64 binding_key after windowed assign_column + refresh_cached, got {key:?}"
    );
}

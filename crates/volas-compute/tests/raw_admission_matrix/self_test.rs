// Seeded defects prove that the matrix reports each extent and object it owns.
type Rewrite = fn(&mut Case<'_>);

fn seeded_failures() -> Vec<String> {
    let mut probe = Probe::default();
    probe.run("seeded::giant", Shape::default(), |_| {
        Vec::<u8>::new().try_reserve(GUARD + 1).is_err().then_some(true)
    });
    probe.run("seeded::giant_zeroed", Shape::default(), |_| {
        let layout = Layout::from_size_align(GUARD + 1, 1).unwrap();
        // SAFETY: the layout has a nonzero size. Only a broken guard grants the
        // block, and that run fails, so the block is not released.
        Some(unsafe { ALLOCATOR.alloc_zeroed(layout) }.is_null())
    });
    probe.run("seeded::giant_regrown", Shape::default(), |_| {
        let mut grown = vec![0_u8];
        grown.try_reserve(GUARD + 1).is_err().then_some(true)
    });
    probe.run(
        "seeded::short_output",
        Shape { columns: 1, block: true, ..Shape::default() },
        |case| {
            let data = case.input.column(0);
            for (out, x) in case.block[..case.input.output_len()].iter_mut().zip(data) {
                *out = *x;
            }
            None
        },
    );
    probe.run(
        "seeded::one_column",
        Shape { columns: 3, block: true, ..Shape::default() },
        |case| (case.input.column(0).len() != case.input.output_len()).then_some(true),
    );
    probe.run(
        "seeded::recovery",
        Shape { capped_recovery: true, ..Shape::default() },
        |case| {
            // Reserve 64 bytes per window slot, as an unadmitted constructor would.
            let bytes = case.input.recovery_period.min(1 << 16) * 64;
            std::hint::black_box(vec![0_u8; bytes]);
            Some(true)
        },
    );
    let rewrites: [(&str, Shape, Rewrite); 8] = [
        ("block", Shape { block: true, ..Shape::default() }, |case| case.block[0] = 0.0),
        ("next_extra", Shape { next_extra: true, ..Shape::default() }, |case| {
            case.next_extra[0] = 0.0
        }),
        ("fast", Shape { fast: Some(1), ..Shape::default() }, |case| case.fast[0] = 0.0),
        ("writer", Shape { writer: true, ..Shape::default() }, |case| {
            // The word before the writer's start belongs to its caller.
            case.writer[0] = 0.0;
        }),
        ("cascade", Shape::default(), |case| {
            case.cascade[0] = 0.0
        }),
        ("mean", Shape { mean: true, ..Shape::default() }, |case| {
            case.mean.as_mut().unwrap().push(9.0, 9.0, 0);
        }),
        ("smoothing", Shape { smoothing: true, ..Shape::default() }, |case| {
            indicators::SmoothingCodec::ema(3).advance(case.smoothing.as_mut().unwrap(), 9.0).unwrap();
        }),
        ("volatility", Shape { volatility: true, ..Shape::default() }, |case| {
            volatility_codec().advance(case.volatility.as_mut().unwrap(), [9.0, 8.0, 8.5]).unwrap();
        }),
    ];
    for (field, shape, rewrite) in rewrites {
        probe.run(&format!("seeded::rewrite::{field}"), shape, |case| {
            rewrite(case);
            Some(true)
        });
    }
    probe.run(
        "seeded::sound",
        Shape { columns: 3, block: true, smoothing: true, writer: true, ..Shape::default() },
        |case| {
            let len = case.input.column(0).len();
            if (1..3).any(|slot| case.input.column(slot).len() != len) || case.input.output_len() != len {
                return Some(true);
            }
            case.block[..len].copy_from_slice(case.input.column(0));
            let codec = indicators::SmoothingCodec::ema(3);
            codec.advance(case.smoothing.as_mut().unwrap(), 1.0).unwrap();
            Some(false)
        },
    );
    probe.run("seeded::unreachable", Shape { block: true, ..Shape::default() }, |_| Some(true));
    // An entry with paired columns but no output must also get past its checks.
    probe.run("seeded::unreachable_columns", Shape { columns: 2, ..Shape::default() }, |_| Some(true));
    // A writer that accepts every boundary, and one that refuses exactly the
    // boundaries it holds no state for.
    probe.run("seeded::any_boundary", Shape { boundary: true, ..Shape::default() }, |_| Some(false));
    probe.run("seeded::held_boundary", Shape { boundary: true, ..Shape::default() }, |case| {
        let end = case.input.end;
        Some(end > SNAPSHOT_ROWS || end == SNAPSHOT_MARK + 1)
    });
    probe.run(
        "seeded::appended",
        Shape { writer: true, ..Shape::default() },
        |case| {
            // A writer's own appended words do not belong to its caller: even
            // widths append a word and then reject, odd widths accept.
            let width = case.input.width;
            let mut writer = StateWordWriter::new(&mut case.writer, width).unwrap();
            let _ = writer.push(0.0);
            Some(width % 2 == 0)
        },
    );
    probe.failures
}

#[test]
fn the_matrix_reports_seeded_extent_and_rewrite_defects() {
    std::panic::set_hook(Box::new(|_| {}));
    let failures = seeded_failures();
    let reported = |prefix: &str| failures.iter().any(|failure| failure.starts_with(prefix));
    let mut expected = vec![
        "seeded::giant: ordinary: requested a block beyond the allocation guard".to_owned(),
        "seeded::giant_zeroed: ordinary: requested a block beyond the allocation guard".to_owned(),
        "seeded::giant_regrown: ordinary: requested a block beyond the allocation guard".to_owned(),
        "seeded::short_output: output length: accepted invalid extent".to_owned(),
        "seeded::one_column: unequal lengths: accepted invalid extent".to_owned(),
        "seeded::recovery: capped recovery window: allocation beyond the declared storage".to_owned(),
    ];
    for field in ["block", "next_extra", "fast", "writer", "cascade", "mean", "smoothing", "volatility"] {
        expected.push(format!("seeded::rewrite::{field}: "));
    }
    expected.push("seeded::unreachable: fixture never reaches the entry".to_owned());
    expected.push("seeded::unreachable_columns: fixture never reaches the entry".to_owned());
    expected.push("seeded::any_boundary: snapshot boundary: accepted invalid extent".to_owned());
    for prefix in &expected {
        assert!(reported(prefix), "missing {prefix:?} in {failures:#?}");
    }
    let rewrites = failures.iter().filter(|failure| failure.starts_with("seeded::rewrite::"));
    for failure in rewrites.filter(|failure| !failure.contains("fixture never reaches")) {
        assert!(failure.contains("changed a caller-owned buffer on rejection"), "{failure}");
    }
    assert!(!reported("seeded::one_column: output length"), "{failures:#?}");
    assert!(!reported("seeded::recovery: bounded"), "{failures:#?}");
    assert!(!reported("seeded::sound"), "{failures:#?}");
    assert!(!reported("seeded::appended"), "{failures:#?}");
    assert!(!reported("seeded::held_boundary"), "{failures:#?}");
}

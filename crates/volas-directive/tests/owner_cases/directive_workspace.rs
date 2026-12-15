use crate::session_fixtures as session;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_compute::window;
use volas_core::{Column, DataFrame, MemoryBudget, VolasError, host_memory};
use volas_directive::exec::{
    DirectiveExecPlan, execute, execute_with_resident_in,
    
};
use volas_directive::{parse, spec::COMMANDS, types::Ast};

#[allow(dead_code)]
use crate::fixture_matrix as matrix;

struct TrackingAllocator;

static ALLOCATOR: TrackingAllocator = TrackingAllocator;

#[derive(Clone, Copy, Default)]
struct Heap {
    live: isize,
    peak: usize,
    largest: usize,
}

thread_local! {
    static MEASUREMENT: Cell<Option<Heap>> = const { Cell::new(None) };
}

fn account(added: usize, removed: usize) {
    let _ = MEASUREMENT.try_with(|measurement| {
        if let Some(mut heap) = measurement.get() {
            heap.live += added as isize - removed as isize;
            heap.peak = heap.peak.max(heap.live.max(0) as usize);
            heap.largest = heap.largest.max(added);
            measurement.set(Some(heap));
        }
    });
}

// SAFETY: All operations forward the original layout and pointer to System.
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let result = unsafe { System.alloc(layout) };
        if !result.is_null() { account(layout.size(), 0); }
        result
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let result = unsafe { System.alloc_zeroed(layout) };
        if !result.is_null() { account(layout.size(), 0); }
        result
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let result = unsafe { System.realloc(ptr, layout, size) };
        if !result.is_null() { account(size, layout.size()); }
        result
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        account(0, layout.size());
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn measure<T>(run: impl FnOnce() -> T) -> (T, Heap) {
    assert!(MEASUREMENT.replace(Some(Heap::default())).is_none());
    let result = run();
    (result, MEASUREMENT.replace(None).unwrap())
}

fn frame(rows: usize, converted: bool, missing: Option<usize>) -> DataFrame {
    let column = |shift| {
        let values = (0..rows).map(|i| 100 + ((i * 11 + i / 31) % 45) as i64 + shift);
        if converted {
            Column::i64_from_options(values.enumerate().map(|(i, value)| (Some(i) != missing).then_some(value)))
        } else {
            let valid = volas_core::Validity::from_valid_iter(rows, (0..rows).map(|i| Some(i) != missing)).unwrap();
            Column::f64_with(values.map(|value| value as f64).collect(), valid).unwrap()
        }
    };
    DataFrame::new(
        ["open", "high", "low", "close", "volume"].map(str::to_owned).to_vec(),
        vec![column(-1), column(3), column(-3), column(0), column(20)],
        None,
    ).unwrap()
}

fn assert_values(got: &[f64], expected: &[f64], expr: &str) {
    assert_eq!(got.len(), expected.len(), "{expr}");
    for (row, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(), "{expr} row {row}: {a} != {b}");
    }
}

fn run_with_cap(frame: &DataFrame, node: &Ast, cap: u64) -> volas_core::Result<Column> {
    execute_with_resident_in(frame, node, Default::default(), u128::from(host_memory() - cap), &mut MemoryBudget::host_default())
}

fn stateless_ceiling(frame: &DataFrame, node: &Ast) -> u64 {
    let mut low = 0;
    let mut high = host_memory().min(64 * 1024 * 1024);
    run_with_cap(frame, node, high).unwrap();
    while low < high {
        let middle = low + (high - low) / 2;
        match run_with_cap(frame, node, middle) {
            Ok(_) => high = middle,
            Err(VolasError::Memory(_)) => low = middle + 1,
            Err(error) => panic!("{error}"),
        }
    }
    low
}

#[test]
fn borrowed_operands_do_not_consume_owned_storage() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let rows = 32_768;
        let input = frame(rows, false, None);
        let typed = frame(rows, true, None);
        for expr in [
            "avgprice", "style.bullish", "style.doji", "pivot_points.r1", "willr:14",
            "trima:5", "willr:14@high,low,close", "willr:14@high,low,(close+1)",
        ] {
            let node = parse(expr).unwrap();
            let (values, measured) = measure(|| execute(&input, &node, Default::default()).unwrap());
            let ceiling = stateless_ceiling(&input, &node) as u128;
            assert!(measured.peak as u128 * 100 <= ceiling * 101, "{expr}: plan {ceiling}, measured {}", measured.peak);
            assert!(ceiling * 10 <= measured.peak as u128 * 11, "{expr}: plan {ceiling}, measured {}", measured.peak);
            assert!(measured.live >= values.storage_bytes() as isize);
        }

        let node = parse("willr:14").unwrap();
        let borrowed = stateless_ceiling(&input, &node);
        let converted = stateless_ceiling(&typed, &node);
        assert_eq!(converted, borrowed, "the typed Williams %R kernel reads both input dtypes without whole-column copies");
        for data in [frame(0, false, None), frame(rows, false, Some(23)), frame(rows, true, Some(23))] {
            let node = parse("ema:9@(close+1)").unwrap();
            let owned = execute(&data, &node, Default::default()).unwrap();
            let cap = stateless_ceiling(&data, &node);
            let admitted = run_with_cap(&data, &node, cap).unwrap();
            assert_values(admitted.as_f64().unwrap(), owned.as_f64().unwrap(), "ema with a derived operand");
        }
    });
}

#[test]
fn window_directives_use_admitted_scratch() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        use window::WindowMetric::{Dev, Kurt, Median, Mode, Quantile, Rank, Sem, Skew};

        const PERIOD: usize = 37;
        let rows = 16_384;
        let input = frame(rows, false, Some(40));
        let source = input.column("close").unwrap();
        let close = source.as_f64().unwrap();
        for (expr, metric) in [
            ("median:37", Median),
            ("quantile:37,0.4", Quantile { q: 0.4, interpolation: volas_core::QuantileInterpolation::Linear }),
            ("rank:37", Rank { method: volas_core::RankMethod::Max, ascending: true, pct: true }),
            ("skew:37", Skew),
            ("kurt:37", Kurt),
            ("sem:37", Sem(1)),
            ("dev:37", Dev),
            ("mode:37", Mode),
        ] {
            let request = window::WindowRequest::Trailing {
                window: PERIOD, min_periods: PERIOD, center: false, metric,
                options: volas_core::ReductionOptions { min_count: PERIOD, ..Default::default() },
            };
            let name = expr.split_once(':').unwrap().0;
            assert!(COMMANDS.contains(&name));
            let node = parse(expr).unwrap();
            let output_only = window::WindowRequest::Trailing {
                window: PERIOD, min_periods: PERIOD, center: false, metric: window::WindowMetric::Count,
                options: volas_core::ReductionOptions { min_count: PERIOD, ..Default::default() },
            };
            let guessed = output_only.peak_bytes(source, None).unwrap() as u64;
            let actual = request.peak_bytes(source, None).unwrap() as u64;
            if matches!(metric, Sem(_)) {
                // Ordinary SEM needs no workspace beyond the fixed-width output.
                assert_eq!(actual, guessed, "{expr}");
            } else {
                assert!(actual > guessed + 1, "{expr}");
            }
            let pos = volas_compute::IndicatorOptions {
                window_clock: volas_compute::Clock::Positions,
                ..Default::default()
            };
            let short = ((actual + guessed) / 2).min(actual - 1);
            let (refused, measurement) = measure(|| {
                execute_with_resident_in(&input, &node, pos, u128::from(host_memory() - short), &mut MemoryBudget::host_default())
            });
            assert!(matches!(refused, Err(VolasError::Memory(_))), "{expr}");
            assert!(measurement.largest < guessed as usize, "{expr}: refusal must precede the output allocation");
            let result = execute_with_resident_in(&input, &node, pos, u128::from(host_memory() - actual), &mut MemoryBudget::host_default()).unwrap();
            let direct = request.run(source, None, &mut MemoryBudget::with_cap(Some(actual))).unwrap();
            assert!(result.equals(&direct), "{expr}");
            let got = result.as_f64().unwrap();
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                direct.as_f64().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{expr}");
            let (short, heap) = measure(|| {
                execute_with_resident_in(&input, &node, pos, u128::from(host_memory() - (actual - 1)), &mut MemoryBudget::host_default())
            });
            assert!(matches!(short, Err(VolasError::Memory(_))), "{expr}");
            assert!(heap.largest < guessed as usize, "{expr}");
            assert!((0..PERIOD - 1).chain(40..40 + PERIOD).all(|row| !result.is_valid(row)));

            let derived = parse(&format!("{expr}@(close+1)")).unwrap();
            let values = close.iter().map(|value| value + 1.0).collect();
            let shifted = DataFrame::new(vec!["close".into()], vec![Column::f64_with(values, source.validity().clone()).unwrap()], None).unwrap();
            let expected = execute(&shifted, &node, Default::default()).unwrap();
            let computed = execute(&input, &derived, Default::default()).unwrap();
            assert_values(computed.as_f64().unwrap(), expected.as_f64().unwrap(), expr);
        }
    });
}

#[test]
fn observation_window_admits_compacted_buffer_for_kernel_peak() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        const PERIOD: usize = 2_048;
        let rows = 16_384;
        let input = frame(rows, false, Some(40));
        let source = input.column("close").unwrap();
        let compact_vals: Vec<f64> = (0..rows)
            .filter(|&row| source.is_valid(row))
            .map(|row| source.get_f64(row))
            .collect();
        let count = compact_vals.len();
        let compact_col = Column::f64(compact_vals);
        let request = window::WindowRequest::Trailing {
            window: PERIOD,
            min_periods: PERIOD,
            center: false,
            metric: window::WindowMetric::Median,
            options: volas_core::ReductionOptions { min_count: PERIOD, ..Default::default() },
        };
        let compact_peak = request.peak_bytes(&compact_col, None).unwrap();
        let compact_bytes = count as u128 * (size_of::<usize>() as u128 + size_of::<f64>() as u128);
        let out_bytes = volas_core::na_storage_bytes(volas_core::DType::F64, rows);
        let compact_out_bytes = volas_core::na_storage_bytes(volas_core::DType::F64, count);
        let cap_without_overlap = compact_bytes
            .max(compact_peak)
            .max(compact_out_bytes + out_bytes + count as u128 * size_of::<usize>() as u128 + 4096);
        assert!(cap_without_overlap < compact_bytes + compact_peak);

        let node = parse("median:2048").unwrap();
        let cap = u64::try_from(cap_without_overlap).unwrap();
        let result = execute_with_resident_in(&input, &node, Default::default(), u128::from(host_memory() - cap), &mut MemoryBudget::host_default());
        assert!(
            matches!(result, Err(VolasError::Memory(_))),
            "observation-clock window must refuse a budget that cannot hold the compacted buffer and kernel peak concurrently (cap={cap})"
        );
    });
}

#[test]
fn observation_window_all_missing_refuses_before_allocating() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let rows = 16_384;
        let all_na = Column::na_of(volas_core::DType::F64, rows).unwrap();
        let input = DataFrame::new(vec!["close".into()], vec![all_na], None).unwrap();
        let node = parse("median:37").unwrap();
        let cap = (rows * size_of::<f64>()) as u64;
        let (result, heap) = measure(|| {
            execute_with_resident_in(&input, &node, Default::default(), u128::from(host_memory() - cap), &mut MemoryBudget::host_default())
        });
        assert!(matches!(result, Err(VolasError::Memory(_))));
        assert!(
            heap.largest < rows * size_of::<f64>(),
            "all-missing observation window must refuse before allocating output storage (largest={})",
            heap.largest
        );

        let request = window::WindowRequest::Trailing {
            window: 37,
            min_periods: 37,
            center: false,
            metric: window::WindowMetric::Median,
            options: volas_core::ReductionOptions { min_count: 37, ..Default::default() },
        };
        let mut zero = MemoryBudget::with_cap(Some(0));
        let (direct, direct_heap) = measure(|| {
            request.run_with_options(
                input.column("close").unwrap(),
                None,
                0,
                Default::default(),
                &mut zero,
            )
        });
        assert!(matches!(direct, Err(VolasError::Memory(_))));
        assert!(
            direct_heap.largest < 1024,
            "zero-budget all-missing window must refuse before allocating output storage (largest={})",
            direct_heap.largest
        );
        assert_eq!(zero.committed(), 0);
    });
}

#[test]
fn eight_statistic_window_directives_match_compute_entry_for_both_clocks() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        use volas_core::{QuantileInterpolation, RankMethod};
        use volas_compute::{Clock, IndicatorOptions};
        use window::WindowMetric::{Dev, Kurt, Median, Mode, Quantile, Rank, Sem, Skew};

        const PERIOD: usize = 5;
        let input = frame(64, false, Some(10));
        let source = input.column("close").unwrap();
        for (expr, metric) in [
            ("median:5", Median),
            ("quantile:5,0.4", Quantile { q: 0.4, interpolation: QuantileInterpolation::Linear }),
            ("rank:5", Rank { method: RankMethod::Max, ascending: true, pct: true }),
            ("skew:5", Skew),
            ("kurt:5", Kurt),
            ("sem:5", Sem(1)),
            ("dev:5", Dev),
            ("mode:5", Mode),
        ] {
            let node = parse(expr).unwrap();
            for clock in [Clock::Observations, Clock::Positions] {
                let opts = IndicatorOptions { window_clock: clock, ..Default::default() };
                let request = window::WindowRequest::Trailing {
                    window: PERIOD,
                    min_periods: PERIOD,
                    center: false,
                    metric,
                    options: volas_core::ReductionOptions {
                        skipna: true,
                        min_count: PERIOD,
                        nan_policy: opts.nan_policy,
                    },
                };
                let via_directive = execute(&input, &node, opts).unwrap();
                let via_compute = request
                    .run_with_options(source, None, 0, opts, &mut MemoryBudget::host_default())
                    .unwrap();
                assert_eq!(
                    via_directive.validity_mask(true).unwrap(),
                    via_compute.validity_mask(true).unwrap(),
                    "{expr} ({clock:?})"
                );
                assert!(!via_directive.is_valid(10), "{expr} ({clock:?}): NA row must yield NA");
                for row in 0..via_directive.len() {
                    if via_directive.is_valid(row) {
                        assert_eq!(
                            via_directive.get_f64(row).to_bits(),
                            via_compute.get_f64(row).to_bits(),
                            "{expr} ({clock:?}) row {row}"
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn kernel_working_sets_bound_the_real_peak() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        use std::collections::BTreeSet;

        let census = matrix::lines();
        let registered: BTreeSet<_> = census.iter().map(|line| line.head.as_str()).collect();
        assert!(registered.len() > 200);
        assert!(COMMANDS.iter().all(|name| registered.iter().any(|head| head.split('.').next() == Some(*name))));

        let rows = 8192;
        let data = frame(rows, false, None);
        for expression in [
            "hma:14", "kst", "vr:14", "bbi:3,6,12,24", "coppock:10,14,11", "cmf:20",
            "ultosc:7,14,28", "dkx", "dkx.ma:5", "relative_vigor:10", "relative_vigor.signal:10",
            "hv:14", "cci:14", "accbands.upper:14", "accbands.lower:14", "emv:14",
        ] {
            assert!(registered.contains(expression.split(':').next().unwrap()), "{expression}");
            let node = parse(expression).unwrap();
            let cap = stateless_ceiling(&data, &node);
            let (result, heap) = measure(|| run_with_cap(&data, &node, cap));
            let expected = result.unwrap();
            assert!(heap.peak as u128 * 100 <= u128::from(cap) * 101, "{expression}: peak {}, cap {cap}", heap.peak);
            assert!(u128::from(cap) * 10 <= heap.peak as u128 * 11, "{expression}: peak {}, cap {cap}", heap.peak);
            assert!(matches!(run_with_cap(&data, &node, cap - 1), Err(VolasError::Memory(_))));

            let cap = DirectiveExecPlan::checkpoint_capture_peak(&data, &node, &mut MemoryBudget::host_default()) as u64;
            let mut short = MemoryBudget::with_cap(Some(cap - 1));
            let (failed, failed_heap) = measure(|| crate::owner_cases::PeriodicCapture::new(&data, &node, Default::default()).run(&mut short));
            assert!(matches!(failed, Err(VolasError::Memory(_))), "{expression}");
            assert_eq!(short.committed(), 0, "{expression}");
            assert!(failed_heap.largest < rows * size_of::<f64>(), "{expression}");

            let mut exact = MemoryBudget::with_cap(Some(cap));
            let (captured, heap) = measure(|| crate::owner_cases::PeriodicCapture::new(&data, &node, Default::default()).run(&mut exact));
            let (values, after, before, marks) = captured.unwrap();
            assert!(after.is_some() && before.is_some() && !marks.is_empty(), "{expression}");
            assert!(heap.peak as u128 * 100 <= u128::from(cap) * 101, "{expression}: peak {}, cap {cap}", heap.peak);
            assert!(u128::from(cap) * 10 <= heap.peak as u128 * 11, "{expression}: peak {}, cap {cap}", heap.peak);
            assert_values(values.as_f64().unwrap(), expected.as_f64().unwrap(), expression);
            let mark = &marks[0];
            let from = mark.at + 1;
            let (tail, _) = {
                let budget = &mut volas_core::MemoryBudget::host_default();
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&data, &workspace).with_options(Default::default());
                crate::exec_resume::resume::execute_resume_in(frame, &node, mark, from..rows, 0, budget)
            }.unwrap().unwrap();
            assert_values(tail.as_f64().unwrap(), &expected.as_f64().unwrap()[from..], expression);
        }
    });
}

#[test]
fn complete_short_k_checkpoints_have_measured_bounds() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        const SHORT: [&str; 2] = ["stochrsi.k:14,5", "stochrsi.k:2,8"];
        const LONG: [&str; 2] = ["stochrsi.k:2,9", "stochrsi.k:2,600"];
        for rows in [6000, 400_000] {
            let data = frame(rows, false, None);
            for expr in SHORT.into_iter().chain(LONG) {
                let node = parse(expr).unwrap();
                let ceiling = u64::try_from(DirectiveExecPlan::checkpoint_capture_peak(&data, &node, &mut MemoryBudget::host_default())).unwrap();
                let mut short = MemoryBudget::with_cap(Some(ceiling - 1));
                let (refused, usage) = measure(|| crate::owner_cases::PeriodicCapture::new(&data, &node, Default::default()).run(&mut short));
                assert!(matches!(refused, Err(VolasError::Memory(_))), "{expr}");
                assert_eq!(short.committed(), 0);
                assert!(usage.largest < rows * size_of::<f64>());

                let mut exact = MemoryBudget::with_cap(Some(ceiling));
                let (captured, heap) = measure(|| crate::owner_cases::PeriodicCapture::new(&data, &node, Default::default()).run(&mut exact));
                let (values, after, before, points) = captured.unwrap();
                let expected = execute(&data, &node, Default::default()).unwrap();
                assert_values(values.as_f64().unwrap(), expected.as_f64().unwrap(), expr);
                assert!(after.is_some() && before.is_some() && !points.is_empty(), "{expr}");
                assert!(heap.live >= values.storage_bytes() as isize);
                assert!(heap.peak as u128 * 100 <= ceiling as u128 * 101, "{expr}: measured {}, planned {ceiling}", heap.peak);
                assert!(ceiling as u128 * 10 <= heap.peak as u128 * 11, "{expr}: measured {}, planned {ceiling}", heap.peak);
                for point in points.iter().take(2) {
                    let begin = point.at + 1;
                    let (tail, _) = {
                        let budget = &mut volas_core::MemoryBudget::host_default();
                        let workspace = budget.workspace("directive resume");
                        let frame = crate::operands::Frame::new(&data, &workspace).with_options(Default::default());
                        crate::exec_resume::resume::execute_resume_in(frame, &node, point, begin..rows, 0, budget)
                    }.unwrap().unwrap();
                    assert_values(tail.as_f64().unwrap(), &expected.as_f64().unwrap()[begin..], expr);
                }
            }
        }
    });
}

#[test]
fn nonrecursive_capture_honors_uniform_width() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        use volas_compute::StateWordArena;
        use volas_core::materialization::MaterializationPlan;

        let data = frame(4096, false, None);
        for expression in ["sum:20", "ma:20", "vr:14", "cci:14"] {
            let node = parse(expression).unwrap();
            let peak = u64::try_from(DirectiveExecPlan::checkpoint_capture_peak(&data, &node, &mut MemoryBudget::host_default())).unwrap();
            let mut short = MemoryBudget::with_cap(Some(peak - size_of::<f64>() as u64));
            let (result, heap) = measure(|| crate::owner_cases::PeriodicCapture::new(&data, &node, Default::default()).run(&mut short));
            assert!(matches!(result, Err(VolasError::Memory(_))), "{expression}");
            assert_eq!(short.committed(), 0);
            assert!(heap.largest < data.height() * size_of::<f64>(), "{expression}");
            let mut exact = MemoryBudget::with_cap(Some(peak));
            let (values, after, before, points) = crate::owner_cases::PeriodicCapture::new(&data, &node, Default::default()).run(&mut exact).unwrap();
            let last = values.len() - 1;
            assert!(!values.is_valid(0) && values.is_valid(last) && values.get_f64(last).is_finite(), "{expression}");
            assert!(points.len() >= 2, "{expression}");
            let after = after.expect("fixed-width terminal state");
            let before = before.expect("fixed-width previous state");
            let width = after.len();
            for (end, words) in [(data.height(), &*after), (data.height() - 1, &*before)].into_iter().chain(
                points.iter().map(|point| (point.at + 1, point.state.as_deref().unwrap())),
            ) {
                let expected = session::capture(&data, &node, end, Default::default()).unwrap().unwrap().state.unwrap();
                assert_eq!(words.len(), width, "{expression} at {end}");
                assert!(words.iter().map(|word| word.to_bits()).eq(expected.iter().map(|word| word.to_bits())),
                    "{expression} at {end}");
            }
        }

        for uniform in [true, false] {
            let widths: &[usize] = if uniform { &[8, 8, 8] } else { &[3, 11, 10] };
            let count = widths.len();
            let words = widths.iter().sum::<usize>();
            let mut plan = MaterializationPlan::new("snapshot workspace", count);
            let bytes = if uniform {
                StateWordArena::uniform_bytes(count, widths[0]).0
            } else {
                StateWordArena::metadata_bytes(count) + words as u128 * 8
            };
            let slot = plan.push_workspace(0, bytes);
            let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
            let mut scope = budget.scope();
            let mut admitted = plan.admit(&mut scope).unwrap();
            let space = admitted.workspace(slot).unwrap();
            admitted.finish();
            scope.commit();
            let mut arena = if uniform {
                StateWordArena::try_with_uniform_workspace(count, widths[0], space).unwrap()
            } else {
                StateWordArena::try_with_workspace(count, words, space).unwrap()
            };
            for (mark, &width) in widths.iter().enumerate() {
                arena.try_write(width, |out| {
                    for _ in 0..width { out.push((mark + 1) as f64)?; }
                    Ok(true)
                }).unwrap();
            }
            assert!(arena.allocated_words() <= words);
            assert!(arena.allocated_bytes() <= bytes);
            let payload = arena.iter().collect::<Vec<_>>();
            for (mark, (&width, state)) in widths.iter().zip(&payload).enumerate() {
                assert_eq!(state.len(), width);
                assert!(state.iter().all(|&word| word == (mark + 1) as f64));
            }
            if uniform {
                assert!(payload.windows(2).all(|pair| pair[0].as_ptr().wrapping_add(widths[0]) == pair[1].as_ptr()));
            }
        }
    });
}

use std::alloc::{GlobalAlloc, Layout, System};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use volas_compute::pass::States;
use volas_compute::raw::{indicators, kernels};
use volas_core::missing::InputFact;

const ROWS: usize = 96;
const WORDS: usize = 192;
const SENTINEL: f64 = 123.25;
const SHORT: usize = 3;
const ALLOCATION_LIMIT: usize = 32 * 1024;

struct MeasuringAllocator;

static MEASURING: AtomicBool = AtomicBool::new(false);
static MAX_REQUEST: AtomicUsize = AtomicUsize::new(0);

fn record_allocation(size: usize) {
    if MEASURING.load(Relaxed) {
        MAX_REQUEST.fetch_max(size, Relaxed);
        // If a new case regresses, stop before asking the OS for a giant block.
        if size > 16 * 1024 * 1024 {
            MEASURING.store(false, Relaxed);
            eprintln!("raw admission requested an allocation of {size} bytes");
            std::process::exit(72);
        }
    }
}

// Wrap the system allocator and count allocated lengths during one single-threaded test.
unsafe impl GlobalAlloc for MeasuringAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_allocation(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record_allocation(size);
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: MeasuringAllocator = MeasuringAllocator;

#[derive(Clone, Copy, Default)]
struct Shape {
    columns: usize,
    periods: usize,
    position: bool,
    origin: bool,
    marks: bool,
    state: bool,
    next: bool,
    out: bool,
    state_result: bool,
}

struct Fixture {
    bars: [[f64; ROWS + 1]; 5],
    state: [f64; WORDS],
    truth: [Option<bool>; ROWS],
}

#[derive(Clone, Copy)]
struct Input<'a> {
    fixture: &'a Fixture,
    len: usize,
    width: usize,
    mismatch: Option<(usize, usize)>,
    period: Option<(usize, usize)>,
    position: usize,
    origin: usize,
    matype: usize,
    switch: bool,
}

impl Input<'_> {
    fn column(&self, slot: usize) -> &[f64] {
        let len = match self.mismatch {
            Some((changed, len)) if changed == slot => len,
            _ => self.len,
        };
        &self.fixture.bars[slot][..len]
    }

    fn tail(&self) -> &[f64] {
        self.column(0)
    }

    fn truth(&self) -> &[Option<bool>] {
        &self.fixture.truth[..self.len]
    }

    fn state(&self) -> &[f64] {
        &self.fixture.state[..self.width]
    }

    fn period(&self, slot: usize) -> usize {
        match self.period {
            Some((changed, period)) if changed == slot => period,
            _ => 3,
        }
    }

    fn fact(&self) -> Option<InputFact> {
        self.switch.then_some(InputFact::WithinBand)
    }

    fn stage(&self, period: usize) -> indicators::MaStage {
        indicators::MaStage::new(period, self.matype)
            .unwrap_or_else(|| indicators::MaStage::ema(period))
    }

    fn recognize(&self, pattern: Option<(indicators::CandlePattern, usize)>) -> Option<bool> {
        use indicators::CandlePattern;
        let (pattern, _) = pattern.expect("doji in the candle registry");
        let [o, h, l, c] = std::array::from_fn(|i| self.column(i));
        let output = match pattern {
            CandlePattern::Plain(f) => f(o, h, l, c, self.origin),
            CandlePattern::Penetration { f, default } => f(o, h, l, c, default, self.origin),
        };
        rejection(output)
    }
}

struct Case<'a> {
    input: Input<'a>,
    marks: States,
    out: Vec<f64>,
    next: [f64; WORDS],
}

trait Rejects {
    fn rejected(&self) -> bool;
}

impl<T> Rejects for Option<T> {
    fn rejected(&self) -> bool {
        self.is_none()
    }
}

impl<T> Rejects for Vec<T> {
    fn rejected(&self) -> bool {
        self.is_empty()
    }
}

impl<T> Rejects for (Vec<T>, Vec<T>) {
    fn rejected(&self) -> bool {
        self.0.is_empty() && self.1.is_empty()
    }
}

fn rejection(result: impl Rejects) -> Option<bool> {
    Some(result.rejected())
}

#[derive(Default)]
struct Probe {
    entries: usize,
    cases: usize,
    failures: Vec<String>,
}

impl Probe {
    fn run(&mut self, name: &str, shape: Shape, call: impl Fn(&mut Case<'_>) -> Option<bool>) {
        self.entries += 1;
        let fixture = Fixture {
            bars: std::array::from_fn(|slot| {
                std::array::from_fn(|row| 100.0 + slot as f64 * 4.0 + (row % 17) as f64 / 8.0)
            }),
            state: [0.0; WORDS],
            truth: [Some(true); ROWS],
        };
        let baseline = Input {
            fixture: &fixture,
            len: ROWS,
            width: 0,
            mismatch: None,
            period: None,
            position: ROWS / 2,
            origin: 0,
            matype: 0,
            switch: false,
        };
        let first_failure = self.failures.len();
        let mut trial =
            |label, input, marks, reject| self.trial(name, label, input, marks, reject, &call);
        trial("ordinary", baseline, vec![], false);
        let widths = if shape.state || shape.next || shape.out {
            WORDS
        } else {
            0
        };
        let mut wrong_marks = false;
        for switch in [false, true] {
            let input = Input { switch, ..baseline };
            for width in 0..=widths {
                let input = Input { width, ..input };
                if shape.columns > 1 {
                    for column in 0..shape.columns {
                        for size in [0, ROWS - 1, ROWS + 1] {
                            let mismatch = Some((column, size));
                            trial("unequal lengths", Input { mismatch, ..input }, vec![], true);
                        }
                        let short = Input {
                            len: 0,
                            position: 0,
                            mismatch: Some((column, 1)),
                            ..input
                        };
                        trial("only one column has rows", short, vec![], true);
                    }
                }
                if shape.position {
                    for position in [0, ROWS, ROWS + 1, usize::MAX] {
                        let reject = position > ROWS && shape.columns > 0;
                        trial(
                            "position bounds",
                            Input { position, ..input },
                            vec![],
                            reject,
                        );
                    }
                }
            }
            if shape.marks {
                let expected = trial("ordered marks", input, vec![2, 5], false);
                let actual = trial(
                    "unordered marks",
                    input,
                    vec![5, 2, 5, 0, usize::MAX],
                    false,
                );
                wrong_marks |= expected != actual;
            }
            if shape.origin {
                let input = Input {
                    len: 8,
                    position: 1,
                    origin: usize::MAX - 1,
                    ..input
                };
                trial("overflowing origin", input, vec![2], false);
            }
        }
        for slot in 0..shape.periods {
            let extreme = std::env::var_os("VOLAS_RAW_EXTREME").is_some();
            let periods = [0, 8_192, if extreme { usize::MAX } else { 100_000 }];
            for period in periods {
                if extreme {
                    eprintln!("{name}: period argument {slot} = {period}");
                }
                for (len, position) in [(0, 0), (SHORT, 2)] {
                    for (switch, matype) in [(false, 0), (true, 1), (true, 5)] {
                        let input = Input {
                            len,
                            position,
                            period: Some((slot, period)),
                            matype,
                            switch,
                            ..baseline
                        };
                        trial(
                            "period bounds",
                            input,
                            vec![1, 2],
                            period == 0 && shape.state_result && !zero_period_is_valid(name, slot),
                        );
                    }
                }
            }
        }
        if wrong_marks {
            self.failures
                .push(format!("{name}: unordered marks changed the snapshots"));
        }
        if self.failures.len() > first_failure {
            eprintln!(
                "{}",
                self.failures[first_failure..].join(
                    "
"
                )
            );
        }
    }

    fn trial(
        &mut self,
        name: &str,
        label: &str,
        input: Input<'_>,
        marks: Vec<usize>,
        reject: bool,
        call: &impl Fn(&mut Case<'_>) -> Option<bool>,
    ) -> Vec<u64> {
        self.cases += 1;
        let mut case = Case {
            input,
            marks: States::with_marks(marks),
            out: vec![SENTINEL],
            next: [SENTINEL; WORDS],
        };
        MAX_REQUEST.store(0, Relaxed);
        MEASURING.store(true, Relaxed);
        let result = catch_unwind(AssertUnwindSafe(|| call(&mut case)));
        MEASURING.store(false, Relaxed);
        let request = MAX_REQUEST.load(Relaxed);
        let failure = match result {
            Err(_) => Some("panicked"),
            Ok(result) if reject && result != Some(true) => Some("accepted invalid extent"),
            Ok(Some(true)) if case.out != [SENTINEL] || case.next != [SENTINEL; WORDS] => {
                Some("changed a caller-owned buffer on rejection")
            }
            _ if input.len <= SHORT && request > ALLOCATION_LIMIT => {
                Some("period-sized allocation")
            }
            _ => None,
        };
        if let Some(failure) = failure {
            let prefix = format!("{name}: {label}: {failure}");
            if !self
                .failures
                .iter()
                .any(|message| message.starts_with(&prefix))
            {
                self.failures.push(format!(
                    "{prefix} (rows={}, mismatch={:?}, position={}, width={}, period={:?}, allocation={request})",
                    input.len, input.mismatch, input.position, input.width, input.period
                ));
            }
        }
        let mut snapshot = Vec::new();
        for state in [case.marks.before.as_deref(), case.marks.after.as_deref()] {
            snapshot.push(state.map_or(u64::MAX, |words| words.len() as u64));
            snapshot.extend(state.into_iter().flatten().map(|x| x.to_bits()));
        }
        for (end, words) in case.marks.points.iter() {
            snapshot.extend([end as u64, words.len() as u64]);
            snapshot.extend(words.iter().map(|x| x.to_bits()));
        }
        snapshot
    }
}

fn zero_period_is_valid(name: &str, slot: usize) -> bool {
    // A Coppock ROC leg may read its current row as both ends of the change.
    name == "indicators::coppock_state" && slot > 0
}

include!("entries.rs");

#[test]
fn every_published_raw_function_admits_its_inputs() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut probe = Probe::default();
    exercise(&mut probe);
    eprintln!(
        "{} published raw functions, {} calls, {} failures",
        probe.entries,
        probe.cases,
        probe.failures.len()
    );
    assert!(
        probe.failures.is_empty(),
        "{}",
        probe.failures.join(
            "
"
        )
    );
}

use std::alloc::{GlobalAlloc, Layout, System};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use volas_compute::pass::States;
use volas_compute::raw::{indicators, kernels};
use volas_core::dataframe::StateWordWriter;
use volas_core::missing::InputFact;

const ROWS: usize = 96;
// Covers the three exact differences in the smoothed DKX checkpoint.
const WORDS: usize = 320;
const SENTINEL: f64 = 123.25;
const SHORT: usize = 3;
const ALLOCATION_LIMIT: usize = 32 * 1024;
// A moving-average capture over this many rows requests one interior boundary.
const SNAPSHOT_ROWS: usize = 8;
const SNAPSHOT_MARK: usize = 4;
static ZEROS: [f64; WORDS] = [0.0; WORDS];

struct MeasuringAllocator;

static MEASURING: AtomicBool = AtomicBool::new(false);
static MAX_REQUEST: AtomicUsize = AtomicUsize::new(0);
static REFUSED: AtomicBool = AtomicBool::new(false);
const GUARD: usize = 16 * 1024 * 1024;

// Refuse a giant block instead of asking the OS for it. Fallible reservations
// then report their failure and the matrix records the trial and continues.
fn admit_allocation(size: usize) -> bool {
    if MEASURING.load(Relaxed) {
        MAX_REQUEST.fetch_max(size, Relaxed);
        if size > GUARD {
            REFUSED.store(true, Relaxed);
            eprintln!("raw admission refused an allocation of {size} bytes");
            return false;
        }
    }
    true
}

// Wrap the system allocator and count allocated lengths during one single-threaded test.
unsafe impl GlobalAlloc for MeasuringAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !admit_allocation(layout.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !admit_allocation(layout.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if !admit_allocation(size) {
            return std::ptr::null_mut();
        }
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
    // Caller-owned objects a call can change. Each lives in the case and is compared after a rejection.
    block: bool,
    next_extra: bool,
    fast: Option<usize>,
    writer: bool,
    mean: bool,
    smoothing: bool,
    volatility: bool,
    stages: bool,
    // Constructors that reserve period-sized windows before they read any rows.
    capped_recovery: bool,
    // The moving-average type of the ordinary calls.
    matype: usize,
    // A total function: every extent has a defined answer and none is rejected.
    total: bool,
    // The return value does not report admission.
    no_admission: bool,
    // An output boundary of a moving-average capture.
    boundary: bool,
    // The state the entry's own kernel captured over the rows before the
    // ordinary position; the state words start with it.
    seed: Option<Seed>,
    state_predicate: bool,
    exact_state_width: Option<usize>,
}

// A state captured from the ordinary call's input.
type Seed = fn(&Input<'_>) -> Option<Vec<f64>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SnapshotStage {
    Sma,
    Ema,
    Dema,
    SmaOne,
    EmaOne,
}

impl SnapshotStage {
    const ALL: [Self; 5] = [Self::Sma, Self::Ema, Self::Dema, Self::SmaOne, Self::EmaOne];

    fn holds(self, end: usize) -> bool {
        if end > SNAPSHOT_ROWS {
            return false;
        }
        match self {
            Self::EmaOne => true,
            Self::Ema if end < 3 => true,
            Self::Dema if end < 5 => true,
            _ => [SNAPSHOT_MARK, SNAPSHOT_ROWS - 1, SNAPSHOT_ROWS].contains(&end),
        }
    }
}

struct Fixture {
    bars: [[f64; ROWS + 1]; 5],
    state: [f64; WORDS],
    truth: [Option<bool>; ROWS + 1],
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
    output: Option<usize>,
    extra_width: Option<usize>,
    stages_len: usize,
    recovery_period: usize,
    allowance: Option<usize>,
    end: usize,
    snapshot: SnapshotStage,
}

impl<'a> Input<'a> {
    // The ordinary call: every column of the full length, the position halfway.
    fn baseline(fixture: &'a Fixture, matype: usize) -> Self {
        Input {
            fixture,
            len: ROWS,
            width: 0,
            mismatch: None,
            period: None,
            position: ROWS / 2,
            origin: 0,
            matype,
            switch: false,
            output: None,
            extra_width: None,
            stages_len: 2,
            recovery_period: 3,
            allowance: None,
            end: SNAPSHOT_MARK,
            snapshot: SnapshotStage::Sma,
        }
    }

    fn column_len(&self, slot: usize) -> usize {
        match self.mismatch {
            Some((changed, len)) if changed == slot => len,
            _ => self.len,
        }
    }

    fn column(&self, slot: usize) -> &[f64] {
        &self.fixture.bars[slot][..self.column_len(slot)]
    }

    // The last `period` rows of an ordinary column, the window a stage of that
    // period averages. A column of another length keeps its difference.
    fn window(&self, slot: usize, period: usize) -> &[f64] {
        let column = self.column(slot);
        &column[self.len.saturating_sub(period).min(column.len())..]
    }

    // The column's rows before the position.
    fn prefix(&self, slot: usize) -> &[f64] {
        let column = self.column(slot);
        &column[..self.position.min(column.len())]
    }

    fn zeros(&self, len: usize) -> &'static [f64] {
        &ZEROS[..len.min(WORDS)]
    }

    fn truth(&self, slot: usize) -> &[Option<bool>] {
        &self.fixture.truth[..self.column_len(slot)]
    }

    fn output_len(&self) -> usize {
        self.output.unwrap_or(self.len)
    }

    fn extra_width(&self, ordinary: usize) -> usize {
        self.extra_width.unwrap_or(ordinary).min(WORDS)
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

    fn snapshot_stage(&self) -> indicators::MaStage {
        match self.snapshot {
            SnapshotStage::Sma => indicators::MaStage::new(3, 0).unwrap(),
            SnapshotStage::Ema => indicators::MaStage::ema(3),
            SnapshotStage::Dema => indicators::MaStage::new(3, 3).unwrap(),
            SnapshotStage::SmaOne => indicators::MaStage::new(1, 1).unwrap(),
            SnapshotStage::EmaOne => indicators::MaStage::ema(1),
        }
    }

    fn stage_state(&self) -> Option<Vec<f64>> {
        let prefix = self.prefix(0);
        self.stage(self.period(0)).state(prefix.len(), 0, |row| prefix[row])
    }

    fn projection_state(&self) -> Option<Vec<f64>> {
        let kernel = projection_fixture();
        let mut words = vec![0.0; kernel.state_words()];
        kernel.seed(self.position.checked_sub(1)?, |_, row| self.column(0).get(row).copied(), &mut words)
            .unwrap()?;
        Some(words)
    }

    fn chained_stage_state(&self) -> Option<Vec<f64>> {
        let mut state = self.stage_state()?;
        let prefix = self.prefix(0);
        let start = prefix.len().checked_sub(self.stage(self.period(0)).reach())?;
        state.extend_from_slice(&prefix[start..]);
        Some(state)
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

fn volatility_codec() -> indicators::VolatilityCodec {
    indicators::VolatilityCodec::atr(3)
}

fn volatility_state() -> indicators::VolatilityState {
    volatility_codec()
        .capture([&[1.5; 8], &[0.5; 8], &[1.0; 8]])
        .unwrap()
}

fn smoothing_state() -> indicators::SmoothingState {
    indicators::SmoothingCodec::ema(3).capture(&[1.0; 8]).unwrap()
}

fn recovery_fixture() -> indicators::FiniteMeanRecovery {
    indicators::FiniteMeanRecovery::try_new_in(indicators::MaStage::new(3, 0).unwrap(), None, 0).unwrap().unwrap()
}

fn projection_fixture() -> indicators::FiniteComposition {
    let sma = |period| indicators::MaStage::new(period, 0).unwrap();
    indicators::FiniteComposition::difference(sma(2), sma(6), None, false).unwrap()
}

// The recovery windows have no public reader: equal replies to the same pushes
// from a fresh accumulator show that a rejected call left the state unchanged.
fn same_recovery(live: &mut indicators::FiniteMeanRecovery) -> bool {
    let mut fresh = recovery_fixture();
    (1..=4).all(|i| {
        let x = f64::from(i);
        format!("{:?}", live.try_push(x, x, 0).unwrap()) == format!("{:?}", fresh.try_push(x, x, 0).unwrap())
    })
}

struct Case<'a> {
    input: Input<'a>,
    marks: States,
    out: Vec<f64>,
    next: [f64; WORDS],
    block: [f64; ROWS + 1],
    next_extra: [f64; WORDS],
    fast: [f64; ROWS + 1],
    writer: Vec<f64>,
    cascade: [f64; 3],
    mean: Option<indicators::FiniteMeanRecovery>,
    smoothing: Option<indicators::SmoothingState>,
    volatility: Option<indicators::VolatilityState>,
}

impl<'a> Case<'a> {
    fn new(input: Input<'a>, shape: Shape, marks: Vec<usize>) -> Self {
        // Earlier words in the writer's vector belong to the caller as well.
        let mut writer = Vec::with_capacity(WORDS + 1);
        writer.push(SENTINEL);
        Case {
            input,
            marks: States::with_marks(marks),
            out: vec![SENTINEL],
            next: [SENTINEL; WORDS],
            block: [SENTINEL; ROWS + 1],
            next_extra: [SENTINEL; WORDS],
            fast: shape
                .fast
                .map_or([SENTINEL; ROWS + 1], |slot| input.fixture.bars[slot]),
            writer,
            cascade: [SENTINEL; 3],
            mean: shape.mean.then(recovery_fixture),
            smoothing: shape.smoothing.then(smoothing_state),
            volatility: shape.volatility.then(volatility_state),
        }
    }

    // Every caller-owned word a call can reach, in comparable form.
    fn observe(&self) -> Vec<u64> {
        let mut live = Vec::new();
        if let Some(state) = self.smoothing {
            state.snapshot_into(&mut live);
        }
        if let Some(state) = self.volatility {
            volatility_codec().snapshot_bound(state, &mut live).unwrap();
        }
        // A writer owns the words it appends; its owner discards them after a
        // failure. The caller owns the words before it and the reservation.
        let mut words = vec![self.writer.capacity() as u64];
        for buffer in [
            &self.out[..],
            &self.next,
            &self.block,
            &self.next_extra,
            &self.fast,
            &self.writer[..1],
            &self.cascade,
            &live,
        ] {
            words.push(buffer.len() as u64);
            words.extend(buffer.iter().map(|x| x.to_bits()));
        }
        words
    }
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

const LENGTH_LABELS: [&str; 6] = [
    "word width",
    "unequal lengths",
    "only one column has rows",
    "output length",
    "extra width",
    "stage count",
];

#[derive(Default)]
struct Probe {
    entries: usize,
    admission_entries: usize,
    no_admission_entries: usize,
    no_admission_cases: usize,
    cases: usize,
    lengths: usize,
    accepted: usize,
    failures: Vec<String>,
}

impl Probe {
    fn run(&mut self, name: &str, shape: Shape, call: impl Fn(&mut Case<'_>) -> Option<bool>) {
        self.entries += 1;
        let (cases, lengths) = (self.cases, self.lengths);
        let no_admission_cases = self.no_admission_cases;
        let first_failure = self.failures.len();
        self.accepted = 0;
        let mut fixture = Fixture {
            bars: std::array::from_fn(|slot| {
                std::array::from_fn(|row| 100.0 + slot as f64 * 4.0 + (row % 17) as f64 / 8.0)
            }),
            state: [0.0; WORDS],
            truth: [Some(true); ROWS + 1],
        };
        let seeded_width = shape.seed.and_then(|seed| {
            let words = seed(&Input::baseline(&fixture, shape.matype))?;
            fixture.state.get_mut(..words.len())?.copy_from_slice(&words);
            Some(words.len())
        });
        if (shape.seed.is_some() || shape.state_predicate) && seeded_width.is_none() {
            self.failures.push(format!("{name}: the seed kernel did not capture a state within the fixture"));
        }
        if let Some(expected) = shape.exact_state_width
            && seeded_width != Some(expected)
        {
            self.failures.push(format!("{name}: captured state width {seeded_width:?}, expected {expected}"));
        }
        let baseline = Input::baseline(&fixture, shape.matype);
        let mut trial = |label, input, marks, expected| {
            self.trial(name, label, shape, input, marks, expected, &call)
        };
        trial("ordinary", baseline, vec![], None);
        if let Some(width) = seeded_width.filter(|_| shape.state_predicate) {
            trial("captured state", Input { width, ..baseline }, vec![], Some(false));
        }
        let widths = if shape.state || shape.next || shape.out || shape.writer || shape.next_extra {
            WORDS
        } else {
            0
        };
        let mut wrong_marks = false;
        for switch in [false, true] {
            let input = Input { switch, ..baseline };
            for width in 0..=widths {
                let input = Input { width, ..input };
                if widths > 0 {
                    // State and output words are sized apart from the rows.
                    let expected = shape.exact_state_width.map(|expected| width != expected);
                    trial("word width", input, vec![], expected);
                }
                if shape.columns > 1 {
                    for column in 0..shape.columns {
                        for size in [0, ROWS - 1, ROWS + 1] {
                            let mismatch = Some((column, size));
                            trial("unequal lengths", Input { mismatch, ..input }, vec![], Some(true));
                        }
                        let short = Input {
                            len: 0,
                            position: 0,
                            mismatch: Some((column, 1)),
                            ..input
                        };
                        trial("only one column has rows", short, vec![], Some(true));
                    }
                }
                if shape.next_extra {
                    for extra in [0, 1, WORDS] {
                        let input = Input { extra_width: Some(extra), ..input };
                        trial("extra width", input, vec![], None);
                    }
                }
                if shape.position {
                    for position in [0, ROWS, ROWS + 1, usize::MAX] {
                        let reject = position > ROWS && shape.columns > 0;
                        trial(
                            "position bounds",
                            Input { position, ..input },
                            vec![],
                            reject.then_some(true),
                        );
                    }
                }
            }
            if shape.block {
                for output in [0, ROWS - 1, ROWS + 1] {
                    let input = Input { output: Some(output), ..input };
                    trial("output length", input, vec![], Some(true));
                }
            }
            if shape.stages {
                for stages_len in [0, 1, 3] {
                    trial("stage count", Input { stages_len, ..input }, vec![], None);
                }
            }
            if shape.marks {
                let expected = trial("ordered marks", input, vec![2, 5], None);
                let actual = trial(
                    "unordered marks",
                    input,
                    vec![5, 2, 5, 0, usize::MAX],
                    None,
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
                trial("overflowing origin", input, vec![2], None);
            }
        }
        if shape.boundary {
            for snapshot in SnapshotStage::ALL {
                for end in (0..=SNAPSHOT_ROWS + 1).chain([usize::MAX]) {
                    let input = Input { end, snapshot, width: WORDS, ..baseline };
                    trial("snapshot boundary", input, vec![], Some(!snapshot.holds(end)));
                }
            }
        }
        if shape.capped_recovery {
            // A constructor reserves its windows from the period alone, so the
            // row count says nothing about it: judge each reservation by the
            // storage the constructor declares, and refuse extreme windows only
            // under an explicitly capped workspace.
            for matype in [0, 1, 2, 5] {
                for recovery_period in [0, 1, 3, 64] {
                    let input = Input { matype, recovery_period, ..baseline };
                    let storage = indicators::FiniteMeanRecovery::storage_bytes(
                        input.stage(recovery_period),
                    )
                    .map_or(0, |bytes| usize::try_from(bytes).unwrap_or(usize::MAX));
                    for switch in [false, true] {
                        let allowance = Some(storage.max(ALLOCATION_LIMIT));
                        let input = Input { switch, allowance, ..input };
                        trial("bounded recovery window", input, vec![], None);
                    }
                }
                for recovery_period in [8_192, 100_000, usize::MAX] {
                    let input = Input {
                        matype,
                        recovery_period,
                        switch: true,
                        allowance: Some(ALLOCATION_LIMIT),
                        ..baseline
                    };
                    trial("capped recovery window", input, vec![], Some(true));
                }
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
                            (period == 0 && shape.state_result && !zero_period_is_valid(name, slot)).then_some(true),
                        );
                    }
                }
            }
        }
        if wrong_marks {
            self.failures
                .push(format!("{name}: unordered marks changed the snapshots"));
        }
        let unobserved = self.no_admission_cases - no_admission_cases;
        if shape.no_admission && unobserved == 0 {
            self.failures.push(format!("{name}: no case executed without an admission verdict"));
        } else if shape.no_admission {
            self.no_admission_entries += 1;
        } else if self.accepted == 0 {
            self.failures
                .push(format!("{name}: fixture never reaches the entry: every call was rejected"));
        } else {
            self.admission_entries += 1;
        }
        eprintln!(
            "raw-count\t{name}\t{}\t{}\t{}\t{unobserved}",
            self.cases - cases,
            self.lengths - lengths,
            self.accepted
        );
        if self.failures.len() > first_failure {
            eprintln!("{}", self.failures[first_failure..].join("\n"));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn trial(
        &mut self,
        name: &str,
        label: &str,
        shape: Shape,
        input: Input<'_>,
        marks: Vec<usize>,
        expected: Option<bool>,
        call: &impl Fn(&mut Case<'_>) -> Option<bool>,
    ) -> Vec<u64> {
        self.cases += 1;
        if LENGTH_LABELS.contains(&label) {
            self.lengths += 1;
        }
        let mut case = Case::new(input, shape, marks);
        let before = case.observe();
        MAX_REQUEST.store(0, Relaxed);
        REFUSED.store(false, Relaxed);
        MEASURING.store(true, Relaxed);
        let result = catch_unwind(AssertUnwindSafe(|| call(&mut case)));
        MEASURING.store(false, Relaxed);
        let request = MAX_REQUEST.load(Relaxed);
        let refused = REFUSED.load(Relaxed);
        if !shape.no_admission && matches!(result, Ok(Some(false))) {
            self.accepted += 1;
        }
        if shape.no_admission && matches!(result, Ok(None)) {
            self.no_admission_cases += 1;
        }
        let expected = expected.filter(|_| !shape.total && !shape.no_admission);
        let changed = matches!(result, Ok(Some(true)))
            && (case.observe() != before
                || shape.boundary && case.writer.len() != 1
                || shape.mean && !same_recovery(case.mean.as_mut().unwrap()));
        let limit = input.allowance.unwrap_or(if input.len <= SHORT {
            ALLOCATION_LIMIT
        } else {
            usize::MAX
        });
        let failure = match result {
            Err(_) => Some("panicked"),
            Ok(_) if refused => Some("requested a block beyond the allocation guard"),
            Ok(result) if expected == Some(true) && result != expected => Some("accepted invalid extent"),
            Ok(result) if expected == Some(false) && result != expected => Some("rejected a valid fixture"),
            Ok(_) if changed => Some("changed a caller-owned buffer on rejection"),
            Ok(result) if result.is_none() != shape.no_admission => Some("unexpected admission observation"),
            _ if request > limit && input.allowance.is_some() => {
                Some("allocation beyond the declared storage")
            }
            _ if request > limit => Some("period-sized allocation"),
            _ => None,
        };
        if let Some(failure) = failure {
            let mut prefix = format!("{name}: {label}: {failure}");
            if label == "snapshot boundary" {
                prefix.push_str(&format!(" ({:?}, end={})", input.snapshot, input.end));
            }
            if !self
                .failures
                .iter()
                .any(|message| message.starts_with(&prefix))
            {
                self.failures.push(format!(
                    "{prefix} (rows={}, mismatch={:?}, output={:?}, position={}, width={}, period={:?}, recovery_period={}, allocation={request})",
                    input.len, input.mismatch, input.output, input.position, input.width, input.period, input.recovery_period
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
include!("self_test.rs");

#[test]
fn every_published_raw_function_admits_its_inputs() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut probe = Probe::default();
    exercise(&mut probe);
    eprintln!(
        "{} published raw functions, {} admission entries, {} total/query/action entries, {} calls, {} length calls, {} calls without an admission verdict, {} failures",
        probe.entries,
        probe.admission_entries,
        probe.no_admission_entries,
        probe.cases,
        probe.lengths,
        probe.no_admission_cases,
        probe.failures.len()
    );
    assert!(probe.failures.is_empty(), "{}", probe.failures.join("\n"));
    assert_eq!(probe.entries, ENTRY_COUNT);
    assert_eq!(probe.admission_entries + probe.no_admission_entries, ENTRY_COUNT);
}

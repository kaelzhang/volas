//! Single-owner observation-window tail continuation codec.
//!
//! Retains at most `period - 1` prior observations (under [`Clock::Observations`],
//! skipping `NA` and, under [`NanPolicy::Omit`], `NaN`) or `period - 1` prior
//! positional rows with a canonical validity bitmask (under [`Clock::Positions`]).
//!
//! Reuses the batch input-validation owners ([`WindowRequest::validate_operands`],
//! [`crate::missing::validate_inputs_at`], [`crate::missing::classify_row`]),
//! preserves exact `i64` payloads for `Min`/`Max`/`Sum` via 2-word `u64` encoding,
//! encodes `period: u64` losslessly across `2^53`, validates real `origin` row
//! numbers on resume, and rejects non-zero trailing mask bits under `Clock::Positions`.

use volas_core::{Column, DType, MemoryBudget, NanPolicy, Result, Validity, VolasError};

use crate::missing::{classify_row, validate_inputs_at, KernelClock, KernelRow};
use crate::state_words::read_u32;
use crate::window::{WindowMetric, WindowRequest};
use crate::{decode_state_count, Clock, IndicatorOptions};

const SCHEMA: f64 = 765_440.0;
const HEADER_WORDS: usize = 7;

const FLAG_POSITIONS: u32 = 1 << 0;
const FLAG_I64_PAYLOAD: u32 = 1 << 3;

/// Operation evaluated over a carried observation-window tail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ObsWindowOp {
    /// Any single-column non-centered trailing statistic window.
    Window(WindowRequest),
    /// Rank Correlation Index (`rci`).
    Rci { period: usize },
    /// Generic observation-tail capture/decode with arbitrary `u64` period.
    Generic { period: u64 },
}

impl ObsWindowOp {
    /// The window period as an exact `u64`.
    pub fn period(self) -> u64 {
        match self {
            Self::Window(WindowRequest::Trailing { window, .. }) => window as u64,
            Self::Window(WindowRequest::Ewm { .. }) => 0,
            Self::Rci { period } => period as u64,
            Self::Generic { period } => period,
        }
    }

    /// Validate that this operation is supported for observation-window tail continuation.
    pub fn validate(self) -> Result<()> {
        match self {
            Self::Window(req) => match req {
                WindowRequest::Trailing {
                    window,
                    min_periods,
                    center: false,
                    metric,
                    ..
                } if !metric.paired()
                    && !matches!(
                        metric,
                        WindowMetric::First
                            | WindowMetric::Last
                            | WindowMetric::Count
                            | WindowMetric::Nunique
                    ) =>
                {
                    metric.validate(window, min_periods)
                }
                _ => Err(VolasError::Value(
                    "observation-window continuation requires a single-column non-centered numeric trailing window"
                        .into(),
                )),
            },
            Self::Rci { period } => {
                if period == 0 {
                    return Err(VolasError::Value("period must be >= 1".into()));
                }
                Ok(())
            }
            Self::Generic { period } => {
                if period == 0 {
                    return Err(VolasError::Value("period must be >= 1".into()));
                }
                Ok(())
            }
        }
    }

    fn with_options(self, options: IndicatorOptions) -> Self {
        match self {
            Self::Window(WindowRequest::Trailing {
                window,
                min_periods,
                center,
                metric,
                options: mut win_opts,
            }) => {
                win_opts.nan_policy = options.nan_policy;
                Self::Window(WindowRequest::Trailing {
                    window,
                    min_periods,
                    center,
                    metric,
                    options: win_opts,
                })
            }
            other => other,
        }
    }
}

/// Result of capturing a full column pass with endpoints and optional intermediate marks.
pub struct ObsWindowCapture {
    pub values: Column,
    pub after: Option<Vec<f64>>,
    pub before: Option<Vec<f64>>,
    pub marks: Vec<(usize, Vec<f64>)>,
}

/// Codec for bounded observation-window tail states.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObsWindowCodec {
    op: ObsWindowOp,
    options: IndicatorOptions,
}

impl ObsWindowCodec {
    /// Construct a validated observation-window tail codec.
    pub fn new(op: ObsWindowOp, options: IndicatorOptions) -> Result<Self> {
        let op = op.with_options(options);
        op.validate()?;
        Ok(Self { op, options })
    }

    /// Underlying operation.
    pub fn op(&self) -> ObsWindowOp {
        self.op
    }

    /// Indicator options (`window_clock`, `nan_policy`).
    pub fn options(&self) -> IndicatorOptions {
        self.options
    }

    /// Window period as an exact `u64`.
    pub fn period(&self) -> u64 {
        self.op.period()
    }

    /// Effective NaN policy for this operation under its options.
    pub fn effective_nan_policy(&self) -> NanPolicy {
        match self.op {
            ObsWindowOp::Window(req) => req.effective_nan_policy(),
            ObsWindowOp::Rci { .. } | ObsWindowOp::Generic { .. } => self.options.nan_policy,
        }
    }

    /// Whether this operation preserves exact `I64` payloads (avoiding eager `2^53` rejection).
    pub fn preserves_i64(&self, dtype: DType) -> bool {
        if dtype != DType::I64 {
            return false;
        }
        match self.op {
            ObsWindowOp::Window(req) => req.compact_dtype(dtype) == DType::I64,
            ObsWindowOp::Rci { .. } => false,
            ObsWindowOp::Generic { .. } => true,
        }
    }

    /// Exact maximum state word count for a column of `rows` rows and `dtype`.
    pub fn max_state_words(&self, rows: usize, dtype: DType) -> usize {
        let tail = usize::try_from(self.period().saturating_sub(1))
            .unwrap_or(usize::MAX)
            .min(rows);
        let words_per_entry = if self.preserves_i64(dtype) { 2 } else { 1 };
        let payload = tail.saturating_mul(words_per_entry);
        match self.options.window_clock {
            Clock::Observations => HEADER_WORDS.saturating_add(payload),
            Clock::Positions => HEADER_WORDS
                .saturating_add(payload)
                .saturating_add(tail.div_ceil(32)),
        }
    }

    /// Validate an input column using the single batch input-validation owner at `origin`.
    pub fn validate_input(&self, col: &Column, origin: usize) -> Result<()> {
        match self.op {
            ObsWindowOp::Window(req) => req.validate_operands(col, None, origin),
            ObsWindowOp::Rci { period } => validate_inputs_at(
                &[col],
                &(0..col.len()),
                origin,
                KernelClock::Window { span: period },
                self.options.nan_policy,
            ),
            ObsWindowOp::Generic { period } => {
                if self.preserves_i64(col.dtype()) {
                    return Ok(());
                }
                let span = usize::try_from(period).unwrap_or(usize::MAX);
                validate_inputs_at(
                    &[col],
                    &(0..col.len()),
                    origin,
                    KernelClock::Window { span },
                    self.options.nan_policy,
                )
            }
        }
    }

    fn expected_flags(&self, i64_payload: bool) -> u32 {
        let clock_bit = u32::from(self.options.window_clock == Clock::Positions) * FLAG_POSITIONS;
        let policy_bits = u32::from(self.effective_nan_policy().code()) << 1;
        let dtype_bit = u32::from(i64_payload) * FLAG_I64_PAYLOAD;
        clock_bit | policy_bits | dtype_bit
    }

    /// Validate encoded state words against `(since, end)`.
    pub fn validate_words(&self, since: usize, end: usize, words: &[f64]) -> Result<()> {
        self.validate_words_at(since, end, words.len(), &|i| words[i])
    }

    /// Validate encoded state words accessed by index against `(since, end)`.
    pub fn validate_words_at(
        &self,
        since: usize,
        end: usize,
        len: usize,
        word_at: &dyn Fn(usize) -> f64,
    ) -> Result<()> {
        let invalid = || VolasError::Value("invalid indicator state".into());
        if len < HEADER_WORDS || word_at(0) != SCHEMA {
            return Err(invalid());
        }
        let s = decode_state_count(word_at(1)).ok_or_else(invalid)?;
        let e = decode_state_count(word_at(2)).ok_or_else(invalid)?;
        let stored_period = decode_u64(word_at(3), word_at(4)).ok_or_else(invalid)?;
        let flags = read_u32(word_at(5)).ok_or_else(invalid)?;
        let count = decode_state_count(word_at(6)).ok_or_else(invalid)?;

        let max_tail = usize::try_from(self.period().saturating_sub(1))
            .unwrap_or(usize::MAX)
            .min(end);
        if s != since
            || e != end
            || stored_period != self.period()
            || count > max_tail
            || count > end.saturating_sub(since)
        {
            return Err(invalid());
        }

        let i64_payload = (flags & FLAG_I64_PAYLOAD) != 0;
        if i64_payload && !self.preserves_i64(DType::I64) {
            return Err(invalid());
        }
        if flags != self.expected_flags(i64_payload) {
            return Err(invalid());
        }

        let words_per_entry = if i64_payload { 2 } else { 1 };
        let payload_len = count.checked_mul(words_per_entry).ok_or_else(invalid)?;
        let payload_end = HEADER_WORDS.checked_add(payload_len).ok_or_else(invalid)?;

        match self.options.window_clock {
            Clock::Observations => {
                if len != payload_end {
                    return Err(invalid());
                }
                if i64_payload {
                    for i in 0..count {
                        let base = HEADER_WORDS + i * 2;
                        decode_u64(word_at(base), word_at(base + 1)).ok_or_else(invalid)?;
                    }
                } else if matches!(
                    self.effective_nan_policy(),
                    NanPolicy::Omit | NanPolicy::Raise
                ) {
                    for i in 0..count {
                        if word_at(HEADER_WORDS + i).is_nan() {
                            return Err(invalid());
                        }
                    }
                }
            }
            Clock::Positions => {
                let expected_count = end.saturating_sub(since).min(max_tail);
                let mask_words = count.div_ceil(32);
                let expected_len = payload_end.checked_add(mask_words).ok_or_else(invalid)?;
                if count != expected_count || len != expected_len {
                    return Err(invalid());
                }
                for w in 0..mask_words {
                    let bits = read_u32(word_at(payload_end + w)).ok_or_else(invalid)?;
                    if w + 1 == mask_words {
                        let rem = count % 32;
                        if rem != 0 && (bits >> rem) != 0 {
                            return Err(invalid());
                        }
                    }
                }
                for i in 0..count {
                    let mask_word = read_u32(word_at(payload_end + i / 32)).expect("validated mask");
                    let is_valid = (mask_word & (1u32 << (i % 32))) != 0;
                    if i64_payload {
                        let base = HEADER_WORDS + i * 2;
                        let val = decode_u64(word_at(base), word_at(base + 1)).ok_or_else(invalid)?;
                        if !is_valid && val != 0 {
                            return Err(invalid());
                        }
                    } else {
                        let v = word_at(HEADER_WORDS + i);
                        if !is_valid && v.to_bits() != 0 {
                            return Err(invalid());
                        }
                        if is_valid
                            && self.effective_nan_policy() == NanPolicy::Raise
                            && v.is_nan()
                        {
                            return Err(invalid());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Check whether `words` is a self-consistent state for this codec.
    pub fn is_valid_state(&self, words: &[f64]) -> bool {
        if words.len() < HEADER_WORDS || words[0] != SCHEMA {
            return false;
        }
        let Some(since) = decode_state_count(words[1]) else {
            return false;
        };
        let Some(end) = decode_state_count(words[2]) else {
            return false;
        };
        self.validate_words(since, end, words).is_ok()
    }

    /// Encode the observation/position tail of `col[..end]` under `budget`.
    pub fn capture_tail(
        &self,
        col: &Column,
        end: usize,
        since: usize,
        abs_end: usize,
        origin: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Vec<f64>> {
        if end > col.len() {
            return Err(VolasError::Shape("capture end exceeds column length".into()));
        }
        if end == col.len() {
            self.validate_input(col, origin)?;
        } else {
            let prefix = col.slice(0, end)?;
            self.validate_input(&prefix, origin)?;
        }
        self.encode_validated(col, end, since, abs_end, budget)
    }

    fn encode_validated(
        &self,
        col: &Column,
        end: usize,
        since: usize,
        abs_end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Vec<f64>> {
        let max_tail = usize::try_from(self.period().saturating_sub(1))
            .unwrap_or(usize::MAX)
            .min(end);
        let i64_payload = self.preserves_i64(col.dtype());
        let policy = self.effective_nan_policy();
        let role = "observation window state";
        let [p_lo, p_hi] = encode_u64(self.period());
        let flags = f64::from(self.expected_flags(i64_payload));

        let scope = budget.scope();
        match self.options.window_clock {
            Clock::Observations => {
                let mut rows = Vec::new();
                let rows_bytes = (max_tail as u128).saturating_mul(size_of::<usize>() as u128);
                scope.check_transient(max_tail, rows_bytes, role)?;
                volas_core::reserve_row_storage(max_tail, role, |c| rows.try_reserve_exact(c))?;
                for row in (0..end).rev() {
                    if rows.len() == max_tail {
                        break;
                    }
                    if classify_row(&[col], row, policy) != KernelRow::Gap {
                        rows.push(row);
                    }
                }
                rows.reverse();
                let count = rows.len();
                let words_per_entry = if i64_payload { 2 } else { 1 };
                let total = HEADER_WORDS + count * words_per_entry;
                let word_bytes = (total as u128).saturating_mul(8);
                scope.check_transient(total, rows_bytes.saturating_add(word_bytes), role)?;
                let mut words = Vec::new();
                volas_core::reserve_row_storage(total, role, |c| words.try_reserve_exact(c))?;
                words.push(SCHEMA);
                words.push(since as f64);
                words.push(abs_end as f64);
                words.push(p_lo);
                words.push(p_hi);
                words.push(flags);
                words.push(count as f64);
                if i64_payload {
                    let vals = col.as_i64().expect("I64 column");
                    for &row in &rows {
                        let [lo, hi] = encode_u64(vals[row] as u64);
                        words.push(lo);
                        words.push(hi);
                    }
                } else {
                    for &row in &rows {
                        words.push(col.get_f64(row));
                    }
                }
                scope.commit();
                Ok(words)
            }
            Clock::Positions => {
                let count = end.min(max_tail);
                let start = end - count;
                let words_per_entry = if i64_payload { 2 } else { 1 };
                let mask_words = count.div_ceil(32);
                let total = HEADER_WORDS + count * words_per_entry + mask_words;
                let word_bytes = (total as u128).saturating_mul(8);
                scope.check_transient(total, word_bytes, role)?;
                let mut words = Vec::new();
                volas_core::reserve_row_storage(total, role, |c| words.try_reserve_exact(c))?;
                words.push(SCHEMA);
                words.push(since as f64);
                words.push(abs_end as f64);
                words.push(p_lo);
                words.push(p_hi);
                words.push(flags);
                words.push(count as f64);
                if i64_payload {
                    let vals = col.as_i64().expect("I64 column");
                    for (offset, &v) in vals[start..end].iter().enumerate() {
                        if col.is_valid(start + offset) {
                            let [lo, hi] = encode_u64(v as u64);
                            words.push(lo);
                            words.push(hi);
                        } else {
                            words.push(0.0);
                            words.push(0.0);
                        }
                    }
                } else {
                    for row in start..end {
                        words.push(if col.is_valid(row) { col.get_f64(row) } else { 0.0 });
                    }
                }
                for w in 0..mask_words {
                    let first = start + w * 32;
                    let mut bits = 0u32;
                    for row in first..end.min(first + 32) {
                        if col.is_valid(row) {
                            bits |= 1u32 << (row - first);
                        }
                    }
                    words.push(f64::from(bits));
                }
                scope.commit();
                Ok(words)
            }
        }
    }

    fn eval_column(&self, col: &Column, origin: usize, budget: &mut MemoryBudget) -> Result<Column> {
        match self.op {
            ObsWindowOp::Window(req) => req.run_with_options(col, None, origin, self.options, budget),
            ObsWindowOp::Rci { period } => {
                crate::indicators::rci(col, period, origin, self.options, budget)
            }
            ObsWindowOp::Generic { .. } => Err(VolasError::Value(
                "generic observation-window tail does not evaluate a standalone indicator".into(),
            )),
        }
    }

    /// Evaluate the full column and capture endpoint and mark states under `budget`.
    pub fn capture_column(
        &self,
        col: &Column,
        origin: usize,
        marks: &[usize],
        budget: &mut MemoryBudget,
    ) -> Result<ObsWindowCapture> {
        let values = self.eval_column(col, origin, budget)?;
        let height = col.len();
        let after = if height > 0 {
            let abs_end = origin
                .checked_add(height)
                .ok_or_else(|| VolasError::Overflow("indicator position overflow".into()))?;
            Some(self.encode_validated(col, height, origin, abs_end, budget)?)
        } else {
            None
        };
        let before = if height > 1 {
            let abs_before = origin
                .checked_add(height - 1)
                .ok_or_else(|| VolasError::Overflow("indicator position overflow".into()))?;
            Some(self.encode_validated(col, height - 1, origin, abs_before, budget)?)
        } else {
            None
        };
        let mut captured_marks = Vec::new();
        for &mark in marks {
            if mark > 0 && mark <= height {
                let abs_mark = origin
                    .checked_add(mark)
                    .ok_or_else(|| VolasError::Overflow("indicator position overflow".into()))?;
                let state = self.encode_validated(col, mark, origin, abs_mark, budget)?;
                captured_marks.push((mark, state));
            }
        }
        Ok(ObsWindowCapture {
            values,
            after,
            before,
            marks: captured_marks,
        })
    }

    /// Decode the carried tail of a validated state into a [`Column`] (preserving `I64` when encoded).
    pub fn decode_tail(&self, state: &[f64], budget: &mut MemoryBudget) -> Result<Option<Column>> {
        if !self.is_valid_state(state) {
            return Ok(None);
        }
        let flags = read_u32(state[5]).expect("validated flags");
        let count = decode_state_count(state[6]).expect("validated count");
        let i64_payload = (flags & FLAG_I64_PAYLOAD) != 0;
        let role = "observation window resume data";
        let mut scope = budget.scope();
        let valid_flags = self.decode_validity(state, count, i64_payload, &mut scope)?;
        let col = if i64_payload {
            let mut data = Vec::new();
            scope.check_transient(count, (count as u128).saturating_mul(8), role)?;
            volas_core::reserve_row_storage(count, role, |c| data.try_reserve_exact(c))?;
            for i in 0..count {
                let base = HEADER_WORDS + i * 2;
                let bits = decode_u64(state[base], state[base + 1]).expect("validated i64 word");
                data.push(bits as i64);
            }
            let mask = Validity::from_valid_iter(count, valid_flags)?;
            Column::i64_with(data, mask)?
        } else {
            let mut data = Vec::new();
            scope.check_transient(count, (count as u128).saturating_mul(8), role)?;
            volas_core::reserve_row_storage(count, role, |c| data.try_reserve_exact(c))?;
            data.extend_from_slice(&state[HEADER_WORDS..HEADER_WORDS + count]);
            let mask = Validity::from_valid_iter(count, valid_flags)?;
            Column::f64_with(data, mask)?
        };
        scope.commit();
        Ok(Some(col))
    }

    fn decode_validity(
        &self,
        state: &[f64],
        count: usize,
        i64_payload: bool,
        scope: &mut volas_core::materialization::BudgetScope<'_>,
    ) -> Result<Vec<bool>> {
        let role = "observation window resume validity";
        scope.check_transient(count, count as u128, role)?;
        let mut valid_flags = Vec::new();
        volas_core::reserve_row_storage(count, role, |c| valid_flags.try_reserve_exact(c))?;
        match self.options.window_clock {
            Clock::Observations => valid_flags.resize(count, true),
            Clock::Positions => {
                let words_per_entry = if i64_payload { 2 } else { 1 };
                let mask_base = HEADER_WORDS + count * words_per_entry;
                for i in 0..count {
                    let word = read_u32(state[mask_base + i / 32]).expect("validated mask");
                    valid_flags.push((word & (1u32 << (i % 32))) != 0);
                }
            }
        }
        Ok(valid_flags)
    }

    /// Resume evaluation over `suffix` starting at absolute row `origin` from `prev_state`.
    ///
    /// Returns `Ok(None)` if `prev_state` does not match `(since, origin)` or fails validation.
    /// Input errors in `suffix` report their real absolute row `origin + row`.
    pub fn resume_column(
        &self,
        prev_state: &[f64],
        suffix: &Column,
        origin: usize,
        since: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Option<(Column, Vec<f64>)>> {
        if self.validate_words(since, origin, prev_state).is_err() {
            return Ok(None);
        }
        // Validate suffix at its real absolute origin before combining.
        self.validate_input(suffix, origin)?;
        if suffix.is_empty() {
            let mut copy = Vec::new();
            volas_core::reserve_row_storage(prev_state.len(), "observation window state", |c| {
                copy.try_reserve_exact(c)
            })?;
            copy.extend_from_slice(prev_state);
            return Ok(Some((Column::f64(Vec::new()), copy)));
        }

        let flags = read_u32(prev_state[5]).expect("validated flags");
        let count = decode_state_count(prev_state[6]).expect("validated count");
        let i64_payload = (flags & FLAG_I64_PAYLOAD) != 0;
        let total = count
            .checked_add(suffix.len())
            .ok_or_else(|| VolasError::Overflow("indicator window length overflow".into()))?;
        let use_i64 = i64_payload && suffix.dtype() == DType::I64;

        let combined = {
            let role = "observation window resume data";
            let scope = budget.scope();
            let mut valid_flags = Vec::new();
            scope.check_transient(total, (total as u128).saturating_mul(9), role)?;
            volas_core::reserve_row_storage(total, role, |c| valid_flags.try_reserve_exact(c))?;
            match self.options.window_clock {
                Clock::Observations => valid_flags.resize(count, true),
                Clock::Positions => {
                    let words_per_entry = if i64_payload { 2 } else { 1 };
                    let mask_base = HEADER_WORDS + count * words_per_entry;
                    for i in 0..count {
                        let word = read_u32(prev_state[mask_base + i / 32]).expect("validated mask");
                        valid_flags.push((word & (1u32 << (i % 32))) != 0);
                    }
                }
            }
            for row in 0..suffix.len() {
                valid_flags.push(suffix.is_valid(row));
            }
            let col = if use_i64 {
                let mut data = Vec::new();
                volas_core::reserve_row_storage(total, role, |c| data.try_reserve_exact(c))?;
                for i in 0..count {
                    let base = HEADER_WORDS + i * 2;
                    let bits =
                        decode_u64(prev_state[base], prev_state[base + 1]).expect("validated i64");
                    data.push(bits as i64);
                }
                let suffix_vals = suffix.as_i64().expect("I64 column");
                for (row, &v) in suffix_vals.iter().enumerate() {
                    data.push(if suffix.is_valid(row) { v } else { 0 });
                }
                let mask = Validity::from_valid_iter(total, valid_flags)?;
                Column::i64_with(data, mask)?
            } else {
                let mut data = Vec::new();
                volas_core::reserve_row_storage(total, role, |c| data.try_reserve_exact(c))?;
                if i64_payload {
                    for (i, &is_valid) in valid_flags.iter().take(count).enumerate() {
                        if is_valid {
                            let base = HEADER_WORDS + i * 2;
                            let v = decode_u64(prev_state[base], prev_state[base + 1])
                                .expect("validated i64") as i64;
                            if !volas_core::numeric::in_f64_domain(v) {
                                return Err(VolasError::PrecisionLoss(format!(
                                    "int64 value {v} cannot be represented exactly as float64"
                                )));
                            }
                            data.push(v as f64);
                        } else {
                            data.push(0.0);
                        }
                    }
                } else {
                    for i in 0..count {
                        data.push(if valid_flags[i] {
                            prev_state[HEADER_WORDS + i]
                        } else {
                            0.0
                        });
                    }
                }
                for row in 0..suffix.len() {
                    data.push(if suffix.is_valid(row) {
                        suffix.get_f64(row)
                    } else {
                        0.0
                    });
                }
                let mask = Validity::from_valid_iter(total, valid_flags)?;
                Column::f64_with(data, mask)?
            };
            scope.commit();
            col
        };

        let out = self.eval_column(&combined, 0, budget)?;
        let tail = out.slice(count, total)?;
        let abs_end = origin
            .checked_add(suffix.len())
            .ok_or_else(|| VolasError::Overflow("indicator position overflow".into()))?;
        let next_state = self.encode_validated(&combined, total, since, abs_end, budget)?;
        Ok(Some((tail, next_state)))
    }
}

#[inline]
fn encode_u64(value: u64) -> [f64; 2] {
    [f64::from(value as u32), f64::from((value >> 32) as u32)]
}

#[inline]
fn decode_u64(lo: f64, hi: f64) -> Option<u64> {
    let lo = read_u32(lo)?;
    let hi = read_u32(hi)?;
    Some(u64::from(lo) | (u64::from(hi) << 32))
}

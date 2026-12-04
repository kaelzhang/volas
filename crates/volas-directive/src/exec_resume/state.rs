//! The continuation's wire format. Core stores these words without interpreting them.
//!
//! A node is `[kernel_len, reach, slots_mask, complete_count, scratch_stride, seed_origin, kernel..., tails..., scratch...]`.
//! Each used input slot has `reach` words, oldest first, padded on the left until
//! warm-up supplies them. Recursive tails contain complete rows; finite-window tails
//! retain raw window rows, including NaNs. Scratch is zeroed before publishing state.
//! A zero-length recursive kernel carries the complete seed rows until it can seed.
//! Chains start with their retained ring span, then concatenate `[node_len, node..., output_ring...]`.
//! Only this module reads or writes either layout.

use std::borrow::Cow;
use volas_compute::decode_state_count;
use volas_core::DataFrame;
use crate::{complete::BoundCommand, operands::{Frame, Operands, Read}};

/// Framed continuation snapshots share immutable word chunks. The byte layout
/// is exactly this module's ordinary node/chain wire format; core stores only slices.
pub(super) struct FramedPoints {
    rows: Vec<usize>,
    words: volas_core::dataframe::StateWordArena,
    width: usize,
}

impl FramedPoints {
    pub fn try_with_capacity(count: usize, planned_words: usize, width: usize) -> volas_core::Result<Self> {
        let bytes = (count as u128)
            .saturating_mul(std::mem::size_of::<usize>() as u128)
            .saturating_add((planned_words as u128).saturating_mul(std::mem::size_of::<f64>() as u128));
        volas_core::admit_bytes(planned_words.max(count), bytes, "checkpoint snapshots")?;
        let rows = volas_core::reserve_rows(count, "checkpoint snapshots")?;
        let words = volas_core::dataframe::StateWordArena::try_with_capacity(count)?;
        Ok(Self { rows, words, width })
    }
    pub fn iter(&self) -> impl Iterator<Item = (usize, &[f64])> {
        self.rows.iter().copied().zip(self.words.iter())
    }
    pub fn capture(&mut self, encoder: &FrameEncoder, end: usize, kernel: &[f64]) -> volas_core::Result<()> {
        let Some(width) = encoder.encoded_size(end, kernel) else { return Ok(()); };
        if self.words.write(width, |words| encoder.write(end, kernel, words))? {
            volas_core::reserve_row_storage(self.rows.len().saturating_add(1), "checkpoint snapshots", |_| {
                self.rows.try_reserve(1)
            })?;
            self.rows.push(end);
        }
        Ok(())
    }
    /// Append a chain already formed through this owner's chain framing helpers.
    pub fn push(&mut self, end: usize, state: &[f64]) -> volas_core::Result<()> {
        self.words.write(state.len(), |words| {
            words.extend_from_slice(state);
            Ok(true)
        })?;
        volas_core::reserve_row_storage(self.rows.len().saturating_add(1), "checkpoint snapshots", |_| {
            self.rows.try_reserve(1)
        })?;
        self.rows.push(end);
        Ok(())
    }
    /// Compose a chain while preserving this owner's wire layout.
    pub fn try_transform(
        &mut self,
        planned_words: usize,
        mut write: impl FnMut(usize, &[f64], &mut Vec<f64>) -> volas_core::Result<bool>,
    ) -> volas_core::Result<()> {
        let prev_bytes = (self.words.allocated_words() as u128).saturating_mul(8);
        let next_bytes = (planned_words as u128).saturating_mul(8).saturating_add(
            (self.rows.len() as u128).saturating_mul(std::mem::size_of::<usize>() as u128),
        );
        volas_core::admit_bytes(
            planned_words.max(self.rows.len()),
            prev_bytes.saturating_add(next_bytes),
            "checkpoint snapshots",
        )?;
        let previous = std::mem::replace(self, Self { rows: Vec::new(), words: Default::default(), width: 0 });
        let mut next = Self::try_with_capacity(previous.rows.len(), planned_words, previous.width)?;
        for (end, state) in previous.rows.into_iter().zip(previous.words.iter()) {
            let mut width = 0;
            if next.words.write(next.width, |words| {
                let start = words.len();
                let ok = write(end, state, words)?;
                width = words.len() - start;
                Ok(ok)
            })? {
                next.rows.push(end);
                // Width is stable once the chain has seeded; warm states may vary.
                next.width = width;
            }
        }
        *self = next;
        Ok(())
    }
    pub fn finish(self) -> volas_core::Result<Vec<(usize, volas_core::StateWords)>> {
        if self.rows.is_empty() { return Ok(Vec::new()); }
        let states = self.words.finish()?;
        let mut out = volas_core::reserve_rows(self.rows.len(), "checkpoint snapshots")?;
        out.extend(self.rows.into_iter().zip(states));
        Ok(out)
    }
}

/// Decoded 6-word framing header shared by slice ([`Node::read`]) and indexed
/// ([`admits_by`]) admission so the wire-format invariant lives once.
struct NodeHeader {
    kernel_len: usize,
    reach: usize,
    mask: usize,
    count: usize,
    stride: usize,
    origin: usize,
}

impl NodeHeader {
    fn decode(len: usize, word: impl Fn(usize) -> f64) -> Option<Self> {
        if len < 6 {
            return None;
        }
        // The words are a caller's: every count and length they name is checked, never
        // trusted — whole numbers, the scratch one row past the tail, the total exact.
        let header = |i: usize| decode_state_count(word(i));
        let (kernel_len, reach, mask, count, stride, origin) =
            (header(0)?, header(1)?, header(2)?, header(3)?, header(4)?, header(5)?);
        let tails = reach.checked_add(stride)?.checked_mul(mask.count_ones() as usize)?;
        if mask >= 256
            || count > reach
            || Some(stride) != reach.checked_add(1)
            || Some(len) != kernel_len.checked_add(6)?.checked_add(tails)
        {
            return None;
        }
        Some(Self { kernel_len, reach, mask, count, stride, origin })
    }

    fn of(&self, cmd: &BoundCommand, recursive: bool) -> bool {
        let framed = if recursive && self.kernel_len == 0 {
            self.reach <= crate::lookback::warm_span(cmd.spec.lookback_of(cmd.args))
                && self.count < self.reach
        } else {
            self.reach == kept_from(cmd, recursive) && self.count == self.reach
        };
        framed && self.mask == (1 << cmd.spec.series.len()) - 1
    }
}

pub(super) struct Node<'a> {
    words: &'a [f64],
    pub kernel: &'a [f64],
    reach: usize,
    mask: usize,
    count: usize,
    stride: usize,
    origin: usize,
}

impl<'a> Node<'a> {
    pub fn read(words: &'a [f64]) -> Option<Self> {
        let h = NodeHeader::decode(words.len(), |i| words[i])?;
        Some(Self {
            words,
            kernel: words.get(6..6 + h.kernel_len)?,
            reach: h.reach,
            mask: h.mask,
            count: h.count,
            stride: h.stride,
            origin: h.origin,
        })
    }

    /// Whether this node is a state of `cmd`: it reads every one of the command's input
    /// slots, its tails are the reach the command's encoder frames — the seeded one, or a
    /// recursion's warm-up span before its seed — a recursion's counted tail rows are
    /// complete (finite, after any warm-up padding), and its kernel words admit themselves.
    fn header_of(&self, cmd: &BoundCommand, recursive: bool) -> bool {
        NodeHeader {
            kernel_len: self.kernel.len(),
            reach: self.reach,
            mask: self.mask,
            count: self.count,
            stride: self.stride,
            origin: self.origin,
        }
        .of(cmd, recursive)
    }

    fn of(&self, cmd: &BoundCommand) -> bool {
        let recursive = cmd.spec.history(cmd.args) == crate::spec::History::Recursive;
        self.header_of(cmd, recursive) && kernel_admits(cmd, self.kernel)
            && (!recursive || self.complete_tail())
    }
    fn complete_tail(&self) -> bool {
        (0..8).filter_map(|slot| self.tail(slot)).flatten().all(|x| x.is_finite())
    }
    fn offset(&self, slot: usize) -> Option<usize> {
        (self.mask & (1 << slot) != 0).then(|| 6 + self.kernel.len() + self.reach * (self.mask & ((1 << slot) - 1)).count_ones() as usize)
    }
    fn tail(&self, slot: usize) -> Option<&[f64]> {
        let end = self.offset(slot)? + self.reach;
        Some(&self.words[end - self.count..end])
    }
    pub fn kernel_mut<'b>(&self, next: &'b mut [f64]) -> &'b mut [f64] {
        &mut next[6..6 + self.kernel.len()]
    }
    fn advance(&self, ops: &Operands, from: usize, end: usize, recursive: bool, next: &mut [f64]) -> Option<()> {
        // Only the final `reach` accepted rows survive in the published tail.
        // Walk backwards to those rows instead of shifting every input through the
        // tail after the batch kernel has already computed the whole batch. A
        // zero-reach recursion therefore reads no rows here.
        let rows = (from..end).rev()
            .filter(|&row| !recursive || ops.reads().all(|(_, r)| !volas_compute::missing::is_missing(r.view()[row])))
            .take(self.reach);
        let mut kept = 0;
        for row in rows {
            for (slot, r) in ops.reads() {
                let at = self.offset(slot)?;
                next[at + self.reach - 1 - kept] = r.view()[row];
            }
            kept += 1;
        }
        // Short batches keep the un-evicted suffix of the previous tail, including
        // any warm-up padding. Read it from the previous state, not the new suffix.
        for (slot, _) in ops.reads() {
            let at = self.offset(slot)?;
            next[at..at + self.reach - kept]
                .copy_from_slice(&self.words[at + kept..at + self.reach]);
        }
        next[3] = (self.count + kept).min(self.reach) as f64;
        Some(())
    }
    fn record(&self, ops: &Operands, cmd: &BoundCommand) -> Option<()> {
        for slot in 0..8 {
            if self.mask & (1 << slot) != 0 { ops.f64(slot, cmd.spec.series.get(slot)?).ok()?; }
        }
        Some(())
    }
    fn in_place(&self, ops: &Operands, from: usize, end: usize, recursive: bool) -> bool {
        from >= self.count && (self.count == self.reach || from == self.count) && (!recursive || ops.reads().all(|(_, r)| {
            r.known_has_nonfinite() == Some(false) || !volas_compute::missing::any_missing(&r.view()[from.saturating_sub(self.reach)..end])
        }))
    }
}

/// Whether `words` are a continuation state of `node` in this module's layouts — the
/// state of its own command, or a chain of its nodes' states and output rings — every
/// count, length and position they name within what the bound directive frames. A
/// state that enters from outside the process (a pickle) is admitted here, before
/// anything is sized or indexed by it.
pub(super) fn admits(node: &crate::types::Ast, words: &[f64]) -> bool {
    use crate::types::Continuation;
    match node.continuation() {
        Continuation::Own(cmd) => Node::read(words).is_some_and(|own| own.of(&super::bound(cmd))),
        Continuation::Chain(plan) => {
            let Some(span) = chain_span(words).filter(|span| (1..=plan.span).contains(span)) else { return false; };
            let mut at = 1;
            plan.nodes.iter().all(|own| chain_node(words, &mut at, span).is_some_and(|(state, _)| admits(own, state)))
                && at == words.len()
        }
        Continuation::None => false,
    }
}

fn kernel_max_len(cmd: &BoundCommand) -> usize {
    super::anchor_plan::kernel_max_len(cmd).unwrap_or(0)
}

/// [`admits`] over indexed words supplied by `word_at`, validating chain framing,
/// node headers, recursive tail completeness, and kernel length bounds before
/// reading kernel words.
pub(super) fn admits_by(node: &crate::types::Ast, len: usize, word_at: impl Fn(usize) -> f64) -> bool {
    admits_range(node, 0, len, &word_at)
}

fn admits_range(node: &crate::types::Ast, base: usize, len: usize, word_at: &impl Fn(usize) -> f64) -> bool {
    use crate::types::Continuation;
    match node.continuation() {
        Continuation::Own(cmd) => admits_node_range(&super::bound(cmd), base, len, word_at),
        Continuation::Chain(plan) => {
            let Some(span) = (len > 0)
                .then(|| decode_state_count(word_at(base)))
                .flatten()
                .filter(|span| (1..=plan.span).contains(span))
            else {
                return false;
            };
            let mut at = 1usize;
            let ok = plan.nodes.iter().all(|own| {
                let Some(node_len) = (at < len).then(|| decode_state_count(word_at(base + at))).flatten() else {
                    return false;
                };
                let Some(ring_end) = at
                    .checked_add(1)
                    .and_then(|s| s.checked_add(node_len))
                    .and_then(|s| s.checked_add(span))
                    .filter(|&end| end <= len)
                else {
                    return false;
                };
                let node_base = base + at + 1;
                at = ring_end;
                admits_range(own, node_base, node_len, word_at)
            });
            ok && at == len
        }
        Continuation::None => false,
    }
}

fn admits_node_range(
    cmd: &BoundCommand,
    base: usize,
    len: usize,
    word_at: &impl Fn(usize) -> f64,
) -> bool {
    let Some(h) = NodeHeader::decode(len, |i| word_at(base + i)) else {
        return false;
    };
    let recursive = cmd.spec.history(cmd.args) == crate::spec::History::Recursive;
    if !h.of(cmd, recursive) || h.kernel_len > kernel_max_len(cmd) {
        return false;
    }
    if recursive {
        let slots = h.mask.count_ones() as usize;
        for slot_idx in 0..slots {
            let start = base + 6 + h.kernel_len + slot_idx * h.reach + (h.reach - h.count);
            for j in 0..h.count {
                if !word_at(start + j).is_finite() {
                    return false;
                }
            }
        }
    }
    if h.kernel_len <= super::anchor_plan::KERNEL_STACK_CAP {
        let mut stack = [0.0f64; super::anchor_plan::KERNEL_STACK_CAP];
        for (j, slot) in stack[..h.kernel_len].iter_mut().enumerate() {
            *slot = word_at(base + 6 + j);
        }
        kernel_admits(cmd, &stack[..h.kernel_len])
    } else {
        let Ok(mut buf) = volas_core::reserve_rows::<f64>(h.kernel_len, "state words") else {
            return false;
        };
        buf.extend((0..h.kernel_len).map(|j| word_at(base + 6 + j)));
        kernel_admits(cmd, &buf)
    }
}

/// Whether a command's kernel words are admitted by the kernel's own state decoder.
fn kernel_admits(cmd: &BoundCommand, kernel: &[f64]) -> bool {
    use crate::exec::arg_usize;
    use volas_compute::raw::indicators as ind;
    if cmd.name == "mavp" {
        return super::mavp::Mavp::new(cmd.args).admits(kernel);
    }
    // The frame header already admits the unseeded recursive form.
    if kernel.is_empty() && cmd.spec.history(cmd.args) == crate::spec::History::Recursive {
        return true;
    }
    let p = |i| arg_usize(cmd.args, i);
    match (cmd.name, cmd.sub) {
        ("avgprice" | "medprice" | "typprice" | "wclprice" | "tr" | "bop", _)
        | ("mom" | "roc" | "rocp" | "rocr" | "rocr100", _) => kernel.is_empty(),
        ("ema", _) | ("keltner", None) => ind::ema_state_admits(kernel),
        ("smma", _) => ind::smma_state_admits(kernel),
        ("dema", _) => ind::dema_state_admits(kernel),
        ("tema", _) => ind::tema_state_admits(kernel),
        ("t3", _) => ind::t3_state_admits(kernel),
        ("trix", _) => ind::trix_state_admits(kernel),
        ("kama", _) => ind::kama_state_admits(kernel),
        ("macd" | "macdfix", None) => ind::macd_state_admits(kernel),
        ("macd" | "macdfix", Some("signal" | "histogram")) => ind::macd_signal_state_admits(kernel),
        ("rsi" | "cmo", _) => ind::rsi_state_admits(kernel),
        ("atr", _) => ind::atr_state_admits(kernel),
        ("natr", _) => ind::natr_state_admits(kernel),
        ("kcw", _) => ind::kcw_state_admits(kernel),
        ("keltner", Some(_)) => ind::keltner_band_state_admits(kernel),
        ("plus_dm" | "minus_dm", _) => ind::dm_state_admits(kernel),
        ("plus_di" | "minus_di", _) => ind::di_state_admits(kernel),
        ("dx" | "adx", _) => ind::dx_state_admits(kernel),
        ("adxr", _) => ind::adxr_state_admits(p(0), kernel),
        ("obv", _) => ind::obv_state_admits(kernel),
        ("ad", _) => ind::ad_state_admits(kernel),
        ("adosc", _) => ind::adosc_state_admits(kernel),
        ("pvt", _) => ind::pvt_state_admits(kernel),
        ("nvi" | "pvi", _) => ind::volume_index_state_admits(kernel),
        ("efi", _) => ind::efi_state_admits(kernel),
        ("tsi", _) => ind::tsi_state_admits(kernel),
        ("mass_index", _) => ind::mass_index_state_admits(p(0), kernel),
        ("crsi", _) => ind::crsi_state_admits(kernel),
        ("wad", _) => ind::wad_state_admits(kernel),
        ("asi", _) => ind::asi_state_admits(kernel),
        ("supertrend", _) => ind::supertrend_state_admits(kernel),
        ("sar", _) => ind::sar_state_admits(kernel),
        ("sarext", _) => ind::sarext_state_admits(kernel),
        ("ht_dcperiod" | "ht_phasor", _) => ind::ht_core_state_admits(kernel),
        ("ht_dcphase" | "ht_sine", _) => ind::ht_dcphase_state_admits(kernel),
        ("ht_trendline", _) => ind::ht_trendline_state_admits(kernel),
        ("ht_trendmode", _) => ind::ht_trendmode_state_admits(kernel),
        ("mama", _) => ind::mama_state_admits(kernel),
        ("stoch_momentum", _) => ind::stoch_momentum_state_admits(p(1), cmd.sub.map(|_| p(2)), kernel),
        ("stochrsi", Some(line @ ("k" | "d"))) => ind::stochrsi_state_admits(p(1), line == "d", p(2), p(3), kernel),
        ("kdj", Some(line @ ("k" | "d" | "j"))) => ind::kdj_state_admits(line != "k", kernel),
        ("maxindex" | "minindex" | "minmaxindex", _) => ind::index_state_admits(kernel),
        ("ma", _) => ind::ma_state_admits(p(0), p(1), kernel),
        ("wma", _) => ind::ma_state_admits(p(0), 2, kernel),
        ("trima", _) => ind::trima_state_admits(p(0), kernel),
        ("boll" | "accbands", None) => ind::ma_state_admits(p(0), 0, kernel),
        ("boll", Some(_)) | ("bbw", _) => ind::boll_band_state_admits(p(0), kernel),
        ("accbands", Some(_)) => ind::accbands_band_state_admits(p(0), kernel),
        ("bbi", _) => ind::bbi_state_admits([p(0), p(1), p(2), p(3)], kernel),
        ("hma", _) => ind::hma_state_admits(p(0), kernel),
        ("vwma", _) => ind::vwma_state_admits(p(0), kernel),
        ("hv", _) => ind::hv_state_admits(p(0), kernel),
        ("var" | "stddev", _) => ind::var_state_admits(p(0), kernel),
        ("sum", _) => ind::sum_state_admits(p(0), kernel),
        ("linearreg" | "linearreg_slope" | "linearreg_intercept" | "linearreg_angle" | "tsf", _) => ind::linreg_state_admits(p(0), kernel),
        ("correl", _) => ind::correl_state_admits(p(0), kernel),
        ("beta", _) => ind::beta_state_admits(p(0), kernel),
        ("cci", _) => ind::cci_state_admits(p(0), kernel),
        ("mfi", _) => ind::mfi_state_admits(p(0), kernel),
        ("cog", _) => ind::cog_state_admits(p(0), kernel),
        ("imi", _) => ind::imi_state_admits(p(0), kernel),
        ("ultosc", _) => ind::ultosc_state_admits([p(0), p(1), p(2)], kernel),
        ("cmf", _) => ind::cmf_state_admits(p(0), kernel),
        ("dpo", _) => ind::dpo_state_admits(p(0), kernel),
        ("emv", _) => ind::emv_state_admits(p(0), kernel),
        ("kst", _) => ind::kst_state_admits(kernel),
        ("coppock", _) => ind::coppock_state_admits(p(0), kernel),
        ("relative_vigor", _) => ind::relative_vigor_state_admits(p(0), cmd.sub == Some("signal"), kernel),
        ("dkx", _) => ind::dkx_state_admits((cmd.sub == Some("ma")).then(|| p(0)), kernel),
        ("wvad", _) => ind::wvad_state_admits(p(0), kernel),
        ("vr", _) => ind::vr_state_admits(p(0), kernel),
        ("stoch", Some("k" | "d")) | ("stochf", Some("d")) => {
            let (stages, k) = super::window::stoch_stages(cmd.name, cmd.sub, cmd.args);
            ind::stoch_state_admits(&stages[..k], kernel)
        }
        ("apo" | "ppo" | "bias" | "dma" | "macdext", _) => super::window::composite_admits(cmd.name, cmd.sub, cmd.args, kernel),
        _ => false, // LCOV_EXCL_LINE every resumable command has a state decoder
    }
}

pub(super) fn capture(df: Frame<'_>, cmd: &BoundCommand, end: usize, kernel: Vec<f64>, recursive: bool) -> Option<Vec<f64>> {
    let ops = Operands::rows(df, cmd.series, 0, end);
    ops.probe();
    if recursive {
        let _ = super::initial_state::state_of(&ops, cmd);
    } else {
        for (slot, default) in cmd.spec.series.iter().enumerate() { ops.f64(slot, default).ok()?; }
    }
    if ops.failed() { return None; }
    capture_read(&ops, cmd, end, kernel, recursive)
}

/// The complete rows a line must have read for its kernel state to be framed: a
/// recursion's resume reach, a window line's reach or lookback. Before them a recursion
/// carries its rows alone (the unseeded form) and a window line nothing — so no kernel
/// state is built before them either ([`kept`]): a kernel's state is sized by its periods
/// (a ring of its window, a seed tail of its warm-up), and what a frame carries is
/// bounded by the rows it holds, whatever the periods.
pub(super) fn kept_from(cmd: &BoundCommand, recursive: bool) -> usize {
    if recursive { cmd.reach() } else { cmd.spec.window_resume_reach(cmd.args) }
}

/// Whether the rows `ops` reads are enough for `cmd`'s kernel state to be kept
/// ([`kept_from`]).
pub(super) fn kept(ops: &Operands, cmd: &BoundCommand) -> bool {
    let recursive = cmd.spec.history(cmd.args) == crate::spec::History::Recursive;
    ops.len() >= kept_from(cmd, recursive)
}

/// Frame the states published by a kernel using its already-resolved input reads.
pub(super) fn capture_read(ops: &Operands, cmd: &BoundCommand, end: usize, kernel: impl AsRef<[f64]>, recursive: bool) -> Option<Vec<f64>> {
    FrameEncoder::new(ops, cmd, recursive, None).with_kernel(kernel.as_ref()).capture(end, kernel.as_ref())
}

type FrameLayout<'k> = (usize, usize, usize, [f64; 6], &'k [f64]);

/// A producing pass's input layout and complete-row proof. Foreign columns keep
/// their unknown NaN metadata; this proof lives only as long as the current pass.
pub(super) struct FrameEncoder<'a> {
    reads: [&'a [f64]; 8],
    slots: usize,
    header: [f64; 6],
    size: usize,
    kernel_len: usize,
    reach: usize,
    warm_limit: usize,
    rows: Option<Cow<'a, volas_compute::missing::CompleteRows>>,
}

impl<'a> FrameEncoder<'a> {
    pub fn new(ops: &'a Operands, cmd: &BoundCommand, recursive: bool, rows: Option<&'a volas_compute::missing::CompleteRows>) -> Self {
        let mut reads = [&[][..]; 8];
        let mut mask = 0;
        let mut slots = 0;
        for (slot, read) in ops.reads() { reads[slots] = read.view(); slots += 1; mask |= 1 << slot; }
        let rows = recursive.then(|| rows.map_or_else(|| {
            let inputs: Vec<_> = ops.reads().map(|(_, r)| volas_compute::missing::Input::known(r.view(), r.has_nonfinite())).collect();
            Cow::Owned(volas_compute::missing::CompleteRows::of(&inputs))
        }, Cow::Borrowed));
        let reach = kept_from(cmd, recursive);
        Self { reads, slots, header: [0.0, reach as f64, mask as f64, reach as f64, reach.saturating_add(1) as f64, ops.origin() as f64],
            size: reach.saturating_mul(2).saturating_add(1).saturating_mul(slots).saturating_add(6), kernel_len: 0, reach,
            warm_limit: crate::lookback::warm_span(cmd.spec.lookback_of(cmd.args)), rows }
    }

    /// All seeded publications use the producing kernel's fixed wire width.
    pub fn with_kernel(mut self, kernel: &[f64]) -> Self {
        self.kernel_len = kernel.len();
        self.header[0] = kernel.len() as f64;
        self.size = self.size.saturating_add(kernel.len());
        self
    }

    pub fn count_at(&self, end: usize) -> usize {
        self.rows.as_deref().map_or(end, |rows| rows.before(end))
    }

    /// Only a recursive prefix before its first seed may omit kernel words. A
    /// missing publication after warm-up must decline the batch path, never turn
    /// into an invented partial seed. The bound lookback owns this seed boundary.
    pub fn unseeded_kernel(&self, end: usize) -> Option<&'static [f64]> {
        (self.rows.is_some() && self.count_at(end) < self.warm_limit / 2).then_some(&[])
    }

    fn layout<'k>(&self, end: usize, kernel: &'k [f64]) -> Option<FrameLayout<'k>> {
        let recursive = self.rows.is_some();
        let available = self.count_at(end);
        let kernel = if recursive && available < self.reach { &[][..] } else { kernel };
        if !(recursive && kernel.is_empty()) {
            if available < self.reach { return None; }
            let mut header = self.header;
            let size = if kernel.len() == self.kernel_len {
                self.size
            } else {
                header[0] = kernel.len() as f64;
                self.size - self.kernel_len + kernel.len()
            };
            Some((self.reach, self.reach, size, header, kernel))
        } else {
            let reach = (available + 1).min(self.warm_limit);
            let count = available.min(reach);
            if count == reach { return None; }
            let stride = reach + 1;
            let header = [0.0, reach as f64, self.header[2], count as f64, stride as f64, self.header[5]];
            Some((reach, count, 6 + (reach + stride) * self.slots, header, kernel))
        }
    }

    pub fn encoded_size(&self, end: usize, kernel: &[f64]) -> Option<usize> {
        self.layout(end, kernel).map(|(_, _, size, _, _)| size)
    }

    pub fn try_capture(&self, end: usize, kernel: &[f64]) -> volas_core::Result<Option<Vec<f64>>> {
        let mut words = Vec::new();
        Ok(self.write(end, kernel, &mut words)?.then_some(words))
    }

    pub fn capture(&self, end: usize, kernel: &[f64]) -> Option<Vec<f64>> {
        self.try_capture(end, kernel).ok().flatten()
    }

    fn write(&self, end: usize, kernel: &[f64], words: &mut Vec<f64>) -> volas_core::Result<bool> {
        let Some((reach, count, size, header, kernel)) = self.layout(end, kernel) else { return Ok(false); };
        let available = self.count_at(end);
        let rows = match self.rows.as_deref() {
            Some(volas_compute::missing::CompleteRows::Kept(rows)) => Some(&rows[available - count..available]),
            _ => None,
        };
        let start = words.len();
        let total = start.saturating_add(size);
        volas_core::admit_storage::<f64>(total, "checkpoint snapshots")?;
        volas_core::reserve_row_storage(total, "checkpoint snapshots", |_| words.try_reserve(size))?;
        words.extend_from_slice(&header);
        words.extend_from_slice(kernel);
        for read in &self.reads[..self.slots] {
            if count < reach { words.extend(std::iter::repeat_n(f64::NAN, reach - count)); }
            if let Some(rows) = rows { words.extend(rows.iter().map(|&row| read[row])); }
            else { words.extend_from_slice(&read[end - count..end]); }
        }
        // The fixed layout already includes every slot's zeroed scratch span.
        words.resize(start + size, 0.0);
        Ok(true)
    }

}

/// Gather only the carried complete tail and complete *new* rows. Never look behind
/// the operand window, even after an arbitrarily long run of missing rows.
fn gathered<'a>(df: Frame<'a>, cmd: &'a BoundCommand, ops: &Operands, prev: &Node, from: usize) -> Option<(Operands<'a>, Vec<usize>)> {
    let recursive = cmd.spec.history(cmd.args) == crate::spec::History::Recursive;
    let rows: Vec<usize> = (from..ops.len()).filter(|&i| !recursive || ops.reads().all(|(_, r)| !volas_compute::missing::is_missing(r.view()[i]))).collect();
    let mut views = (0..8).map(|_| None).collect::<Vec<_>>();
    for (slot, r) in ops.reads() {
        let mut values = prev.tail(slot)?.to_vec();
        values.extend(rows.iter().map(|&i| r.view()[i]));
        views[slot] = Some(Read::prepared(Cow::Owned(values), None));
    }
    // the carried tail's first row: a state counting more rows than its series has
    // before `from` names none, and is declined
    let origin = if prev.kernel.is_empty() { prev.origin } else { (df.origin() + ops.start() + from).checked_sub(prev.count)? };
    Some((Operands::over(df, cmd.series, ops.start(), views).with_origin(origin), rows))
}

fn resize_nan(out: &mut Vec<f64>, at: usize, added: usize) -> Option<()> {
    let total = at.checked_add(added)?;
    volas_core::admit_storage::<f64>(total, "directive output values").ok()?;
    volas_core::reserve_row_storage(added, "directive output values", |n| out.try_reserve(n)).ok()?;
    out.resize(total, f64::NAN);
    Some(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resume(
    df: Frame<'_>, cmd: &BoundCommand, start: usize, words: &[f64], from: usize, end: usize,
    out: &mut Vec<f64>, raw_tail: bool, run: impl Fn(&Operands, &[f64], usize, &mut Vec<f64>) -> Option<Vec<f64>>,
) -> Option<Vec<f64>> {
    let prev = Node::read(words)?;
    let recursive = cmd.spec.history(cmd.args) == crate::spec::History::Recursive;
    if !prev.header_of(cmd, recursive) || (recursive && !prev.kernel.is_empty() && !kernel_admits(cmd, prev.kernel)) {
        return None;
    }
    let added = end - from;
    let at = out.len();
    volas_core::admit_storage::<f64>(at.checked_add(added)?, "directive output values").ok()?;
    let ops = Operands::rows(df, cmd.series, start, end);
    let local = from - start;
    // The state describes the carried tail, not an arbitrary raw frame window.
    // Resolve its recorded inputs before choosing the rows to slide: a speculative
    // run across a missing row can evict a value the kernel never accumulated.
    prev.record(&ops, cmd)?;
    let mut next = words.to_vec();
    if recursive && prev.kernel.is_empty() {
        let (gather, rows) = gathered(df, cmd, &ops, &prev, local)?;
        if rows.is_empty() {
            if !prev.complete_tail() { return None; }
            resize_nan(out, at, added)?;
            return Some(next);
        }
        let values = crate::complete::into_f64(crate::exec::execute_inputs(&gather, cmd).ok()?).ok()?;
        let kernel = super::initial_state::state_of(&gather, cmd).unwrap_or_default();
        let next = capture_read(&gather, cmd, gather.len(), kernel, true)?;
        resize_nan(out, at, added)?;
        for (row, value) in rows.into_iter().zip(values.iter().skip(prev.count)) { out[at + row - local] = *value; }
        return Some(next);
    }
    let kernel = if raw_tail && prev.in_place(&ops, local, ops.len(), recursive) {
        run(&ops, prev.kernel, local, out)?
    } else {
        let (gather, rows) = gathered(df, cmd, &ops, &prev, local)?;
        let mut values = Vec::new();
        let kernel = if rows.is_empty() {
            // An empty tail still goes through the command's kernel admission.
            // Keep the original cursor since no complete row was consumed.
            validate_idle_batch(df, cmd, &prev, gather.origin())?;
            resize_nan(out, at, added)?;
            return Some(next);
        } else {
            run(&gather, prev.kernel, prev.count, &mut values)?
        };
        resize_nan(out, at, added)?;
        for (row, value) in rows.into_iter().zip(values) { out[at + row - local] = value; }
        kernel
    };
    prev.advance(&ops, local, ops.len(), recursive, &mut next)?;
    if kernel.len() == prev.kernel.len() {
        prev.kernel_mut(&mut next).copy_from_slice(&kernel);
    } else {
        next[0] = kernel.len() as f64;
        next.splice(6..6 + prev.kernel.len(), kernel);
    }
    Some(next)
}

pub(super) fn try_push_chain(
    chain: &mut Vec<f64>,
    state: &[f64],
    ring_len: usize,
    ring: impl Iterator<Item = f64>,
) -> volas_core::Result<()> {
    let extra = 1usize.saturating_add(state.len()).saturating_add(ring_len);
    let total = chain.len().saturating_add(extra);
    volas_core::admit_storage::<f64>(total, "checkpoint snapshots")?;
    volas_core::reserve_row_storage(total, "checkpoint snapshots", |_| chain.try_reserve(extra))?;
    chain.push(state.len() as f64);
    chain.extend_from_slice(state);
    chain.extend(ring);
    Ok(())
}

pub(super) fn map_kernel(mut words: Vec<f64>, map: impl FnOnce(&[f64]) -> Option<Vec<f64>>) -> Option<Vec<f64>> {
    let node = Node::read(&words)?;
    let end = 6 + node.kernel.len();
    let kernel = map(node.kernel)?;
    words[0] = kernel.len() as f64;
    words.splice(6..end, kernel);
    Some(words)
}

/// The span of output rows a chain's rings retain: its first word, a count.
pub(super) fn chain_span(chain: &[f64]) -> Option<usize> {
    decode_state_count(*chain.first()?)
}

pub(super) fn chain_node<'a>(chain: &'a [f64], at: &mut usize, span: usize) -> Option<(&'a [f64], &'a [f64])> {
    let len = decode_state_count(*chain.get(*at)?)?;
    // the lengths are the chain's own words: checked, never trusted
    let state_end = at.checked_add(1)?.checked_add(len)?;
    let ring_end = state_end.checked_add(span)?;
    let state = chain.get(*at + 1..state_end)?;
    let ring = chain.get(state_end..ring_end)?;
    *at = ring_end;
    Some((state, ring))
}

/// Step a node directly through the plan's scalar operand reader. Scratch lives after
/// the tails in the serialized buffer and is zeroed before publishing the new state.
pub(super) fn planned_step(
    df: &DataFrame, cmd: &BoundCommand, words: &[f64], row: usize, next: &mut [f64],
    mut read: impl FnMut(usize, &str, usize) -> Option<f64>,
) -> Option<f64> {
    let prev = Node::read(words)?;
    let recursive = cmd.spec.history(cmd.args) == crate::spec::History::Recursive;
    if next.len() != words.len() || !prev.header_of(cmd, recursive)
        || (recursive && !prev.kernel.is_empty() && !kernel_admits(cmd, prev.kernel))
    {
        return None;
    }
    let count = prev.count;
    let origin = df.origin().checked_add(row)?.checked_sub(count)?;
    let scratch_at = 6 + prev.kernel.len() + prev.reach * prev.mask.count_ones() as usize;
    let (stored, scratch) = next.split_at_mut(scratch_at);
    stored.copy_from_slice(&words[..scratch_at]);
    let mut missing = false;
    let mut k = 0;
    for slot in 0..8 {
        if prev.mask & (1 << slot) == 0 { continue; }
        let buf = &mut scratch[k * prev.stride..(k + 1) * prev.stride];
        let default = cmd.spec.series.get(slot)?;
        buf[..count].copy_from_slice(prev.tail(slot)?);
        buf[count] = read(slot, default, row)?;
        missing |= volas_compute::missing::is_missing(buf[count]);
        k += 1;
    }
    if recursive && missing {
        return missing_step(cmd, &prev, stored, scratch);
    }
    if recursive && prev.kernel.is_empty() { scratch.fill(0.0); return None; }
    let views = prev.step_views(scratch);
    let kernel = &mut stored[6..6 + prev.kernel.len()];
    let value = if recursive {
        super::scalar::step_of(&views, cmd.name, cmd.sub, cmd.args, prev.kernel, count, kernel)
    } else {
        let ops = Operands::borrowed(df, cmd.series, 0, views).with_origin(origin);
        super::window::step(&ops, cmd.name, cmd.sub, cmd.args, prev.kernel, count, kernel)
    }?;
    if prev.reach > 0 {
        for (slot, view) in views.iter().enumerate() {
            if let Some(view) = view {
                let at = prev.offset(slot)?;
                stored.copy_within(at + 1..at + prev.reach, at);
                stored[at + prev.reach - 1] = view[count];
            }
        }
        stored[3] = (stored[3] + 1.0).min(prev.reach as f64);
    }
    scratch.fill(0.0);
    Some(value)
}

// Use the same decoder as a normal continuation without advancing the recurrence.
#[cold]
#[inline(never)]
fn validate_idle_batch(df: Frame<'_>, cmd: &BoundCommand, prev: &Node<'_>, origin: usize) -> Option<()> {
    if !prev.complete_tail() { return None; }
    if cmd.name == "mavp" {
        return kernel_admits(cmd, prev.kernel).then_some(());
    }
    let views = std::array::from_fn(|slot| prev.tail(slot));
    let ops = Operands::borrowed(df, cmd.series, 0, views).with_origin(origin);
    super::resume::resume_rows(&ops, cmd, prev.kernel, prev.count, &mut Vec::new(), origin, super::prefix::Use::Values)?;
    Some(())
}

impl Node<'_> {
    #[inline]
    fn step_views<'b>(&self, scratch: &'b [f64]) -> [Option<&'b [f64]>; 8] {
        let mut views = [None; 8];
        let mut k = 0;
        for (slot, view) in views.iter_mut().enumerate() {
            if self.mask & (1 << slot) != 0 {
                *view = Some(&scratch[k * self.stride..k * self.stride + self.count + 1]);
                k += 1;
            }
        }
        views
    }
}

#[cold]
#[inline(never)]
fn missing_step(cmd: &BoundCommand, prev: &Node<'_>, stored: &mut [f64], scratch: &mut [f64]) -> Option<f64> {
    if !prev.complete_tail() { return None; }
    if !prev.kernel.is_empty() {
        // The scalar decoder is allocation-free. Repeat the last complete input
        // in scratch, then discard the trial update: a missing row advances nothing.
        for slot in scratch.chunks_exact_mut(prev.stride) {
            slot[prev.count] = slot[..prev.count].last().copied().unwrap_or(0.0);
        }
        let views = prev.step_views(scratch);
        let kernel = prev.kernel_mut(stored);
        super::scalar::step_of(&views, cmd.name, cmd.sub, cmd.args, prev.kernel, prev.count, kernel)?;
        kernel.copy_from_slice(prev.kernel);
    }
    scratch.fill(0.0);
    Some(f64::NAN)
}

/// Locate a node and its ring without exposing framing to the plan executor.
pub(super) fn chain_part_mut(words: &mut [f64], state_len: usize, span: usize) -> Option<(&mut [f64], &mut [f64])> {
    let (state, ring) = words.get_mut(1..1 + state_len + span)?.split_at_mut(state_len);
    Some((state, ring))
}

#[cfg(test)]
mod framing_tests {
    use super::*;

    #[test]
    fn an_unseeded_atr_tail_is_admitted_and_resumes_across_its_first_seed() {
        let series = |value| volas_core::Column::f64(vec![value, f64::NAN, value, value, value, value]);
        let df = DataFrame::new(
            vec!["high".into(), "low".into(), "close".into()],
            vec![series(3.0), series(1.0), series(2.0)],
            None,
        ).unwrap();
        let ast = crate::parse("atr:3").unwrap();
        let from = 2;
        let (_, state, _) = crate::exec::execute_with_states(&df.slice_data(0, from).unwrap(), &ast).unwrap();
        let state = state.expect("the warm prefix carries a tail");
        let node = Node::read(&state).unwrap();
        assert!(node.kernel.is_empty());
        assert_eq!(node.count, 1);
        assert!(admits(&ast, &state));

        let (resumed, seeded) = crate::exec::execute_resume(&df, &ast, &state, from, df.height(), 0).unwrap();
        let full = crate::exec::execute(&df, &ast).unwrap();
        let resumed = resumed.as_f64().unwrap();
        let bits = |values: &[f64]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(resumed), bits(&full.as_f64().unwrap()[from..]));
        assert!(resumed[..2].iter().all(|x| x.is_nan()));
        assert_eq!(bits(&resumed[2..]), [2.0_f64.to_bits(); 2]);
        assert!(!Node::read(&seeded).unwrap().kernel.is_empty());
        assert!(admits(&ast, &seeded));
    }

    /// A header that keeps the total length but moves words from the scratch into the
    /// kernel — a scratch shorter than a tail row and its new row — is not a node: a
    /// step would slice the scratch by the tail it does not hold.
    #[test]
    fn a_header_whose_scratch_is_not_one_row_past_its_tail_is_refused() {
        let df = DataFrame::new(vec!["close".into()], vec![volas_core::Column::f64((0..40).map(f64::from).collect())], None).unwrap();
        let node = crate::parse("ema:5").unwrap();
        let (_, Some(state), _) = crate::exec::execute_with_states(&df.slice_data(0, 39).unwrap(), &node).unwrap() else { panic!("a carried state") };
        assert!(admits(&node, &state));
        let read = Node::read(&state).unwrap();
        let (reach, slots) = (read.reach, read.mask.count_ones() as usize);
        let mut moved = state.clone();
        moved[4] = 0.0; // no scratch: its words counted into the kernel instead
        moved[0] += ((reach + 1) * slots) as f64;
        assert!(Node::read(&moved).is_none() && !admits(&node, &moved));
        assert_eq!(crate::exec::execute_resume_step(&df, &node, &moved, (39, 0), &mut moved.clone(), &mut crate::exec::ResumeScratch::default()), None);
        // a chain: its span at most the plan's, each node a state of its own, nothing after
        let chain = crate::parse("ema:3 - ema:5").unwrap();
        assert!(matches!(chain.continuation(), crate::types::Continuation::Chain(_)));
        let (_, Some(words), _) = crate::exec::execute_with_states(&df, &chain).unwrap() else { panic!("a carried chain") };
        assert!(admits(&chain, &words));
        for bad in [[&[1e300][..], &words[1..]].concat(), [&words[..], &[0.0][..]].concat(), state.clone()] {
            assert!(!admits(&chain, &bad));
        }
        // a line without a continuation carries no state
        let stateless = crate::parse("close + 1").unwrap();
        assert!(matches!(stateless.continuation(), crate::types::Continuation::None) && !admits(&stateless, &state));
        // every header word is a count: no fraction, sign, NaN or 2^53 and past
        for (at, word) in [(5, f64::NAN), (5, -1.0), (5, 0.5), (5, 1e300), (2, f64::NAN)] {
            let mut bad = state.clone();
            bad[at] = word;
            assert!(Node::read(&bad).is_none(), "{at}: {word}");
        }
    }

    /// A state counting more complete rows than its history has before the resumed row
    /// (a pickle's, over a frame whose series starts at position 0) names a seed before
    /// the series: declined, never a position wrapped below zero.
    #[test]
    fn a_tail_counting_rows_before_the_series_is_declined() {
        let rows = |n: usize| {
            let line = |k: f64| volas_core::Column::f64((0..n).map(|i| 100.0 + k + (i % 7) as f64).collect());
            DataFrame::new(vec!["high".into(), "low".into(), "close".into()], vec![line(9.0), line(-9.0), line(0.0)], None).unwrap()
        };
        // a recursion reading the row before each of its own: its tail carries complete rows
        let node = crate::parse("atr:5").unwrap();
        let (_, Some(state), _) = crate::exec::execute_with_states(&rows(40), &node).unwrap() else { panic!("a carried state") };
        let count = Node::read(&state).unwrap().count;
        assert!(count > 0 && admits(&node, &state));
        // resumed from the series' first row: no row before it carries anything
        let short = rows(3);
        assert!(crate::exec::execute_resume(&short, &node, &state, 0, 3, 0).is_none());
    }

    /// A chain's first word is the span of output rows it retains, a count: a word that is
    /// not one (a fraction, a sign, a NaN) is no chain of the directive, declined by both
    /// continuations — never read as the count it truncates to.
    #[test]
    fn a_chain_span_word_that_is_no_count_is_declined() {
        let df = DataFrame::new(vec!["close".into()], vec![volas_core::Column::f64((0..40).map(|i| 100.0 + (i as f64 * 0.3).sin()).collect())], None).unwrap();
        let chain = crate::parse("ema:3 - ema:5").unwrap();
        let (_, Some(words), _) = crate::exec::execute_with_states(&df.slice_data(0, 39).unwrap(), &chain).unwrap() else { panic!("a carried chain") };
        let span = decode_state_count(words[0]).unwrap();
        assert!(span > 0 && admits(&chain, &words));
        assert!(crate::exec::execute_resume_step(&df, &chain, &words, (39, 0), &mut words.clone(), &mut crate::exec::ResumeScratch::default()).is_some());
        assert!(crate::exec::execute_resume(&df, &chain, &words, 39, 40, 0).is_some());
        for word in [span as f64 + 0.5, span as f64 - 0.5, -(span as f64), f64::NAN] {
            let mut bad = words.clone();
            bad[0] = word;
            assert!(!admits(&chain, &bad), "{word}");
            assert_eq!(crate::exec::execute_resume_step(&df, &chain, &bad, (39, 0), &mut bad.clone(), &mut crate::exec::ResumeScratch::default()), None, "{word}");
            assert!(crate::exec::execute_resume(&df, &chain, &bad, 39, 40, 0).is_none(), "{word}");
        }
    }

    /// A node reads every input slot of its command, and a recursion's tail carries its
    /// complete rows — finite — after any warm-up padding: a state reading fewer slots, or
    /// carrying a row that is not complete, is no state of its line.
    #[test]
    fn a_node_reading_other_slots_or_carrying_an_incomplete_row_is_refused() {
        let line = |k: f64| volas_core::Column::f64((0..40).map(|i| 100.0 + k + (i % 7) as f64).collect());
        let df = DataFrame::new(vec!["high".into(), "low".into(), "close".into()], vec![line(9.0), line(-9.0), line(0.0)], None).unwrap();
        let node = crate::parse("atr:5").unwrap();
        let (_, Some(state), _) = crate::exec::execute_with_states(&df, &node).unwrap() else { panic!("a carried state") };
        let own = Node::read(&state).unwrap();
        assert!(own.mask == 0b111 && own.count == own.reach && admits(&node, &state));
        let tails = 6 + own.kernel.len();
        // the header and kernel alone, reading no slot
        let mut none = state[..tails].to_vec();
        none[2] = 0.0;
        assert!(Node::read(&none).is_some() && !admits(&node, &none));
        for word in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = state.clone();
            bad[tails] = word;
            assert!(!admits(&node, &bad), "{word}");
        }
        // a warm recursion's padding is its own
        let (_, Some(warm), _) = crate::exec::execute_with_states(&df.slice_data(0, 2).unwrap(), &node).unwrap() else { panic!("a warm tail") };
        let read = Node::read(&warm).unwrap();
        assert!(read.kernel.is_empty() && read.count < read.reach && admits(&node, &warm));
    }

    #[test]
    fn prepared_layout_preserves_opaque_kernel_words_and_raw_finite_tails() {
        let df = DataFrame::new(vec!["close".into()], vec![volas_core::Column::f64(vec![1.0, f64::NAN, 3.0])], None).unwrap();
        let ast = crate::parse("ma:2").unwrap();
        let crate::types::Continuation::Own(cmd) = ast.continuation() else { panic!("finite command owner") };
        let cmd = super::super::bound(cmd);
        let ops = Operands::new(&df, cmd.series);
        ops.f64(0, "close").unwrap();
        let encoder = FrameEncoder::new(&ops, &cmd, false, None).with_kernel(&[10.0, 11.0]);
        assert!(encoder.unseeded_kernel(1).is_none());
        assert!(encoder.capture(1, &[10.0, 11.0]).is_none());
        // Framing owns lengths and tails, not the kernel's opaque word contents.
        for kernel in [&[10.0, 11.0][..], &[12.0][..]] {
            let words = encoder.capture(3, kernel).unwrap();
            let node = Node::read(&words).unwrap();
            assert_eq!(node.kernel, kernel);
            let tail = node.tail(0).unwrap();
            assert!(volas_compute::missing::is_missing(tail[0]));
            assert_eq!(tail[1], 3.0);
            assert!(words[words.len() - node.stride..].iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn framed_points_and_resize_refuse_over_host_reservations() {
        let over_words = usize::try_from(volas_core::host_memory() / 8).unwrap() + 1;
        assert!(matches!(FramedPoints::try_with_capacity(1usize << 53, 1, 1), Err(volas_core::VolasError::Memory(_))));
        let mut pts = FramedPoints::try_with_capacity(1, 2, 1).unwrap();
        pts.push(1, &[1.0]).unwrap();
        assert!(matches!(pts.try_transform(over_words, |_, _, _| Ok(true)), Err(volas_core::VolasError::Memory(_))));
        let mut chain = vec![1.0];
        assert!(matches!(try_push_chain(&mut chain, &[1.0], over_words, std::iter::empty()), Err(volas_core::VolasError::Memory(_))));
        let mut out = vec![1.0];
        assert!(resize_nan(&mut out, 1, 1usize << 53).is_none());
        assert_eq!(out, vec![1.0]);
    }
}

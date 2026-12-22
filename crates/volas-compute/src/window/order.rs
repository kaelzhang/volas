//! A coordinate-compressed window multiset. A leaf preserves the total order
//! (including the sign of zero), and each internal node summarizes its two
//! children. Updating, selecting and reading a prefix visit one tree level
//! at a time. Empty leaves cannot win a selection or a mode.

use super::{abs_dev, win_start};
use crate::buf::drop_vec;
use crate::missing::is_nan;
use volas_core::budget::{capacity_overflow, try_alloc_exact_vec, MemoryReservation};
use volas_core::Result;
use volas_numeric::exact::{Csum, RecoveryBox};
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::{SpillBudget, SpillExhausted};

const SMALL_ORDER_WINDOW: usize = 64;

#[inline]
pub(super) fn uses_small_sorted(rows: usize, window: usize, mode: bool) -> bool {
    !mode && window <= SMALL_ORDER_WINDOW && rows > 0
}

fn tree_workspace_bytes(rows: usize, window: usize, mode: bool) -> Result<u128> {
    let (coordinates, nodes) = scratch_sizes(rows, window);
    let _ = usize::try_from(coordinates)
        .map_err(|_| capacity_overflow("window order workspace"))?;
    let _ = usize::try_from(nodes)
        .map_err(|_| capacity_overflow("window order workspace"))?;
    let values = coordinates.saturating_mul(std::mem::size_of::<f64>() as u128);
    let counts = nodes.saturating_mul(std::mem::size_of::<usize>() as u128);
    let modes = if mode { counts } else { 0 };
    Ok(values.saturating_add(counts).saturating_add(modes))
}

pub(super) fn order_workspace_bytes(rows: usize, window: usize, mode: bool) -> Result<u128> {
    if uses_small_sorted(rows, window, mode) {
        return Ok((rows.min(window) as u128).saturating_mul(std::mem::size_of::<f64>() as u128));
    }
    tree_workspace_bytes(rows, window, mode)
}

pub(super) fn dev_workspace_bytes(rows: usize, window: usize) -> Result<u128> {
    let present = (dev_present_capacity(rows, window) as u128)
        .saturating_mul(std::mem::size_of::<f64>() as u128);
    let order = if rows.min(window) > super::moments::DIRECT_ROWS {
        let base = tree_workspace_bytes(rows, window, false)?;
        let (_, nodes) = scratch_sizes(rows, window);
        let sums = nodes.saturating_mul(std::mem::size_of::<Total<'static>>() as u128);
        base.saturating_add(sums)
    } else {
        0
    };
    Ok(present.saturating_add(order))
}

pub(super) struct Order<'a> {
    values: Vec<f64>,
    values_len: usize,
    counts: Vec<usize>,
    modes: Vec<usize>,
    sums: Vec<Total<'a>>,
    leaves: usize,
    budget: &'a SpillBudget,
}

/// Two words hold the usual totals. The full expansion is needed only for
/// nodes combining widely separated exponents, so storage stays small.
#[derive(Default)]
struct Total<'a> {
    compact: Csum,
    extended: Option<RecoveryBox<'a, WideExpansion<'a>>>,
}

impl<'a> Total<'a> {
    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    fn repeated(value: f64, count: usize, budget: &'a SpillBudget) -> std::result::Result<Self, SpillExhausted> {
        let mut compact = Csum::default();
        compact.add_prod(value, count as f64);
        if compact.is_exact() && compact.value().is_finite() {
            return Ok(Self {
                compact,
                extended: None,
            });
        }
        let mut sum = WideExpansion::with_budget(budget);
        sum.try_add_float_product(Wide::of(value), Wide::of(count as f64))?;
        Self::extended(sum, budget)
    }

    fn join(left: &Self, right: &Self, budget: &'a SpillBudget) -> std::result::Result<Self, SpillExhausted> {
        let mut compact = left.compact;
        compact.add_sum(&right.compact);
        if left.extended.is_none()
            && right.extended.is_none()
            && compact.is_exact()
            && compact.value().is_finite()
        {
            return Ok(Self {
                compact,
                extended: None,
            });
        }
        let mut sum = WideExpansion::with_budget(budget);
        left.add_to(&mut sum, 1.0)?;
        right.add_to(&mut sum, 1.0)?;
        Self::extended(sum, budget)
    }

    fn extended(sum: WideExpansion<'a>, budget: &'a SpillBudget) -> std::result::Result<Self, SpillExhausted> {
        let storage = RecoveryBox::try_new(sum, budget)?;
        Ok(Self { compact: Csum::default(), extended: Some(storage) })
    }

    fn add_to(&self, sum: &mut WideExpansion<'_>, sign: f64) -> std::result::Result<(), SpillExhausted> {
        if let Some(extended) = &self.extended {
            sum.try_add_scaled(extended.as_ref(), sign)?;
        } else {
            let (hi, lo) = self.compact.words();
            let factor = Wide::of(sign);
            sum.try_add_float_product(Wide::of(hi), factor)?;
            sum.try_add_float_product(Wide::of(lo), factor)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OrderMode {
    Plain,
    Mode,
    Dev,
}

#[inline]
fn order_present(mode: OrderMode, value: f64) -> bool {
    if mode == OrderMode::Dev { value.is_finite() } else { !value.is_nan() }
}

impl<'a> Order<'a> {
    fn empty(budget: &'a SpillBudget) -> Self {
        Self {
            values: Vec::new(),
            values_len: 0,
            counts: Vec::new(),
            modes: Vec::new(),
            sums: Vec::new(),
            leaves: 0,
            budget,
        }
    }

    pub(super) fn drop_in(self, res: &mut MemoryReservation) {
        drop_vec(self.sums, res);
        drop_vec(self.modes, res);
        drop_vec(self.counts, res);
        drop_vec(self.values, res);
    }

    fn values_slice(&self) -> &[f64] {
        &self.values[..self.values_len]
    }

    fn counts_slice(&self) -> &[usize] {
        &self.counts
    }

    fn counts_mut(&mut self) -> &mut [usize] {
        &mut self.counts
    }

    fn modes_slice(&self) -> &[usize] {
        &self.modes
    }

    fn modes_mut(&mut self) -> &mut [usize] {
        &mut self.modes
    }

    fn sums_slice(&self) -> &[Total<'a>] {
        &self.sums
    }

    fn sums_mut(&mut self) -> &mut [Total<'a>] {
        &mut self.sums
    }

    fn load(&mut self, mode: OrderMode, data: &[f64]) {
        let values = self.values.as_mut_slice();
        let mut len = 0usize;
        for &x in data {
            if order_present(mode, x) {
                values[len] = if mode == OrderMode::Mode { x + 0.0 } else { x };
                len += 1;
            }
        }
        let present = &mut values[..len];
        present.sort_unstable_by(|a, b| a.total_cmp(b));
        let mut unique = 0usize;
        for i in 0..len {
            if unique == 0 || present[i].to_bits() != present[unique - 1].to_bits() {
                present[unique] = present[i];
                unique += 1;
            }
        }
        self.values_len = unique;
        self.leaves = unique.next_power_of_two();
        let size = 2 * self.leaves;
        self.counts_mut()[..size].fill(0);
        if mode == OrderMode::Mode {
            self.modes_mut()[..size].fill(0);
        }
        if mode == OrderMode::Dev {
            for slot in &mut self.sums_mut()[..size] {
                *slot = Total::default();
            }
        }
    }

    pub(super) fn try_new(
        rows: usize,
        window: usize,
        mode: bool,
        res: &mut MemoryReservation,
        budget: &'a SpillBudget,
    ) -> Result<Self> {
        let role = "window order workspace";
        let (coordinates, nodes) = scratch_sizes(rows, window);
        let coordinates = usize::try_from(coordinates).map_err(|_| capacity_overflow(role))?;
        let nodes = usize::try_from(nodes).map_err(|_| capacity_overflow(role))?;
        let mut values = try_alloc_exact_vec::<f64>(coordinates, res, role)?;
        values.resize(coordinates, 0.0);
        let mut counts = try_alloc_exact_vec::<usize>(nodes, res, role)?;
        counts.resize(nodes, 0);
        let modes = if mode {
            let mut m = try_alloc_exact_vec::<usize>(nodes, res, role)?;
            m.resize(nodes, 0);
            m
        } else {
            Vec::new()
        };
        Ok(Self {
            values,
            counts,
            modes,
            ..Self::empty(budget)
        })
    }

    #[inline(always)]
    fn update(&mut self, mode: OrderMode, x: f64, enter: bool) -> std::result::Result<(), SpillExhausted> {
        let key = if mode == OrderMode::Mode { x + 0.0 } else { x };
        let i = self
            .values_slice()
            .binary_search_by(|probe| probe.total_cmp(&key))
            .expect("only present input rows update the multiset");
        let mut node = self.leaves + i;
        let updated_count = {
            let count = &mut self.counts_mut()[node];
            if enter {
                *count += 1;
            } else {
                *count -= 1;
            }
            *count
        };
        if mode == OrderMode::Mode {
            self.modes_mut()[node] = node;
        }
        if mode == OrderMode::Dev {
            let budget = self.budget;
            self.sums_mut()[node] = Total::repeated(x, updated_count, budget)?;
        }
        while node > 1 {
            node /= 2;
            let left = 2 * node;
            let right = left + 1;
            let counts = self.counts_mut();
            counts[node] = counts[left] + counts[right];
            if mode == OrderMode::Mode {
                let a = self.modes_slice()[left];
                let b = self.modes_slice()[right];
                let winner = if self.counts_slice()[a] >= self.counts_slice()[b] {
                    a
                } else {
                    b
                };
                self.modes_mut()[node] = winner;
            }
            if mode == OrderMode::Dev {
                let budget = self.budget;
                let joined = Total::join(&self.sums_slice()[left], &self.sums_slice()[right], budget)?;
                self.sums_mut()[node] = joined;
            }
        }
        Ok(())
    }

    pub(super) fn len(&self) -> usize {
        self.counts_slice()[1]
    }

    pub(super) fn mode(&self) -> f64 {
        self.values_slice()[self.modes_slice()[1] - self.leaves]
    }

    pub(super) fn select(&self, mut index: usize) -> f64 {
        let counts = self.counts_slice();
        let mut node = 1;
        while node < self.leaves {
            node *= 2;
            let left = counts[node];
            if index >= left {
                index -= left;
                node += 1;
            }
        }
        self.values_slice()[node - self.leaves]
    }

    pub(super) fn median(&self) -> f64 {
        let counts = self.counts_slice();
        let n = self.len() - 1;
        let mut lower = n / 2;
        let gap = n % 2;
        let mut node = 1;
        while node < self.leaves {
            node *= 2;
            let left = counts[node];
            if lower >= left {
                lower -= left;
                node += 1;
            } else if lower + gap == left {
                return self.midpoint_between(node);
            }
        }
        // Odd windows and even windows with equal middle values reach one leaf.
        self.values_slice()[node - self.leaves]
    }

    /// Once adjacent ranks split, take the last occupied leaf on the left and
    /// the first occupied leaf on the right.
    #[inline(never)]
    fn midpoint_between(&self, left: usize) -> f64 {
        let counts = self.counts_slice();
        let values = self.values_slice();
        let (mut lo, mut hi) = (left, left + 1);
        while lo < self.leaves {
            lo = 2 * lo + usize::from(counts[2 * lo + 1] != 0);
            hi = 2 * hi + usize::from(counts[2 * hi] == 0);
        }
        volas_numeric::algebra::midpoint(values[lo - self.leaves], values[hi - self.leaves])
    }

    /// Prefix count and, when requested, sum over the values satisfying a
    /// monotone numeric comparison. Both signs of zero compare equally.
    fn prefix<E>(
        &self, include: impl Fn(f64) -> bool, mut visit: impl FnMut(usize) -> std::result::Result<(), E>,
    ) -> std::result::Result<usize, E> {
        let counts = self.counts_slice();
        let end = self.values_slice().partition_point(|&x| include(x));
        if end == self.leaves {
            visit(1)?;
            return Ok(self.len());
        }
        let mut node = self.leaves + end;
        let mut n = 0;
        while node > 1 {
            if node % 2 == 1 {
                n += counts[node - 1];
                visit(node - 1)?;
            }
            node /= 2;
        }
        Ok(n)
    }

    pub(super) fn ranks(&self, x: f64) -> (usize, usize) {
        (
            self.prefix(|v| v < x, |_| Ok::<_, std::convert::Infallible>(())).unwrap(),
            self.prefix(|v| v <= x, |_| Ok::<_, std::convert::Infallible>(())).unwrap(),
        )
    }

    fn dev(&self) -> std::result::Result<f64, SpillExhausted> {
        let n = self.len();
        let sums = self.sums_slice();
        let mut total = WideExpansion::with_budget(self.budget);
        sums[1].add_to(&mut total, 1.0)?;
        let floor = total.try_mean_floor(n)?;
        let mut prefix = WideExpansion::with_budget(self.budget);
        let below = self.prefix(
            |x| x <= floor,
            |node| sums[node].add_to(&mut prefix, 1.0),
        )?;
        total.try_mean_abs_deviation(n, &prefix, below)
    }
}

fn block_size(rows: usize, window: usize) -> usize {
    window.saturating_mul(2).min(rows).max(256)
}

fn scratch_sizes(rows: usize, window: usize) -> (u128, u128) {
    if rows == 0 {
        return (0, 0);
    }
    let coordinates = rows.min(block_size(rows, window).saturating_add(window - 1)) as u128;
    (coordinates, coordinates.next_power_of_two().saturating_mul(2))
}

fn dev_present_capacity(rows: usize, window: usize) -> usize {
    rows.min(window).min(super::moments::DIRECT_ROWS)
}

pub(super) struct DevStorage<'a> {
    present: Vec<f64>,
    order: Order<'a>,
}

impl<'a> DevStorage<'a> {
    pub(super) fn try_new(
        rows: usize,
        window: usize,
        res: &mut MemoryReservation,
        budget: &'a SpillBudget,
    ) -> Result<Self> {
        let role = "window order workspace";
        let capacity = dev_present_capacity(rows, window);
        let mut present = try_alloc_exact_vec::<f64>(capacity, res, role)?;
        present.resize(capacity, 0.0);
        if rows.min(window) <= super::moments::DIRECT_ROWS {
            return Ok(Self { present, order: Order::empty(budget) });
        }
        let mut order = Order::try_new(rows, window, false, res, budget)?;
        let (_, nodes) = scratch_sizes(rows, window);
        let nodes = usize::try_from(nodes).map_err(|_| capacity_overflow(role))?;
        let mut sums = try_alloc_exact_vec::<Total<'a>>(nodes, res, role)?;
        sums.resize_with(nodes, Total::default);
        order.sums = sums;
        Ok(Self { present, order })
    }

    pub(super) fn drop_in(self, res: &mut MemoryReservation) {
        self.order.drop_in(res);
        drop_vec(self.present, res);
    }
}

#[inline(always)]
pub(super) fn sorted_median(sorted: &[f64]) -> f64 {
    let len = sorted.len();
    let mid = len >> 1;
    if len & 1 == 1 {
        sorted[mid]
    } else {
        volas_numeric::algebra::midpoint(sorted[mid - 1], sorted[mid])
    }
}

#[inline(always)]
pub(super) fn sorted_ranks(sorted: &[f64], x: f64) -> (usize, usize) {
    let below = sorted.partition_point(|&v| v < x);
    let through = below + sorted[below..].partition_point(|&v| v <= x);
    (below, through)
}

#[inline(always)]
fn lower_bound(sorted: &[f64], x: f64) -> usize {
    if x != 0.0 {
        sorted.partition_point(|&a| a < x)
    } else {
        sorted.partition_point(|a| a.total_cmp(&x).is_lt())
    }
}

#[inline(always)]
fn small_sorted_replace(sorted: &mut [f64], old: f64, new: f64) {
    if old.to_bits() == new.to_bits() {
        return;
    }
    if old != 0.0 && new != 0.0 {
        let mut old_pos = 0usize;
        let mut new_pos = 0usize;
        for &a in sorted.iter() {
            old_pos += usize::from(a < old);
            new_pos += usize::from(a < new);
        }
        debug_assert!(old_pos < sorted.len() && sorted[old_pos].to_bits() == old.to_bits());
        if new > old {
            let dst = new_pos - 1;
            if dst > old_pos {
                sorted.copy_within(old_pos + 1..=dst, old_pos);
            }
            sorted[dst] = new;
        } else {
            let dst = new_pos;
            if dst < old_pos {
                sorted.copy_within(dst..old_pos, dst + 1);
            }
            sorted[dst] = new;
        }
    } else {
        small_sorted_replace_zero(sorted, old, new);
    }
}

#[cold]
#[inline(never)]
fn small_sorted_replace_zero(sorted: &mut [f64], old: f64, new: f64) {
    let old_pos = sorted.partition_point(|a| a.total_cmp(&old).is_lt());
    debug_assert!(old_pos < sorted.len() && sorted[old_pos].to_bits() == old.to_bits());
    if new.total_cmp(&old).is_gt() {
        let offset = sorted[old_pos + 1..].partition_point(|a| a.total_cmp(&new).is_lt());
        let dst = old_pos + offset;
        if offset > 0 {
            sorted.copy_within(old_pos + 1..=dst, old_pos);
        }
        sorted[dst] = new;
    } else {
        let dst = sorted[..old_pos].partition_point(|a| a.total_cmp(&new).is_lt());
        if dst < old_pos {
            sorted.copy_within(dst..old_pos, dst + 1);
        }
        sorted[dst] = new;
    }
}

/// Fused single-move L1-resident sorted buffer fast path for small fixed windows (`<= 64`).
/// Preserves exact `f64::total_cmp` ordering (including `-0.0 < +0.0`), skips `NaN`, and
/// allocates exactly `data.len().min(window) * size_of::<f64>()` bytes under `res`.
pub(super) fn small_sorted_slide_into(
    data: &[f64],
    window: usize,
    minimum: usize,
    mut read: impl FnMut(&[f64], usize) -> f64,
    out: &mut [f64],
    res: &mut MemoryReservation,
) -> Result<()> {
    let active = data.len().min(window);
    let mut sorted = try_alloc_exact_vec::<f64>(active, res, "window order workspace")?;
    let minimum = minimum.max(1);
    let warmup = data.len().min(window);
    for (i, (&x, slot)) in data[..warmup].iter().zip(&mut out[..warmup]).enumerate() {
        if !x.is_nan() {
            let pos = lower_bound(&sorted, x);
            sorted.insert(pos, x);
        }
        *slot = if sorted.len() < minimum {
            f64::NAN
        } else {
            read(&sorted, i)
        };
    }
    for ((i, (&old, &new)), slot) in (warmup..data.len())
        .zip(data[..data.len() - warmup].iter().zip(&data[warmup..]))
        .zip(&mut out[warmup..data.len()])
    {
        if !old.is_nan() && !new.is_nan() {
            small_sorted_replace(&mut sorted, old, new);
        } else {
            if !old.is_nan() {
                let old_pos = lower_bound(&sorted, old);
                debug_assert!(
                    old_pos < sorted.len() && sorted[old_pos].to_bits() == old.to_bits()
                );
                sorted.remove(old_pos);
            }
            if !new.is_nan() {
                let pos = lower_bound(&sorted, new);
                sorted.insert(pos, new);
            }
        }
        *slot = if sorted.len() < minimum {
            f64::NAN
        } else {
            read(&sorted, i)
        };
    }
    drop_vec(sorted, res);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
pub(super) fn slide_into(
    mode: OrderMode,
    data: &[f64],
    window: usize,
    minimum: usize,
    read: impl FnMut(&Order<'_>, usize) -> f64,
    out: &mut [f64],
    order: &mut Order<'_>,
) {
    let mut read = read;
    try_slide_into(mode, data, window, minimum, |order, i| Ok(read(order, i)), out, order)
        .expect("ordinary order storage can grow");
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
fn try_slide_into(
    mode: OrderMode,
    data: &[f64],
    window: usize,
    minimum: usize,
    mut read: impl FnMut(&Order<'_>, usize) -> std::result::Result<f64, SpillExhausted>,
    out: &mut [f64],
    order: &mut Order<'_>,
) -> std::result::Result<(), SpillExhausted> {
    let minimum = minimum.max(1);
    // Reuse the coordinate and tree buffers across blocks, including overlap.
    let block_size = block_size(data.len(), window);
    for start in (0..data.len()).step_by(block_size) {
        let end = start.saturating_add(block_size).min(data.len());
        let first = win_start(start, window);
        order.load(mode, &data[first..end]);
        for &x in &data[first..start] {
            if order_present(mode, x) {
                order.update(mode, x, true)?;
            }
        }
        for (i, &x) in data[..end].iter().enumerate().skip(start) {
            if i > start && i >= window && order_present(mode, data[i - window]) {
                order.update(mode, data[i - window], false)?;
            }
            if order_present(mode, x) {
                order.update(mode, x, true)?;
            }
            out[i] = if order.len() < minimum {
                f64::NAN
            } else {
                read(order, i)?
            };
        }
    }
    Ok(())
}

volas_numeric::fma_dispatch! {
pub(super) fn dev_into(
    data: &[f64],
    window: usize,
    minimum: usize,
    out: &mut [f64],
    storage: &mut DevStorage<'_>,
    res: &MemoryReservation,
) -> Result<()> {
    let DevStorage { present, order } = storage;
    let budget = order.budget;
    let mut direct_at = |i| -> std::result::Result<f64, SpillExhausted> {
        let rows = &data[win_start(i, window)..=i];
        let buf = present.as_mut_slice();
        let mut len = 0usize;
        for &x in rows {
            if !is_nan(x) {
                buf[len] = x;
                len += 1;
            }
        }
        let active = &buf[..len];
        if active.len() < minimum.max(1) || active.iter().any(|x| x.is_infinite()) {
            return Ok(f64::NAN);
        }
        abs_dev(active, budget)
    };
    if window.min(data.len()) <= super::moments::DIRECT_ROWS {
        for (i, slot) in out.iter_mut().take(data.len()).enumerate() {
            *slot = direct_at(i)
                .map_err(|_| res.spill_refusal_error("window expansion scratch"))?;
        }
        return Ok(());
    }
    try_slide_into(OrderMode::Dev, data, window, minimum, |order, i| {
        if i - win_start(i, window) < super::moments::DIRECT_ROWS {
            direct_at(i)
        } else {
            order.dev()
        }
    }, out, order)
    .map_err(|_| res.spill_refusal_error("window expansion scratch"))
}
}

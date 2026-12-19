//! A coordinate-compressed window multiset. A leaf preserves the total order
//! (including the sign of zero), and each internal node summarizes its two
//! children. Updating, selecting and reading a prefix visit one tree level
//! at a time. Empty leaves cannot win a selection or a mode.

use super::{abs_dev, win_start};
use volas_core::Result;
use volas_core::materialization::{AdmittedVec, AllocSink};
use volas_numeric::exact::{Csum, RecoveryBox};
use crate::missing::is_nan;
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::{SpillBudget, SpillExhausted};

pub(super) struct Order<'a> {
    values: Option<AdmittedVec<f64>>,
    values_len: usize,
    counts: Option<AdmittedVec<usize>>,
    modes: Option<AdmittedVec<usize>>,
    sums: Option<AdmittedVec<Total<'a>>>,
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
            values: None,
            values_len: 0,
            counts: None,
            modes: None,
            sums: None,
            leaves: 0,
            budget,
        }
    }

    fn values_slice(&self) -> &[f64] {
        self.values.as_ref().map_or(&[], |v| &v.as_slice()[..self.values_len])
    }

    fn counts_slice(&self) -> &[usize] {
        self.counts.as_ref().map_or(&[], AdmittedVec::as_slice)
    }

    fn counts_mut(&mut self) -> &mut [usize] {
        self.counts.as_mut().map_or(&mut [], AdmittedVec::as_mut_slice)
    }

    fn modes_slice(&self) -> &[usize] {
        self.modes.as_ref().map_or(&[], AdmittedVec::as_slice)
    }

    fn modes_mut(&mut self) -> &mut [usize] {
        self.modes.as_mut().map_or(&mut [], AdmittedVec::as_mut_slice)
    }

    fn sums_slice(&self) -> &[Total<'a>] {
        self.sums.as_ref().map_or(&[], AdmittedVec::as_slice)
    }

    fn sums_mut(&mut self) -> &mut [Total<'a>] {
        self.sums.as_mut().map_or(&mut [], AdmittedVec::as_mut_slice)
    }

    fn load(&mut self, mode: OrderMode, data: &[f64]) {
        let values = self.values.as_mut().expect("order values storage").as_mut_slice();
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

    pub(super) fn admitted(
        rows: usize, window: usize, mode: bool, sink: &mut AllocSink<'_, '_>, budget: &'a SpillBudget,
    ) -> Result<Self> {
        let (coordinates, nodes) = scratch_sizes(rows, window);
        let coordinates = usize::try_from(coordinates)
            .map_err(|_| volas_core::materialization::capacity_overflow("window order workspace"))?;
        let nodes = usize::try_from(nodes)
            .map_err(|_| volas_core::materialization::capacity_overflow("window order workspace"))?;
        let mut values = sink.vec(coordinates)?;
        for _ in 0..coordinates {
            values.try_push(0.0, sink)?;
        }
        let mut counts = sink.vec(nodes)?;
        for _ in 0..nodes {
            counts.try_push(0, sink)?;
        }
        let modes = if mode {
            let mut m = sink.vec(nodes)?;
            for _ in 0..nodes {
                m.try_push(0, sink)?;
            }
            Some(m)
        } else {
            None
        };
        Ok(Self {
            values: Some(values),
            counts: Some(counts),
            modes,
            ..Self::empty(budget)
        })
    }

    pub(super) fn reclaim_in(self, sink: &mut AllocSink<'_, '_>) -> Result<()> {
        if let Some(values) = self.values {
            sink.reclaim_scratch(values)?;
        }
        if let Some(counts) = self.counts {
            sink.reclaim_scratch(counts)?;
        }
        if let Some(modes) = self.modes {
            sink.reclaim_scratch(modes)?;
        }
        if let Some(sums) = self.sums {
            sink.reclaim_scratch(sums)?;
        }
        Ok(())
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

pub(super) fn order_structural_bytes(rows: usize, window: usize, mode: bool) -> u128 {
    let (coordinates, nodes) = scratch_sizes(rows, window);
    coordinates
        .saturating_mul(size_of::<f64>() as u128)
        .saturating_add(nodes.saturating_mul(size_of::<usize>() as u128).saturating_mul(if mode { 2 } else { 1 }))
}

pub(super) fn dev_structural_bytes(rows: usize, window: usize) -> u128 {
    let mut bytes = (dev_present_capacity(rows, window) as u128).saturating_mul(size_of::<f64>() as u128);
    if rows.min(window) > super::moments::DIRECT_ROWS {
        let (_, nodes) = scratch_sizes(rows, window);
        bytes = bytes
            .saturating_add(order_structural_bytes(rows, window, false))
            .saturating_add(nodes.saturating_mul(size_of::<Total<'_>>() as u128));
    }
    bytes
}

pub(super) struct DevStorage<'a> {
    present: AdmittedVec<f64>,
    order: Order<'a>,
}

impl<'a> DevStorage<'a> {
    pub(super) fn admitted(
        rows: usize, window: usize, sink: &mut AllocSink<'_, '_>, budget: &'a SpillBudget,
    ) -> Result<Self> {
        let capacity = dev_present_capacity(rows, window);
        let mut present = sink.vec(capacity)?;
        for _ in 0..capacity {
            present.try_push(0.0, sink)?;
        }
        if rows.min(window) <= super::moments::DIRECT_ROWS {
            return Ok(Self { present, order: Order::empty(budget) });
        }
        let mut order = Order::admitted(rows, window, false, sink, budget)?;
        let (_, nodes) = scratch_sizes(rows, window);
        let nodes = usize::try_from(nodes)
            .map_err(|_| volas_core::materialization::capacity_overflow("window order workspace"))?;
        let mut sums = sink.vec(nodes)?;
        for _ in 0..nodes {
            sums.try_push(Total::default(), sink)?;
        }
        order.sums = Some(sums);
        Ok(Self { present, order })
    }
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
    mut order: Order<'_>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<()> {
    let mut read = read;
    try_slide_into(mode, data, window, minimum, |order, i| Ok(read(order, i)), out, &mut order)
        .expect("ordinary order storage can grow");
    order.reclaim_in(sink)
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
    storage: DevStorage<'_>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<()> {
    let DevStorage { mut present, mut order } = storage;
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
                .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?;
        }
        sink.reclaim_scratch(present)?;
        return order.reclaim_in(sink);
    }
    try_slide_into(OrderMode::Dev, data, window, minimum, |order, i| {
        if i - win_start(i, window) < super::moments::DIRECT_ROWS {
            direct_at(i)
        } else {
            order.dev()
        }
    }, out, &mut order)
    .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?;
    sink.reclaim_scratch(present)?;
    order.reclaim_in(sink)
}
}

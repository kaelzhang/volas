//! A coordinate-compressed window multiset. A leaf preserves the total order
//! (including the sign of zero), and each internal node summarizes its two
//! children. Updating, selecting and reading a prefix visit one tree level
//! at a time. Empty leaves cannot win a selection or a mode.

use super::{abs_dev, win_start};
use super::operation::spill_error;
use volas_core::{Result, VolasError};
use volas_core::materialization::AdmittedWorkspace;
use volas_numeric::exact::Csum;
use crate::missing::is_missing;
use volas_numeric::wide::{Wide, WideExpansion, WideSum};
use volas_numeric::{SpillBudget, SpillExhausted};

#[derive(Default)]
pub(super) struct Order<'a> {
    values: Vec<f64>,
    leaves: usize,
    counts: Vec<usize>,
    modes: Vec<usize>,
    sums: Vec<Total<'a>>,
    budget: Option<&'a SpillBudget>,
    admitted: bool,
}

/// Two words hold the usual totals. The full expansion is needed only for
/// nodes combining widely separated exponents, so storage stays small.
#[derive(Default)]
struct Total<'a> {
    compact: Csum,
    extended: Option<Box<[WideExpansion<'a>; 1]>>,
}

impl<'a> Total<'a> {
    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    fn repeated(value: f64, count: usize, admitted: bool, budget: Option<&'a SpillBudget>) -> Result<Self> {
        let mut compact = Csum::default();
        compact.add_prod(value, count as f64);
        if compact.is_exact() && compact.value().is_finite() {
            return Ok(Self {
                compact,
                extended: None,
            });
        }
        let mut sum = WideExpansion::with_budget(budget);
        sum.try_add_float_product(Wide::of(value), Wide::of(count as f64)).map_err(spill_error)?;
        Self::extended(sum, admitted)
    }

    fn join(left: &Self, right: &Self, admitted: bool, budget: Option<&'a SpillBudget>) -> Result<Self> {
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
        left.add_to(&mut sum, 1.0).map_err(spill_error)?;
        right.add_to(&mut sum, 1.0).map_err(spill_error)?;
        Self::extended(sum, admitted)
    }

    fn extended(sum: WideExpansion<'a>, admitted: bool) -> Result<Self> {
        let storage = if admitted {
            let mut storage = Vec::new();
            storage.try_reserve_exact(1)
                .map_err(|_| VolasError::Memory("cannot reserve a window deviation total".into()))?;
            storage.push(sum);
            storage.into_boxed_slice().try_into().expect("one deviation total")
        } else {
            Box::new([sum])
        };
        Ok(Self { compact: Csum::default(), extended: Some(storage) })
    }

    fn add_to(&self, sum: &mut WideExpansion<'_>, sign: f64) -> std::result::Result<(), SpillExhausted> {
        if let Some(extended) = &self.extended {
            sum.try_add_scaled(&extended[0], sign)?;
        } else {
            let (hi, lo) = self.compact.words();
            let factor = Wide::of(sign);
            sum.try_add_float_product(Wide::of(hi), factor)?;
            sum.try_add_float_product(Wide::of(lo), factor)?;
        }
        Ok(())
    }
}

impl Order<'_> {
    fn load<const MODE: bool, const DEV: bool>(&mut self, data: &[f64]) {
        self.values.clear();
        self.values.extend(data.iter().copied().filter(|&x| !is_missing(x))
            .map(|x| if MODE { x + 0.0 } else { x }));
        self.values.sort_unstable_by(|a, b| {
            #[cfg(test)]
            super::tests::count_statistic_work(1);
            a.total_cmp(b)
        });
        self.values.dedup_by(|a, b| a.to_bits() == b.to_bits());
        self.leaves = self.values.len().next_power_of_two();
        let size = 2 * self.leaves;
        self.counts.clear();
        self.counts.resize(size, 0);
        if MODE {
            self.modes.clear();
            self.modes.resize(size, 0);
        }
        if DEV {
            self.sums.clear();
            self.sums.resize_with(size, Total::default);
        }
    }

    pub(super) fn admitted(
        rows: usize, window: usize, mode: bool, workspace: &AdmittedWorkspace, live: u128,
    ) -> Result<Self> {
        let (coordinates, nodes) = scratch_sizes(rows, window);
        let values = workspace.alloc_vec(coordinates, live)?;
        let live = live + bytes::<f64>(coordinates);
        let counts = workspace.alloc_vec(nodes, live)?;
        let modes = if mode {
            workspace.alloc_vec(nodes, live + bytes::<usize>(nodes))?
        } else {
            Vec::new()
        };
        Ok(Self { values, counts, modes, admitted: true, ..Self::default() })
    }

    #[inline(always)]
    fn update<const MODE: bool, const DEV: bool>(&mut self, x: f64, enter: bool) -> Result<()> {
        let key = if MODE { x + 0.0 } else { x };
        let i = self
            .values
            .binary_search_by(|probe| {
                #[cfg(test)]
                super::tests::count_statistic_work(1);
                probe.total_cmp(&key)
            })
            .expect("only present input rows update the multiset");
        let mut node = self.leaves + i;
        let count = &mut self.counts[node];
        if enter {
            *count += 1;
        } else {
            *count -= 1;
        }
        if MODE {
            self.modes[node] = node;
        }
        if DEV {
            self.sums[node] = Total::repeated(x, *count, self.admitted, self.budget)?;
        }
        while node > 1 {
            #[cfg(test)]
            super::tests::count_statistic_work(1);
            node /= 2;
            let left = 2 * node;
            let right = left + 1;
            self.counts[node] = self.counts[left] + self.counts[right];
            if MODE {
                let a = self.modes[left];
                let b = self.modes[right];
                self.modes[node] = if self.counts[a] >= self.counts[b] {
                    a
                } else {
                    b
                };
            }
            if DEV {
                self.sums[node] = Total::join(&self.sums[left], &self.sums[right], self.admitted, self.budget)?;
            }
        }
        Ok(())
    }

    pub(super) fn len(&self) -> usize {
        self.counts[1]
    }

    pub(super) fn mode(&self) -> f64 {
        self.values[self.modes[1] - self.leaves]
    }

    pub(super) fn select(&self, mut index: usize) -> f64 {
        let mut node = 1;
        while node < self.leaves {
            #[cfg(test)]
            super::tests::count_statistic_work(1);
            node *= 2;
            let left = self.counts[node];
            if index >= left {
                index -= left;
                node += 1;
            }
        }
        self.values[node - self.leaves]
    }

    pub(super) fn median(&self) -> f64 {
        let n = self.len() - 1;
        let mut lower = n / 2;
        let gap = n % 2;
        let mut node = 1;
        while node < self.leaves {
            #[cfg(test)]
            super::tests::count_statistic_work(1);
            node *= 2;
            let left = self.counts[node];
            if lower >= left {
                lower -= left;
                node += 1;
            } else if lower + gap == left {
                return self.midpoint_between(node);
            }
        }
        // Odd windows and even windows with equal middle values reach one leaf.
        self.values[node - self.leaves]
    }

    /// Once adjacent ranks split, take the last occupied leaf on the left and
    /// the first occupied leaf on the right.
    #[inline(never)]
    fn midpoint_between(&self, left: usize) -> f64 {
        let (mut lo, mut hi) = (left, left + 1);
        while lo < self.leaves {
            #[cfg(test)]
            super::tests::count_statistic_work(2);
            lo = 2 * lo + usize::from(self.counts[2 * lo + 1] != 0);
            hi = 2 * hi + usize::from(self.counts[2 * hi] == 0);
        }
        volas_numeric::algebra::midpoint(self.values[lo - self.leaves], self.values[hi - self.leaves])
    }

    /// Prefix count and, when requested, sum over the values satisfying a
    /// monotone numeric comparison. Both signs of zero compare equally.
    fn prefix<E>(
        &self, include: impl Fn(f64) -> bool, mut visit: impl FnMut(usize) -> std::result::Result<(), E>,
    ) -> std::result::Result<usize, E> {
        let end = self.values.partition_point(|&x| {
            #[cfg(test)]
            super::tests::count_statistic_work(1);
            include(x)
        });
        if end == self.leaves {
            visit(1)?;
            return Ok(self.len());
        }
        let mut node = self.leaves + end;
        let mut n = 0;
        while node > 1 {
            #[cfg(test)]
            super::tests::count_statistic_work(1);
            if node % 2 == 1 {
                n += self.counts[node - 1];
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
        let mut total = WideExpansion::with_budget(self.budget);
        self.sums[1].add_to(&mut total, 1.0)?;
        let floor = total.try_mean_floor(n)?;
        let mut prefix = WideExpansion::with_budget(self.budget);
        let below = self.prefix(
            |x| x <= floor,
            |node| self.sums[node].add_to(&mut prefix, 1.0),
        )?;
        total.try_mean_abs_deviation(n, &prefix, below)
    }
}

fn block_size(rows: usize, window: usize) -> usize {
    window.saturating_mul(2).min(rows).max(256)
}

fn scratch_sizes(rows: usize, window: usize) -> (usize, usize) {
    if rows == 0 {
        return (0, 0);
    }
    let coordinates = rows.min(block_size(rows, window).saturating_add(window - 1));
    (coordinates, coordinates.next_power_of_two() * 2)
}

fn bytes<T>(len: usize) -> u128 {
    len as u128 * size_of::<T>() as u128
}

pub(super) fn scratch_bytes(rows: usize, window: usize, mode: bool) -> u128 {
    let (coordinates, nodes) = scratch_sizes(rows, window);
    bytes::<f64>(coordinates) + bytes::<usize>(nodes) * (1 + u128::from(mode))
}

fn dev_present_capacity(rows: usize, window: usize) -> usize {
    rows.min(window).min(super::moments::DIRECT_ROWS)
}

pub(super) fn dev_scratch_bytes(rows: usize, window: usize) -> u128 {
    let present = bytes::<f64>(dev_present_capacity(rows, window));
    if rows.min(window) <= super::moments::DIRECT_ROWS {
        return present;
    }
    let (_, nodes) = scratch_sizes(rows, window);
    // A node's previous total survives while its replacement is built.
    present + scratch_bytes(rows, window, false) + bytes::<Total<'_>>(nodes) + bytes::<WideSum>(nodes + 1)
}

pub(super) fn dev_partial_bytes(rows: usize, window: usize, capacity: usize) -> u128 {
    if rows.min(window) <= super::moments::DIRECT_ROWS {
        return 0;
    }
    let (_, nodes) = scratch_sizes(rows, window);
    let leaves = nodes / 2;
    let mut total = 0;
    // A leaf has at most two product words. At each level the node combines
    // its leaves' words, and the full layer can be live during an update.
    for level in 0..=leaves.ilog2() {
        let width = 1usize << level;
        let terms = 2 * width.min(window);
        if terms > WideSum::INLINE_WORDS {
            let words = terms.next_power_of_two().min(capacity);
            total += bytes::<Wide>(words) * (leaves / width + 1) as u128;
        }
    }
    total
}

#[derive(Default)]
pub(super) struct DevStorage<'a> {
    present: Vec<f64>,
    order: Order<'a>,
}

impl<'a> DevStorage<'a> {
    pub(super) fn admitted(
        rows: usize, window: usize, workspace: &AdmittedWorkspace, live: u128, budget: &'a SpillBudget,
    ) -> Result<Self> {
        let capacity = dev_present_capacity(rows, window);
        let present = workspace.alloc_vec(capacity, live)?;
        if rows.min(window) <= super::moments::DIRECT_ROWS {
            return Ok(Self { present, order: Order { budget: Some(budget), ..Order::default() } });
        }
        let live = live + bytes::<f64>(capacity);
        let mut order = Order::admitted(rows, window, false, workspace, live)?;
        order.budget = Some(budget);
        let (_, nodes) = scratch_sizes(rows, window);
        order.sums = workspace.alloc_vec(nodes, live + scratch_bytes(rows, window, false))?;
        Ok(Self { present, order })
    }
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
pub(super) fn slide<const MODE: bool, const DEV: bool>(
    data: &[f64],
    window: usize,
    minimum: usize,
    read: impl FnMut(&Order<'_>, usize) -> f64,
) -> Vec<f64> {
    slide_into::<MODE, DEV>(data, window, minimum, read, Vec::with_capacity(data.len()), Order::default())
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
pub(super) fn slide_into<const MODE: bool, const DEV: bool>(
    data: &[f64],
    window: usize,
    minimum: usize,
    read: impl FnMut(&Order<'_>, usize) -> f64,
    out: Vec<f64>,
    order: Order<'_>,
) -> Vec<f64> {
    let mut read = read;
    try_slide_into::<MODE, DEV>(data, window, minimum, |order, i| Ok(read(order, i)), out, order)
        .expect("ordinary order storage can grow")
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
fn try_slide_into<const MODE: bool, const DEV: bool>(
    data: &[f64],
    window: usize,
    minimum: usize,
    mut read: impl FnMut(&Order<'_>, usize) -> Result<f64>,
    mut out: Vec<f64>,
    mut order: Order<'_>,
) -> Result<Vec<f64>> {
    let minimum = minimum.max(1);
    // Reuse the coordinate and tree buffers across blocks, including overlap.
    let block_size = block_size(data.len(), window);
    for start in (0..data.len()).step_by(block_size) {
        let end = start.saturating_add(block_size).min(data.len());
        let first = win_start(start, window);
        order.load::<MODE, DEV>(&data[first..end]);
        for &x in &data[first..start] {
            if !is_missing(x) {
                order.update::<MODE, DEV>(x, true)?;
            }
        }
        for (i, &x) in data[..end].iter().enumerate().skip(start) {
            if i > start && i >= window && !is_missing(data[i - window]) {
                order.update::<MODE, DEV>(data[i - window], false)?;
            }
            if !is_missing(x) {
                order.update::<MODE, DEV>(x, true)?;
            }
            out.push(if order.len() < minimum {
                f64::NAN
            } else {
                read(&order, i)?
            });
        }
    }
    Ok(out)
}

pub(super) fn dev(data: &[f64], window: usize, minimum: usize) -> Vec<f64> {
    dev_into(data, window, minimum, Vec::with_capacity(data.len()), DevStorage::default())
        .expect("ordinary deviation storage can grow")
}

volas_numeric::fma_dispatch! {
pub(super) fn dev_into(data: &[f64], window: usize, minimum: usize, out: Vec<f64>, storage: DevStorage<'_>) -> Result<Vec<f64>> {
    let DevStorage { mut present, order } = storage;
    let budget = order.budget;
    let mut direct_at = |i| {
        let rows = &data[win_start(i, window)..=i];
        #[cfg(test)]
        super::tests::count_statistic_work(rows.len());
        present.clear();
        present.extend(rows.iter().copied().filter(|&x| !is_missing(x)));
        if present.len() < minimum.max(1) {
            return Ok(f64::NAN);
        }
        abs_dev(&present, budget).map_err(spill_error)
    };
    if window.min(data.len()) <= super::moments::DIRECT_ROWS {
        let mut out = out;
        for i in 0..data.len() {
            out.push(direct_at(i)?);
        }
        return Ok(out);
    }
    try_slide_into::<false, true>(data, window, minimum, |order, i| {
        if i - win_start(i, window) < super::moments::DIRECT_ROWS {
            direct_at(i)
        } else {
            order.dev().map_err(spill_error)
        }
    }, out, order)
}
}

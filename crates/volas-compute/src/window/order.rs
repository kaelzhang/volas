//! A coordinate-compressed window multiset. A leaf preserves the total order
//! (including the sign of zero), and each internal node summarizes its two
//! children. Updating, selecting and reading a prefix visit one tree level
//! at a time. Empty leaves cannot win a selection or a mode.

use super::{abs_dev, range, win_start};
use volas_numeric::exact::Csum;
use crate::missing::is_missing;
use volas_numeric::wide::{Wide, WideSum};

pub(super) struct Order {
    values: Vec<f64>,
    leaves: usize,
    counts: Vec<usize>,
    modes: Vec<usize>,
    sums: Vec<Total>,
}

/// Two words hold the usual totals. The full expansion is needed only for
/// nodes combining widely separated exponents, so storage stays small.
#[derive(Default)]
struct Total {
    compact: Csum,
    extended: Option<Box<WideSum>>,
}

impl Total {
    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    fn repeated(value: f64, count: usize) -> Self {
        let mut compact = Csum::default();
        compact.add_prod(value, count as f64);
        if compact.is_exact() && compact.value().is_finite() {
            return Self {
                compact,
                extended: None,
            };
        }
        let mut sum = Box::<WideSum>::default();
        sum.add_float_product(Wide::of(value), Wide::of(count as f64));
        Self {
            compact: Csum::default(),
            extended: Some(sum),
        }
    }

    fn join(left: &Self, right: &Self) -> Self {
        let mut compact = left.compact;
        compact.add_sum(&right.compact);
        if left.extended.is_none()
            && right.extended.is_none()
            && compact.is_exact()
            && compact.value().is_finite()
        {
            return Self {
                compact,
                extended: None,
            };
        }
        let mut sum = Box::<WideSum>::default();
        left.add_to(&mut sum, 1.0);
        right.add_to(&mut sum, 1.0);
        Self {
            compact: Csum::default(),
            extended: Some(sum),
        }
    }

    fn add_to(&self, sum: &mut WideSum, sign: f64) {
        if let Some(extended) = &self.extended {
            sum.add_scaled(extended, sign);
        } else {
            let (hi, lo) = self.compact.words();
            let factor = Wide::of(sign);
            sum.add_float_product(Wide::of(hi), factor);
            sum.add_float_product(Wide::of(lo), factor);
        }
    }
}

impl Order {
    fn new<const MODE: bool, const DEV: bool>(data: &[f64]) -> Self {
        let mut values: Vec<_> = data
            .iter()
            .copied()
            .filter(|&x| !is_missing(x))
            .map(|x| if MODE { x + 0.0 } else { x })
            .collect();
        values.sort_unstable_by(|a, b| {
            #[cfg(test)]
            super::tests::count_statistic_work(1);
            a.total_cmp(b)
        });
        values.dedup_by(|a, b| a.to_bits() == b.to_bits());
        let leaves = values.len().next_power_of_two();
        let size = 2 * leaves;
        Self {
            values,
            leaves,
            counts: vec![0; size],
            modes: if MODE { vec![0; size] } else { Vec::new() },
            sums: if DEV {
                (0..size).map(|_| Total::default()).collect()
            } else {
                Vec::new()
            },
        }
    }

    #[inline(always)]
    fn update<const MODE: bool, const DEV: bool>(&mut self, x: f64, enter: bool) {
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
            self.sums[node] = Total::repeated(x, *count);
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
                self.sums[node] = Total::join(&self.sums[left], &self.sums[right]);
            }
        }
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
    fn prefix(&self, include: impl Fn(f64) -> bool, mut visit: impl FnMut(usize)) -> usize {
        let end = self.values.partition_point(|&x| {
            #[cfg(test)]
            super::tests::count_statistic_work(1);
            include(x)
        });
        if end == self.leaves {
            visit(1);
            return self.len();
        }
        let mut node = self.leaves + end;
        let mut n = 0;
        while node > 1 {
            #[cfg(test)]
            super::tests::count_statistic_work(1);
            if node % 2 == 1 {
                n += self.counts[node - 1];
                visit(node - 1);
            }
            node /= 2;
        }
        n
    }

    pub(super) fn ranks(&self, x: f64) -> (usize, usize) {
        (
            self.prefix(|v| v < x, |_| {}),
            self.prefix(|v| v <= x, |_| {}),
        )
    }

    fn dev(&self) -> f64 {
        let n = self.len();
        let mut total = WideSum::default();
        self.sums[1].add_to(&mut total, 1.0);
        let floor = total.mean_floor(n);
        let mut prefix = WideSum::default();
        let below = self.prefix(
            |x| x <= floor,
            |node| self.sums[node].add_to(&mut prefix, 1.0),
        );
        total.mean_abs_deviation(n, &prefix, below)
    }
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
pub(super) fn slide<const MODE: bool, const DEV: bool>(
    data: &[f64],
    window: usize,
    minimum: usize,
    mut read: impl FnMut(&Order, usize) -> f64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(data.len());
    let minimum = minimum.max(1);
    // Compress a block and its overlap. Each rolling coordinate universe
    // is bounded by the period, even on a series with millions of rows.
    let block_size = window.saturating_mul(2).min(data.len()).max(256);
    for start in (0..data.len()).step_by(block_size) {
        let end = start.saturating_add(block_size).min(data.len());
        let first = win_start(start, window);
        let mut order = Order::new::<MODE, DEV>(&data[first..end]);
        for &x in &data[first..start] {
            if !is_missing(x) {
                order.update::<MODE, DEV>(x, true);
            }
        }
        for (i, &x) in data[..end].iter().enumerate().skip(start) {
            if i > start && i >= window && !is_missing(data[i - window]) {
                order.update::<MODE, DEV>(data[i - window], false);
            }
            if !is_missing(x) {
                order.update::<MODE, DEV>(x, true);
            }
            out.push(if order.len() < minimum {
                f64::NAN
            } else {
                read(&order, i)
            });
        }
    }
    out
}

volas_numeric::fma_dispatch! {
pub(super) fn dev(data: &[f64], window: usize, minimum: usize) -> Vec<f64> {
    let mut present = Vec::new();
    let mut direct_at = |i| {
        let rows = &data[win_start(i, window)..=i];
        #[cfg(test)]
        super::tests::count_statistic_work(rows.len());
        present.clear();
        present.extend(rows.iter().copied().filter(|&x| !is_missing(x)));
        if present.len() < minimum.max(1) {
            return f64::NAN;
        }
        let value = abs_dev(&present);
        if (f64::MIN_POSITIVE..=f64::MAX).contains(&value) {
            value
        } else {
            range::abs_dev_of(&present)
        }
    };
    if window.min(data.len()) <= super::moments::DIRECT_ROWS {
        return (0..data.len()).map(direct_at).collect();
    }
    slide::<false, true>(data, window, minimum, |order, i| {
        if i - win_start(i, window) < super::moments::DIRECT_ROWS {
            direct_at(i)
        } else {
            order.dev()
        }
    })
}
}

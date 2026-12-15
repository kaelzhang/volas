//! Window expiry and incremental updates to the mathematical summary.

use super::{Class, Clock, ExactMath, IndicatorCursor, Math, Numerator, Reduction, Sample, WindowKind, WindowSpec, previous_position};
use volas_numeric::exact::{Csum, ExactExpansion, anchors_at, square_terms};

impl WindowKind {
    pub(super) fn has_dispersion_moments(self) -> bool {
        matches!(self, Self::Boll(..) | Self::StandardDeviation { .. })
    }
    pub(super) fn has_univariate_reduction(self) -> bool {
        matches!(self, Self::Reduction(Reduction::Var { .. } | Reduction::Std { .. } | Reduction::Sem { .. }))
    }

    pub(super) fn has_pair_reduction(self) -> bool {
        matches!(self, Self::Correlation | Self::Reduction(Reduction::Corr | Reduction::Cov { .. }))
    }

}

impl WindowSpec {
    fn expire(self, math: Math, absolute: usize, clock: Clock, get: impl Fn(usize) -> Sample) -> usize {
        if clock == Clock::Observations { return usize::from(math.len == self.period); }
        let left = (absolute + 1).saturating_sub(self.period);
        if math.len == 0 || get(0).row >= left { return 0; }
        if get(math.len - 1).row < left { return math.len; }
        (1..math.len).take_while(|&i| get(i).row < left).count() + 1
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance(self, math: Math, cursor: IndicatorCursor, newest: Sample, clock: Clock, recursive_clock: Clock,
        get: impl Fn(usize) -> Sample, push: bool, budget: &volas_numeric::SpillBudget,
    ) -> Result<(Math, usize), volas_numeric::SpillExhausted> {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        #[allow(clippy::too_many_arguments)]
        fn advance(this: WindowSpec, math: Math, cursor: IndicatorCursor, newest: Sample, clock: Clock,
            recursive_clock: Clock, get: impl Fn(usize) -> Sample, push: bool, budget: &volas_numeric::SpillBudget,
        ) -> Result<(Math, usize), volas_numeric::SpillExhausted> {
            let mut math = math;
            if !push { return Ok((math, 0)); }
            // A skipped position prevents every window overlapping it from yielding a
            // value. Restart the consecutive suffix in constant time.
            let restart = matches!(this.kind, WindowKind::Average(_) | WindowKind::Extrema | WindowKind::ScalarExtrema) && clock == Clock::Positions
                && previous_position(math, &get).is_some_and(|last| last + 1 != newest.row);
            let expired = if restart { math.len } else { this.expire(math, newest.row, clock, &get) };
            let remaining = math.len - expired;
            let is_adjacent = clock == Clock::Observations || newest.row == cursor.next_row;
            if this.kind.has_extrema_pair() && math.flat == math.len && remaining != 0
                && math.gaps + math.nans + math.positive + math.negative == 0
                && this.same(get(math.len - 1), newest)
            {
                math.len = remaining + 1;
                math.seen += 1;
                math.flat = if is_adjacent { math.len } else { 1 };
                return Ok((math, expired));
            }
            let old = math;
            let last_equal = remaining > 0 && is_adjacent && this.same(get(math.len - 1), newest);
            if expired == math.len {
                let seen = math.seen;
                let cache_reductions = matches!(math.exact, ExactMath::Dispersion(_) | ExactMath::Pair(_));
                let exact = ExactMath::for_window(this, cache_reductions);
                math = Math { seen, exact, ..Math::default() };
            } else {
                if matches!(this.kind, WindowKind::Average(crate::raw::indicators::FiniteKind::Wma) | WindowKind::CenterOfGravity) && expired == 1 {
                    let out = get(0).values[0].filter(|value| value.is_finite()).unwrap_or(0.0);
                    let mut removed = math.sums[0];
                    removed.sub(out);
                    math.sums[7].sub_sum(&removed);
                    math.sums[7].sub(out);
                    if this.exact_width != 0 {
                        let total = math.numerators()[0];
                        math.numerators_mut()[1].sub(total);
                    }
                }
                if matches!(this.kind, WindowKind::Average(crate::raw::indicators::FiniteKind::Wma) | WindowKind::CenterOfGravity) && expired > 1 {
                    math.sums[7] = Csum::from_parts(0.0, 0.0, false);
                    if this.exact_width != 0 {
                        math.numerators_mut()[1] = Numerator::default();
                        for i in 0..remaining {
                            this.add_exact(&mut math.numerators_mut()[1], get(expired + i), 1.0, i + 1);
                        }
                    }
                }
                for i in 0..expired { math.account(get(i), this, false); }
            }
            math.len = remaining + 1;
            math.seen += 1;
            math.flat = if last_equal { math.flat.min(remaining) + 1 } else { 1 };
            math.account(newest, this, true);
            let block_anchor = anchors_at(newest.row, this.period);
            let heal = block_anchor && math.flat < this.period;
            if matches!(this.kind, WindowKind::Average(crate::raw::indicators::FiniteKind::Wma) | WindowKind::CenterOfGravity) {
                if let Some(value) = newest.values[0].filter(|value| value.is_finite()) {
                    math.sums[7].add_prod(value, math.len as f64);
                    if this.exact_width != 0 {
                        let len = math.len;
                        this.add_exact(&mut math.numerators_mut()[1], newest, 1.0, len);
                    }
                }
                if heal && (!math.sums[0].is_exact() || !math.sums[7].is_exact()) {
                    let rows = (expired..old.len)
                        .map(&get)
                        .chain(std::iter::once(newest))
                        .enumerate()
                        .filter_map(|(i, row)| {
                            let x = row.values[0].filter(|v| v.is_finite())?;
                            let w = (i + 1) as f64;
                            let p = x * w;
                            Some([x, p, x.mul_add(w, -p)])
                        });
                    let [total, mut weighted, weighted_err] = Csum::try_of_rows(rows, Some(budget))?;
                    weighted.add_sum(&weighted_err);
                    math.sums[0] = total;
                    math.sums[7] = weighted;
                }
            } else if matches!(
                this.kind,
                WindowKind::Average(crate::raw::indicators::FiniteKind::Sma)
                    | WindowKind::Reduction(Reduction::Sum | Reduction::Mean)
            ) {
                if heal && !math.sums[0].is_exact() && math.nans + math.positive + math.negative == 0 {
                    let values = (expired..old.len)
                        .map(&get)
                        .chain(std::iter::once(newest))
                        .filter_map(|row| row.values[0].filter(|x| x.is_finite()));
                    math.sums[0] = Csum::try_of(values, Some(budget))?;
                }
            } else if matches!(this.kind, WindowKind::Average(crate::raw::indicators::FiniteKind::Trima)) {
                if !this.signal_terms() { this.advance_triangle_means(&old, &mut math, newest, expired, &get, budget)?; }
                this.advance_triangle(&mut math, newest, expired, get);
            } else if matches!(this.kind, WindowKind::LinearRegression(_)) {
                let [sum_y, sum_xy, ..] = math.numerators_mut();
                if remaining != 0 {
                    sum_xy.add(*sum_y);
                    for i in 0..expired {
                        if let Some(value) = get(i).values[0].filter(|value| value.is_finite()) {
                            sum_y.add_product(-value, 1);
                            sum_xy.add_product(-value, old.len - i);
                        }
                    }
                }
                if let Some(value) = newest.values[0].filter(|value| value.is_finite()) {
                    sum_y.add_product(value, 1);
                }
            } else if matches!(
                this.kind,
                WindowKind::Boll(..)
                    | WindowKind::StandardDeviation { .. }
                    | WindowKind::Reduction(Reduction::Var { .. } | Reduction::Std { .. } | Reduction::Sem { .. })
            ) {
                let newest_abs = newest.values[0].filter(|v| v.is_finite()).map_or(0.0, f64::abs);
                let old_finite = old.sums[0].is_finite() && old.sums[1].is_finite();
                let maintained = this.kind.has_dispersion_moments();
                let leaving_overflow = !maintained && !old_finite
                    && (0..expired).any(|i| {
                        get(i).values[0].filter(|v| v.is_finite()).is_some_and(|v| !(v * v).is_finite())
                    })
                    && (expired..old.len).all(|i| {
                        get(i).values[0].filter(|v| v.is_finite()).is_none_or(|v| (v * v).is_finite())
                    });
                if math.flat < this.period
                    && (newest_abs * newest_abs).is_finite()
                    && (block_anchor || (!maintained && expired > 0 && old_finite) || leaving_overflow)
                    && (!math.sums[0].is_exact() || !math.sums[1].is_exact() || !math.sums[5].is_exact())
                {
                    let values = (expired..old.len)
                        .map(&get)
                        .chain(std::iter::once(newest))
                        .filter_map(|row| row.values[0].filter(|x| x.is_finite()))
                        .map(square_terms);
                    let [x, square, residual] = Csum::try_of_rows(values, Some(budget))?;
                    math.sums[0] = x;
                    math.sums[1] = square;
                    math.sums[5] = residual;
                }
            } else if matches!(
                this.kind,
                WindowKind::Correlation | WindowKind::Reduction(Reduction::Corr | Reduction::Cov { .. })
            ) {
                let nx = newest.values[0].filter(|v| v.is_finite()).map_or(0.0, f64::abs);
                let ny = newest.values[1].filter(|v| v.is_finite()).map_or(0.0, f64::abs);
                let newest_finite = (nx * nx).is_finite() && (ny * ny).is_finite() && (nx * ny).is_finite();
                let leaving_exceeds = (0..expired).any(|i| {
                    let row = get(i);
                    row.values[0].filter(|v| v.is_finite()).is_some_and(|v| v.abs() > nx)
                        || row.values[1].filter(|v| v.is_finite()).is_some_and(|v| v.abs() > ny)
                });
                let old_finite = old.sums[1].is_finite()
                    && old.sums[3].is_finite()
                    && old.sums[4].is_finite();
                let pair_overflows = |row: Sample| {
                    let lx = row.values[0].filter(|v| v.is_finite()).unwrap_or(0.0);
                    let ly = row.values[1].filter(|v| v.is_finite()).unwrap_or(0.0);
                    !(lx * lx).is_finite() || !(ly * ly).is_finite() || !(lx * ly).is_finite()
                };
                let leaving_overflow = !old_finite
                    && (0..expired).any(|i| pair_overflows(get(i)))
                    && (expired..old.len).all(|i| !pair_overflows(get(i)));
                if newest_finite
                    && (block_anchor || (old_finite && leaving_exceeds) || leaving_overflow)
                    && !math.sums.iter().all(Csum::is_exact)
                {
                    let pairs = (expired..old.len)
                        .map(&get)
                        .chain(std::iter::once(newest))
                        .filter_map(|row| {
                            let x = row.values[0].filter(|v| v.is_finite())?;
                            let y = row.values[1].filter(|v| v.is_finite())?;
                            let [_, sx, rx] = square_terms(x);
                            let [_, sy, ry] = square_terms(y);
                            let p = x * y;
                            let rp = x.mul_add(y, -p);
                            Some([x, sx, y, sy, p, rx, ry, rp])
                        });
                    math.sums = Csum::try_of_rows(pairs, Some(budget))?;
                }
            } else if matches!(this.kind, WindowKind::VolumeWeightedAverage) {
                if heal
                    && (!math.sums[2].is_exact() || !math.sums[4].is_exact() || !math.sums[6].is_exact())
                {
                    let rows = (expired..old.len)
                        .map(&get)
                        .chain(std::iter::once(newest))
                        .filter_map(|row| {
                            let price = row.values[0].filter(|v| v.is_finite())?;
                            let volume = row.values[1].filter(|v| v.is_finite())?;
                            let product = volas_numeric::algebra::checked_product(price, volume);
                            if product.is_finite() {
                                Some([volume, product, 0.0])
                            } else {
                                Some([volume, 0.0, 1.0])
                            }
                        });
                    let [volume, term, overflow] = Csum::try_of_rows(rows, Some(budget))?;
                    math.sums[2] = volume;
                    math.sums[4] = term;
                    math.sums[6] = overflow;
                }
            } else if matches!(this.kind, WindowKind::Kama) {
                let previous = (recursive_clock == Clock::Positions && remaining != 0)
                    .then(|| get(remaining + expired - 1).row);
                let elapsed = crate::raw::kernels::clock::elapsed(recursive_clock, newest.row, previous, 1);
                if this.signal_terms() {
                    math.kama_mut().advance_signal(this.period, remaining, expired, WindowSpec::signal(newest).expect("admitted KAMA signal"),
                        elapsed, |i| WindowSpec::signal(get(i)).expect("retained KAMA signal"));
                } else {
                    math.kama_mut().advance(this.period, remaining, expired, newest.values[0].expect("observed KAMA price"),
                        elapsed, |i| get(i).values[0].expect("retained KAMA price"));
                }
            }
            Ok((math, expired))
        }
        }
        advance(self, math, cursor, newest, clock, recursive_clock, get, push, budget)
    }

    pub(super) fn same(self, previous: Sample, current: Sample) -> bool {
        if matches!(self.kind, WindowKind::Boll(..) | WindowKind::LinearRegression(_)) {
            previous.values[0].map(f64::to_bits) == current.values[0].map(f64::to_bits)
        } else {
            previous.values == current.values
        }
    }

    fn advance_triangle(self, math: &mut Math, newest: Sample, expired: usize, get: impl Fn(usize) -> Sample) {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn advance_triangle(this: WindowSpec, math: &mut Math, newest: Sample, expired: usize, get: impl Fn(usize) -> Sample) {
            let half = this.period.div_ceil(2);
            let suffix = this.period - (half - 1);
            let value = |sample: Sample| sample.values[0].filter(|x| x.is_finite()).unwrap_or(0.0);
            let incoming = value(newest);
            let mut unused = [Numerator::default(); 4];
            let exact = match &mut math.exact {
                ExactMath::Numerators(exact) => exact,
                _ => &mut unused,
            };
            let [left, right, weighted] = &mut math.sums[5..8] else { unreachable!() };
            let [_, exact_weighted, exact_left, exact_right] = exact;
            if expired == 1 && math.len == this.period {
                // A shift lowers the first half's weights by one and raises the
                // decreasing tail's weights by one. The arriving row has weight one.
                let outgoing = value(get(0));
                let middle = value(get(half));
                let leaving_right = if half > 1 { value(get(suffix)) } else { 0.0 };
                weighted.sub_sum(left);
                weighted.add_sum(right);
                weighted.add(incoming);
                left.sub(outgoing);
                left.add(middle);
                if half > 1 {
                    right.sub(leaving_right);
                    right.add(incoming);
                }
                if this.exact_width != 0 {
                    exact_weighted.sub(*exact_left);
                    exact_weighted.add(*exact_right);
                    this.add_exact(exact_weighted, newest, 1.0, 1);
                    this.add_exact(exact_left, get(0), -1.0, 1);
                    this.add_exact(exact_left, get(half), 1.0, 1);
                    if half > 1 {
                        this.add_exact(exact_right, get(suffix), -1.0, 1);
                        this.add_exact(exact_right, newest, 1.0, 1);
                    }
                }
            } else {
                // The prefix uses the same weights it will have in the first full
                // window. Even completing warm-up only adds the entering value.
                if expired != 0 && math.len > 1 {
                    // Only possible when switching a live window between clocks.
                    // Reindex the remaining prefix before resuming normal advances.
                    *left = Csum::default();
                    *right = Csum::default();
                    *weighted = Csum::default();
                    *exact_left = Numerator::default();
                    *exact_right = Numerator::default();
                    *exact_weighted = Numerator::default();
                }
                let mut append = |i: usize, sample: Sample| {
                    let x = value(sample);
                    let weight = (i + 1).min(this.period - i);
                    if i < half { left.add(x); }
                    if i >= suffix { right.add(x); }
                    weighted.add_prod(x, weight as f64);
                    if this.exact_width != 0 {
                        if i < half { this.add_exact(exact_left, sample, 1.0, 1); }
                        if i >= suffix { this.add_exact(exact_right, sample, 1.0, 1); }
                        this.add_exact(exact_weighted, sample, 1.0, weight);
                    }
                };
                if expired != 0 && math.len > 1 {
                    for i in 0..math.len - 1 { append(i, get(expired + i)); }
                }
                append(math.len - 1, newest);
            }
        }
        }
        advance_triangle(self, math, newest, expired, get)
    }

    fn advance_triangle_means(
        self, old: &Math, math: &mut Math, newest: Sample, expired: usize, get: &impl Fn(usize) -> Sample,
        budget: &volas_numeric::SpillBudget,
    ) -> Result<(), volas_numeric::SpillExhausted> {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn advance_triangle_means(
            this: WindowSpec, old: &Math, math: &mut Math, newest: Sample, expired: usize, get: &impl Fn(usize) -> Sample,
            budget: &volas_numeric::SpillBudget,
        ) -> Result<(), volas_numeric::SpillExhausted> {
            let inner_width = this.period.div_ceil(2);
            let len = math.len;
            let finite = |sample: Sample| sample.values[0].filter(|x| x.is_finite()).unwrap_or_default();
            let next = |i| if i == len - 1 { finite(newest) } else { finite(get(expired + i)) };
            let [inner, leading, outer] = &mut math.sums[1..4] else { unreachable!() };
            if math.flat == len {
                let repeated = |count| {
                    let mut sum = Csum::default();
                    sum.add_prod(finite(newest), count as f64);
                    sum
                };
                *inner = repeated(len.min(inner_width));
                *leading = *inner;
                *outer = repeated(len.saturating_sub(inner_width - 1));
                return Ok(());
            }

            if expired == 1 && len == this.period && this.period > 1 {
                inner.add(next(len - 1));
                inner.sub(finite(get(old.len - inner_width)));
                leading.add(next(inner_width - 1));
                leading.sub(finite(get(0)));
                let departing = crate::raw::kernels::mean_from_sum(&old.sums[2], inner_width, || {
                    (0..inner_width).map(|i| finite(get(i)))
                }, budget)?;
                outer.add(crate::raw::kernels::mean_from_sum(inner, inner_width, || (len - inner_width..len).map(&next), budget)?);
                outer.sub(departing);
            } else if expired == 0 {
                inner.add(next(len - 1));
                if len > inner_width { inner.sub(next(len - 1 - inner_width)); }
                if len <= inner_width { leading.add(next(len - 1)); }
                if len >= inner_width {
                    outer.add(crate::raw::kernels::mean_from_sum(inner, inner_width, || (len - inner_width..len).map(&next), budget)?);
                }
            } else {
                *inner = Csum::try_of((len.saturating_sub(inner_width)..len).map(&next), Some(budget))?;
                *leading = Csum::try_of((0..len.min(inner_width)).map(&next), Some(budget))?;
                *outer = Csum::default();
                WindowSpec::visit_triangle_inner_means(inner_width, len, next, budget, |mean| outer.add(mean))?;
                *outer = if outer.is_exact() {
                    outer.canonical()
                } else {
                    WindowSpec::recover_triangle_sum(inner_width, len, next, budget)?
                };
            }
            if anchors_at(newest.row, this.period) {
                if !inner.is_exact() || !inner.is_finite() {
                    *inner = Csum::try_of((len.saturating_sub(inner_width)..len).map(&next), Some(budget))?;
                }
                if !leading.is_exact() || !leading.is_finite() {
                    *leading = Csum::try_of((0..len.min(inner_width)).map(&next), Some(budget))?;
                }
                if (!outer.is_exact() || !outer.is_finite()) && len >= inner_width {
                    let mut rebuilt = Csum::default();
                    WindowSpec::visit_triangle_inner_means(inner_width, len, next, budget, |mean| rebuilt.add(mean))?;
                    *outer = if rebuilt.is_exact() {
                        rebuilt.canonical()
                    } else {
                        WindowSpec::recover_triangle_sum(inner_width, len, next, budget)?
                    };
                }
            }
            Ok(())
        }
        }
        advance_triangle_means(self, old, math, newest, expired, get, budget)
    }

    #[inline(always)]
    pub(super) fn visit_triangle_inner_means(
        width: usize, len: usize, get: impl Fn(usize) -> f64,
        budget: &volas_numeric::SpillBudget, mut visit: impl FnMut(f64),
    ) -> Result<(), volas_numeric::SpillExhausted> {
        let mut sum = Csum::default();
        for index in 0..len.min(width.saturating_sub(1)) {
            sum.add(get(index));
        }
        for index in width - 1..len {
            let first = index + 1 - width;
            sum.add(get(index));
            let mean = crate::raw::kernels::mean_from_sum(&sum, width, || (first..=index).map(&get), budget)?;
            sum.sub(get(first));
            visit(mean);
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn recover_triangle_sum(
        width: usize, len: usize, get: impl Fn(usize) -> f64, budget: &volas_numeric::SpillBudget,
    ) -> Result<Csum, volas_numeric::SpillExhausted> {
        let mut exact = ExactExpansion::with_budget(Some(budget));
        let mut exhausted = false;
        Self::visit_triangle_inner_means(width, len, get, budget, |mean| {
            if !exhausted && exact.try_add_product(1.0, mean).is_err() {
                exhausted = true;
            }
        })?;
        if exhausted {
            return Err(volas_numeric::SpillExhausted);
        }
        let (hi, lo, exact_flag) = exact.try_csum_words()?;
        Ok(Csum::from_parts(hi, lo, exact_flag))
    }
}

impl Math {
    pub(super) fn account(&mut self, sample: Sample, spec: WindowSpec, entering: bool) {
        volas_numeric::fma_dispatch! {
        #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
        fn account(this: &mut Math, sample: Sample, spec: WindowSpec, entering: bool) {
            let update = |count: &mut usize| {
                if entering { *count += 1; } else { *count -= 1; }
            };
            match sample.class(spec.slots) {
                Class::Gap => update(&mut this.gaps),
                Class::Nan => update(&mut this.nans),
                Class::Positive => update(&mut this.positive),
                Class::Negative => update(&mut this.negative),
                Class::Mixed => { update(&mut this.positive); update(&mut this.negative); }
                Class::Finite if spec.kind.has_extrema_queue() || spec.kind.bar_window()
                    || matches!(spec.kind, WindowKind::LaggedPair | WindowKind::Rolling(_) | WindowKind::LinearRegression(_)) => {}
                Class::Finite if matches!(spec.kind, WindowKind::VolumeWeightedAverage) => {
                    let price = sample.values[0].expect("finite price");
                    let volume = sample.values[1].expect("finite volume");
                    let sign = if entering { 1.0 } else { -1.0 };
                    this.sums[2].add(sign * volume);
                    let product = volas_numeric::algebra::checked_product(price, volume);
                    if product.is_finite() {
                        this.sums[4].add(sign * product);
                    } else {
                        this.sums[6].add(sign);
                    }
                }
                Class::Finite if spec.signal_terms() && spec.exact_width != 0 => {
                    let sign = if entering { 1.0 } else { -1.0 };
                    spec.add_exact(&mut this.numerators_mut()[0], sample, sign, 1);
                }
                Class::Finite => {
                    let sign = if entering { 1.0 } else { -1.0 };
                    let x = sample.values[0].expect("finite input");
                    this.exact.account(sample, entering);
                    this.sums[0].add(sign * x);
                    if spec.exact_width != 0 { this.numerators_mut()[0].add_product(sign * x, 1); }
                    if !matches!(spec.kind, WindowKind::Average(_) | WindowKind::Extrema | WindowKind::ScalarExtrema | WindowKind::PartialExtrema | WindowKind::ConnorsRank | WindowKind::ExtremeIndex(_) | WindowKind::CenterOfGravity | WindowKind::LinearRegression(_) | WindowKind::Kama | WindowKind::Reduction(Reduction::Sum | Reduction::Mean | Reduction::Min | Reduction::Max | Reduction::Skew | Reduction::Kurt) | WindowKind::Composition) {
                        let [_, square, residual] = square_terms(x);
                        this.sums[1].add(sign * square);
                        this.sums[5].add(sign * residual);
                    }
                    if spec.slots == 2 {
                        let y = sample.values[1].expect("finite pair");
                        this.sums[2].add(sign * y);
                        if matches!(
                            spec.kind,
                            WindowKind::Correlation
                                | WindowKind::Reduction(Reduction::Corr | Reduction::Cov { .. })
                        ) {
                            let [_, square, residual] = square_terms(y);
                            let product = x * y;
                            this.sums[3].add(sign * square);
                            this.sums[6].add(sign * residual);
                            this.sums[4].add(sign * product);
                            this.sums[7].add(sign * x.mul_add(y, -product));
                        } else {
                            this.sums[3].add_prod(sign * y, y);
                            this.sums[4].add_prod(sign * x, y);
                        }
                    }

                }
            }
        }
        }
        account(self, sample, spec, entering)
    }
}

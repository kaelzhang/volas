//! Operation-count assertions for amortized range recovery.

#[cfg(test)]
mod tests {
    use volas_numeric::exact::work::measure_work;
    use crate::raw::indicators as ind;
    use crate::window;

    use volas_core::{Column, MemoryBudget, ReductionOptions, Validity};

    fn window_values(data: &[f64], size: usize, minimum: usize, metric: window::WindowMetric<'_>) -> Vec<f64> {
        let valid = Validity::from_valid_iter(data.len(), data.iter().map(|value| value.is_finite())).unwrap();
        let source = Column::f64_with(data.to_vec(), valid).unwrap();
        let result = window::WindowRequest::Trailing {
            window: size, min_periods: minimum, center: false, metric,
            options: ReductionOptions::default(),
        }.run(&source, None, &mut MemoryBudget::host_default()).unwrap();
        (0..result.len()).map(|row| {
            if result.is_valid(row) { result.get_f64(row) } else { f64::NAN }
        }).collect()
    }

    const N: usize = 1024;
    const W: usize = 256; // N / 4: 256 * 1.375e306 = 3.52e308 > f64::MAX; O(n*W) >= 196_608 ops (> 192*N)
    const BUDGET: usize = 48 * N; // 49_152: well above O(n), far below O(n*W) / O(n^2)

    /// Deterministic periodic base with exact binary fractions in [1, 2).
    fn base_series(n: usize, phase: usize) -> Vec<f64> {
        (0..n).map(|i| 1.0 + ((i + phase) % 7) as f64 * 0.125).collect()
    }

    fn scaled_series(n: usize, scale: f64, phase: usize) -> Vec<f64> {
        base_series(n, phase).into_iter().map(|x| x * scale).collect()
    }

    /// Ordinary prices ~100 with one extreme spike every W rows.
    fn spike_series(n: usize, w: usize, spike: f64, phase: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                if i % w == w / 2 {
                    spike
                } else {
                    100.0 + ((i + phase) % 7) as f64 * 0.25
                }
            })
            .collect()
    }

    #[test]
    fn window_api_extreme_scales_and_spikes_stay_linear() {
        let cases: [(&str, Vec<f64>); 5] = [
            ("1e200", scaled_series(N, 1e200, 0)),
            ("1e-200", scaled_series(N, 1e-200, 0)),
            ("1e306", scaled_series(N, 1e306, 0)),
            ("spike_1e200", spike_series(N, W, 1e200, 0)),
            ("spike_1e306", spike_series(N, W, 1e306, 0)),
        ];
        for (label, data) in &cases {
            for (kind, w) in [("rolling", W), ("expanding", usize::MAX)] {
                let (m, used) = measure_work(BUDGET, || window_values(data, w, 2, window::WindowMetric::Mean));
                assert!(m[N - 1].is_finite(), "mean {label} {kind}: used={used}");

                let (v, used) = measure_work(BUDGET, || window_values(data, w, 2, window::WindowMetric::Var(1)));
                assert!(!v[N - 1].is_nan(), "var {label} {kind}: used={used}");

                let (s, used) = measure_work(BUDGET, || window_values(data, w, 2, window::WindowMetric::Std(1)));
                assert!(s[N - 1].is_finite(), "std {label} {kind}: used={used}");

                let (e, used) = measure_work(BUDGET, || window_values(data, w, 2, window::WindowMetric::Sem(1)));
                assert!(e[N - 1].is_finite(), "sem {label} {kind}: used={used}");

                let (tot, used) = measure_work(BUDGET, || window_values(data, w, 2, window::WindowMetric::Sum));
                assert!(!tot[N - 1].is_nan(), "sum {label} {kind}: used={used}");
            }
        }
    }

    #[test]
    fn sum_overflow_yields_inf_without_recovery_rescan() {
        let data = scaled_series(N, 1e306, 0);
        let (out, used) = measure_work(BUDGET, || ind::sum(&data, W, 0));
        assert_eq!(out[N - 1], f64::INFINITY, "sum:W used={used}");
        assert!(used <= 8 * N, "sum:W overflow did too much work: {used}");
    }

    #[test]
    fn directive_means_and_dispersion_stay_linear() {
        let cases: [(&str, Vec<f64>); 5] = [
            ("1e200", scaled_series(N, 1e200, 0)),
            ("1e-200", scaled_series(N, 1e-200, 0)),
            ("1e306", scaled_series(N, 1e306, 0)),
            ("spike_1e200", spike_series(N, W, 1e200, 0)),
            ("spike_1e306", spike_series(N, W, 1e306, 0)),
        ];
        for (label, data) in &cases {
            let (out, used) = measure_work(BUDGET, || ind::ma(data, W, 0));
            assert!(out[N - 1].is_finite(), "ma {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::wma(data, W, 0));
            assert!(out[N - 1].is_finite(), "wma {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::trima(data, W, 0));
            assert!(out[N - 1].is_finite(), "trima {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::stddev(data, W, 1.0, 0));
            assert!(out[N - 1].is_finite(), "stddev {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::var(data, W, 0));
            assert!(!out[N - 1].is_nan(), "var {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::boll(data, W, 0));
            assert!(out[N - 1].is_finite(), "boll {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::boll_upper(data, W, 2.0, 0));
            assert!(!out[N - 1].is_nan(), "boll_upper {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::boll_lower(data, W, 2.0, 0));
            assert!(!out[N - 1].is_nan(), "boll_lower {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::bbw(data, W, 0));
            assert!(out[N - 1].is_finite(), "bbw {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::linearreg(data, W, 0));
            assert!(out[N - 1].is_finite(), "linearreg {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::linearreg_slope(data, W, 0));
            assert!(out[N - 1].is_finite(), "linearreg_slope {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::linearreg_intercept(data, W, 0));
            assert!(out[N - 1].is_finite(), "linearreg_intercept {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::linearreg_angle(data, W, 0));
            assert!(out[N - 1].is_finite(), "linearreg_angle {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::tsf(data, W, 0));
            assert!(out[N - 1].is_finite(), "tsf {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || ind::cci(data, data, data, W, 0));
            assert!(out[N - 1].is_finite(), "cci {label}: used={used}");
        }
    }

    /// Small hand-built windows with exact power-of-two scaling (no rounding
    /// in scaling) verify bit-identical / closed-form results across all 13 kernel
    /// families and window statistics, plus a spike window that forces WideSum.
    #[test]
    fn small_hand_built_windows_match_exact_references() {
        use volas_numeric::ieee::shift;
        let base_x = [2.0, 4.0, 6.0, 8.0, 4.0, 2.0];
        let base_y = [1.0, 3.0, 2.0, 5.0, 4.0, 2.0];
        let p = 4usize;

        let check_scaled = |what: &str, got: &[f64], base: &[f64], exp: i32, degree: i32| {
            assert_eq!(got.len(), base.len(), "{what}");
            for (i, (&g, &b)) in got.iter().zip(base).enumerate() {
                if b.is_nan() {
                    assert!(g.is_nan(), "{what} row {i}: expected NaN, got {g}");
                    continue;
                }
                let want = shift(b, exp * degree);
                if want.is_finite() && (b == 0.0 || want.abs() >= f64::MIN_POSITIVE) {
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "{what} exp={exp} row {i}: got {g:?}, want {want:?}"
                    );
                }
            }
        };

        let ref_win_mean_r = window_values(&base_x, p, 2, window::WindowMetric::Mean);
        let ref_win_mean_e = window_values(&base_x, usize::MAX, 2, window::WindowMetric::Mean);
        let ref_win_var_r = window_values(&base_x, p, 2, window::WindowMetric::Var(1));
        let ref_win_var_e = window_values(&base_x, usize::MAX, 2, window::WindowMetric::Var(1));
        let ref_win_std_r = window_values(&base_x, p, 2, window::WindowMetric::Std(1));
        let ref_win_std_e = window_values(&base_x, usize::MAX, 2, window::WindowMetric::Std(1));
        let ref_win_sem_r = window_values(&base_x, p, 2, window::WindowMetric::Sem(1));
        let ref_win_sem_e = window_values(&base_x, usize::MAX, 2, window::WindowMetric::Sem(1));

        let ref_ma = ind::ma(&base_x, p, 0);
        let ref_wma = ind::wma(&base_x, p, 0);
        let ref_trima = ind::trima(&base_x, p, 0);
        let ref_stddev = ind::stddev(&base_x, p, 1.0, 0);
        let ref_var = ind::var(&base_x, p, 0);
        let ref_boll = ind::boll(&base_x, p, 0);
        let ref_upper = ind::boll_upper(&base_x, p, 2.0, 0);
        let ref_lower = ind::boll_lower(&base_x, p, 2.0, 0);
        let ref_bbw = ind::bbw(&base_x, p, 0);
        let ref_correl = ind::correl(&base_x, &base_y, p, 0);
        let ref_beta = ind::beta(&base_x, &base_y, p, 0);
        let ref_lr = ind::linearreg(&base_x, p, 0);
        let ref_lrs = ind::linearreg_slope(&base_x, p, 0);
        let ref_lri = ind::linearreg_intercept(&base_x, p, 0);
        let ref_tsf = ind::tsf(&base_x, p, 0);
        let ref_cci = ind::cci(&base_x, &base_x, &base_x, p, 0);

        // Exact binary scales matching ~1e200, ~1e-200, and ~1e306 (sum overflows f64::MAX).
        for exp in [664, -664, 1017] {
            let sx: Vec<f64> = base_x.iter().map(|&v| shift(v, exp)).collect();
            let sy: Vec<f64> = base_y.iter().map(|&v| shift(v, exp)).collect();

            check_scaled("win_mean_r", &window_values(&sx, p, 2, window::WindowMetric::Mean), &ref_win_mean_r, exp, 1);
            check_scaled("win_mean_e", &window_values(&sx, usize::MAX, 2, window::WindowMetric::Mean), &ref_win_mean_e, exp, 1);
            check_scaled("win_var_r", &window_values(&sx, p, 2, window::WindowMetric::Var(1)), &ref_win_var_r, exp, 2);
            check_scaled("win_var_e", &window_values(&sx, usize::MAX, 2, window::WindowMetric::Var(1)), &ref_win_var_e, exp, 2);
            check_scaled("win_std_r", &window_values(&sx, p, 2, window::WindowMetric::Std(1)), &ref_win_std_r, exp, 1);
            check_scaled("win_std_e", &window_values(&sx, usize::MAX, 2, window::WindowMetric::Std(1)), &ref_win_std_e, exp, 1);
            check_scaled("win_sem_r", &window_values(&sx, p, 2, window::WindowMetric::Sem(1)), &ref_win_sem_r, exp, 1);
            check_scaled("win_sem_e", &window_values(&sx, usize::MAX, 2, window::WindowMetric::Sem(1)), &ref_win_sem_e, exp, 1);

            check_scaled("ma", &ind::ma(&sx, p, 0), &ref_ma, exp, 1);
            check_scaled("wma", &ind::wma(&sx, p, 0), &ref_wma, exp, 1);
            check_scaled("trima", &ind::trima(&sx, p, 0), &ref_trima, exp, 1);
            check_scaled("stddev", &ind::stddev(&sx, p, 1.0, 0), &ref_stddev, exp, 1);
            check_scaled("var", &ind::var(&sx, p, 0), &ref_var, exp, 2);
            check_scaled("boll", &ind::boll(&sx, p, 0), &ref_boll, exp, 1);
            check_scaled("boll_upper", &ind::boll_upper(&sx, p, 2.0, 0), &ref_upper, exp, 1);
            check_scaled("boll_lower", &ind::boll_lower(&sx, p, 2.0, 0), &ref_lower, exp, 1);
            check_scaled("bbw", &ind::bbw(&sx, p, 0), &ref_bbw, exp, 0);
            check_scaled("correl", &ind::correl(&sx, &sy, p, 0), &ref_correl, exp, 0);
            check_scaled("beta", &ind::beta(&sx, &sy, p, 0), &ref_beta, exp, 0);
            check_scaled("linearreg", &ind::linearreg(&sx, p, 0), &ref_lr, exp, 1);
            check_scaled("linearreg_slope", &ind::linearreg_slope(&sx, p, 0), &ref_lrs, exp, 1);
            check_scaled("linearreg_intercept", &ind::linearreg_intercept(&sx, p, 0), &ref_lri, exp, 1);
            check_scaled("tsf", &ind::tsf(&sx, p, 0), &ref_tsf, exp, 1);
            check_scaled("cci", &ind::cci(&sx, &sx, &sx, p, 0), &ref_cci, exp, 0);
        }

        // Exact closed-form spike window: [0, 0, 2^1017, 0] (no common scale with 1.0):
        // mean = 2^1015, population std = sqrt(3/16) * 2^1017, sample std = 0.5 * 2^1017.
        let big = shift(1.0, 1017);
        let spike = [1.0, 1.0, big, 1.0, 1.0, 1.0];
        // Window [1, 1, 2^1017, 1]: exact mean = (2^1017 + 3)/4 = 2^1015 (rounds to 2^1015).
        assert_eq!(ind::ma(&spike, 4, 0)[3], shift(1.0, 1015));
        assert_eq!(window_values(&spike, 4, 4, window::WindowMetric::Mean)[3], shift(1.0, 1015));
        // Sample std of [1, 1, big, 1]: sqrt((3/4)*(big-1)^2 / 3) = (big-1)/2 -> 2^1016.
        assert_eq!(window_values(&spike, 4, 4, window::WindowMetric::Std(1))[3], shift(1.0, 1016));
        // Population std of [1, 1, big, 1]: sqrt(3/16) * (big - 1) -> sqrt(3)/4 * big.
        let want_pop_std = (3.0_f64.sqrt() * 0.25) * big;
        assert!((ind::stddev(&spike, 4, 1.0, 0)[3] - want_pop_std).abs() <= want_pop_std * 2.0 * f64::EPSILON);
        // After spike leaves at row 6? Row 5 window is [big, 1, 1, 1]; row 6 isn't present.
        // Add one more row so spike leaves completely at row 6 -> exact [1, 1, 1, 1]: mean=1, std=0!
        let spike_leave = [1.0, 1.0, big, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(ind::ma(&spike_leave, 4, 0)[6], 1.0);
        assert_eq!(ind::stddev(&spike_leave, 4, 1.0, 0)[6], 0.0);
        assert_eq!(window_values(&spike_leave, 4, 4, window::WindowMetric::Std(1))[6], 0.0);
        assert_eq!(ind::wma(&spike_leave, 4, 0)[6], 1.0);
        assert_eq!(ind::linearreg(&spike_leave, 4, 0)[6], 1.0);
    }

    #[test]
    fn correl_and_beta_stay_linear_under_extreme_inputs() {
        let cases: [(&str, Vec<f64>, Vec<f64>); 5] = [
            ("1e200", scaled_series(N, 1e200, 0), scaled_series(N, 1e200, 2)),
            ("1e-200", scaled_series(N, 1e-200, 0), scaled_series(N, 1e-200, 2)),
            ("1e306", scaled_series(N, 1e306, 0), scaled_series(N, 1e306, 2)),
            ("spike_1e200", spike_series(N, W, 1e200, 0), spike_series(N, W, 1e200, 3)),
            ("spike_1e306", spike_series(N, W, 1e306, 0), spike_series(N, W, 1e306, 3)),
        ];
        for (label, x, y) in &cases {
            let (out, used) = measure_work(BUDGET, || ind::correl(x, y, W, 0));
            assert!(out[N - 1].is_finite(), "correl {label}: used={used}");
        }

        // Beta with extreme returns (~1e200), overflowing returns (>1e308),
        // one extreme return spike per W rows, and orthogonal cancelling returns.
        let extreme_ret_x: Vec<f64> = (0..N)
            .map(|i| if i % 2 == 0 { 1e-100 } else { (1.0 + (i % 7) as f64 * 0.25) * 1e100 })
            .collect();
        let ordinary_y = base_series(N, 1);
        let (out, used) = measure_work(BUDGET, || ind::beta(&extreme_ret_x, &ordinary_y, W, 0));
        assert!(out[N - 1].is_finite(), "beta extreme returns: used={used}");

        let overflow_ret_x: Vec<f64> = (0..N)
            .map(|i| if i % 2 == 0 { 1e-160 } else { (1.0 + (i % 7) as f64 * 0.25) * 1e160 })
            .collect();
        let (out, used) = measure_work(BUDGET, || ind::beta(&overflow_ret_x, &ordinary_y, W, 0));
        assert!(out[N - 1].is_finite(), "beta overflow returns: used={used}");

        let mut spike_ret_x = base_series(N, 0);
        for i in (W / 2..N).step_by(W) {
            spike_ret_x[i - 1] = 1e-100;
            spike_ret_x[i] = 1e100;
        }
        let (out, used) = measure_work(BUDGET, || ind::beta(&spike_ret_x, &ordinary_y, W, 0));
        assert!(out[N - 1].is_finite(), "beta spike returns: used={used}");
    }

    /// Purpose-built small fixtures for state capture on careful passes,
    /// `NEG_INFINITY` propagation, `BetaMode::Scaled` segment extension,
    /// `linreg_step` exact recovery on spikes, `cci` deviation overflow, and
    /// `Correl` Wide↔Scaled transitions.
    #[test]
    fn recovery_edge_cases_and_state_capture() {
        use crate::pass::KernelPass;
        use crate::raw::kernels;
        use volas_numeric::ieee::shift;

        // 1. State capture across all careful passes on a mixed extreme/NaN/-Inf series,
        //    plus a warmup capture for wma_pass when row 1 is infinite.
        let mixed = [1e308, 1e308, f64::NAN, f64::NEG_INFINITY, 1e308, 1e308, 1e308, 2.0, 4.0];
        let y_mix = [1.0, 2.0, 3.0, 4.0, 1e200, 2e200, 3e200, 4.0, 5.0];
        let marks = [1, 2, 4, 6, 8];
        assert!(KernelPass::run_marked(&marks, |s| volas_core::Column::f64(ind::sum_pass(&mixed, 3, 0, s))).is_some());
        assert!(KernelPass::run_marked(&marks, |s| volas_core::Column::f64(kernels::sma_pass(&mixed, 3, 0, s))).is_some());
        assert!(KernelPass::run_marked(&marks, |s| volas_core::Column::f64(ind::wma_pass(&mixed, 3, 0, s))).is_some());
        assert!(KernelPass::run_marked(&[2], |s| volas_core::Column::f64(ind::wma_pass(&[1e308, f64::INFINITY, 1e308, 1e308], 3, 0, s))).is_some());
        assert!(ind::wma(&[1.0, f64::NAN, 2.0, 3.0], 3, 0)[2].is_nan());
        assert!(KernelPass::run_marked(&marks, |s| volas_core::Column::f64(ind::var_pass(&mixed, 3, 0, s))).is_some());
        assert!(KernelPass::run_marked(&marks, |s| volas_core::Column::f64(ind::correl_pass(&mixed, &y_mix, 3, 0, s))).is_some());
        assert!(KernelPass::run_marked(&marks, |s| volas_core::Column::f64(ind::boll_band_pass(&mixed, 3, 2.0, ind::BollLine::Upper, 0, s))).is_some());
        assert!(KernelPass::run_marked(&marks, |s| volas_core::Column::f64(ind::cci_pass(&mixed, &mixed, &mixed, 3, 0, s))).is_some());
        assert!(KernelPass::run_marked(&marks, |s| volas_core::Column::f64(ind::linreg_pass(&mixed, 3, ind::LinregLine::Value, 0, s))).is_some());

        // 2. Internal sum & dispersion with -inf entering and leaving, plus constant 1e200 window.
        let neg_inf_series = [1.0, f64::NEG_INFINITY, 1e200, 1e200, 1e200, 2.0];
        let (sum_int, _) = ind::sum_pass_with_finiteness(&neg_inf_series, 2, 0, &mut ());
        assert_eq!(sum_int[1], f64::NEG_INFINITY);
        let sma_int = kernels::sma_internal_pass(&neg_inf_series, 2, 0, &mut ());
        assert_eq!(sma_int[1], f64::NEG_INFINITY);
        let boll_neg = ind::boll_upper(&neg_inf_series, 2, 1.0, 0);
        assert!(boll_neg[1].is_nan() && boll_neg[3] == 1e200);
        let var_const = ind::var(&[1e200, 1e200, 1e200, 1e200], 3, 0);
        assert_eq!(var_const[3], 0.0);

        // 3. window::var where finish_var starts on a NaN row (1.0 leaves -> [1e-200, 2e-200, NaN]).
        let nan_start = [1.0, 1e-200, 2e-200, f64::NAN, 3e-200];
        let wv = window_values(&nan_start, 3, 2, window::WindowMetric::Var(1));
        assert_eq!(wv[3], 0.0);

        // 4. BetaMode::Scaled across a segment boundary (4 consecutive ~1e155 returns so dx² overflows,
        //    period=2, by returns decreasing from 0.2 -> 0.1 so fits_returns passes) + beta_step recovery.
        let bx = [1e-307, 1e-152, 1.5e3, 2.5e158, 5.0e307];
        let by = [10.0, 12.0, 13.2, 14.52, 15.972];
        let b_batch = ind::beta(&bx, &by, 2, 0);
        assert!(b_batch[2..].iter().all(|v| v.is_finite()));
        let mut st = ind::beta_state(&bx[..2], &by[..2], 2, 0).unwrap();
        let mut nx = st.clone();
        for (r, &want) in b_batch.iter().enumerate().skip(2) {
            let v = ind::beta_step(&bx, &by, 2, r, &st, &mut nx).unwrap();
            assert_eq!(v.to_bits(), want.to_bits());
            std::mem::swap(&mut st, &mut nx);
        }
        // Beta segment boundary failing fits_returns (overflowing return in next segment `3..5`).
        let bx_over = [1e-307, 1e-152, 1.5e3, 2.5e158, 1e-160, 1e160];
        let by_over = [10.0, 12.0, 13.2, 14.52, 15.972, 17.5692];
        let b_over = ind::beta(&bx_over, &by_over, 2, 0);
        assert!(b_over[2..].iter().all(|v| v.is_finite()));
        // BetaMode::Scaled hitting 3-word inexact slide_one (period=3: [r0, r0, r2] is 2-word exact,
        // 4th return r3=2^316 forces 3rd word in sums[0]) and rebuild (period=4).
        let p0 = shift(1.0, -1020);
        let r0 = shift(1.0, 516) + shift(1.0, 464);
        let p1 = p0 * r0;
        let p2 = p1 * r0;
        let p3 = p2 * shift(1.0, 454);
        let p4 = p3 * shift(1.0, 316);
        let bx_3word = [p0, p1, p2, p3, p4];
        let by_dyadic = [1.0, 2.0, 4.0, 8.0, 16.0];
        assert!(ind::beta(&bx_3word, &by_dyadic, 3, 0)[3..].iter().all(|v| v.is_finite()));
        assert!(ind::beta(&bx_3word, &by_dyadic, 4, 0)[4..].iter().all(|v| v.is_finite()));

        // SlidingBeta sliding through exact-cancellation overflowing quotients (Tier 2),
        // non-cancelling overflowing quotients (Tier 1), and back to finite returns: batch
        // must match row-by-row beta_step bit-for-bit at every row.
        let big_q = shift(1.0, 600);
        let tiny_q = shift(1.0, -600);
        let bx_q = [1.0, 2.0, 2.0, 4.0, 4.0, 8.0, 8.0, 16.0, 16.0, 32.0, 32.0, 64.0, 64.0];
        let by_q = [3.0 * tiny_q, big_q, 6.0 * tiny_q, big_q, -2.0 * tiny_q, big_q, 3.0 * tiny_q,
            1.0, 2.0, 2.0, 4.0, 4.0, 8.0];
        let bq_batch = ind::beta(&bx_q, &by_q, 6, 0);
        assert_eq!(bq_batch[6].to_bits(), 0.0_f64.to_bits());
        assert!(KernelPass::run_marked(&[7, 8, 9], |s| volas_core::Column::f64(ind::beta_pass(&bx_q, &by_q, 6, 0, s))).is_some());
        let mut st_q = ind::beta_state(&bx_q[..6], &by_q[..6], 6, 0).unwrap();
        let mut nx_q = st_q.clone();
        for (r, &want) in bq_batch.iter().enumerate().skip(6) {
            let v = ind::beta_step(&bx_q, &by_q, 6, r, &st_q, &mut nx_q).unwrap();
            assert_eq!(v.to_bits(), want.to_bits(), "beta quotient slide row {r}");
            std::mem::swap(&mut st_q, &mut nx_q);
        }

        // 5. linreg_step + linreg on overflowing wide-span spike ([1e-200, 2^1022, 2^1022, 2^1022])
        //    hitting linreg_recovery::exact_projection and all 5 LinregExactLine arms,
        //    plus finite-sum fit overflow (1e307), scaled d!=0 shift, and 2-word exact cancellation.
        let big = shift(1.0, 1022);
        let lr_spike = [1e-200, big, big, big, 2e-200, 3e-200];
        for line in [
            ind::LinregLine::Value,
            ind::LinregLine::Slope,
            ind::LinregLine::Intercept,
            ind::LinregLine::Angle,
            ind::LinregLine::Forecast,
        ] {
            let full = ind::linreg_pass(&lr_spike, 4, line, 0, &mut ());
            let mut st = ind::linreg_state(&lr_spike[..3], 4, 0).unwrap();
            let mut nx = st.clone();
            for (r, &want) in full.iter().enumerate().skip(3) {
                let v = ind::linreg_step(&lr_spike, 4, line, r, &st, &mut nx).unwrap();
                assert_eq!(v.to_bits(), want.to_bits(), "{line:?} row {r}");
                std::mem::swap(&mut st, &mut nx);
            }
        }
        // Overflowing segment whose later window has smaller exponent (exp=1022, win_exp=1021 -> d=1)
        // and still overflows linreg_fit_of so `scaled_sums_at` runs with d != 0.
        let fit_over = [
            shift(1.5, 1022), shift(1.5, 1022), shift(1.5, 1022), shift(1.5, 1022),
            shift(1.5, 1021), shift(1.25, 1021), shift(1.5, 1021), shift(1.25, 1021),
        ];
        assert!(ind::linearreg(&fit_over, 4, 0)[3..].iter().all(|v| v.is_finite()));
        // Symmetric 2-word 2^1022 window with exact cancelling slope = 0 (Scaled exact_projection with lo != 0).
        let a = shift(1.0, 1022);
        let b = a + shift(1.0, 970);
        let sym = [b, a, a, b, b, a];
        assert_eq!(ind::linearreg_slope(&sym, 4, 0)[3], 0.0);
        assert_eq!(ind::linearreg_angle(&sym, 4, 0)[3], 0.0);
        // Large period (2^28) exercises i128 hi+lo split in linreg_exact_from_wide in O(1).
        let one_ws = volas_numeric::wide::WideSum::of(1.0);
        let large_p = crate::raw::indicators::statistic::linreg_recovery::linreg_exact_from_wide(
            &one_ws,
            &one_ws,
            1 << 28,
            crate::raw::indicators::LinregLine::Value,
        );
        assert!(large_p.is_finite());

        // 6. CCI entering cci_nonfinite via leading NaN, then exact zero sum with overflowing |tp - mean|.
        let alt = [f64::NAN, -1e308, 1e308, -1e308, 1e308, -1e308];
        let cci_alt = ind::cci(&alt, &alt, &alt, 4, 0);
        assert!(cci_alt[4..].iter().all(|v| v.is_finite()));
        // Exact cancelling mean == 0 in SlidingSum::Scaled + all-zero window.
        let cancel_sum = [1e308, 1e308, -1e308, -1e308, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(window_values(&cancel_sum, 4, 2, window::WindowMetric::Mean)[3], 0.0);
        assert_eq!(window_values(&cancel_sum, 4, 2, window::WindowMetric::Mean)[7], 0.0);

        // 7. 3-word inexact Csum within 400-bit span: starts with overflowing [s_hi, s_hi, s_hi]
        //    so Scaled activates at row 2, then s_mid (word 2) + s_lo (word 3) enter on slide_one!
        let s_hi = shift(1.5, 1022) + shift(1.0, 970);
        let s_hi2 = shift(1.5, 1022);
        let s_mid = shift(1.0, 960);
        let s_lo = shift(1.0, 700);
        let promo = [s_hi, s_hi2, s_hi, s_mid, s_lo, s_hi];
        assert!(window_values(&promo, 3, 2, window::WindowMetric::Mean)[2..].iter().all(|v| v.is_finite()));
        assert!(window_values(&promo, 3, 2, window::WindowMetric::Std(1))[2..].iter().all(|v| v.is_finite()));
        assert!(ind::wma(&promo, 3, 0)[2..].iter().all(|v| v.is_finite()));
        assert!(ind::linearreg(&promo, 3, 0)[2..].iter().all(|v| v.is_finite()));
        let promo_y = [s_hi2, s_hi, s_hi2, s_mid, s_lo, s_hi];
        assert!(ind::correl(&promo, &promo_y, 3, 0)[2..].iter().all(|v| v.is_finite()));
        // 3-word window within CORREL_WIN_SPAN (300) <= QUAD_SPAN (400) where first 2 rows
        // stay in-band so finish_var/rebuild sees all 3 rows at once and falls back to WideSum.
        let r_lo = shift(1.0, 300);
        let r_mid = shift(1.0, 400);
        let r_hi = shift(1.0, 520) + shift(1.0, 468);
        let three_band = [r_lo, r_mid, r_hi];
        assert!(window_values(&three_band, 3, 3, window::WindowMetric::Std(1))[2].is_finite());
        assert!(volas_numeric::window::window_shifted_var_stat(three_band.into_iter(), r_lo, 3, None) > 0.0);
        assert!(volas_numeric::window::window_shifted_mean_std(three_band.into_iter(), r_lo, 3, 0).1 > 0.0);
        assert!(volas_numeric::window::correl_window_recover(&three_band, &[r_mid, r_lo, r_hi], (r_lo, r_mid)).is_finite());
        assert!(ind::correl(&three_band, &[r_mid, r_lo, r_hi], 3, 0)[2].is_finite());

        // 8. Correl Wide -> Scaled transition BEFORE seg_end, narrow lookahead skipping NaN then
        //    breaking on 1e200 jump, 350-bit span inside CORREL_SEG_SPAN (400) > CORREL_WIN_SPAN (300),
        //    and orthogonal 1e200 cancellation.
        let cx = [1e200, 1e-200, 2e-200, 3e-200, f64::NAN, 1e200, 5e-200];
        let cy = [2e200, 2e-200, 1e-200, 4e-200, 1.0, 2e200, 6e-200];
        let c_out = ind::correl(&cx, &cy, 3, 0);
        assert!(c_out[2].is_finite() && c_out[3].is_finite());
        let span_x = [shift(1.0, 600), shift(1.5, 600), shift(1.0, 600), shift(1.0, 250)];
        let span_y = [shift(1.5, 600), shift(1.0, 600), shift(1.5, 600), shift(1.0, 250)];
        assert!(ind::correl(&span_x, &span_y, 3, 0)[2..].iter().all(|v| v.is_finite()));
        let ox = [1e200, 2e200, 1e200, 2e200];
        let oy = [1e200, 1e200, 2e200, 2e200];
        assert_eq!(ind::correl(&ox, &oy, 4, 0)[3], 0.0);
        assert_eq!(volas_numeric::window::correl_window_recover(&ox, &oy, (1e200, 1e200)), 0.0);

        // 9. TRIMA with S::CAPTURE hitting delayed `ahead` inexact re-sum and overflow break.
        let tr = [1e20, 1.0, 1e-20, 1.0, 1.0, 1.0, 1.0, 1.0];
        assert!(KernelPass::run_marked(&[4, 7], |s| volas_core::Column::f64(ind::trima_pass(&tr, 4, 0, s))).is_some());
        let tr_over = [1e308; 8];
        assert!(KernelPass::run_marked(&[4, 7], |s| volas_core::Column::f64(ind::trima_pass(&tr_over, 4, 0, s))).is_some());

        // 10. Subtotal overflow on read (sum = MAX, comp = 2^970: both words finite and exact,
        //     yet sum + comp overflows when read by mean) in ma and wma, plus post-drop state
        //     publication (`csum_state_without`) in both Scaled (with lo!=0 and missing leaving) and Wide modes.
        let half_ulp_over = [f64::MAX, shift(1.0, 969), shift(1.0, 969), 0.0];
        assert!(ind::ma(&half_ulp_over, 3, 0)[2..].iter().all(|v| v.is_finite()));
        let wma_half_ulp_over = [f64::MAX, shift(1.0, 968), shift(1.0, 968), 0.0];
        assert!(ind::wma(&wma_half_ulp_over, 3, 0)[2..].iter().all(|v| v.is_finite()));
        let scaled_drop = [shift(1.5, 1023), shift(1.0, 960), shift(1.5, 1023), shift(1.5, 1023), shift(1.0, 960)];
        assert!(KernelPass::run_marked(&[2, 3, 4], |s| volas_core::Column::f64(ind::sum_pass(&scaled_drop, 3, 0, s))).is_some());
        let wide_drop = [1e308, 1e308, 1e-200, 1e308, 1e308];
        assert!(KernelPass::run_marked(&[3, 4], |s| volas_core::Column::f64(ind::sum_pass(&wide_drop, 3, 0, s))).is_some());

        // 11. Direct unit checks for amortized helpers on all-zero and constant windows (Scaled & Wide).
        assert_eq!(
            volas_numeric::window::window_shifted_var_stat([0.0, 0.0, 0.0].into_iter(), 0.0, 3, None),
            0.0
        );
        assert_eq!(
            volas_numeric::window::window_shifted_var_stat([0.0, 0.0, 0.0].into_iter(), 0.0, 3, Some(1.0)),
            0.0
        );
        assert_eq!(
            volas_numeric::window::window_shifted_mean_std([0.0, 0.0, 0.0].into_iter(), 0.0, 3, 0),
            (0.0, 0.0)
        );
        assert_eq!(
            volas_numeric::window::window_shifted_var_stat([1.0, 1.0, 2.0_f64.powi(600)].into_iter(), 1.0, 3, Some(1.0)),
            ind::stddev(&[1.0, 1.0, 2.0_f64.powi(600)], 3, 1.0, 0)[2]
        );
        assert_eq!(
            volas_numeric::window::window_shifted_mean_std([1.0, 1.0, 2.0_f64.powi(600)].into_iter(), 1.0, 3, 0).1,
            crate::raw::kernels::rolling_std(&[1.0, 1.0, 2.0_f64.powi(600)], 3, 0, 0)[2]
        );
        assert_eq!(
            volas_numeric::window::correl_window_recover(&[0.0, 0.0, 0.0], &[1.0, 2.0, 3.0], (0.0, 1.0)),
            0.0
        );
        assert_eq!(
            volas_numeric::window::correl_window_recover(&[1e200, 1e200, 1e200], &[1e200, 2e200, 3e200], (1e200, 1e200)),
            0.0
        );
        assert_eq!(
            volas_numeric::window::correl_window_recover(&[1e200, 1e200, 1e200], &[1e-200, 1e200, 2e200], (1e200, 1e-200)),
            0.0
        );
    }

    /// Purpose-built non-exact-mantissa fixtures verifying bitwise power-of-two scale
    /// invariance and batch-vs-step parity across anchor-shifted dispersion kernels and
    /// stateless window variance, plus Scaled <-> Wide mode transitions and NaN gaps.
    #[test]
    fn shifted_dispersion_and_window_var_scale_bitwise_and_match_steps() {
        use crate::raw::kernels;
        use volas_numeric::ieee::shift;

        // Small deterministic series with non-dyadic mantissas so shifted `spread`
        // rounding and fast `comoment` rounding both differ from `comoment_exact`.
        let base: Vec<f64> = (0..24)
            .map(|i| {
                let t = i as f64;
                64.1 + (t * 0.73).sin() * 4.3 + (t * 0.29).cos() * 2.7
            })
            .collect();
        let p = 5usize;

        let ref_var = ind::var(&base, p, 0);
        let ref_std = ind::stddev(&base, p, 1.0, 0);
        let ref_up = ind::boll_upper(&base, p, 2.0, 0);
        let ref_lo = ind::boll_lower(&base, p, 2.0, 0);
        let ref_bbw = ind::bbw(&base, p, 0);
        let ref_rstd = kernels::rolling_std(&base, p, 1, 0);
        let ref_wvar_r = window_values(&base, p, 2, window::WindowMetric::Var(1));
        let ref_wvar_e = window_values(&base, usize::MAX, 2, window::WindowMetric::Var(1));
        let ref_wstd_e = window_values(&base, usize::MAX, 2, window::WindowMetric::Std(1));
        let ref_wsem_e = window_values(&base, usize::MAX, 2, window::WindowMetric::Sem(1));

        let assert_scaled_bits = |label: &str, got: &[f64], ord: &[f64], exp: i32, deg: i32| {
            for (i, (&g, &o)) in got.iter().zip(ord).enumerate() {
                if o.is_nan() {
                    assert!(g.is_nan(), "{label} exp={exp} row {i}: want NaN got {g:?}");
                } else {
                    let want = shift(o, exp * deg);
                    assert_eq!(g.to_bits(), want.to_bits(), "{label} exp={exp} row {i}: got {g:?} want {want:?}");
                }
            }
        };

        for exp in [-900, -520, 504, 508, 513, 900] {
            let scaled: Vec<f64> = base.iter().map(|&x| shift(x, exp)).collect();
            let got_var = ind::var(&scaled, p, 0);
            let got_std = ind::stddev(&scaled, p, 1.0, 0);
            let got_up = ind::boll_upper(&scaled, p, 2.0, 0);
            let got_lo = ind::boll_lower(&scaled, p, 2.0, 0);
            let got_bbw = ind::bbw(&scaled, p, 0);
            let got_rstd = kernels::rolling_std(&scaled, p, 1, 0);
            assert_scaled_bits("var", &got_var, &ref_var, exp, 2);
            assert_scaled_bits("stddev", &got_std, &ref_std, exp, 1);
            assert_scaled_bits("boll_upper", &got_up, &ref_up, exp, 1);
            assert_scaled_bits("boll_lower", &got_lo, &ref_lo, exp, 1);
            assert_scaled_bits("bbw", &got_bbw, &ref_bbw, exp, 0);
            assert_scaled_bits("rolling_std", &got_rstd, &ref_rstd, exp, 1);
            assert_scaled_bits("win_var_r", &window_values(&scaled, p, 2, window::WindowMetric::Var(1)), &ref_wvar_r, exp, 2);
            assert_scaled_bits("win_var_e", &window_values(&scaled, usize::MAX, 2, window::WindowMetric::Var(1)), &ref_wvar_e, exp, 2);
            assert_scaled_bits("win_std_e", &window_values(&scaled, usize::MAX, 2, window::WindowMetric::Std(1)), &ref_wstd_e, exp, 1);
            assert_scaled_bits("win_sem_e", &window_values(&scaled, usize::MAX, 2, window::WindowMetric::Sem(1)), &ref_wsem_e, exp, 1);

            // Row-by-row var_step and boll_band_step must agree bit-for-bit with batch.
            let mut vst = ind::var_state(&scaled[..p], p, 0).unwrap();
            let mut vnx = vst.clone();
            let mut bst = ind::boll_band_state(&scaled[..p], p, 0).unwrap();
            let mut bnx = bst.clone();
            for r in p..scaled.len() {
                let v = ind::var_step(&scaled, p, None, r, &vst, &mut vnx).unwrap();
                assert_eq!(v.to_bits(), got_var[r].to_bits(), "var_step exp={exp} row {r}");
                let s = ind::var_step(&scaled, p, Some(1.0), r, &vst, &mut vnx).unwrap();
                assert_eq!(s.to_bits(), got_std[r].to_bits(), "stddev_step exp={exp} row {r}");
                let u = ind::boll_band_step(&scaled, p, 2.0, ind::BollLine::Upper, r, &bst, &mut bnx).unwrap();
                assert_eq!(u.to_bits(), got_up[r].to_bits(), "boll_upper_step exp={exp} row {r}");
                std::mem::swap(&mut vst, &mut vnx);
                std::mem::swap(&mut bst, &mut bnx);
            }
        }

        // Transitions: Scaled -> Wide (span > 300 inside 400-bit band, then > 400 across
        // segment boundary) -> Scaled when spikes leave -> NaN gap -> Scaled again, plus
        // all-zero extreme segment and constant Scaled/Wide windows.
        let s600 = shift(1.3, 600);
        let s600b = shift(1.7, 600);
        let s250 = shift(1.1, 250);
        let s900 = shift(1.5, 900);
        let trans = [
            s600, s600b, s600, s600b, // Scaled at exp=600 (d^2 overflows -> activates amort at row 2)
            s250,                     // span 350 > 300 (fits 400-bit segment): Scaled -> Wide
            s900, s250, s900, s250,   // Wide across segment boundary
            s600, s600b, s600, s600b, // spikes leave: Wide -> Scaled
            f64::NAN,                 // NaN gap suspends clean amortized updates
            s600, s600b, s600, s600b, // clean again: rebuilds Scaled
            f64::NAN,                 // NaN gap before all-zero segment forces zero-segment rebuild
            0.0, 0.0, 0.0, 0.0,       // all-zero window after extreme segment
        ];
        let tp = 3usize;
        let t_var = ind::var(&trans, tp, 0);
        let t_std = ind::stddev(&trans, tp, 1.0, 0);
        let t_up = ind::boll_upper(&trans, tp, 2.0, 0);
        let mut vst = ind::var_state(&trans[..tp], tp, 0).unwrap();
        let mut vnx = vst.clone();
        let mut bst = ind::boll_band_state(&trans[..tp], tp, 0).unwrap();
        let mut bnx = bst.clone();
        for r in tp..trans.len() {
            let v = ind::var_step(&trans, tp, None, r, &vst, &mut vnx).unwrap();
            let s = ind::var_step(&trans, tp, Some(1.0), r, &vst, &mut vnx).unwrap();
            let u = ind::boll_band_step(&trans, tp, 2.0, ind::BollLine::Upper, r, &bst, &mut bnx).unwrap();
            if t_var[r].is_nan() {
                assert!(v.is_nan() && s.is_nan() && u.is_nan(), "row {r}");
            } else {
                assert_eq!(v.to_bits(), t_var[r].to_bits(), "trans var_step row {r}");
                assert_eq!(s.to_bits(), t_std[r].to_bits(), "trans stddev_step row {r}");
                assert_eq!(u.to_bits(), t_up[r].to_bits(), "trans boll_upper_step row {r}");
            }
            std::mem::swap(&mut vst, &mut vnx);
            std::mem::swap(&mut bst, &mut bnx);
        }
    }

    #[test]
    fn correl_persistent_wide_recovery_stays_linear_and_matches_step() {
        use volas_numeric::ieee::shift;
        let s = shift(1.0, 600);

        // Persistent zero correlation with overflowing squares: must stay linear.
        let zx: Vec<f64> = (0..N).map(|i| if i % 2 == 0 { s } else { -s }).collect();
        let zy: Vec<f64> = (0..N).map(|i| if (i / 2) % 2 == 0 { s } else { -s }).collect();
        let (out, used) = measure_work(BUDGET, || ind::correl(&zx, &zy, W, 0));
        assert!(out[W - 1..].iter().all(|&v| v.to_bits() == 0.0_f64.to_bits()), "zero correl used={used}");

        // Persistent 3-word inexact shifted sums inside narrow (<= 300-bit) span: must stay linear.
        let trio = [shift(1.0, 600), shift(1.0, 500), shift(1.0, 400)];
        let tx: Vec<f64> = (0..N).map(|i| trio[i % 3]).collect();
        let ty: Vec<f64> = (0..N).map(|i| trio[(i + 1) % 3]).collect();
        let (out, used) = measure_work(BUDGET, || ind::correl(&tx, &ty, W, 0));
        assert!(out[W - 1..].iter().all(|v| v.is_finite()), "three-word correl used={used}");

        // Bit-identical batch vs step on zero-correl, three-word narrow span, and alternating windows.
        let small_cases: [(&str, Vec<f64>, Vec<f64>, usize); 3] = [
            (
                "zero",
                [s, -s, s, -s, s, -s, s, -s].to_vec(),
                [s, s, -s, -s, s, s, -s, -s].to_vec(),
                4,
            ),
            (
                "three_word",
                (0..10).map(|i| trio[i % 3]).collect(),
                (0..10).map(|i| trio[(i + 1) % 3]).collect(),
                4,
            ),
            (
                "alternating_zero_and_nonzero",
                vec![s, -s, s, -s, 2.0 * s, -s, s, -s, 2.0 * s],
                vec![s, s, -s, -s, 2.0 * s, s, -s, -s, 2.0 * s],
                4,
            ),
        ];
        for (label, xs, ys, p) in small_cases {
            let batch = ind::correl(&xs, &ys, p, 0);
            let mut st = ind::correl_state(&xs[..p - 1], &ys[..p - 1], p, 0).unwrap();
            let mut nx = st.clone();
            for (r, &want) in batch.iter().enumerate().skip(p - 1) {
                let got = ind::correl_step(&xs, &ys, p, r, &st, &mut nx).unwrap();
                assert_eq!(got.to_bits(), want.to_bits(), "{label} row {r}");
                std::mem::swap(&mut st, &mut nx);
            }
        }
    }

    #[test]
    fn wide_accumulator_checkpoint_publication_stays_linear_and_matches_step() {
        use crate::pass::KernelPass;
        use volas_numeric::ieee::shift;

        let s = shift(1.0, 600);
        let alt: Vec<f64> = (0..N).map(|i| if i % 2 == 0 { s } else { -s }).collect();
        let alt_y: Vec<f64> = (0..N).map(|i| if (i / 2) % 2 == 0 { s } else { -s }).collect();
        let all_marks: Vec<usize> = (1..=N).collect();
        let periodic_marks: Vec<usize> = (512..=N).step_by(512).collect();

        for marks in [&all_marks, &periodic_marks] {
            let (pass, used) = measure_work(BUDGET, || {
                KernelPass::run_marked(marks, |st| volas_core::Column::f64(ind::stddev_pass(&alt, W, 1.0, 0, st))).unwrap()
            });
            assert_eq!(pass.values.get_f64(N - 1), s, "stddev marks={} used={used}", marks.len());

            let (pass, used) = measure_work(BUDGET, || {
                KernelPass::run_marked(marks, |st| volas_core::Column::f64(ind::var_pass(&alt, W, 0, st))).unwrap()
            });
            assert_eq!(pass.values.get_f64(N - 1), f64::INFINITY, "var marks={} used={used}", marks.len());

            let (pass, used) = measure_work(BUDGET, || {
                KernelPass::run_marked(marks, |st| volas_core::Column::f64({
                    ind::boll_band_pass(&alt, W, 2.0, ind::BollLine::Upper, 0, st)
                }))
                .unwrap()
            });
            assert!(pass.values.get_f64(N - 1).is_finite(), "boll marks={} used={used}", marks.len());

            let (pass, used) = measure_work(BUDGET, || {
                KernelPass::run_marked(marks, |st| volas_core::Column::f64(ind::correl_pass(&alt, &alt_y, W, 0, st))).unwrap()
            });
            assert_eq!(pass.values.get_f64(N - 1), 0.0, "correl marks={} used={used}", marks.len());
        }

        // Beta with overflowing shifted return squares and every-row checkpoint marks.
        let bx: Vec<f64> = (0..N)
            .map(|i| if i % 2 == 0 { 1e-100 } else { (1.0 + (i % 7) as f64 * 0.25) * 1e100 })
            .collect();
        let by = base_series(N, 1);
        let (pass, used) = measure_work(BUDGET, || {
            KernelPass::run_marked(&all_marks, |st| volas_core::Column::f64(ind::beta_pass(&bx, &by, W, 0, st))).unwrap()
        });
        assert!(pass.values.get_f64(N - 1).is_finite(), "beta marks used={used}");

        // Bit-for-bit checkpoint states and resumed values across all three slide orders,
        // covering overflowing squares, 3-word finite sums, and overflow-then-cancel sums.
        let bits = |v: &[f64]| -> Vec<u64> {
            v.iter().map(|x| if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits() }).collect()
        };
        let p = 4usize;
        let small_x = [s, -s, s, -s, s, 1e35, 1e20, 1.3, 1e308, 1e308, -1e308, 2.0];
        let small_y = [s, s, -s, -s, s, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let small_marks: Vec<usize> = (1..small_x.len()).collect();

        let vp = KernelPass::run_marked(&small_marks, |st| volas_core::Column::f64(ind::var_pass(&small_x, p, 0, st))).unwrap();
        for m in 1..=small_x.len() {
            let got = if m == small_x.len() {
                vp.after.as_slice()
            } else if m + 1 == small_x.len() {
                vp.before.as_slice()
            } else {
                vp.points.at(m).unwrap()
            };
            let want = ind::var_state(&small_x[..m], p, 0).unwrap();
            assert_eq!(bits(got), bits(&want), "var checkpoint state at {m}");
        }

        let bp = KernelPass::run_marked(&small_marks, |st| volas_core::Column::f64({
            ind::boll_band_pass(&small_x, p, 2.0, ind::BollLine::Upper, 0, st)
        }))
        .unwrap();
        for m in 1..=small_x.len() {
            let got = if m == small_x.len() {
                bp.after.as_slice()
            } else if m + 1 == small_x.len() {
                bp.before.as_slice()
            } else {
                bp.points.at(m).unwrap()
            };
            let want = ind::boll_band_state(&small_x[..m], p, 0).unwrap();
            assert_eq!(bits(got), bits(&want), "boll checkpoint state at {m}");
        }

        let cp = KernelPass::run_marked(&small_marks, |st| volas_core::Column::f64({
            ind::correl_pass(&small_x, &small_y, p, 0, st)
        }))
        .unwrap();
        for m in 1..=small_x.len() {
            let got = if m == small_x.len() {
                cp.after.as_slice()
            } else if m + 1 == small_x.len() {
                cp.before.as_slice()
            } else {
                cp.points.at(m).unwrap()
            };
            let want = ind::correl_state(&small_x[..m], &small_y[..m], p, 0).unwrap();
            assert_eq!(bits(got), bits(&want), "correl checkpoint state at {m}");
        }

        let b_small_x = [1e-100, 1e100, 1e-100, 2e100, 1e-100, 3e100, 1e-100, 4e100, 1.0, 2.0];
        let b_small_y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let b_marks: Vec<usize> = (1..b_small_x.len()).collect();
        let betap = KernelPass::run_marked(&b_marks, |st| volas_core::Column::f64({
            ind::beta_pass(&b_small_x, &b_small_y, p, 0, st)
        }))
        .unwrap();
        for m in 1..=b_small_x.len() {
            let got = if m == b_small_x.len() {
                betap.after.as_slice()
            } else if m + 1 == b_small_x.len() {
                betap.before.as_slice()
            } else {
                betap.points.at(m).unwrap()
            };
            let want = ind::beta_state(&b_small_x[..m], &b_small_y[..m], p, 0).unwrap();
            assert_eq!(bits(got), bits(&want), "beta checkpoint state at {m}");
        }
    }

    #[test]
    fn linreg_lossless_subnormal_scaling_stays_linear() {
        let a = 2.0_f64.powi(1023);
        let data: Vec<f64> = (0..N).map(|i| if i % 4 == 2 { 1.0 } else { a }).collect();
        let (out, used) = measure_work(BUDGET, || ind::linearreg(&data, W, 0));
        assert!(out[W - 1..].iter().all(|v| v.is_finite()), "linreg subnormal-scaled used={used}");
    }

    #[test]
    fn window_var_recovery_is_prefix_invariant() {
        use volas_numeric::ieee::shift;
        let base: Vec<f64> = (0..24)
            .map(|i| {
                let t = i as f64;
                shift(64.1 + (t * 0.73).sin() * 4.3 + (t * 0.29).cos() * 2.7, 600)
            })
            .collect();
        for end in 5..=base.len() {
            let prefix = &base[..end];
            let mut ext = prefix.to_vec();
            ext.push(1.0);
            let short = window_values(prefix, 5, 2, window::WindowMetric::Var(1));
            let long = window_values(&ext, 5, 2, window::WindowMetric::Var(1));
            assert_eq!(
                short[end - 1].to_bits(),
                long[end - 1].to_bits(),
                "window::var prefix invariance at end={end}"
            );
        }
    }
}

#[path = "window_regressions.rs"]
mod window_regressions;

#[cfg(test)]
mod remainder;

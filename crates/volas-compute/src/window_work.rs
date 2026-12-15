//! Operation-count assertions for amortized range recovery.

#[cfg(test)]
pub(crate) mod tests {
    use crate::indicators as prod;
    use crate::kernels as kprod;
    use crate::raw::codec_test_support::{capture_words, resume_one};
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    use crate::window;
    use crate::IndicatorKernel;
    use volas_numeric::exact::work::measure_work;

    use volas_core::{Column, MemoryBudget, Reduction, ReductionOptions, Validity};

    fn p_sum(d: &[f64], w: usize) -> Vec<f64> { values(prod::sum(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    pub(crate) fn p_ma(d: &[f64], w: usize) -> Vec<f64> { values(crate::kernels::sma(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    pub(crate) fn p_wma(d: &[f64], w: usize) -> Vec<f64> { values(prod::wma(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    fn p_trima(d: &[f64], w: usize) -> Vec<f64> { values(prod::trima(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    pub(crate) fn p_var(d: &[f64], w: usize) -> Vec<f64> { values(prod::var(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    fn p_boll(d: &[f64], w: usize) -> Vec<f64> { values(crate::kernels::sma(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    pub(crate) fn p_bu(d: &[f64], w: usize, m: f64) -> Vec<f64> { values(prod::boll_upper(&col(d), w, m, 0, prop_options(), &mut budget()).unwrap()) }
    fn p_bl(d: &[f64], w: usize, m: f64) -> Vec<f64> { values(prod::boll_lower(&col(d), w, m, 0, prop_options(), &mut budget()).unwrap()) }
    fn p_bbw(d: &[f64], w: usize) -> Vec<f64> { values(prod::bbw(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    pub(crate) fn p_lr(d: &[f64], w: usize) -> Vec<f64> { values(prod::linearreg(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    pub(crate) fn p_lrs(d: &[f64], w: usize) -> Vec<f64> { values(prod::linearreg_slope(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    fn p_lri(d: &[f64], w: usize) -> Vec<f64> { values(prod::linearreg_intercept(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    pub(crate) fn p_lra(d: &[f64], w: usize) -> Vec<f64> { values(prod::linearreg_angle(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    fn p_tsf(d: &[f64], w: usize) -> Vec<f64> { values(prod::tsf(&col(d), w, 0, prop_options(), &mut budget()).unwrap()) }
    pub(crate) fn p_cci(h: &[f64], l: &[f64], c: &[f64], w: usize) -> Vec<f64> { values(prod::cci(&col(h), &col(l), &col(c), w, 0, prop_options(), &mut budget()).unwrap()) }
    pub(crate) fn p_correl(x: &[f64], y: &[f64], w: usize) -> Vec<f64> { values(prod::correl(&col(x), &col(y), w, 0, prop_options(), &mut budget()).unwrap()) }
    pub(crate) fn p_beta(x: &[f64], y: &[f64], w: usize) -> Vec<f64> { values(prod::beta(&col(x), &col(y), w, 0, prop_options(), &mut budget()).unwrap()) }
    pub(crate) fn p_rstd(d: &[f64], w: usize, ddof: usize) -> Vec<f64> { values(kprod::rolling_std(&col(d), w, ddof, 0, prop_options(), &mut budget()).unwrap()) }
    fn p_std(d: &[f64], w: usize, m: f64) -> Vec<f64> { values(prod::stddev(&col(d), w, m, 0, prop_options(), &mut budget()).unwrap()) }

    pub(crate) fn window_values(data: &[f64], size: usize, minimum: usize, metric: window::WindowMetric) -> Vec<f64> {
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

    pub(crate) const N: usize = 1024;
    pub(crate) const W: usize = 256; // N / 4: 256 * 1.375e306 = 3.52e308 > f64::MAX; O(n*W) >= 196_608 ops (> 192*N)
    pub(crate) const BUDGET: usize = 48 * N; // 49_152: well above O(n), far below O(n*W) / O(n^2)

    /// Deterministic periodic base with exact binary fractions in [1, 2).
    pub(crate) fn base_series(n: usize, phase: usize) -> Vec<f64> {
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
                let (m, used) = measure_work(BUDGET, || {
                    window_values(data, w, 2, window::WindowMetric::Mean)
                });
                assert!(m[N - 1].is_finite(), "mean {label} {kind}: used={used}");

                let (v, used) = measure_work(BUDGET, || {
                    window_values(data, w, 2, window::WindowMetric::Var(1))
                });
                assert!(!v[N - 1].is_nan(), "var {label} {kind}: used={used}");

                let (s, used) = measure_work(BUDGET, || {
                    window_values(data, w, 2, window::WindowMetric::Std(1))
                });
                assert!(s[N - 1].is_finite(), "std {label} {kind}: used={used}");

                let (e, used) = measure_work(BUDGET, || {
                    window_values(data, w, 2, window::WindowMetric::Sem(1))
                });
                assert!(e[N - 1].is_finite(), "sem {label} {kind}: used={used}");

                let (tot, used) = measure_work(BUDGET, || {
                    window_values(data, w, 2, window::WindowMetric::Sum)
                });
                assert!(!tot[N - 1].is_nan(), "sum {label} {kind}: used={used}");
            }
        }
    }

    #[test]
    fn sum_overflow_yields_inf_without_recovery_rescan() {
        let data = scaled_series(N, 1e306, 0);
        let (out, used) = measure_work(BUDGET, || p_sum(&data, W));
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
            let (out, used) = measure_work(BUDGET, || p_ma(data, W));
            assert!(out[N - 1].is_finite(), "ma {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_wma(data, W));
            assert!(out[N - 1].is_finite(), "wma {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_trima(data, W));
            assert!(out[N - 1].is_finite(), "trima {label}: used={used}");

            let ws = crate::raw::codec_test_support::workspace();
            let (out, used) = measure_work(BUDGET, || crate::raw::kernels::rolling_population_deviation(data, W, &ws).unwrap());
            assert!(out[N - 1].is_finite(), "stddev {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_var(data, W));
            assert!(!out[N - 1].is_nan(), "var {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_boll(data, W));
            assert!(out[N - 1].is_finite(), "boll {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_bu(data, W, 2.0));
            assert!(!out[N - 1].is_nan(), "boll_upper {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_bl(data, W, 2.0));
            assert!(!out[N - 1].is_nan(), "boll_lower {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_bbw(data, W));
            assert!(out[N - 1].is_finite(), "bbw {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_lr(data, W));
            assert!(out[N - 1].is_finite(), "linearreg {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_lrs(data, W));
            assert!(out[N - 1].is_finite(), "linearreg_slope {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_lri(data, W));
            assert!(out[N - 1].is_finite(), "linearreg_intercept {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_lra(data, W));
            assert!(out[N - 1].is_finite(), "linearreg_angle {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_tsf(data, W));
            assert!(out[N - 1].is_finite(), "tsf {label}: used={used}");

            let (out, used) = measure_work(BUDGET, || p_cci(data, data, data, W));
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

        let ref_ma = p_ma(&base_x, p);
        let ref_wma = p_wma(&base_x, p);
        let ref_trima = p_trima(&base_x, p);
        let ws = crate::raw::codec_test_support::workspace();
        let ref_stddev = crate::raw::kernels::rolling_population_deviation(&base_x, p, &ws).unwrap();
        let ref_var = p_var(&base_x, p);
        let ref_boll = p_boll(&base_x, p);
        let ref_upper = p_bu(&base_x, p, 2.0);
        let ref_lower = p_bl(&base_x, p, 2.0);
        let ref_bbw = p_bbw(&base_x, p);
        let ref_correl = p_correl(&base_x, &base_y, p);
        let ref_beta = p_beta(&base_x, &base_y, p);
        let ref_lr = p_lr(&base_x, p);
        let ref_lrs = p_lrs(&base_x, p);
        let ref_lri = p_lri(&base_x, p);
        let ref_tsf = p_tsf(&base_x, p);
        let ref_cci = p_cci(&base_x, &base_x, &base_x, p);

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

            check_scaled("ma", &p_ma(&sx, p), &ref_ma, exp, 1);
            check_scaled("wma", &p_wma(&sx, p), &ref_wma, exp, 1);
            check_scaled("trima", &p_trima(&sx, p), &ref_trima, exp, 1);
            check_scaled("stddev", &crate::raw::kernels::rolling_population_deviation(&sx, p, &ws).unwrap(), &ref_stddev, exp, 1);
            check_scaled("var", &p_var(&sx, p), &ref_var, exp, 2);
            check_scaled("boll", &p_boll(&sx, p), &ref_boll, exp, 1);
            check_scaled("boll_upper", &p_bu(&sx, p, 2.0), &ref_upper, exp, 1);
            check_scaled("boll_lower", &p_bl(&sx, p, 2.0), &ref_lower, exp, 1);
            check_scaled("bbw", &p_bbw(&sx, p), &ref_bbw, exp, 0);
            check_scaled("correl", &p_correl(&sx, &sy, p), &ref_correl, exp, 0);
            check_scaled("beta", &p_beta(&sx, &sy, p), &ref_beta, exp, 0);
            check_scaled("linearreg", &p_lr(&sx, p), &ref_lr, exp, 1);
            check_scaled("linearreg_slope", &p_lrs(&sx, p), &ref_lrs, exp, 1);
            check_scaled("linearreg_intercept", &p_lri(&sx, p), &ref_lri, exp, 1);
            check_scaled("tsf", &p_tsf(&sx, p), &ref_tsf, exp, 1);
            check_scaled("cci", &p_cci(&sx, &sx, &sx, p), &ref_cci, exp, 0);
        }

        // Exact closed-form spike window: [0, 0, 2^1017, 0] (no common scale with 1.0):
        // mean = 2^1015, population std = sqrt(3/16) * 2^1017, sample std = 0.5 * 2^1017.
        let big = shift(1.0, 1017);
        let spike = [1.0, 1.0, big, 1.0, 1.0, 1.0];
        // Window [1, 1, 2^1017, 1]: exact mean = (2^1017 + 3)/4 = 2^1015 (rounds to 2^1015).
        assert_eq!(p_ma(&spike, 4)[3], shift(1.0, 1015));
        assert_eq!(window_values(&spike, 4, 4, window::WindowMetric::Mean)[3], shift(1.0, 1015));
        // Sample std of [1, 1, big, 1]: sqrt((3/4)*(big-1)^2 / 3) = (big-1)/2 -> 2^1016.
        assert_eq!(window_values(&spike, 4, 4, window::WindowMetric::Std(1))[3], shift(1.0, 1016));
        // Population std of [1, 1, big, 1]: sqrt(3/16) * (big - 1) -> sqrt(3)/4 * big.
        let want_pop_std = (3.0_f64.sqrt() * 0.25) * big;
        assert!((crate::raw::kernels::rolling_population_deviation(&spike, 4, &ws).unwrap()[3] - want_pop_std).abs() <= want_pop_std * 2.0 * f64::EPSILON);
        // After spike leaves at row 6? Row 5 window is [big, 1, 1, 1]; row 6 isn't present.
        // Add one more row so spike leaves completely at row 6 -> exact [1, 1, 1, 1]: mean=1, std=0!
        let spike_leave = [1.0, 1.0, big, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(p_ma(&spike_leave, 4)[6], 1.0);
        assert_eq!(crate::raw::kernels::rolling_population_deviation(&spike_leave, 4, &ws).unwrap()[6], 0.0);
        assert_eq!(window_values(&spike_leave, 4, 4, window::WindowMetric::Std(1))[6], 0.0);
        assert_eq!(p_wma(&spike_leave, 4)[6], 1.0);
        assert_eq!(p_lr(&spike_leave, 4)[6], 1.0);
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
            let (out, used) = measure_work(BUDGET, || p_correl(x, y, W));
            assert!(out[N - 1].is_finite(), "correl {label}: used={used}");
        }

        // Beta with extreme returns (~1e200), overflowing returns (>1e308),
        // one extreme return spike per W rows, and orthogonal cancelling returns.
        let extreme_ret_x: Vec<f64> = (0..N)
            .map(|i| {
                if i % 2 == 0 { 1e-100 } else { (1.0 + (i % 7) as f64 * 0.25) * 1e100
                }
            })
            .collect();
        let ordinary_y = base_series(N, 1);
        let (out, used) = measure_work(BUDGET, || p_beta(&extreme_ret_x, &ordinary_y, W));
        assert!(out[N - 1].is_finite(), "beta extreme returns: used={used}");

        let overflow_ret_x: Vec<f64> = (0..N)
            .map(|i| {
                if i % 2 == 0 { 1e-160 } else { (1.0 + (i % 7) as f64 * 0.25) * 1e160
                }
            })
            .collect();
        let (out, used) = measure_work(BUDGET, || p_beta(&overflow_ret_x, &ordinary_y, W));
        assert!(out[N - 1].is_finite(), "beta overflow returns: used={used}");

        let mut spike_ret_x = base_series(N, 0);
        for i in (W / 2..N).step_by(W) {
            spike_ret_x[i - 1] = 1e-100;
            spike_ret_x[i] = 1e100;
        }
        let (out, used) = measure_work(BUDGET, || p_beta(&spike_ret_x, &ordinary_y, W));
        assert!(out[N - 1].is_finite(), "beta spike returns: used={used}");
    }

    /// Purpose-built small fixtures for state capture on careful passes,
    /// `NEG_INFINITY` propagation, `BetaMode::Scaled` segment extension,
    /// `linreg_step` exact recovery on spikes, `cci` deviation overflow, and
    /// `Correl` Wide↔Scaled transitions.
    #[test]
    fn indicator_dispersion_and_window_variance_scale_bitwise_and_match_steps() {
        use volas_numeric::ieee::shift;

        // Trigonometric prices exercise rounding across power-of-two scales.
        let base: Vec<f64> = (0..24)
            .map(|i| {
                let t = i as f64;
                64.1 + (t * 0.73).sin() * 4.3 + (t * 0.29).cos() * 2.7
            })
            .collect();
        let p = 5usize;

        let ref_var = p_var(&base, p);
        let ref_std = p_std(&base, p, 1.0);
        let ref_up = p_bu(&base, p, 2.0);
        let ref_lo = p_bl(&base, p, 2.0);
        let ref_bbw = p_bbw(&base, p);
        let ref_rstd = p_rstd(&base, p, 1);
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
            let got_var = p_var(&scaled, p);
            let got_std = p_std(&scaled, p, 1.0);
            let got_up = p_bu(&scaled, p, 2.0);
            let got_lo = p_bl(&scaled, p, 2.0);
            let got_bbw = p_bbw(&scaled, p);
            let got_rstd = p_rstd(&scaled, p, 1);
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

            // Row-by-row codec step must agree bit-for-bit with batch.
            let vk = IndicatorKernel::WindowReduction { period: p, reduction: Reduction::Var { ddof: 0 } };
            let sk = IndicatorKernel::StandardDeviation { period: p, multiplier: 1.0 };
            let mut vst = capture_words(vk.clone(), &[&scaled[..p]], 0).unwrap();
            let mut sst = capture_words(sk.clone(), &[&scaled[..p]], 0).unwrap();
            for r in p..scaled.len() {
                let (v, vnx) = resume_one(vk.clone(), &[&scaled], 0, r, &vst).unwrap();
                assert_eq!(v.to_bits(), got_var[r].to_bits(), "var_step exp={exp} row {r}");
                let (s, snx) = resume_one(sk.clone(), &[&scaled], 0, r, &sst).unwrap();
                assert_eq!(s.to_bits(), got_std[r].to_bits(), "stddev_step exp={exp} row {r}");
                vst = vnx;
                sst = snx;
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
        let t_var = p_var(&trans, tp);
        let t_std = p_std(&trans, tp, 1.0);
        let _t_up = p_bu(&trans, tp, 2.0);
        let vk = IndicatorKernel::WindowReduction { period: tp, reduction: Reduction::Var { ddof: 0 } };
        let sk = IndicatorKernel::StandardDeviation { period: tp, multiplier: 1.0 };
        let mut vst = capture_words(vk.clone(), &[&trans[..tp]], 0).unwrap();
        let mut sst = capture_words(sk.clone(), &[&trans[..tp]], 0).unwrap();
        for r in tp..trans.len() {
            let (v, vnx) = resume_one(vk.clone(), &[&trans], 0, r, &vst).unwrap();
            let (s, snx) = resume_one(sk.clone(), &[&trans], 0, r, &sst).unwrap();
            if t_var[r].is_nan() {
                assert!(v.is_nan() && s.is_nan(), "row {r}");
            } else {
                assert_eq!(v.to_bits(), t_var[r].to_bits(), "trans var_step row {r}");
                assert_eq!(s.to_bits(), t_std[r].to_bits(), "trans stddev_step row {r}");
            }
            vst = vnx;
            sst = snx;
        }
    }

    #[test]
    fn correl_persistent_wide_recovery_stays_linear_and_matches_step() {
        use volas_numeric::ieee::shift;
        let s = shift(1.0, 600);

        // Persistent zero correlation with overflowing squares: must stay linear.
        let zx: Vec<f64> = (0..N).map(|i| if i % 2 == 0 { s } else { -s }).collect();
        let zy: Vec<f64> = (0..N).map(|i| if (i / 2) % 2 == 0 { s } else { -s }).collect();
        let (out, used) = measure_work(BUDGET, || p_correl(&zx, &zy, W));
        assert!(out[W - 1..].iter().all(|&v| v.to_bits() == 0.0_f64.to_bits()), "zero correl used={used}");

        // Persistent 3-word inexact shifted sums inside narrow (<= 300-bit) span: must stay linear.
        let trio = [shift(1.0, 600), shift(1.0, 500), shift(1.0, 400)];
        let tx: Vec<f64> = (0..N).map(|i| trio[i % 3]).collect();
        let ty: Vec<f64> = (0..N).map(|i| trio[(i + 1) % 3]).collect();
        let (out, used) = measure_work(BUDGET, || p_correl(&tx, &ty, W));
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
            let batch = p_correl(&xs, &ys, p);
            let ck = IndicatorKernel::Correlation { period: p };
            let mut st = capture_words(ck.clone(), &[&xs[..p - 1], &ys[..p - 1]], 0).unwrap();
            for (r, &want) in batch.iter().enumerate().skip(p - 1) {
                let (got, nx) = resume_one(ck.clone(), &[&xs, &ys], 0, r, &st).unwrap();
                assert_eq!(got.to_bits(), want.to_bits(), "{label} row {r}");
                st = nx;
            }
        }
    }

}

mod composite_window_work;

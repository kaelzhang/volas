//! A moving-average stage stepped one row at a time from its initial state — through its
//! warm-up, its seed and its steady recursion — gives the batch average bit for bit, by
//! both its own step and its step over a series produced one row at a time; on ordinary
//! prices and on prices whose changes overflow (KAMA's wide efficiency, its inexact
//! change sums). The KAMA period bank continues every period of such prices as that
//! period's own batch average over its rows does.

use crate::raw::raw_tests::kernel_contract_matrix::{initial_with_retained_prices, step_with_retained_prices};
use crate::raw::indicators as ind;

fn ordinary() -> Vec<f64> {
    (0..80).map(|i| 100.0 + (i as f64 * 0.37).sin() * 5.0 + (i % 7) as f64).collect()
}

/// Prices whose changes overflow and whose change sums lose exactness.
fn extreme() -> Vec<f64> {
    (0..80).map(|i| match i % 5 {
        0 => 1.5e308,
        1 => -1.5e308,
        2 => 1.0 + i as f64,
        3 => 1e-300,
        _ => 7e307,
    }).collect()
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[test]
fn every_stage_steps_to_its_batch_average() {
    let mut faults = Vec::new();
    for (name, data) in [("ordinary", ordinary()), ("extreme", extreme())] {
        for matype in 0..=8 {
            for period in [2, 3, 5] {
                let stage = ind::MaStage::new(period, matype).unwrap();
                let want = crate::raw::indicators::test_support::values(
                    crate::indicators::generic_ma(
                        &crate::raw::indicators::test_support::col(&data),
                        period,
                        matype,
                        0,
                        crate::raw::indicators::test_support::prop_options(),
                        &mut crate::raw::indicators::test_support::budget(),
                    ).unwrap(),
                );
                let term = |i: usize| data[i];
                let (mut own, mut chained) = (stage.initial(data.len(), 0).unwrap(), initial_with_retained_prices(&stage, data.len(), 0).unwrap());
                let spill = volas_numeric::SpillBudget::new(1 << 20);
                for row in 0..data.len() {
                    let mut next = vec![0.0; own.len()];
                    let got = stage.step(row, term, &own, &mut next, &spill).unwrap();
                    if !got.is_some_and(|v| same(v, want[row])) {
                        faults.push(format!("{name} ma({period}, {matype}).step at {row}: {got:?} != {}", want[row]));
                        break;
                    }
                    own = next;
                    let mut next = vec![0.0; chained.len()];
                    let got = step_with_retained_prices(&stage, row, data[row], &chained, &mut next, &spill).unwrap();
                    if !got.is_some_and(|v| same(v, want[row])) {
                        faults.push(format!("{name} ma({period}, {matype}).step_chained at {row}: {got:?} != {}", want[row]));
                        break;
                    }
                    chained = next;
                }
            }
        }
    }
    assert!(faults.is_empty(), "{} stage step(s) left the batch average:\n{}", faults.len(), faults.join("\n"));
}



mod column_admission {
    use crate::IndicatorOptions;
    use crate::raw::indicators as raw;
    use volas_core::VolasError;
    use super::super::window_recovery_admission::{check_bits, workspace};

    #[test]
    fn recursive_ppo_identity_stage_admits_value_pass_against_workspace() {
        let ppo = raw::RecursivePpo::new(1, 2, 1).unwrap();
        let ([fast, _slow], _) = ppo.stages();
        let prices: Vec<f64> = (1..=16).map(|i| i as f64 * 1.25).collect();
        let line_bytes = (prices.len() * size_of::<f64>()) as u64;

        assert!(
            matches!(
                fast.pass(&prices, &workspace(line_bytes - 1)),
                Err(VolasError::Memory(_))
            ),
            "identity stage in value-only pass must admit its copy against workspace"
        );
        let admitted = fast.pass(&prices, &workspace(line_bytes))
            .expect("exact workspace must admit identity stage")
            .unwrap();
        check_bits(&admitted, &prices);

        let expected = ppo.pass(&prices, 0, true, &workspace(1 << 20)).unwrap();
        let got = ppo.pass(&prices, 0, true, &workspace(2 * line_bytes))
            .expect("two-line workspace must admit RecursivePpo(1, 2, 1)");
        check_bits(&got, &expected);
    }

    #[test]
    fn recursive_value_pass_admits_nan_rows_gather_and_scatter() {
        // Leading NaN prefix with a kernel that does not skip leading NaNs (KAMA):
        // compute_in allocates only the suffix (4 * 8 = 32 B), while scatter grows to full length (6 * 8 = 48 B).
        let leading = [f64::NAN, f64::NAN, 10.0, 12.0, 11.0, 14.0];
        let kama = raw::MaStage::new(2, 6).unwrap();
        let suffix_bytes = (4 * size_of::<f64>()) as u64;
        let full_bytes = (leading.len() * size_of::<f64>()) as u64;
        assert!(
            matches!(
                kama.pass(&leading, &workspace(suffix_bytes)),
                Err(VolasError::Memory(_))
            ),
            "value-only pass must admit try_scatter growth against workspace"
        );
        let expected_leading = kama.pass(&leading, &workspace(1 << 20)).unwrap().unwrap();
        let got_leading = kama.pass(&leading, &workspace(full_bytes + 80))
            .expect("full-length workspace must admit leading-NaN scatter")
            .unwrap();
        check_bits(&got_leading, &expected_leading);

        // Interior NaN forces NaNRows::Kept (try_of + try_gather + try_scatter).
        let sparse = [10.0, f64::NAN, 12.0, 13.0, f64::NAN, 15.0, 16.0, 17.0];
        let ema = raw::MaStage::new(2, 1).unwrap();
        assert!(
            matches!(
                ema.pass(&sparse, &workspace(0)),
                Err(VolasError::Memory(_))
            ),
            "value-only pass must admit NaNRows::try_of against workspace"
        );
        let expected_sparse = ema.pass(&sparse, &workspace(1 << 20)).unwrap().unwrap();
        let got_sparse = ema.pass(&sparse, &workspace(4096))
            .expect("generous workspace must admit sparse value-only pass")
            .unwrap();
        check_bits(&got_sparse, &expected_sparse);
    }

    #[test]
    fn ichimoku_senkou_admits_suffix_buffer_against_budget() {
        use volas_core::{Column, MemoryBudget};
        let n = 64;
        let high_v: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.3).sin() * 5.0 + 2.0).collect();
        let low_v: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.3).sin() * 5.0 - 2.0).collect();
        let close_v: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.3).sin() * 5.0).collect();
        let (high, low, close) = (
            Column::f64(high_v.clone()),
            Column::f64(low_v.clone()),
            Column::f64(close_v.clone()),
        );
        let opts = IndicatorOptions::default();

        // Measure exact budget consumed by SenkouB with small senkou_b (suffix = 32 B)
        // vs large senkou_b = w (suffix = w * 16 = 512 B) while keeping lookback < n.
        let w = 32;
        let mut probe = MemoryBudget::with_cap(Some(1 << 20));
        let _ = crate::indicators::ichimoku(&high, &low, &close, 8, 16, w, crate::indicators::IchimokuLine::SenkouB, 0, opts, &mut probe).unwrap();
        let base_output = probe.limit() - probe.remaining();

        // Budget that covers output + 1 * n * 8 + overhead (single-allocation `dense_output`),
        // but NOT the w * 16 = 512 B van Herk suffix buffer.
        let line = (n * size_of::<f64>()) as u64;
        let tight_b = base_output as u64 + line + 256;
        let mut budget_b = MemoryBudget::with_cap(Some(tight_b));
        assert!(
            matches!(
                crate::indicators::ichimoku(&high, &low, &close, 8, 16, w, crate::indicators::IchimokuLine::SenkouB, 0, opts, &mut budget_b),
                Err(VolasError::Memory(_))
            ),
            "ichimoku SenkouB must admit van Herk suffix buffer against budget"
        );

        // Same for SenkouA with kijun = w (3 scratch lines + output + w * 16 suffix).
        let tight_a = base_output as u64 + 3 * line + 256;
        let mut budget_a = MemoryBudget::with_cap(Some(tight_a));
        assert!(
            matches!(
                crate::indicators::ichimoku(&high, &low, &close, 8, w, w, crate::indicators::IchimokuLine::SenkouA, 0, opts, &mut budget_a),
                Err(VolasError::Memory(_))
            ),
            "ichimoku SenkouA must admit van Herk suffix buffer against budget"
        );

        // Generous budget must succeed and match raw::ichimoku_with_workspace bit-for-bit.
        for (line_kind, tenkan, kijun, sb) in [
            (crate::indicators::IchimokuLine::SenkouA, 8, 16, 32),
            (crate::indicators::IchimokuLine::SenkouB, 8, 16, 32),
        ] {
            let mut generous = MemoryBudget::with_cap(Some(1 << 20));
            let col = crate::indicators::ichimoku(&high, &low, &close, tenkan, kijun, sb, line_kind, 0, opts, &mut generous).unwrap();
            let got: Vec<f64> = (0..n).map(|i| if col.is_valid(i) { col.get_f64(i) } else { f64::NAN }).collect();
            let expected = raw::ichimoku_with_workspace(&high_v, &low_v, &close_v, tenkan, kijun, sb, line_kind, false, &workspace(1 << 20)).unwrap();
            check_bits(&got, &expected);
        }
    }

}

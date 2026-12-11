//! Term/window owners also cover kernels whose NaN propagation was implicit IEEE math.
use crate::raw::indicators as ind;

fn outputs(o: &[f64], h: &[f64], l: &[f64], c: &[f64], v: &[f64]) -> Vec<Vec<f64>> {
    let mut out = vec![
        ind::alma(c, 5, 0.85, 6.0), ind::swma(c), ind::hma(c, 1, 0),
        ind::avgprice(o, h, l, c), ind::medprice(h, l), ind::typprice(h, l, c),
        ind::wclprice(h, l, c), ind::bop(o, h, l, c), ind::change(c, 2),
        ind::iii(h, l, c, v), ind::emv(h, l, v, 5, 0), ind::kst(c, 0),
        ind::coppock(c, 5, 14, 11, 0), ind::wvad(o, h, l, c, v, 5, 0),
        ind::ichimoku_with_workspace(h, l, c, 9, 26, 52, ind::IchimokuLine::Chikou, false, None).unwrap(),
    ];
    let inc_col = crate::indicators::increase(
        &volas_core::Column::f64(c.to_vec()),
        2,
        1,
        volas_core::IndicatorOptions::default(),
        &mut volas_core::MemoryBudget::with_cap(None),
    )
    .unwrap();
    let inc_bools = inc_col.as_bool().unwrap();
    let inc: Vec<Option<bool>> = (0..inc_col.len()).map(|i| inc_col.is_valid(i).then_some(inc_bools[i])).collect();
    for values in [inc, ind::style(ind::Style::Bullish, o, c), ind::style(ind::Style::Bearish, o, c)] {
        out.push(values.into_iter().map(|v| v.map_or(f64::NAN, |b| if b { 1.0 } else { 0.0 })).collect());
    }
    for line in [ind::CdpLine::Cdp, ind::CdpLine::Ah, ind::CdpLine::Nh, ind::CdpLine::Nl, ind::CdpLine::Al] {
        out.push(ind::cdp(h, l, c, line));
    }
    for line in [ind::PivotLine::Pp, ind::PivotLine::R1, ind::PivotLine::R2, ind::PivotLine::R3,
        ind::PivotLine::S1, ind::PivotLine::S2, ind::PivotLine::S3] {
        out.push(ind::pivot_points(h, l, c, line));
    }
    for line in [ind::MikeLine::WeakR, ind::MikeLine::MidR, ind::MikeLine::StrongR,
        ind::MikeLine::WeakS, ind::MikeLine::MidS, ind::MikeLine::StrongS] {
        out.push(ind::mike(h, l, c, 5, line));
    }
    out
}

#[test]
fn nonfinite_operands_preserve_their_ieee_values_and_read_footprints() {
    let c: Vec<_> = (0..80).map(|i| 100.0 + (i as f64 * 0.1).sin()).collect();
    let original = [c.iter().map(|x| x - 1.0).collect(), c.iter().map(|x| x + 2.0).collect(),
        c.iter().map(|x| x - 2.0).collect(), c, vec![1000.0; 80]];
    let evaluate = |x: &[Vec<f64>; 5]| outputs(&x[0], &x[1], &x[2], &x[3], &x[4]);
    let baseline = evaluate(&original);
    for slot in 0..5 {
        for lane in [0, 1, 31, 63, 79] {
            for bad in [f64::INFINITY, f64::NEG_INFINITY] {
                let mut inf = original.clone();
                let mut nan = original.clone();
                inf[slot][lane] = bad;
                nan[slot][lane] = f64::NAN;
                let infinite = evaluate(&inf);
                let poisoned = evaluate(&nan);
                for (kernel, ((infinite, poisoned), finite)) in infinite.iter().zip(&poisoned).zip(&baseline).enumerate() {
                    assert_eq!((infinite.len(), poisoned.len()), (finite.len(), finite.len()));
                    let operands = match kernel {
                        0..=2 | 8 | 11 | 12 | 14 | 15 => &[3][..],
                        3 | 7 => &[0, 1, 2, 3],
                        4 => &[1, 2],
                        9 => &[1, 2, 3, 4],
                        10 => &[1, 2, 4],
                        13 => &[0, 1, 2, 3, 4],
                        16 | 17 => &[0, 3],
                        _ => &[1, 2, 3],
                    };
                    let first_read = if !operands.contains(&slot) {
                        finite.len()
                    } else {
                        lane
                    };
                    for (row, ((&inf, &nan), &value)) in infinite.iter().zip(poisoned).zip(finite).enumerate().take(first_read) {
                        assert!(inf.to_bits() == value.to_bits() || inf.is_nan() && value.is_nan(),
                            "infinity outside the read range: kernel={kernel}, slot={slot}, lane={lane}, row={row}");
                        assert!(nan.to_bits() == value.to_bits() || nan.is_nan() && value.is_nan(),
                            "NaN outside the read range: kernel={kernel}, slot={slot}, lane={lane}, row={row}");
                    }
                    if matches!(kernel, 3..=6 | 14) && operands.contains(&slot) {
                        assert_eq!(infinite[lane].to_bits(), bad.to_bits());
                        assert!(poisoned[lane].is_nan());
                    }
                }
            }
        }
    }
    // An overflow of the kernel's own arithmetic from finite inputs is no missing
    // value: the average price of a bar at the largest float is that float.
    assert_eq!(ind::avgprice(&[f64::MAX], &[f64::MAX], &[f64::MAX], &[f64::MAX])[0], f64::MAX);
}

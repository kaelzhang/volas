//! Term/window owners also cover kernels whose NaN propagation was implicit IEEE math.
use crate::indicators as prod;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};

fn bool_to_f64(c: volas_core::Column) -> Vec<f64> {
    let bools = c.as_bool().unwrap();
    (0..c.len()).map(|i| if c.is_valid(i) { if bools[i] { 1.0 } else { 0.0 } } else { f64::NAN }).collect()
}

fn outputs(o: &[f64], h: &[f64], l: &[f64], c: &[f64], v: &[f64]) -> Vec<Vec<f64>> {
    let opt = prop_options();
    let (oc, hc, lc, cc, vc) = (col(o), col(h), col(l), col(c), col(v));
    let mut out = vec![
        values(prod::alma(&cc, 5, 0.85, 6.0, 0, opt, &mut budget()).unwrap()),
        values(prod::swma(&cc, 0, opt, &mut budget()).unwrap()),
        values(prod::hma(&cc, 1, 0, opt, &mut budget()).unwrap()),
        values(prod::avgprice(&oc, &hc, &lc, &cc, opt, &mut budget()).unwrap()),
        values(prod::medprice(&hc, &lc, opt, &mut budget()).unwrap()),
        values(prod::typprice(&hc, &lc, &cc, opt, &mut budget()).unwrap()),
        values(prod::wclprice(&hc, &lc, &cc, opt, &mut budget()).unwrap()),
        values(prod::bop(&oc, &hc, &lc, &cc, opt, &mut budget()).unwrap()),
        values(prod::change(&cc, 2, opt, &mut budget()).unwrap()),
        values(prod::iii(&hc, &lc, &cc, &vc, 0, opt, &mut budget()).unwrap()),
        values(prod::emv(&hc, &lc, &vc, 5, 0, opt, &mut budget()).unwrap()),
        values(prod::kst(&cc, 0, opt, &mut budget()).unwrap()),
        values(prod::coppock(&cc, 5, 14, 11, 0, opt, &mut budget()).unwrap()),
        values(prod::wvad(&oc, &hc, &lc, &cc, &vc, 5, 0, opt, &mut budget()).unwrap()),
        values(prod::ichimoku(&hc, &lc, &cc, 9, 26, 52, prod::IchimokuLine::Chikou, 0, opt, &mut budget()).unwrap()),
    ];
    out.push(bool_to_f64(prod::increase(&cc, 2, 1, opt, &mut budget()).unwrap()));
    for line in [prod::CdpLine::Cdp, prod::CdpLine::Ah, prod::CdpLine::Nh, prod::CdpLine::Nl, prod::CdpLine::Al] {
        out.push(values(prod::cdp(&hc, &lc, &cc, line, opt, &mut budget()).unwrap()));
    }
    for line in [prod::PivotLine::Pp, prod::PivotLine::R1, prod::PivotLine::R2, prod::PivotLine::R3,
        prod::PivotLine::S1, prod::PivotLine::S2, prod::PivotLine::S3] {
        out.push(values(prod::pivot_points(&hc, &lc, &cc, line, opt, &mut budget()).unwrap()));
    }
    for line in [prod::MikeLine::WeakR, prod::MikeLine::MidR, prod::MikeLine::StrongR,
        prod::MikeLine::WeakS, prod::MikeLine::MidS, prod::MikeLine::StrongS] {
        out.push(values(prod::mike(&hc, &lc, &cc, 5, line, 0, opt, &mut budget()).unwrap()));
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
                    if operands.contains(&slot) {
                        match kernel {
                            0 => {
                                let at = lane.max(4);
                                assert_eq!(infinite[at].to_bits(), bad.to_bits(), "alma inf lane={lane}");
                                assert!(poisoned[at].is_nan(), "alma nan lane={lane}");
                            }
                            1 => {
                                let at = lane.max(3);
                                assert_eq!(infinite[at].to_bits(), bad.to_bits(), "swma inf lane={lane}");
                                assert!(poisoned[at].is_nan(), "swma nan lane={lane}");
                            }
                            2..=6 | 14 => {
                                assert_eq!(infinite[lane].to_bits(), bad.to_bits(), "k={kernel} inf lane={lane}");
                                assert!(poisoned[lane].is_nan(), "k={kernel} nan lane={lane}");
                            }
                            16 | 21 => {
                                if lane + 1 < infinite.len() {
                                    assert_eq!(infinite[lane + 1].to_bits(), bad.to_bits(), "k={kernel} inf lane={lane}");
                                    assert!(poisoned[lane + 1].is_nan(), "k={kernel} nan lane={lane}");
                                }
                            }
                            7 => {
                                assert!(poisoned[lane].is_nan(), "bop nan slot={slot} lane={lane}");
                                match slot {
                                    0 => assert_eq!(infinite[lane].to_bits(), (-bad).to_bits()),
                                    1 | 2 => assert_eq!(infinite[lane], 0.0),
                                    3 => assert_eq!(infinite[lane].to_bits(), bad.to_bits()),
                                    _ => unreachable!(),
                                }
                            }
                            8 => {
                                if lane >= 1 {
                                    assert_eq!(infinite[lane].to_bits(), bad.to_bits(), "change inf lane={lane}");
                                    assert!(poisoned[lane].is_nan(), "change nan lane={lane}");
                                } else {
                                    assert!(infinite[1].is_nan(), "change inf lane=0");
                                    assert!(poisoned[1].is_nan(), "change nan lane=0");
                                }
                            }
                            9 => {
                                assert!(poisoned[lane].is_nan(), "iii nan slot={slot} lane={lane}");
                                if slot == 3 {
                                    assert_eq!(infinite[lane].to_bits(), bad.to_bits());
                                } else if slot == 4 {
                                    assert!(infinite[lane].is_nan(), "iii inf volume with midpoint close lane={lane}");
                                }
                            }
                            10 => if slot != 4 || lane >= 1 { assert!(poisoned[lane.max(5)].is_nan(), "emv nan slot={slot} lane={lane}"); },
                            11 => assert!(poisoned[lane.max(39)].is_nan(), "kst nan lane={lane}"),
                            12 => assert!(poisoned[lane.max(18)].is_nan(), "coppock nan lane={lane}"),
                            13 => {
                                let at = lane.max(4);
                                assert!(poisoned[at].is_nan(), "wvad nan slot={slot} lane={lane}");
                                if slot == 3 {
                                    assert_eq!(infinite[at].to_bits(), bad.to_bits());
                                }
                            }
                            15 => {
                                if lane >= 2 {
                                    assert_eq!(poisoned[lane], 0.0, "increase nan lane={lane}");
                                }
                            }
                            17..=20 | 22..=27 => {
                                if lane + 1 < poisoned.len() {
                                    assert!(poisoned[lane + 1].is_nan(), "k={kernel} nan slot={slot} lane={lane}");
                                }
                            }
                            28..=33 => {
                                let current_only = slot == 3 || (kernel == 28 && slot == 1) || (kernel == 31 && slot == 2);
                                let unused = (kernel == 30 || kernel == 33) && slot == 3;
                                if !unused {
                                    if current_only {
                                        if lane >= 4 {
                                            assert!(poisoned[lane].is_nan(), "mike k={kernel} nan slot={slot} lane={lane}");
                                        }
                                    } else {
                                        assert!(poisoned[lane.max(4)].is_nan(), "mike k={kernel} nan slot={slot} lane={lane}");
                                    }
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
        }
    }
    // An overflow of the kernel's own arithmetic from finite inputs is no missing
    // value: the average price of a bar at the largest float is that float.
    let m = col(&[f64::MAX]);
    assert_eq!(values(prod::avgprice(&m, &m, &m, &m, prop_options(), &mut budget()).unwrap())[0], f64::MAX);
}

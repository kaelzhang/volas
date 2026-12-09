use super::*;
use crate::{CombineOp, MemoryBudget, ReductionOptions};

pub(super) fn seed_fold(frame: &DataFrame, row: usize, ops: &[(usize, usize, CombineOp)]) -> CheckpointFold {
    let names = ops.iter().map(|&(dst, _, _)| frame.names[dst].clone()).collect();
    let columns = ops.iter().map(|&(dst, _, _)| frame.columns[dst].slice(row, row + 1).unwrap()).collect();
    let raw = DataFrame::from_columns(names, columns, 1).unwrap();
    FoldLayout::new(&raw, |name| ops[raw.column_pos(name).unwrap()].2, Default::default()).unwrap()
        .seed_checkpoint(&raw, &[0], &mut MemoryBudget::host_default()).unwrap()
}

#[test]
fn prepared_fold_checks_each_destination_before_reducing_the_next() {
    for names in [["close", "volume"], ["volume", "close"]] {
        for replace in [false, true] {
            let names = names.map(str::to_owned).to_vec();
            let make = |close, volume| DataFrame::new(
                names.clone(),
                names.iter().map(|name| Column::i64(vec![if name == "close" { close } else { volume }])).collect(),
                None,
            ).unwrap();
            let base = make(1 << 53, i64::MAX);
            let zero = make(0, 0);
            let mut raw = base.clone();
            if replace {
                raw.append(&zero).unwrap();
            }
            let cols = names.iter().map(|name| {
                if name == "close" { Column::f64(vec![0.0; 4]) } else { Column::i64(vec![i64::MAX; 4]) }
            }).collect();
            let mut target = DataFrame::new(names.clone(), cols, None).unwrap();
            target.set_computed_column(
                "ma", Column::f64(vec![0.0; 4]), Arc::new(()),
                Reach { lookback: 2, resume: 1, continuation: 1, history: History::Window },
                "ma".into(), IndicatorOptions::default(),
            ).unwrap();
            let mut target = target.rows(3, 4, &super::derive::NoReplay).unwrap();
            assert!(target.lead_rows() > 0);
            for name in &names {
                target.set_column(name, base.column(name).unwrap().clone()).unwrap();
            }
            let original = target.clone();
            let options = ReductionOptions::default();
            let layout = FoldLayout::new(&raw, |_| CombineOp::Sum, options).unwrap().project(&target).unwrap();
            let mut budget = MemoryBudget::host_default();
            let mut checkpoint = layout.seed_checkpoint(&raw, &(0..raw.height()).collect::<Vec<_>>(), &mut budget).unwrap();
            let mut current = base.clone();
            let mut before = if replace { base.clone() } else { zero.clone() };
            let original_before = before.clone();
            let ops = [(0, 0, CombineOp::Sum), (1, 1, CombineOp::Sum)];
            let mut fold = |incoming: &DataFrame, legal| {
                let bars = layout.admit(&raw, incoming).unwrap();
                let bar = bars.bar(0).unwrap();
                let plan = bar.prepare_checkpoint(&mut current, &mut before, &ops, &mut checkpoint, replace).unwrap();
                let committed = budget.committed();
                let mut reserved = false;
                let result = plan.fold(&mut target, &mut budget, |_| { reserved = true; Ok(()) });
                assert_eq!(reserved, legal);
                if !legal {
                    assert!(target.equals(&original));
                    assert!(current.equals(&base));
                    assert!(before.equals(&original_before));
                    assert_eq!(budget.committed(), committed);
                }
                result
            };
            for _ in 0..2 {
                let error = fold(&make(1, 1), false).unwrap_err();
                if names[0] == "close" {
                    assert!(matches!(error, VolasError::DType(ref message) if message.contains("close")), "{error}");
                } else {
                    assert!(matches!(error, VolasError::Overflow(_)), "{error}");
                }
            }
            fold(&make(-1, 0), true).unwrap();
            let expected = make((1 << 53) - 1, i64::MAX);
            for name in &names {
                assert_eq!(target.column(name).unwrap().get_i64(0), expected.column(name).unwrap().get_i64(0));
            }
            assert!(current.equals(&expected));
            assert!(before.equals(&base));
        }
    }
}

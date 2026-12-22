//! Budget rollback tests for row slicing and compaction.

#[cfg(test)]
mod tests_budget_rollback {
    use super::super::{Column, DataFrame, SliceMode};
    use crate::budget::fail_next_alloc_vec;
    use crate::error::VolasError;

    #[test]
    fn slice_rows_in_budget_rolls_back_budget_on_post_admit_alloc_failure() {
        let df_slab = DataFrame::new(
            vec!["a".into(), "b".into()],
            vec![
                Column::f64(vec![1.0, 2.0, 3.0]),
                Column::f64(vec![4.0, 5.0, 6.0]),
            ],
            None,
        )
        .unwrap();
        let budget = crate::MemoryBudget::with_cap(1024 * 1024);
        {
            let _guard = fail_next_alloc_vec(0);
            let err = df_slab
                .slice_rows_funded(0, 2, SliceMode::ReadOnly, &budget)
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(
            budget.report().reserved_bytes,
            0,
            "float slab path leaked committed budget"
        );

        let df_general =
            DataFrame::new(vec!["a".into()], vec![Column::i64(vec![1, 2, 3])], None).unwrap();
        {
            // The descriptor is admitted first. Refuse the following values buffer.
            let _guard = fail_next_alloc_vec(1);
            let err = df_general
                .slice_rows_funded(0, 2, SliceMode::LiveAppend, &budget)
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(
            budget.report().reserved_bytes,
            0,
            "general slice path leaked committed budget"
        );
    }
}

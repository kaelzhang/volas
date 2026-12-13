//! Physical data labels and cached directive columns share one canonical
//! directive-identity namespace. All namespace logic lives in
//! `volas_directive::live::namespace`.

#[cfg(test)]
mod tests {
    use pyo3::Python;
    use volas_directive::live::{namespace, LiveFrame};
    use volas_core::{Column, DataFrame};
    use volas_directive::live::{History, Reach};

    fn scalar_reach() -> Reach {
        Reach {
            lookback: 0,
            resume: 0,
            continuation: 0,
            history: History::Window,
        }
    }

    fn raw_df(names: &[&str]) -> DataFrame {
        let cols: Vec<Column> = names.iter().map(|_| Column::f64(vec![1.0, 2.0])).collect();
        DataFrame::new(
            names.iter().map(|s| (*s).to_string()).collect(),
            cols,
            None,
        )
        .unwrap()
    }

    fn frame_with_computed(names: &[&str], computed: &str) -> LiveFrame {
        let mut live = LiveFrame::new(raw_df(names)).unwrap();
        let ast = volas_directive::parse(computed).unwrap();
        live.set_computed(computed, (*ast).clone(), scalar_reach())
            .unwrap();
        live
    }

    #[test]
    fn validate_schema_checks_computed_and_data_columns_together() {
        crate::entry_budget::initialize();
        Python::attach(|_py| {
            // LiveFrame::new enforces schema identity uniqueness in both orderings.
            let err = LiveFrame::new(raw_df(&["close", "ma:2", "MA:02"])).err().unwrap();
            assert!(err.to_string().contains("both own directive identity 'ma:2'"));

            let err = LiveFrame::new(raw_df(&["MA:02", "close", "ma:2"])).err().unwrap();
            assert!(err.to_string().contains("both own directive identity 'ma:2'"));

            // Spill path (> 8 columns) also catches identity collisions at LiveFrame::new.
            let err = LiveFrame::new(raw_df(&[
                "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "1", "1.0",
            ]))
            .err()
            .unwrap();
            assert!(err.to_string().contains("both own directive identity '1'"));

            // Distinct identities across data (including an alias-spelled data column) and computed pass.
            let valid = frame_with_computed(&["close", "EMA:02", "ma:2"], "ma:2");
            namespace::validate_schema(&valid).unwrap();
        });
    }

    #[test]
    fn identity_owner_resolves_exact_cached_and_aliased_data_columns() {
        let df = frame_with_computed(&["close", "1.0", "ma:2"], "ma:2");
        assert_eq!(
            namespace::identity_owner(&df, "ma:2").as_deref(),
            Some("ma:2")
        );
        assert_eq!(
            namespace::identity_owner(&df, "1").as_deref(),
            Some("1.0")
        );
        assert_eq!(namespace::identity_owner(&df, "rsi:14"), None);
    }
}

//! Physical data labels and cached directive columns share one canonical
//! directive-identity namespace. All namespace logic lives in
//! `volas_directive::live::namespace`; this module adapts errors to Python.

use pyo3::prelude::*;
use volas_directive::live::namespace;

pub(crate) use volas_directive::live::namespace::data_identity;

use crate::errors::pyerr;
use crate::frame::PyDataFrame;

impl PyDataFrame {
    /// Admit a write's new data columns and any rows a first column would create.
    /// Surviving cached columns keep their canonical identities and bindings.
    pub(crate) fn admit_assignment(&self, introduced: &[&str], adds_rows: bool) -> PyResult<()> {
        if adds_rows
            && (self.tf.is_some()
                || (self.inner.window().is_some()
                    && !matches!(
                        self.inner.frame().index().kind(),
                        volas_core::IndexKind::Range { .. }
                    )))
        {
            return Err(crate::errors::val_err(
                "cannot add rows by assigning a column to this empty frame; append rows with a matching index",
            ));
        }
        namespace::check_introduced_columns(&self.inner, introduced).map_err(pyerr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_directive::live::LiveFrame;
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

    fn frame_with_computed(names: &[&str], computed: &str) -> LiveFrame {
        let cols: Vec<Column> = names.iter().map(|_| Column::f64(vec![1.0, 2.0])).collect();
        let df = DataFrame::new(
            names.iter().map(|s| (*s).to_string()).collect(),
            cols,
            None,
        )
        .unwrap();
        let mut live = LiveFrame::new(df).unwrap();
        let ast = volas_directive::parse(computed).unwrap();
        live.set_computed(computed, (*ast).clone(), scalar_reach())
            .unwrap();
        live
    }

    #[test]
    fn validate_schema_checks_computed_and_data_columns_together() {
        crate::entry_budget::initialize();
        Python::attach(|_py| {
            // Both orderings (computed before data, data before computed) collide.
            let computed_first = frame_with_computed(&["close", "ma:2", "MA:02"], "ma:2");
            let err = namespace::validate_schema(&computed_first).unwrap_err();
            assert!(err.to_string().contains("both own directive identity 'ma:2'"));

            let data_first = frame_with_computed(&["MA:02", "close", "ma:2"], "ma:2");
            let err = namespace::validate_schema(&data_first).unwrap_err();
            assert!(err.to_string().contains("both own directive identity 'ma:2'"));

            // Spill path (> 8 columns) also catches computed/data identity collisions.
            let wide = frame_with_computed(
                &["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "1", "1.0"],
                "1",
            );
            let err = namespace::validate_schema(&wide).unwrap_err();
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

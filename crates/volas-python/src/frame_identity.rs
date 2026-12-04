//! Physical data labels and cached directive columns share one canonical
//! directive-identity namespace. Schema changes validate uniqueness here; every
//! binder, getter, declaration, assignment, cache install, and unpickle entry
//! resolves through the same owner.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_core::DataFrame;
use std::borrow::Cow;
use std::collections::HashMap;

use crate::{bound_directive, PyDataFrame};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColumnRole {
    Data,
    Computed,
}

#[inline]
pub(crate) fn data_identity(name: &str) -> Cow<'_, str> {
    volas_directive::canonical_data_name(name).unwrap_or(Cow::Borrowed(name))
}

fn conflicting_owner(
    previous: &str,
    previous_role: ColumnRole,
    name: &str,
    role: ColumnRole,
    canonical: &str,
) -> PyErr {
    if previous == name {
        return PyValueError::new_err(format!("duplicate column name \"{name}\""));
    }
    if previous_role == ColumnRole::Data && role == ColumnRole::Data {
        return PyValueError::new_err(format!(
            "conflicting data columns '{previous}' and '{name}': both own directive identity '{canonical}'. Rename one column."
        ));
    }
    PyValueError::new_err(format!(
        "conflicting columns '{previous}' and '{name}': both own directive identity '{canonical}'. Drop the cached directive or rename the data column."
    ))
}

impl PyDataFrame {
    pub(crate) fn validate_data_names<'a>(names: impl IntoIterator<Item = &'a str>) -> PyResult<()> {
        Self::validate_identities(
            names.into_iter().map(|name| (name, ColumnRole::Data, data_identity(name))),
        )
    }

    /// Validate one directive-identity namespace across both data and computed
    /// column labels before a frame is materialized.
    pub(crate) fn validate_column_names<'a>(
        names: impl IntoIterator<Item = (&'a str, ColumnRole)>,
    ) -> PyResult<()> {
        Self::validate_identities(
            names.into_iter().map(|(name, role)| (name, role, data_identity(name))),
        )
    }

    fn validate_identities<'a>(
        identities: impl IntoIterator<Item = (&'a str, ColumnRole, Cow<'a, str>)>,
    ) -> PyResult<()> {
        // Typical OHLCV schemas need neither a map nor heap-owned identities.
        // Spill once for wider schemas, preserving linear-time validation there.
        let mut small: [Option<(Cow<'a, str>, &'a str, ColumnRole)>; 8] = [const { None }; 8];
        let mut len = 0;
        let mut owners: Option<HashMap<Cow<'a, str>, (&'a str, ColumnRole)>> = None;
        for (name, role, canonical) in identities {
            if owners.is_none() {
                for (identity, previous, previous_role) in small[..len].iter().flatten() {
                    if *identity == canonical {
                        return Err(conflicting_owner(
                            previous,
                            *previous_role,
                            name,
                            role,
                            &canonical,
                        ));
                    }
                }
                if len < small.len() {
                    small[len] = Some((canonical, name, role));
                    len += 1;
                    continue;
                }
                owners = Some(
                    small
                        .iter_mut()
                        .filter_map(Option::take)
                        .map(|(id, prev, prev_role)| (id, (prev, prev_role)))
                        .collect(),
                );
            }
            let map = owners.as_mut().unwrap();
            if let Some(&(previous, previous_role)) = map.get(&canonical) {
                return Err(conflicting_owner(previous, previous_role, name, role, &canonical));
            }
            map.insert(canonical, (name, role));
        }
        Ok(())
    }

    // Keep the ordinary predicate in its constructor: an out-of-line call would
    // make the newly built frame's address escape before it is returned.
    #[inline(always)]
    pub(crate) fn validate_schema(frame: &DataFrame) -> PyResult<()> {
        // Core already guarantees unique physical labels. Every computed column is
        // stored under its canonical directive name, so if every data column's
        // identity is its own label, physical uniqueness proves identity uniqueness
        // across both data and computed columns with no extra storage.
        for (i, label) in frame.names().iter().enumerate() {
            if frame.is_computed(label) {
                continue;
            }
            let name = label.as_str();
            let canonical = data_identity(name);
            if canonical != name {
                // The prefix already owns its exact labels (both data and computed).
                // Carry those known identities and this first changed identity into
                // the same checker across the whole frame namespace.
                let known = frame.names()[..i].iter().map(|n| {
                    let role = if frame.is_computed(n) {
                        ColumnRole::Computed
                    } else {
                        ColumnRole::Data
                    };
                    (n.as_str(), role, Cow::Borrowed(n.as_str()))
                });
                let remaining = frame.names()[i + 1..].iter().map(|n| {
                    if frame.is_computed(n) {
                        (n.as_str(), ColumnRole::Computed, Cow::Borrowed(n.as_str()))
                    } else {
                        (n.as_str(), ColumnRole::Data, data_identity(n))
                    }
                });
                return Self::validate_identities(
                    known
                        .chain(std::iter::once((name, ColumnRole::Data, canonical)))
                        .chain(remaining),
                );
            }
        }
        Ok(())
    }

    /// Look up an exact data label, then its directive identity. The binder
    /// supplies its own canonical spelling, so that key needs no second parse.
    pub(crate) fn data_column_name(frame: &DataFrame, name: &str, is_canonical: bool) -> Option<String> {
        if frame.has_column(name) && !frame.is_computed(name) {
            return Some(name.to_string());
        }
        let canonical = if is_canonical { Cow::Borrowed(name) } else { data_identity(name) };
        frame.names().iter().find(|actual| !frame.is_computed(actual) && data_identity(actual) == canonical).cloned()
    }

    /// The column (exact or alias-spelled data, or cached directive) that already
    /// owns `canonical`, if any.
    pub(crate) fn identity_owner(frame: &DataFrame, canonical: &str) -> Option<String> {
        if frame.has_column(canonical) {
            return Some(canonical.to_string());
        }
        Self::data_column_name(frame, canonical, true)
    }

    /// Admit a write's new data columns and any rows a first column would create.
    /// Surviving cached columns keep their canonical identities and bindings.
    pub(crate) fn admit_assignment(&self, introduced: &[&str], adds_rows: bool) -> PyResult<()> {
        if adds_rows && (self.tf.is_some()
            || (self.window.is_some() && !matches!(self.inner.index().kind(), volas_core::IndexKind::Range { .. })))
        {
            return Err(PyValueError::new_err(
                "cannot add rows by assigning a column to this empty frame; append rows with a matching index",
            ));
        }
        if introduced.is_empty() {
            return Ok(());
        }
        let existing = self.inner.names().iter().filter_map(|n| {
            let name = n.as_str();
            if self.inner.is_computed(name) {
                (!introduced.contains(&name))
                    .then_some((name, ColumnRole::Computed, Cow::Borrowed(name)))
            } else {
                Some((name, ColumnRole::Data, data_identity(name)))
            }
        });
        let incoming = introduced.iter().map(|&name| (name, ColumnRole::Data, data_identity(name)));
        Self::validate_identities(existing.chain(incoming))?;
        let surviving: Vec<_> = self.inner.names().iter().filter_map(|cached| {
            let directive = self.inner.computed_directive(cached)?;
            (!introduced.contains(&cached.as_str())).then_some((cached, bound_directive(directive)))
        }).collect();
        if surviving.is_empty() {
            return Ok(());
        }
        for &name in introduced {
            let canonical = data_identity(name);
            let mut users = Vec::new();
            for &(cached, directive) in &surviving {
                if volas_directive::uses_command_shadow(directive, &canonical) {
                    users.push(format!("'{cached}'"));
                }
            }
            if users.is_empty() {
                continue;
            }
            let (which, verb, them) = if users.len() == 1 {
                (
                    format!("the cached directive {}", users[0]),
                    "uses",
                    "the cached directive",
                )
            } else {
                (
                    format!("the cached directives {}", users.join(", ")),
                    "use",
                    "the cached directives",
                )
            };
            return Err(PyValueError::new_err(format!(
                "cannot add column '{name}': {which} {verb} the built-in command '{command}' under \
                 that name. Rename the new column, or drop {them} first — \
                 df.drop([{list}], axis=1).",
                command = canonical,
                list = users.join(", ")
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use volas_core::{Column, History, Reach};

    fn scalar_reach() -> Reach {
        Reach { lookback: 0, resume: 0, continuation: 0, history: History::Window }
    }

    fn frame_with_computed(names: &[&str], computed: &str) -> DataFrame {
        let cols: Vec<Column> = names.iter().map(|_| Column::f64(vec![1.0, 2.0])).collect();
        let mut df = DataFrame::new(names.iter().map(|s| (*s).to_string()).collect(), cols, None).unwrap();
        let ast = volas_directive::parse(computed).unwrap();
        df.set_computed(computed, Arc::new((*ast).clone()), scalar_reach()).unwrap();
        df
    }

    #[test]
    fn validate_schema_checks_computed_and_data_columns_together() {
        crate::entry_budget::initialize();
        Python::attach(|_py| {
            // Both orderings (computed before data, data before computed) collide.
            let computed_first = frame_with_computed(&["close", "ma:2", "MA:02"], "ma:2");
            let err = PyDataFrame::validate_schema(&computed_first).unwrap_err();
            assert!(err.to_string().contains("both own directive identity 'ma:2'"));

            let data_first = frame_with_computed(&["MA:02", "close", "ma:2"], "ma:2");
            let err = PyDataFrame::validate_schema(&data_first).unwrap_err();
            assert!(err.to_string().contains("both own directive identity 'ma:2'"));

            // Spill path (> 8 columns) also catches computed/data identity collisions.
            let wide = frame_with_computed(
                &["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "1", "1.0"],
                "1",
            );
            let err = PyDataFrame::validate_schema(&wide).unwrap_err();
            assert!(err.to_string().contains("both own directive identity '1'"));

            // Distinct identities across data (including an alias-spelled data column) and computed pass.
            let valid = frame_with_computed(&["close", "EMA:02", "ma:2"], "ma:2");
            PyDataFrame::validate_schema(&valid).unwrap();
        });
    }

    #[test]
    fn identity_owner_resolves_exact_cached_and_aliased_data_columns() {
        let df = frame_with_computed(&["close", "1.0", "ma:2"], "ma:2");
        assert_eq!(PyDataFrame::identity_owner(&df, "ma:2").as_deref(), Some("ma:2"));
        assert_eq!(PyDataFrame::identity_owner(&df, "1").as_deref(), Some("1.0"));
        assert_eq!(PyDataFrame::identity_owner(&df, "rsi:14"), None);
    }
}

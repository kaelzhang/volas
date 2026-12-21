//! Canonical directive-identity namespace shared by physical data labels and
//! cached directive columns.

use std::borrow::Cow;

use volas_core::{Result, SeededHashMap, VolasError};

use super::{LiveConflict, LiveFrame, ServiceError};

/// Whether a column in a frame is a physical data column or a cached directive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnRole {
    Data,
    Computed,
}

/// Canonical directive identity of a column label.
#[inline]
pub fn data_identity(name: &str) -> Cow<'_, str> {
    crate::canonical_data_name(name).unwrap_or(Cow::Borrowed(name))
}

fn conflicting_owner(
    previous: &str,
    previous_role: ColumnRole,
    name: &str,
    role: ColumnRole,
    canonical: &str,
) -> VolasError {
    if previous == name {
        return VolasError::Value(format!("duplicate column name \"{name}\""));
    }
    if previous_role == ColumnRole::Data && role == ColumnRole::Data {
        return VolasError::Value(format!(
            "conflicting data columns '{previous}' and '{name}': both own directive identity '{canonical}'. Rename one column."
        ));
    }
    VolasError::Value(format!(
        "conflicting columns '{previous}' and '{name}': both own directive identity '{canonical}'. Drop the cached directive or rename the data column."
    ))
}

/// Validate uniqueness of directive identities across a sequence of data column names.
pub fn validate_data_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<()> {
    validate_identities(names.into_iter().map(|name| (name, ColumnRole::Data, data_identity(name))))
}

/// Validate one directive-identity namespace across both data and computed column labels.
pub fn validate_column_names<'a>(names: impl IntoIterator<Item = (&'a str, ColumnRole)>) -> Result<()> {
    validate_identities(names.into_iter().map(|(name, role)| (name, role, data_identity(name))))
}

fn validate_identities<'a>(
    identities: impl IntoIterator<Item = (&'a str, ColumnRole, Cow<'a, str>)>,
) -> Result<()> {
    let mut small: [Option<(Cow<'a, str>, &'a str, ColumnRole)>; 8] = [const { None }; 8];
    let mut len = 0;
    let mut owners: Option<SeededHashMap<Cow<'a, str>, (&'a str, ColumnRole)>> = None;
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
            let mut map = SeededHashMap::default();
            for (id, prev, prev_role) in small.iter_mut().filter_map(Option::take) {
                map.insert(id, (prev, prev_role));
            }
            owners = Some(map);
        }
        let map = owners.as_mut().unwrap();
        if let Some(&(previous, previous_role)) = map.get(&canonical) {
            return Err(conflicting_owner(previous, previous_role, name, role, &canonical));
        }
        map.insert(canonical, (name, role));
    }
    Ok(())
}

/// Validate that all column labels in a `LiveFrame` occupy distinct directive identities.
pub fn validate_schema(frame: &LiveFrame) -> Result<()> {
    let names = frame.frame().names();
    for (i, label) in names.iter().enumerate() {
        if frame.is_computed(label) {
            continue;
        }
        let name = label.as_str();
        let canonical = data_identity(name);
        if canonical != name {
            let known = names[..i].iter().map(|n| {
                let role = if frame.is_computed(n) {
                    ColumnRole::Computed
                } else {
                    ColumnRole::Data
                };
                (n.as_str(), role, Cow::Borrowed(n.as_str()))
            });
            let remaining = names[i + 1..].iter().map(|n| {
                if frame.is_computed(n) {
                    (n.as_str(), ColumnRole::Computed, Cow::Borrowed(n.as_str()))
                } else {
                    (n.as_str(), ColumnRole::Data, data_identity(n))
                }
            });
            return validate_identities(
                known
                    .chain(std::iter::once((name, ColumnRole::Data, canonical)))
                    .chain(remaining),
            );
        }
    }
    Ok(())
}

/// Look up an exact data label, then its directive identity on a plain [`DataFrame`].
pub fn data_column_name_in(frame: &volas_core::DataFrame, name: &str, is_canonical: bool) -> Option<String> {
    crate::bind::data_column_name_in(frame, name, is_canonical)
}

/// Look up an exact data label, then its directive identity.
pub fn data_column_label<'a>(frame: &'a LiveFrame, name: &str, is_canonical: bool) -> Option<&'a str> {
    if !frame.is_computed(name) {
        if let Some(pos) = frame.frame().column_pos(name) {
            return Some(frame.frame().names()[pos].as_str());
        }
    }
    fn identity(label: &str) -> std::borrow::Cow<'_, str> {
        crate::canonical_data_name(label).unwrap_or(std::borrow::Cow::Borrowed(label))
    }
    let canonical = if is_canonical {
        std::borrow::Cow::Borrowed(name)
    } else {
        identity(name)
    };
    frame
        .frame()
        .names()
        .iter()
        .find(|actual| !frame.is_computed(actual) && identity(actual) == canonical)
        .map(String::as_str)
}

/// The column (exact or alias-spelled data, or cached directive) that already owns `canonical`.
pub fn identity_owner(frame: &LiveFrame, canonical: &str) -> Option<String> {
    if frame.frame().has_column(canonical) {
        return Some(canonical.to_string());
    }
    data_column_label(frame, canonical, true).map(str::to_owned)
}

/// Check whether introducing `introduced` data column names conflicts with existing columns
/// or shadows a built-in command used by a surviving cached directive.
pub(crate) fn check_introduced_columns(
    frame: &LiveFrame, introduced: &[&str],
) -> std::result::Result<(), ServiceError> {
    if introduced.is_empty() {
        return Ok(());
    }
    let names = frame.frame().names();
    let existing = names.iter().filter_map(|n| {
        let name = n.as_str();
        if frame.is_computed(name) {
            (!introduced.contains(&name))
                .then_some((name, ColumnRole::Computed, Cow::Borrowed(name)))
        } else {
            Some((name, ColumnRole::Data, data_identity(name)))
        }
    });
    let incoming = introduced.iter().map(|&name| (name, ColumnRole::Data, data_identity(name)));
    validate_identities(existing.chain(incoming))?;
    let surviving: Vec<_> = names.iter().filter_map(|cached| {
        let directive = frame.computed_directive(cached)?;
        (!introduced.contains(&cached.as_str())).then_some((cached, directive))
    }).collect();
    if surviving.is_empty() {
        return Ok(());
    }
    for &name in introduced {
        let canonical = data_identity(name);
        let mut users = Vec::new();
        for &(cached, directive) in &surviving {
            if crate::uses_command_shadow(directive, &canonical) {
                users.push(cached.clone());
            }
        }
        if users.is_empty() {
            continue;
        }
        return Err(ServiceError::Conflict(
            LiveConflict::CachedDirectiveUsesBuiltinCommand {
                column: name.to_string(),
                command: canonical.into_owned(),
                cached: users,
            },
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use volas_core::budget::MemoryBudget;
    use volas_core::{Column, DataFrame};
    use volas_compute::IndicatorOptions;

    use super::check_introduced_columns;
    use crate::live::{LiveConflict, LiveFrame, ServiceError};

    #[test]
    fn check_introduced_columns_emits_structured_command_shadow_conflict() {
        let df = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![1.0, 2.0, 3.0])],
            None,
        )
        .unwrap();
        let mut live = LiveFrame::new(df).unwrap();
        let parsed = crate::parse("close*change").unwrap();
        let bound = crate::bind_frame(&parsed, &|name| live.frame().has_column(name)).unwrap();
        live.install_computed(
            "close*change",
            bound,
            IndicatorOptions::default(),
            &mut MemoryBudget::tracked(),
        )
        .unwrap();

        let err = check_introduced_columns(&live, &["change"]).unwrap_err();
        assert!(matches!(
            &err,
            ServiceError::Conflict(LiveConflict::CachedDirectiveUsesBuiltinCommand { column, command, cached })
                if column == "change" && command == "change" && cached == &["close*change"]
        ));
        assert!(!err.to_string().contains("df.drop"));
    }
}

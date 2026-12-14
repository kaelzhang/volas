//! Discover candidate line spellings from the production spec and its aliases.

use std::collections::BTreeSet;

const SPEC: &str = concat!(
    include_str!("../../src/spec/table.rs"),
    include_str!("../../src/spec/validation.rs"),
);

pub fn discover<T>(
    spec_source: &str,
    commands: &[&str],
    mut accept: impl FnMut(&str, Option<&str>) -> Option<T>,
) -> Vec<T> {
    let tokens: BTreeSet<_> = spec_source.split('"').skip(1).step_by(2)
        .filter(|token| !token.is_empty()
            && token.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'))
        .collect();
    let mut lines = Vec::new();
    for &name in commands {
        let candle_patterns = if name == "style" { volas_compute::metadata::CANDLE_PATTERNS } else { &[] };
        for sub in std::iter::once(None).chain(tokens.iter().copied().chain(candle_patterns.iter().copied()).map(Some)) {
            lines.extend(accept(name, sub));
        }
    }
    lines
}

pub fn accepted<T>(commands: &[&str], accept: impl FnMut(&str, Option<&str>) -> Option<T>) -> Vec<T> {
    discover(SPEC, commands, accept)
}

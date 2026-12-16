//! Enumerate command outputs declared by the spec.

pub fn discover<'a, T>(
    outputs: impl IntoIterator<Item = (&'a str, Option<&'a str>)>,
    commands: &[&str],
    mut accept: impl FnMut(&str, Option<&str>) -> Option<T>,
) -> Vec<T> {
    outputs.into_iter().filter(|(name, _)| commands.contains(name))
        .filter_map(|(name, sub)| accept(name, sub)).collect()
}

pub fn accepted<T>(commands: &[&str], accept: impl FnMut(&str, Option<&str>) -> Option<T>) -> Vec<T> {
    discover(volas_directive::spec::canonical_outputs(), commands, accept)
}

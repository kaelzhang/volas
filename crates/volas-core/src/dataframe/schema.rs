//! Shared empty schema storage for zero-column `DataFrame` instances.

use std::sync::OnceLock;

use super::{SeededHashMap, StateShare};

struct EmptySchema {
    names: StateShare<Vec<String>>,
    directory: StateShare<SeededHashMap<String, usize>>,
}

fn empty_schema() -> &'static EmptySchema {
    static EMPTY: OnceLock<EmptySchema> = OnceLock::new();
    EMPTY.get_or_init(|| EmptySchema {
        names: StateShare::try_new(Vec::new(), "empty frame names")
            .expect("empty frame names"),
        directory: StateShare::try_new(SeededHashMap::default(), "empty frame directory")
            .expect("empty frame directory"),
    })
}

pub(super) type EmptySchemaParts = (
    StateShare<Vec<String>>,
    StateShare<SeededHashMap<String, usize>>,
);

pub(super) fn empty_schema_parts() -> EmptySchemaParts {
    let empty = empty_schema();
    (empty.names.clone(), empty.directory.clone())
}

//! Domain error type for CSV I/O operations.

use std::fmt;
use std::path::PathBuf;

use volas_core::VolasError;

/// Error returned by CSV file and stream operations, keeping OS I/O failures
/// distinct from core data, schema, and memory-budget errors.
#[derive(Debug)]
pub enum IoError {
    Core(VolasError),
    Io {
        path: Option<PathBuf>,
        source: std::io::Error,
    },
}

impl IoError {
    pub(crate) fn io(source: std::io::Error, path: Option<PathBuf>) -> Self {
        Self::Io { path, source }
    }
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(err) => fmt::Display::fmt(err, f),
            Self::Io { path: Some(path), source } => {
                write!(f, "io error: {source}: {:?}", path.display().to_string())
            }
            Self::Io { path: None, source } => write!(f, "io error: {source}"),
        }
    }
}

impl std::error::Error for IoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(err) => Some(err),
            Self::Io { source, .. } => Some(source),
        }
    }
}

impl From<VolasError> for IoError {
    fn from(err: VolasError) -> Self {
        Self::Core(err)
    }
}

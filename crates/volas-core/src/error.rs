//! Error type for the volas core kernel.

use std::fmt;

/// Errors raised by the volas core. The Python binding maps each variant to a
/// typed exception (see `volas-python`).
#[derive(Debug, Clone, PartialEq)]
pub enum VolasError {
    /// A column name was not found in the frame.
    ColumnNotFound(String),

    /// A dtype-incompatible operation (e.g. appending Bool onto F64).
    DType(String),

    /// Mismatched lengths / shapes (e.g. columns of unequal height).
    Shape(String),

    /// Out-of-range or otherwise invalid index access.
    Index(String),

    /// A row label the operation needs is not in the index (or is not unique
    /// there), e.g. a label-slice bound on an unordered index.
    Key(String),

    /// A bad argument value.
    Value(String),

    /// The requested rescale would take a valid numerical state outside its
    /// supported range. The state remains unchanged.
    SafeRescaleNotApplicable,

    /// A value outside the range its operation is defined on: an integer result
    /// past its dtype, or an integer past the float64-exact range
    /// fed to float64 math.
    Overflow(String),

    /// An allocation required to represent the output could not be reserved.
    Memory(String),

    /// A directive string that could not be tokenized / parsed (a *syntax* error,
    /// annotated with line / column), as opposed to a [`Value`](Self::Value) error
    /// for a well-formed directive with an invalid command / argument.
    Parse(String),

    /// The operating system refused a file operation ([`IoFailure`]). Boxed: file
    /// access is the rare, cold failure, and every other error — and every `Result`
    /// on a hot path — keeps the size of one message.
    Io(Box<IoFailure>),
}

/// A file operation the operating system refused.
#[derive(Debug, Clone, PartialEq)]
pub struct IoFailure {
    /// The OS error number (`errno`), if the failure carried one.
    pub errno: Option<i32>,
    /// The OS's description of the failure.
    pub message: String,
    /// The path the operation named.
    pub path: String,
}

impl VolasError {
    /// The failure `error` of a file operation on `path`.
    pub fn io(error: &std::io::Error, path: &std::path::Path) -> VolasError {
        // the OS text without Rust's " (os error N)" suffix: the number is carried apart
        let message = match error.raw_os_error() {
            Some(code) => error.to_string().trim_end_matches(&format!(" (os error {code})")).to_string(),
            None => error.to_string(),
        };
        VolasError::Io(Box::new(IoFailure { errno: error.raw_os_error(), message, path: path.display().to_string() }))
    }
}

/// Convenience result alias used throughout the core.
pub type Result<T> = std::result::Result<T, VolasError>;

impl fmt::Display for VolasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ColumnNotFound(name) => write!(f, "column \"{name}\" not found"),
            Self::DType(message) => write!(f, "dtype error: {message}"),
            Self::Shape(message) => write!(f, "shape error: {message}"),
            Self::Index(message) => write!(f, "index error: {message}"),
            Self::Key(message) => write!(f, "key error: {message}"),
            Self::Value(message) => write!(f, "value error: {message}"),
            Self::SafeRescaleNotApplicable => f.write_str("safe rescale not applicable"),
            Self::Overflow(message) => write!(f, "overflow: {message}"),
            Self::Memory(message) => write!(f, "memory error: {message}"),
            Self::Parse(message) => write!(f, "parse error: {message}"),
            Self::Io(failure) => write!(f, "io error: {}: {:?}", failure.message, failure.path),
        }
    }
}

impl std::error::Error for VolasError {}

impl From<std::convert::Infallible> for VolasError {
    fn from(error: std::convert::Infallible) -> Self {
        match error {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_error_keeps_its_public_message_and_error_trait() {
        for (error, text) in [
            (
                VolasError::ColumnNotFound("price".into()),
                "column \"price\" not found",
            ),
            (VolasError::DType("detail".into()), "dtype error: detail"),
            (VolasError::Shape("detail".into()), "shape error: detail"),
            (VolasError::Index("detail".into()), "index error: detail"),
            (VolasError::Key("detail".into()), "key error: detail"),
            (VolasError::Value("detail".into()), "value error: detail"),
            (VolasError::SafeRescaleNotApplicable, "safe rescale not applicable"),
            (VolasError::Overflow("detail".into()), "overflow: detail"),
            (VolasError::Memory("detail".into()), "memory error: detail"),
            (VolasError::Parse("detail".into()), "parse error: detail"),
            // an I/O failure keeps the OS text, its error number apart
            (
                VolasError::io(&std::io::Error::from_raw_os_error(2), std::path::Path::new("a.csv")),
                "io error: No such file or directory: \"a.csv\"",
            ),
            (
                VolasError::io(&std::io::Error::other("closed"), std::path::Path::new("a.csv")),
                "io error: closed: \"a.csv\"",
            ),
        ] {
            assert_eq!(error.to_string(), text);
            let error: &dyn std::error::Error = &error;
            assert!(error.source().is_none());
        }
    }

    #[test]
    fn an_error_is_no_larger_than_one_message() {
        // every `Result` on a hot path carries this type: the rare I/O failure is boxed
        assert!(std::mem::size_of::<VolasError>() <= std::mem::size_of::<String>() + std::mem::size_of::<usize>());
    }
}

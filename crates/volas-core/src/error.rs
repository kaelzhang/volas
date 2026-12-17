//! Error type for the volas core kernel.

use std::borrow::Cow;
use std::fmt;

/// Errors raised by the volas core. The Python binding maps each variant to a
/// typed exception (see `volas-python`).
#[derive(Debug, Clone, PartialEq)]
pub enum VolasError {
    /// A column name was not found in the frame.
    ColumnNotFound(String),

    /// A dtype-incompatible operation (e.g. appending Bool onto F64).
    DType(String),

    /// An unsupported dtype or external schema type (e.g. an unsupported Arrow
    /// column format or unrecognised dtype specifier).
    UnsupportedDType(String),

    /// Mismatched lengths / shapes (e.g. columns of unequal height).
    Shape(String),

    /// Out-of-range or otherwise invalid index access.
    Index(String),

    /// A row label the operation needs is not in the index (or is not unique
    /// there), e.g. a label-slice bound on an unordered index.
    Key(String),

    /// A bad argument value.
    Value(String),

    /// A present value's magnitude exceeds the target's fixed-width range
    /// (fixed-width integer overflow, `±inf` to integer, narrow float range,
    /// timestamp unit overflow or the `i64::MIN` `NaT` sentinel).
    Overflow(String),

    /// A present value cannot be represented without losing precision or
    /// exactness (e.g. an integer the target float cannot hold exactly, such
    /// as `2^53 + 1` to `f64` or `2^24 + 1` to `f32`, or a fractional
    /// float such as `1.5` to an integer dtype).
    PrecisionLoss(String),

    /// A present value is outside the target's domain for a non-magnitude
    /// reason (e.g. valid `NaN` cast to an integer dtype).
    InvalidCastValue(String),

    /// An allocation required to represent the output could not be reserved.
    Memory(String),

    /// A directive string that could not be tokenized / parsed (a *syntax* error,
    /// annotated with line / column), as opposed to a [`Directive`](Self::Directive)
    /// error for a well-formed directive with an invalid command / argument.
    Parse(String),

    /// A well-formed directive that failed command/argument/column binding or
    /// validation (mapped to `DirectiveValueError` in Python).
    Directive(String),

    /// The operating system refused a file operation ([`IoFailure`]). Boxed: file
    /// errors stay off hot paths.
    Io(Box<IoFailure>),

    /// A duplicate index label and the physical position it collides with.
    DuplicateIndexLabel { label: String, position: usize },
}

/// Single source of truth for all message-bearing [`VolasError`] variants.
macro_rules! for_message_variants {
    ($macro:ident) => {
        $macro! {
            (ColumnNotFound, |f, m| write!(f, "column {m:?} not found")),
            (DType, |f, m| write!(f, "dtype error: {m}")),
            (UnsupportedDType, |f, m| write!(f, "unsupported dtype: {m}")),
            (Shape, |f, m| write!(f, "shape error: {m}")),
            (Index, |f, m| write!(f, "index error: {m}")),
            (Key, |f, m| write!(f, "key error: {m}")),
            (Value, |f, m| write!(f, "value error: {m}")),
            (Overflow, |f, m| write!(f, "overflow: {m}")),
            (PrecisionLoss, |f, m| write!(f, "precision loss: {m}")),
            (InvalidCastValue, |f, m| write!(f, "invalid cast value: {m}")),
            (Memory, |f, m| write!(f, "memory error: {m}")),
            (Parse, |f, m| write!(f, "parse error: {m}")),
            (Directive, |f, m| write!(f, "directive error: {m}")),
        }
    };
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

fn duplicate_label_detail(label: &str) -> String {
    format!("cannot append a row labelled {label}: an earlier row has that label (only the last row can be replaced)")
}

macro_rules! impl_volas_error_tables {
    ($(($variant:ident, |$f:ident, $m:ident| $display:expr),)*) => {
        impl VolasError {
            /// Transform freeform detail, including an I/O message. Index collisions keep their structured fields.
            #[doc(hidden)]
            pub fn map_message(self, f: impl FnOnce(String) -> String) -> Self {
                match self {
                    $(Self::$variant(m) => Self::$variant(f(m)),)*
                    Self::Io(mut failure) => {
                        failure.message = f(std::mem::take(&mut failure.message));
                        Self::Io(failure)
                    }
                    error @ Self::DuplicateIndexLabel { .. } => error,
                }
            }

            /// Return the error's detail text without any `Display` variant prefix.
            ///
            /// Use this when embedding a [`VolasError`] detail inside another error
            /// message across crate boundaries instead of `Display` / `to_string()`.
            #[doc(hidden)]
            pub fn detail(&self) -> Cow<'_, str> {
                match self {
                    $(Self::$variant(m) => Cow::Borrowed(m.as_str()),)*
                    Self::Io(failure) => Cow::Borrowed(failure.message.as_str()),
                    Self::DuplicateIndexLabel { label, .. } => Cow::Owned(duplicate_label_detail(label)),
                }
            }

        }

        impl fmt::Display for VolasError {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    $(Self::$variant(message) => {
                        let ($f, $m) = (f, message);
                        $display
                    })*
                    Self::Io(failure) => write!(f, "io error: {}: {:?}", failure.message, failure.path),
                    Self::DuplicateIndexLabel { label, .. } => write!(f, "value error: {}", duplicate_label_detail(label)),
                }
            }
        }
    };
}

for_message_variants!(impl_volas_error_tables);

impl VolasError {
    /// The failure `error` of a file operation on `path`.
    #[doc(hidden)]
    pub fn io(error: &std::io::Error, path: &std::path::Path) -> VolasError {
        // the OS text without Rust's " (os error N)" suffix: the number is carried apart
        let message = match error.raw_os_error() {
            Some(code) => error.to_string().trim_end_matches(&format!(" (os error {code})")).to_string(),
            None => error.to_string(),
        };
        VolasError::Io(Box::new(IoFailure { errno: error.raw_os_error(), message, path: path.display().to_string() }))
    }

    /// Replace free-form detail while preserving the variant and structured fields.
    /// Index collisions keep their structured fields.
    #[doc(hidden)]
    pub fn with_message(self, message: String) -> Self {
        self.map_message(|_| message)
    }

    /// Prefix the error's detail message with `column "<name>": ` while keeping its domain variant.
    #[doc(hidden)]
    pub fn with_column(self, name: &str) -> Self {
        self.map_message(|m| format!("column {name:?}: {m}"))
    }

    /// Prefix the error's detail message with `column "<name>": ` when a column name is present.
    #[doc(hidden)]
    pub fn with_optional_column(self, name: Option<&str>) -> Self {
        match name {
            Some(name) => self.with_column(name),
            None => self,
        }
    }
}

/// Convenience result alias used throughout the core.
pub type Result<T> = std::result::Result<T, VolasError>;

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
            (VolasError::UnsupportedDType("detail".into()), "unsupported dtype: detail"),
            (VolasError::Shape("detail".into()), "shape error: detail"),
            (VolasError::Index("detail".into()), "index error: detail"),
            (VolasError::Key("detail".into()), "key error: detail"),
            (VolasError::Value("detail".into()), "value error: detail"),
            (VolasError::DuplicateIndexLabel { label: "2".into(), position: 0 },
                "value error: cannot append a row labelled 2: an earlier row has that label (only the last row can be replaced)"),
            (VolasError::Overflow("detail".into()), "overflow: detail"),
            (VolasError::PrecisionLoss("detail".into()), "precision loss: detail"),
            (VolasError::InvalidCastValue("detail".into()), "invalid cast value: detail"),
            (VolasError::Memory("detail".into()), "memory error: detail"),
            (VolasError::Parse("detail".into()), "parse error: detail"),
            (VolasError::Directive("detail".into()), "directive error: detail"),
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
    fn with_column_prefixes_detail_without_repeating_variant_label() {
        let err = VolasError::PrecisionLoss("9007199254740993 is not exactly representable as float64".into())
            .with_column("when");
        assert_eq!(
            err,
            VolasError::PrecisionLoss(
                "column \"when\": 9007199254740993 is not exactly representable as float64".into()
            )
        );
        assert_eq!(
            err.to_string(),
            "precision loss: column \"when\": 9007199254740993 is not exactly representable as float64"
        );
    }

    #[test]
    fn column_not_found_and_with_column_escape_quotes_identically() {
        let name = "a\"b";
        assert_eq!(
            VolasError::ColumnNotFound(name.into()).to_string(),
            "column \"a\\\"b\" not found"
        );
        let prefixed = VolasError::Value("bad".into()).with_column(name);
        assert_eq!(prefixed.detail().as_ref(), "column \"a\\\"b\": bad");
    }

}

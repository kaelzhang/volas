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
    /// access is the rare, cold failure, and every other error — and every `Result`
    /// on a hot path — keeps the size of one message.
    Io(Box<IoFailure>),

    /// A structured value conflict carrying domain fields so frontends can
    /// render host-specific hints without parsing English error text. Boxed to
    /// keep `VolasError` no larger than one message.
    ValueConflict(Box<ValueConflict>),
}

/// Single source of truth for all message-bearing [`VolasError`] variants.
macro_rules! for_message_variants {
    ($macro:ident) => {
        $macro! {
            (ColumnNotFound, Column, "column", |f, m| write!(f, "column {m:?} not found")),
            (DType, DType, "dtype", |f, m| write!(f, "dtype error: {m}")),
            (UnsupportedDType, UnsupportedDType, "unsupported_dtype", |f, m| write!(f, "unsupported dtype: {m}")),
            (Shape, Shape, "shape", |f, m| write!(f, "shape error: {m}")),
            (Index, Index, "index", |f, m| write!(f, "index error: {m}")),
            (Key, Key, "key", |f, m| write!(f, "key error: {m}")),
            (Value, Value, "value", |f, m| write!(f, "value error: {m}")),
            (Overflow, Overflow, "overflow", |f, m| write!(f, "overflow: {m}")),
            (PrecisionLoss, PrecisionLoss, "precision_loss", |f, m| write!(f, "precision loss: {m}")),
            (InvalidCastValue, InvalidCastValue, "invalid_cast_value", |f, m| write!(f, "invalid cast value: {m}")),
            (Memory, Memory, "memory", |f, m| write!(f, "memory error: {m}")),
            (Parse, Parse, "parse", |f, m| write!(f, "parse error: {m}")),
            (Directive, Directive, "directive", |f, m| write!(f, "directive error: {m}")),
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

/// Structured payload for [`VolasError::ValueConflict`].
///
/// Its [`fmt::Display`] produces the language-neutral English text seen by Rust
/// callers; frontends format host-specific hints directly from these fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueConflict {
    /// Adding `column` would shadow built-in `command` used by surviving
    /// cached directive columns `cached`.
    CachedDirectiveUsesBuiltinCommand {
        column: String,
        command: String,
        cached: Vec<String>,
    },
    /// Appending rows that include `cached` directive columns this frame
    /// computes itself; `data` lists the frame's data columns.
    AppendIncludesCachedDirectiveColumns {
        cached: Vec<String>,
        data: Vec<String>,
    },
    /// Appending `label` collides with an earlier row still retained in the
    /// bounded window's hidden margin.
    RetainedInHiddenMargin {
        label: String,
    },
    /// A row `label` is not an exact period start on the frame's `interval` grid.
    LabelOffTimeFrameGrid {
        interval: String,
        label: String,
    },
}

fn write_quoted_list(f: &mut fmt::Formatter<'_>, names: &[String]) -> fmt::Result {
    for (i, name) in names.iter().enumerate() {
        if i > 0 {
            f.write_str(", ")?;
        }
        write!(f, "'{name}'")?;
    }
    Ok(())
}

impl ValueConflict {
    /// Core English sentence shared by `Display` and language-binding hints,
    /// without trailing punctuation or binding-specific suffixes.
    #[doc(hidden)]
    pub fn write_lead(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CachedDirectiveUsesBuiltinCommand { column, command, cached } => {
                write!(f, "cannot add column '{column}': ")?;
                if cached.len() == 1 {
                    write!(
                        f,
                        "the cached directive '{}' uses the built-in command '{command}' under \
                         that name. Rename the new column, or drop the cached directive first",
                        cached[0]
                    )
                } else {
                    f.write_str("the cached directives ")?;
                    write_quoted_list(f, cached)?;
                    write!(
                        f,
                        " use the built-in command '{command}' under that name. Rename the new \
                         column, or drop the cached directives first"
                    )
                }
            }
            Self::AppendIncludesCachedDirectiveColumns { cached, .. } => {
                f.write_str("cannot append columns [")?;
                write_quoted_list(f, cached)?;
                f.write_str(
                    "]: they are cached directives that this DataFrame computes itself. \
                     Select the data columns first",
                )
            }
            Self::RetainedInHiddenMargin { label } => write!(
                f,
                "cannot append label {label}: an earlier row with that label is still retained \
                 in the window's hidden margin"
            ),
            Self::LabelOffTimeFrameGrid { interval, label } => {
                write!(f, "time_frame {interval}: label {label} is not a period start")
            }
        }
    }

    /// Return [`Self::write_lead`] as an owned string.
    #[doc(hidden)]
    pub fn lead(&self) -> String {
        struct Lead<'a>(&'a ValueConflict);
        impl fmt::Display for Lead<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.write_lead(f)
            }
        }
        Lead(self).to_string()
    }
}

impl fmt::Display for ValueConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_lead(f)?;
        match self {
            Self::CachedDirectiveUsesBuiltinCommand { .. } => f.write_str("."),
            Self::AppendIncludesCachedDirectiveColumns { data, .. } => {
                if data.is_empty() {
                    f.write_str(".")
                } else {
                    f.write_str(" (")?;
                    write_quoted_list(f, data)?;
                    f.write_str(").")
                }
            }
            Self::RetainedInHiddenMargin { .. } | Self::LabelOffTimeFrameGrid { .. } => Ok(()),
        }
    }
}

macro_rules! impl_volas_error_tables {
    ($(($variant:ident, $kind:ident, $tag:literal, |$f:ident, $m:ident| $display:expr),)*) => {
        /// Validated discriminant of a serialized [`VolasError`].
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum ErrorKind {
            $($kind,)*
        }

        impl ErrorKind {
            /// Parse a serialized error kind name produced by [`VolasError::state_parts`].
            pub fn parse(kind: &str) -> Option<Self> {
                Some(match kind {
                    $($tag => Self::$kind,)*
                    _ => return None,
                })
            }

            /// Reconstruct the [`VolasError`] for this kind and detail message.
            pub fn into_error(self, message: String) -> VolasError {
                match self {
                    $(Self::$kind => VolasError::$variant(message),)*
                }
            }
        }

        impl VolasError {
            /// Transform freeform detail, including an I/O message. Structured
            /// value conflicts derive their detail from their fields.
            #[doc(hidden)]
            pub fn map_message(self, f: impl FnOnce(String) -> String) -> Self {
                match self {
                    $(Self::$variant(m) => Self::$variant(f(m)),)*
                    Self::Io(mut failure) => {
                        failure.message = f(std::mem::take(&mut failure.message));
                        Self::Io(failure)
                    }
                    Self::ValueConflict(conflict) => Self::ValueConflict(conflict),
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
                    Self::ValueConflict(conflict) => Cow::Owned(conflict.to_string()),
                }
            }

            /// Stable `(kind, message)` pair for serializing a cached computation error.
            ///
            /// Returns `None` for [`VolasError::Io`], which is not a cacheable computation
            /// error and must not silently round-trip as another exception class.
            #[doc(hidden)]
            pub fn state_parts(&self) -> Option<(&'static str, String)> {
                Some(match self {
                    $(Self::$variant(m) => ($tag, m.clone()),)*
                    Self::Io(_) => return None,
                    Self::ValueConflict(conflict) => ("value", conflict.to_string()),
                })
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
                    Self::ValueConflict(conflict) => write!(f, "value error: {conflict}"),
                }
            }
        }
    };
}

for_message_variants!(impl_volas_error_tables);

impl VolasError {
    /// Wrap a structured [`ValueConflict`] in a [`VolasError`].
    #[doc(hidden)]
    pub fn value_conflict(conflict: ValueConflict) -> Self {
        Self::ValueConflict(Box::new(conflict))
    }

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
    /// Structured value conflicts retain their original detail.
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
    fn an_error_is_no_larger_than_one_message() {
        // every `Result` on a hot path carries this type: the rare I/O failure is boxed
        assert!(std::mem::size_of::<VolasError>() <= std::mem::size_of::<String>() + std::mem::size_of::<usize>());
    }

    #[test]
    fn state_parts_round_trip_every_cacheable_variant_and_refuse_io() {
        for error in [
            VolasError::ColumnNotFound("c".into()),
            VolasError::DType("d".into()),
            VolasError::UnsupportedDType("u".into()),
            VolasError::Shape("s".into()),
            VolasError::Index("i".into()),
            VolasError::Key("k".into()),
            VolasError::Value("v".into()),
            VolasError::Directive("dir".into()),
            VolasError::Overflow("o".into()),
            VolasError::PrecisionLoss("pl".into()),
            VolasError::InvalidCastValue("icv".into()),
            VolasError::Memory("m".into()),
            VolasError::Parse("p".into()),
        ] {
            let (kind, message) = error.state_parts().expect("cacheable variant");
            assert_eq!(ErrorKind::parse(kind).unwrap().into_error(message), error);
        }
        let io = VolasError::io(&std::io::Error::other("closed"), std::path::Path::new("a.csv"));
        assert!(io.state_parts().is_none());
        assert!(ErrorKind::parse("bogus").is_none());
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

    #[test]
    fn value_conflict_displays_neutral_english_without_python_syntax() {
        let single = VolasError::value_conflict(ValueConflict::CachedDirectiveUsesBuiltinCommand {
            column: "change".into(),
            command: "change".into(),
            cached: vec!["close*change".into()],
        });
        assert_eq!(
            single.to_string(),
            "value error: cannot add column 'change': the cached directive 'close*change' uses the \
             built-in command 'change' under that name. Rename the new column, or drop the cached \
             directive first."
        );

        let multi = VolasError::value_conflict(ValueConflict::CachedDirectiveUsesBuiltinCommand {
            column: "change".into(),
            command: "change".into(),
            cached: vec!["a".into(), "b".into()],
        });
        assert_eq!(
            multi.to_string(),
            "value error: cannot add column 'change': the cached directives 'a', 'b' use the \
             built-in command 'change' under that name. Rename the new column, or drop the cached \
             directives first."
        );

        let append = VolasError::value_conflict(ValueConflict::AppendIncludesCachedDirectiveColumns {
            cached: vec!["ema:12".into()],
            data: vec!["open".into(), "close".into()],
        });
        assert_eq!(
            append.to_string(),
            "value error: cannot append columns ['ema:12']: they are cached directives that this \
             DataFrame computes itself. Select the data columns first ('open', 'close')."
        );
        assert_eq!(
            append.detail().as_ref(),
            "cannot append columns ['ema:12']: they are cached directives that this DataFrame \
             computes itself. Select the data columns first ('open', 'close')."
        );

        let append_empty = VolasError::value_conflict(
            ValueConflict::AppendIncludesCachedDirectiveColumns {
                cached: vec!["ema:12".into()],
                data: vec![],
            },
        );
        assert_eq!(
            append_empty.to_string(),
            "value error: cannot append columns ['ema:12']: they are cached directives that this \
             DataFrame computes itself. Select the data columns first."
        );

        let margin = VolasError::value_conflict(ValueConflict::RetainedInHiddenMargin {
            label: "20".into(),
        });
        assert_eq!(
            margin.to_string(),
            "value error: cannot append label 20: an earlier row with that label is still retained \
             in the window's hidden margin"
        );
        assert_eq!(
            margin.detail().as_ref(),
            "cannot append label 20: an earlier row with that label is still retained in the \
             window's hidden margin"
        );

        let off_grid = VolasError::value_conflict(ValueConflict::LabelOffTimeFrameGrid {
            interval: "5m".into(),
            label: "2024-01-01 00:01:00".into(),
        });
        assert_eq!(
            off_grid.to_string(),
            "value error: time_frame 5m: label 2024-01-01 00:01:00 is not a period start"
        );
        assert_eq!(
            off_grid.detail().as_ref(),
            "time_frame 5m: label 2024-01-01 00:01:00 is not a period start"
        );
    }
}

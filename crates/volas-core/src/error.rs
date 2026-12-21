//! Error type for the volas core kernel.

use std::borrow::Cow;
use std::fmt;

/// Origin of a [`VolasError::Memory`] refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryRefusalOrigin {
    /// Refused by a caller-specified cap (`MemoryBudget::with_cap`).
    ExplicitCap,
    /// Refused by the host's physical memory ceiling.
    HostCap,
    /// Refused by the OS / global allocator (OOM).
    Allocator,
}

/// Structured details for a [`VolasError::Memory`] refusal.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryFailure {
    pub message: String,
    pub explicit_cap: bool,
    pub origin: MemoryRefusalOrigin,
    pub limit_bytes: u128,
    pub requested_bytes: u128,
    pub additional_debit_bytes: u128,
    pub available_bytes: u64,
}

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
    Memory(Box<MemoryFailure>),

    /// An operation's pre-funded allocation plan was under-quoted and could not
    /// satisfy an internal allocation request.
    PlanExhausted {
        role: &'static str,
        count: usize,
        requested_bytes: u128,
    },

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
        }
    };
}

fn duplicate_label_detail(label: &str) -> String {
    format!("cannot append a row labelled {label}: an earlier row has that label (only the last row can be replaced)")
}

fn plan_exhausted_detail(role: &str, count: usize, requested_bytes: u128) -> String {
    if requested_bytes > 0 {
        format!(
            "cannot reserve {count} {role}: {requested_bytes} bytes exceed the operation's pre-funded plan (internal accounting error)"
        )
    } else {
        format!(
            "cannot reserve {count} {role}: exceeds the operation's pre-funded plan (internal accounting error)"
        )
    }
}

macro_rules! impl_volas_error_tables {
    ($(($variant:ident, |$f:ident, $m:ident| $display:expr),)*) => {
        impl VolasError {
            /// Transform freeform detail, including a memory refusal message. Index collisions keep their structured fields.
            #[doc(hidden)]
            pub fn map_message(self, f: impl FnOnce(String) -> String) -> Self {
                match self {
                    $(Self::$variant(m) => Self::$variant(f(m)),)*
                    Self::Memory(mut failure) => {
                        failure.message = f(std::mem::take(&mut failure.message));
                        Self::Memory(failure)
                    }
                    error @ Self::PlanExhausted { .. } => error,
                    error @ Self::DuplicateIndexLabel { .. } => error,
                }
            }

            /// Return the error's detail text without any `Display` variant prefix.
            ///
            /// Use this when embedding a [`VolasError`] detail inside another error
            /// message across crate boundaries instead of `Display` / `to_string()`.
            pub fn detail(&self) -> Cow<'_, str> {
                match self {
                    $(Self::$variant(m) => Cow::Borrowed(m.as_str()),)*
                    Self::Memory(failure) => Cow::Borrowed(failure.message.as_str()),
                    Self::PlanExhausted {
                        role,
                        count,
                        requested_bytes,
                    } => Cow::Owned(plan_exhausted_detail(role, *count, *requested_bytes)),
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
                    Self::Memory(failure) => write!(f, "memory error: {}", failure.message),
                    Self::PlanExhausted {
                        role,
                        count,
                        requested_bytes,
                    } => write!(
                        f,
                        "plan exhausted: {}",
                        plan_exhausted_detail(role, *count, *requested_bytes)
                    ),
                    Self::DuplicateIndexLabel { label, .. } => write!(f, "value error: {}", duplicate_label_detail(label)),
                }
            }
        }
    };
}

for_message_variants!(impl_volas_error_tables);

impl VolasError {
    /// Construct a structured [`VolasError::Memory`].
    #[inline]
    pub fn memory_failure(
        message: impl Into<String>,
        explicit_cap: bool,
        limit_bytes: u128,
        requested_bytes: u128,
    ) -> Self {
        let origin = if explicit_cap {
            MemoryRefusalOrigin::ExplicitCap
        } else if limit_bytes == 0 {
            MemoryRefusalOrigin::Allocator
        } else {
            MemoryRefusalOrigin::HostCap
        };
        Self::Memory(Box::new(MemoryFailure {
            message: message.into(),
            explicit_cap,
            origin,
            limit_bytes,
            requested_bytes,
            additional_debit_bytes: requested_bytes,
            available_bytes: 0,
        }))
    }

    /// Construct a quantized [`VolasError::Memory`] with full AR7 refusal details.
    #[inline]
    pub fn quantized_memory_failure(
        message: impl Into<String>,
        origin: MemoryRefusalOrigin,
        requested_bytes: u128,
        additional_debit_bytes: u128,
        available_bytes: u64,
        limit_bytes: u128,
    ) -> Self {
        Self::Memory(Box::new(MemoryFailure {
            message: message.into(),
            explicit_cap: origin == MemoryRefusalOrigin::ExplicitCap,
            origin,
            limit_bytes,
            requested_bytes,
            additional_debit_bytes,
            available_bytes,
        }))
    }

    /// Construct an allocator-origin [`VolasError::Memory`] without panicking on OOM.
    #[cold]
    #[inline(never)]
    pub fn allocator_failure(count: usize, role: &str) -> Self {
        Self::quantized_memory_failure(
            format!("cannot reserve {count} {role}"),
            MemoryRefusalOrigin::Allocator,
            0,
            0,
            0,
            0,
        )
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
            (VolasError::memory_failure("detail", false, 0, 0), "memory error: detail"),
            (
                VolasError::PlanExhausted {
                    role: "scratch",
                    count: 4,
                    requested_bytes: 32,
                },
                "plan exhausted: cannot reserve 4 scratch: 32 bytes exceed the operation's pre-funded plan (internal accounting error)",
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

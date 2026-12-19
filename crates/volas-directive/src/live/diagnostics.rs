//! Directive errors crossing the live-frame and evaluation boundaries.

use std::fmt;

use volas_core::VolasError;
use volas_time::TimeError;

/// Syntax or binding/validation error for a directive expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DirectiveError {
    /// A directive string that could not be tokenized / parsed (annotated with line / column).
    Parse(String),
    /// A well-formed directive that failed command, argument, or column binding / validation.
    Directive(String),
}

impl DirectiveError {
    /// The underlying error message without the category prefix.
    pub fn detail(&self) -> &str {
        match self {
            Self::Parse(msg) | Self::Directive(msg) => msg.as_str(),
        }
    }
}

impl fmt::Display for DirectiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(msg) => write!(f, "parse error: {msg}"),
            Self::Directive(msg) => write!(f, "directive error: {msg}"),
        }
    }
}

impl std::error::Error for DirectiveError {}

#[derive(Debug)]
pub enum ServiceError {
    Core(VolasError),
    Directive(DirectiveError),
    Bound(BoundRejection),
    MissingInput { column: String },
    Conflict(LiveConflict),
    Time(TimeError),
    Continuation(ContinuationError),
}

#[derive(Debug)]
pub enum LiveConflict {
    CachedDirectiveUsesBuiltinCommand { column: String, command: String, cached: Vec<String> },
    AppendIncludesCachedDirectiveColumns { cached: Vec<String>, data: Vec<String> },
    RetainedLabel { label: String },
    StaleComputed { columns: Vec<String>, cause: &'static str },
}

#[derive(Debug)]
pub enum ContinuationError {
    Format,
    Malformed,
    Binding { column: String },
    History { column: String },
}

impl ServiceError {
    pub(crate) fn execution(error: VolasError) -> Self {
        match error {
            VolasError::ColumnNotFound(column) => Self::MissingInput { column },
            error => Self::Core(error),
        }
    }

    pub(crate) fn map_missing_input(self) -> Self {
        match self {
            Self::Core(VolasError::ColumnNotFound(column)) => Self::MissingInput { column },
            other => other,
        }
    }
}

impl From<VolasError> for ServiceError {
    fn from(error: VolasError) -> Self { Self::Core(error) }
}

impl From<DirectiveError> for ServiceError {
    fn from(error: DirectiveError) -> Self { Self::Directive(error) }
}

impl From<TimeError> for ServiceError {
    fn from(error: TimeError) -> Self { Self::Time(error) }
}

impl From<BoundRejection> for ServiceError {
    fn from(error: BoundRejection) -> Self { Self::Bound(error) }
}

impl fmt::Display for ServiceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => fmt::Display::fmt(error, f),
            Self::Directive(error) => fmt::Display::fmt(error, f),
            Self::Bound(error) => fmt::Display::fmt(error, f),
            Self::Time(error) => fmt::Display::fmt(error, f),
            Self::MissingInput { column } => write!(f, "directive error: column {column:?} not found"),
            Self::Conflict(conflict) => match conflict {
                LiveConflict::CachedDirectiveUsesBuiltinCommand { column, command, cached } => write!(
                    f, "cannot add column {column:?}: it shadows the built-in command {command:?} used by cached directives {cached:?}"
                ),
                LiveConflict::AppendIncludesCachedDirectiveColumns { cached, data } => write!(
                    f, "cannot append cached directive columns {cached:?}; append data columns {data:?}"
                ),
                LiveConflict::RetainedLabel { label } => write!(
                    f, "label {label} is already in the retained lookback margin"
                ),
                LiveConflict::StaleComputed { columns, cause } => write!(
                    f, "frame has stale computed directive columns after {cause}: {columns:?}; refresh them before reading or editing, or drop them"
                ),
            },
            Self::Continuation(error) => match error {
                ContinuationError::Format => f.write_str("unsupported live continuation format"),
                ContinuationError::Malformed => f.write_str("malformed live continuation record"),
                ContinuationError::Binding { column } => write!(
                    f, "live continuation does not match the data for column {column:?}"
                ),
                ContinuationError::History { column } => write!(
                    f, "live continuation has inconsistent history for column {column:?}"
                ),
            },
        }
    }
}

impl std::error::Error for ServiceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(error) => Some(error),
            Self::Directive(error) => Some(error),
            Self::Time(error) => Some(error),
            _ => None,
        }
    }
}

/// Structured cause of a [`BoundRejection`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundRejectionKind {
    WindowLookback { required: usize, kept: usize },
    Accumulating,
    Counted,
    Recursive { capacity: usize },
}

/// Structured reason why a directive cannot be computed on-demand on a bounded [`super::LiveFrame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundRejection {
    /// Original directive text as requested by the caller.
    pub text: String,
    /// Structured reason the directive exceeds the bounded frame's policy.
    pub kind: BoundRejectionKind,
    /// Canonical directive spelling.
    pub canonical: String,
    /// Whether the directive is already materialized as a computed column on the frame.
    pub is_declared: bool,
    /// The frame's logical output window length.
    pub window: usize,
}

impl BoundRejectionKind {
    /// The common domain reason, before an entry point adds its calling syntax.
    pub fn reason(&self) -> std::borrow::Cow<'static, str> {
        match *self {
            Self::WindowLookback { required, kept } => format!(
                "it reads {required} rows before each row, more than the {kept} rows kept"
            ).into(),
            Self::Accumulating => "it carries a running accumulator (a class-2 directive)".into(),
            Self::Counted => "it counts a run of rows (a class-3 directive)".into(),
            Self::Recursive { capacity } => format!(
                "each of its values depends on every row before it, and the frame keeps only its \
                 last {capacity} rows"
            ).into(),
        }
    }
}

impl std::fmt::Display for BoundRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let reason = self.kind.reason();
        if self.is_declared {
            write!(
                f, "cannot compute '{}' from this windowed frame's rows: {reason}. It is declared — read its column '{}'.",
                self.text, self.canonical
            )
        } else {
            write!(
                f, "cannot compute '{}' on this windowed frame: {reason}. Declare it when constructing the frame, or compute it on an unbounded frame.",
                self.text
            )
        }
    }
}

impl From<BoundRejection> for VolasError {
    fn from(rejection: BoundRejection) -> Self {
        Self::Value(rejection.to_string())
    }
}

/// Structured conflict when a declared directive's canonical column name collides with
/// a physical data column (either by exact name or shared directive identity).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclarableConflict {
    pub text: String,
    pub canonical: String,
    pub data_column: String,
    pub kind: DeclarableConflictKind,
}

/// How the physical label collides with the declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclarableConflictKind {
    ExactName,
    SharedDirectiveIdentity,
}

impl From<DeclarableConflict> for VolasError {
    fn from(conflict: DeclarableConflict) -> Self {
        if conflict.kind == DeclarableConflictKind::ExactName {
            VolasError::Value(format!(
                "cannot declare '{}': its column name '{}' is a data column of this frame. \
                 Rename the data column or declare another directive.",
                conflict.text, conflict.canonical
            ))
        } else {
            VolasError::Value(format!(
                "cannot declare '{}': its column name '{}' shares directive identity with data \
                 column '{}' of this frame. Rename the data column or declare another directive.",
                conflict.text, conflict.canonical, conflict.data_column
            ))
        }
    }
}

/// Structured domain error returned by bounded-frame construction (`into_bounded` / `bounded_with`),
/// allowing language bindings to format binding-specific hints while keeping `volas-directive`
/// language-neutral.
#[derive(Debug)]
pub enum BoundedError {
    EmptyDirectives,
    DeclarableConflict(DeclarableConflict),
    KeptMarginExceeded {
        text: String,
        kept: usize,
        required: usize,
    },
    MissingDirectiveDeclaration,
    Core(VolasError),
    Directive(DirectiveError),
    Service(ServiceError),
}

impl From<VolasError> for BoundedError {
    fn from(err: VolasError) -> Self {
        Self::Core(err)
    }
}

impl From<DirectiveError> for BoundedError {
    fn from(err: DirectiveError) -> Self {
        Self::Directive(err)
    }
}

impl From<ServiceError> for BoundedError {
    fn from(error: ServiceError) -> Self {
        match error {
            ServiceError::Core(err) => Self::Core(err),
            other => Self::Service(other),
        }
    }
}

impl From<DeclarableConflict> for BoundedError {
    fn from(conflict: DeclarableConflict) -> Self {
        Self::DeclarableConflict(conflict)
    }
}

impl From<BoundedError> for VolasError {
    fn from(err: BoundedError) -> Self {
        match err {
            BoundedError::EmptyDirectives => VolasError::Value(
                "window lookback directives must not be empty".into(),
            ),
            BoundedError::DeclarableConflict(conflict) => conflict.into(),
            BoundedError::KeptMarginExceeded {
                text,
                kept,
                required,
            } => kept_margin_error(&text, kept, required),
            BoundedError::MissingDirectiveDeclaration => missing_directive_declaration(),
            BoundedError::Core(err) | BoundedError::Service(ServiceError::Core(err)) => err,
            BoundedError::Directive(err) => VolasError::Value(err.to_string()),
            BoundedError::Service(err) => VolasError::Value(err.to_string()),
        }
    }
}

impl std::fmt::Display for BoundedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyDirectives => f.write_str("window lookback directives must not be empty"),
            Self::DeclarableConflict(conflict) => {
                let error = VolasError::from(conflict.clone());
                f.write_str(&error.detail())
            }
            Self::KeptMarginExceeded { text, kept, required } => {
                f.write_str(&kept_margin_error(text, *kept, *required).detail())
            }
            Self::MissingDirectiveDeclaration => f.write_str(&missing_directive_declaration().detail()),
            Self::Core(error) => std::fmt::Display::fmt(error, f),
            Self::Directive(error) => std::fmt::Display::fmt(error, f),
            Self::Service(error) => std::fmt::Display::fmt(error, f),
        }
    }
}

#[cold]
#[inline(never)]
fn kept_margin_error(text: &str, kept: usize, required: usize) -> VolasError {
    VolasError::Value(format!(
        "cannot keep '{text}' on a windowed frame with lookback={kept}: it reads {required} \
         rows before each row. Declare it in the window lookback, or drop the column first."
    ))
}

#[cold]
#[inline(never)]
fn missing_directive_declaration() -> VolasError {
    VolasError::Value("non-default indicator options require a declared directive".into())
}

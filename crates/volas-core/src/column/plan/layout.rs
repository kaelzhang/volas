//! Output layouts shared by built and unbuilt casts.

use crate::{Column, DatetimeParseErrors, FloatNaNMode};
use crate::column::TextCastPrice;

use super::{fixed_dense, fixed_maybe_masked, BufferKind, CastTarget, ColumnOpAction, DType, ValiditySpec};

/// The destination layout known from the input declaration, including where
/// evidence about the input cells can refine its price.
#[derive(Clone, Copy)]
pub(in crate::column) enum CastLayout {
    Known(ColumnOpAction),
    EpochIntegers { rows: usize },
    Text { rows: usize },
}

impl CastLayout {
    fn action(
        self,
        text: impl FnOnce() -> TextCastPrice,
    ) -> ColumnOpAction {
        match self {
            Self::Known(action) => action,
            Self::EpochIntegers { .. } => ColumnOpAction::ZeroCopy,
            Self::Text { rows } => {
                let price = text();
                ColumnOpAction::Materialize {
                    persistent: BufferKind::StrColumn {
                        rows,
                        spare_rows: 0,
                        payload_bytes: price.payload_bytes,
                        spare_bytes: 0,
                        validity: if price.has_missing {
                            ValiditySpec::Bitmap { rows }
                        } else {
                            ValiditySpec::None
                        },
                    },
                    transient: 0,
                }
            }
        }
    }

    pub(in crate::column) fn mandatory(self) -> ColumnOpAction {
        self.action(TextCastPrice::default)
    }

    /// Check the target I64 extent even when the epoch storage can be reused.
    /// The final allocation quote still charges zero for the shared storage.
    pub(in crate::column) fn preflight(self) -> ColumnOpAction {
        match self {
            Self::EpochIntegers { rows } => ColumnOpAction::Materialize {
                persistent: fixed_dense(DType::I64, rows),
                transient: 0,
            },
            _ => self.mandatory(),
        }
    }

    /// Price the conditional bitmap or text payload only when the layout needs it.
    pub(in crate::column) fn for_column(self, col: &Column) -> ColumnOpAction {
        self.action(|| col.text_cast_price())
    }
}

/// The common layout rule for built and unbuilt casts. The fallible entry points
/// check the declared dtype before refining this layout with values.
pub(in crate::column) fn cast_layout(target: CastTarget<'_>, dtype: DType, n: usize) -> CastLayout {
    let can_mask_epoch = matches!(target, CastTarget::Ingest { errors: DatetimeParseErrors::Coerce, .. })
        || dtype.is_float() && matches!(target, CastTarget::Ingest { nan_to_na: FloatNaNMode::AsNA, .. });
    let target = target.dtype();
    if dtype == target {
        return CastLayout::Known(ColumnOpAction::ZeroCopy);
    }
    let action = match (target, dtype) {
        (DType::Utf8, _) => return CastLayout::Text { rows: n },
        (DType::Datetime, source) if source == DType::Utf8 || can_mask_epoch => ColumnOpAction::Materialize {
            persistent: fixed_maybe_masked(target, n, true),
            transient: 0,
        },
        (DType::I64, DType::Datetime) => return CastLayout::EpochIntegers { rows: n },
        (DType::F32 | DType::F64 | DType::I64 | DType::I32, DType::Utf8) => ColumnOpAction::Materialize {
            persistent: fixed_maybe_masked(target, n, true),
            transient: n as u128,
        },
        (DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::Datetime | DType::Bool, _) => {
            ColumnOpAction::Materialize { persistent: fixed_dense(target, n), transient: 0 }
        }
    };
    CastLayout::Known(action)
}

/// The most UTF-8 bytes casting one cell of `dtype` to [`DType::Utf8`] writes:
/// a float's shortest round-trip digits written without an exponent — a sign, `0.`
/// and at most 324 (`f64`) or 45 (`f32`) fractional digits, the last one no finer
/// than the type's least subnormal, or at most 309 / 39 integer digits — an integer's
/// sign and digits, `False`, a datetime's `YYYY-MM-DD HH:MM:SS.fffffffff` (years
/// 1677–2262), and a string's own bytes (no cast).
pub(super) const fn astype_str_cell_max(dtype: DType) -> u128 {
    match dtype {
        DType::F64 => 1 + 2 + 324,
        DType::F32 => 1 + 2 + 45,
        DType::I64 => 20,
        DType::I32 => 11,
        DType::Bool => 5,
        DType::Datetime => 29,
        DType::Utf8 => 0,
    }
}

/// The most storage casting a column not yet built to `target` needs, by the rule a
/// built column's cast is planned by ([`cast_layout`]), from what is known before its
/// cells exist: its `rows`, its dtype when known — with none known, the most any
/// dtype's cast keeps and the most any needs meanwhile — and, for a cast to text, the
/// exact `text` its readable values format to ([`TextCastPrice`]). Without it any cell
/// may be missing, and each formats to the most text its dtype writes
/// ([`astype_str_cell_max`]), so the cast of the column once built never needs more.
pub fn plan_astype_unbuilt(dtype: Option<DType>, rows: usize, target: DType, text: Option<TextCastPrice>) -> ColumnOpAction {
    unbuilt_cast_layout(CastTarget::DType(target), dtype, rows, text)
}

pub(super) fn unbuilt_cast_layout(
    target: CastTarget<'_>, dtype: Option<DType>, rows: usize, text: Option<TextCastPrice>,
) -> ColumnOpAction {
    let unbuilt = |dtype: DType| {
        cast_layout(target, dtype, rows).action(
            || text.unwrap_or_else(|| TextCastPrice {
                payload_bytes: (rows as u128).saturating_mul(astype_str_cell_max(dtype)),
                has_missing: true,
            }),
        )
    };
    if let Some(dtype) = dtype {
        return unbuilt(dtype);
    }
    let (persistent, transient) = DType::ALL.into_iter().map(unbuilt).fold((0u128, 0u128), |(p, t), action| {
        (p.max(action.persistent_bytes()), t.max(action.transient_bytes()))
    });
    ColumnOpAction::Materialize { persistent: BufferKind::Overhead { bytes: persistent }, transient }
}

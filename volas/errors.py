"""Exception hierarchy for volas.

Every volas domain error inherits both :class:`VolasError` and the matching
Python built-in exception, following the first-principles taxonomy:

* :class:`DTypeError` (``TypeError``): static dtype, schema, or argument-type
  incompatibility decided before inspecting any row (including an incompatible
  ``na_value`` type for a temporal target, converting between calendar and
  fixed ``timedelta64`` units, exporting a ``float`` or ``bool`` column to
  ``datetime64`` / ``timedelta64``, or an incompatible Arrow
  ``requested_schema``).
* :class:`UnsupportedDTypeError` (:class:`DTypeError`): unrecognised dtype
  specifier or unsupported external schema type (e.g. Arrow column format).
* :class:`OutOfBoundsError` (``OverflowError``): a count, capacity or storage
  layout exceeds representable bounds, or a present value's magnitude exceeds
  the target's fixed-width range (fixed-width integer overflow,
  ``±inf`` to integer, finite float or integer past the ``float16`` finite
  range ``±65504``, finite float past the ``float32`` range, timestamp unit
  overflow or the ``i64::MIN`` ``NaT`` sentinel).
* :class:`PrecisionLossError` (``ValueError``): a present value cannot be
  represented without losing precision or exactness (e.g. an in-range integer
  or datetime value that needs more significant bits than the target float
  holds — every integer within ``±2**53`` for ``float64``, ``±2**24`` for
  ``float32``, ``±2**11`` for ``float16`` is exact; within the target's finite
  range, values such as ``2**53 + 1`` raise while exact powers such as
  ``2**60`` succeed in ``float64``, whereas integers exceeding the ``float16``
  finite range ``±65504`` raise :class:`OutOfBoundsError` — a non-integer
  float such as ``1.5`` to integer, or a time-unit conversion with a
  sub-unit remainder on input, export, or ``na_value``).
* :class:`InvalidCastValueError` (``ValueError``): a present value is outside
  the target's domain for a non-magnitude reason (e.g. valid ``NaN`` to
  integer or ``bool``, or non-ASCII text to a NumPy ``S`` byte-string target).
* :class:`DirectiveError` (``ValueError``): base class for directive syntax
  (:class:`DirectiveSyntaxError`) and binding/argument
  (:class:`DirectiveValueError`) errors; errors raised while computing a
  bound directive keep their own class.

Caller operation budget and allocator refusals raise the built-in
``MemoryError``. Standalone ``Series.from_arrow`` and ``DataFrame.from_arrow``
raise ``ValueError`` when the import exceeds the effective byte cap (host
physical memory, lowered by ``max_bytes`` if supplied). A stream's cap
includes Volas-owned schema, batch and column directory storage. Borrowed producer
buffers are outside the cap.
"""


class VolasError(Exception):
    """Base class for all volas library exceptions."""


class DTypeError(TypeError, VolasError):
    """Static dtype, schema, or argument-type incompatibility."""


class UnsupportedDTypeError(DTypeError):
    """An unrecognised dtype specifier or unsupported external schema type."""


class OutOfBoundsError(OverflowError, VolasError):
    """A value, count, capacity or storage layout exceeds representable bounds."""


class PrecisionLossError(ValueError, VolasError):
    """A present value cannot be represented without losing precision or exactness."""


class InvalidCastValueError(ValueError, VolasError):
    """A present value is outside the target's domain (e.g. valid NaN to integer)."""


class DirectiveError(ValueError, VolasError):
    """Base class for volas directive errors."""


class DirectiveSyntaxError(DirectiveError):
    """A directive string could not be parsed (with line / column)."""


class DirectiveValueError(DirectiveError):
    """A directive has an unknown command / sub-command or an invalid argument."""


__all__ = [
    'VolasError',
    'DTypeError',
    'UnsupportedDTypeError',
    'OutOfBoundsError',
    'PrecisionLossError',
    'InvalidCastValueError',
    'DirectiveError',
    'DirectiveSyntaxError',
    'DirectiveValueError',
]

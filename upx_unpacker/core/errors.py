"""Exception hierarchy shared by every core module.

Every parser, decompressor and rebuilder in :mod:`core` either returns a
result or raises a subclass of :class:`ParseError`.  Low-level exceptions such
as ``IndexError``, ``struct.error``, ``RecursionError`` or ``MemoryError`` are
never allowed to escape for malformed input.
"""

from __future__ import annotations

__all__ = [
    "CancelledError",
    "DecompressionError",
    "FilterError",
    "LimitError",
    "NotPackedError",
    "ParseError",
    "TruncatedError",
    "UnsupportedError",
]


class ParseError(Exception):
    """The input is malformed, truncated, inconsistent or unsupported."""


class TruncatedError(ParseError):
    """A read or a declared extent goes past the end of the available data."""


class LimitError(ParseError):
    """A hard safety limit (size, count or depth) would be exceeded."""


class DecompressionError(ParseError):
    """A compressed stream is corrupt or does not match its declared size."""


class FilterError(ParseError):
    """A branch-target filter cannot be applied or reversed."""


class UnsupportedError(ParseError):
    """The input is well formed but uses a feature that is not implemented."""


class NotPackedError(ParseError):
    """No usable UPX structures were found in the input."""


class CancelledError(Exception):
    """A caller-supplied cancellation callback requested a stop.

    This is deliberately *not* a :class:`ParseError`: cancellation is not a
    property of the input and callers usually want to handle it separately.
    """

"""Bounds-checked byte access.

:class:`ByteReader` is a sequential cursor over an immutable buffer and the
``*_at`` helpers are random-access equivalents.  All of them validate offsets
and lengths *before* touching the data (Python slicing silently clamps and
negative indices silently wrap, so neither is relied upon) and raise
:class:`~.errors.TruncatedError` instead of ``IndexError``/``struct.error``.
"""

from __future__ import annotations

from typing import Union

from .errors import LimitError, TruncatedError

__all__ = [
    "ByteReader",
    "BytesLike",
    "as_bytes",
    "check_range",
    "cstring_at",
    "u8_at",
    "u16_at",
    "u32_at",
    "u64_at",
]

BytesLike = Union[bytes, bytearray, memoryview]

#: Default upper bound for NUL-terminated strings.
DEFAULT_MAX_CSTRING = 4096


def as_bytes(data: BytesLike) -> bytes:
    """Return *data* as an immutable :class:`bytes` object (no copy for bytes)."""
    if isinstance(data, bytes):
        return data
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    raise TypeError(f"expected a bytes-like object, got {type(data).__name__}")


def check_range(data_len: int, offset: int, size: int) -> None:
    """Raise :class:`TruncatedError` unless ``[offset, offset+size)`` fits in *data_len*."""
    if offset < 0 or size < 0 or offset + size > data_len:
        raise TruncatedError(
            f"range 0x{max(offset, 0):x}+0x{max(size, 0):x} exceeds data of size 0x{data_len:x}"
        )


def _uint_at(data: bytes, offset: int, size: int, big_endian: bool) -> int:
    check_range(len(data), offset, size)
    return int.from_bytes(data[offset : offset + size], "big" if big_endian else "little")


def u8_at(data: bytes, offset: int) -> int:
    check_range(len(data), offset, 1)
    return data[offset]


def u16_at(data: bytes, offset: int, big_endian: bool = False) -> int:
    return _uint_at(data, offset, 2, big_endian)


def u32_at(data: bytes, offset: int, big_endian: bool = False) -> int:
    return _uint_at(data, offset, 4, big_endian)


def u64_at(data: bytes, offset: int, big_endian: bool = False) -> int:
    return _uint_at(data, offset, 8, big_endian)


def cstring_at(data: bytes, offset: int, max_len: int = DEFAULT_MAX_CSTRING) -> bytes:
    """Return the NUL-terminated byte string at *offset* (without the NUL).

    Raises :class:`TruncatedError` if the data ends before a terminator and
    :class:`LimitError` if no terminator appears within *max_len* bytes.
    """
    check_range(len(data), offset, 0)
    if offset >= len(data):
        raise TruncatedError(f"string offset 0x{offset:x} is at or past the end of data")
    end = data.find(b"\x00", offset, offset + max_len + 1)
    if end < 0:
        if offset + max_len + 1 <= len(data):
            raise LimitError(f"string at 0x{offset:x} is longer than {max_len} bytes")
        raise TruncatedError(f"unterminated string at 0x{offset:x}")
    return data[offset:end]


class ByteReader:
    """Sequential, bounds-checked reader.

    The reader never reads outside ``[start, end)`` of the underlying buffer.
    ``pos`` is an absolute offset into the buffer, which keeps error messages
    and cross references meaningful.
    """

    __slots__ = ("_data", "_pos", "_start", "_end", "big_endian")

    def __init__(
        self,
        data: BytesLike,
        offset: int = 0,
        length: int | None = None,
        *,
        big_endian: bool = False,
    ) -> None:
        buf = as_bytes(data)
        if length is None:
            length = len(buf) - offset
        check_range(len(buf), offset, length)
        self._data = buf
        self._start = offset
        self._end = offset + length
        self._pos = offset
        self.big_endian = big_endian

    # -- position -------------------------------------------------------
    @property
    def pos(self) -> int:
        return self._pos

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._end

    @property
    def remaining(self) -> int:
        return self._end - self._pos

    def at_end(self) -> bool:
        return self._pos >= self._end

    def seek(self, pos: int) -> None:
        if pos < self._start or pos > self._end:
            raise TruncatedError(f"seek to 0x{pos:x} outside [0x{self._start:x}, 0x{self._end:x}]")
        self._pos = pos

    def skip(self, count: int) -> None:
        self._need(count)
        self._pos += count

    def align(self, alignment: int) -> None:
        """Advance to the next multiple of *alignment* (relative to offset 0)."""
        if alignment <= 0:
            raise LimitError("alignment must be positive")
        rem = self._pos % alignment
        if rem:
            self.skip(alignment - rem)

    def _need(self, count: int) -> None:
        if count < 0 or self._pos + count > self._end:
            raise TruncatedError(
                f"read of {count} bytes at 0x{self._pos:x} exceeds end 0x{self._end:x}"
            )

    # -- raw reads ------------------------------------------------------
    def read(self, count: int) -> bytes:
        self._need(count)
        out = self._data[self._pos : self._pos + count]
        self._pos += count
        return out

    def peek(self, count: int) -> bytes:
        self._need(count)
        return self._data[self._pos : self._pos + count]

    def _uint(self, size: int, big_endian: bool) -> int:
        self._need(size)
        value = int.from_bytes(self._data[self._pos : self._pos + size], "big" if big_endian else "little")
        self._pos += size
        return value

    # -- integers -------------------------------------------------------
    def u8(self) -> int:
        self._need(1)
        value = self._data[self._pos]
        self._pos += 1
        return value

    def u16(self) -> int:
        return self._uint(2, self.big_endian)

    def u32(self) -> int:
        return self._uint(4, self.big_endian)

    def u64(self) -> int:
        return self._uint(8, self.big_endian)

    def u16le(self) -> int:
        return self._uint(2, False)

    def u32le(self) -> int:
        return self._uint(4, False)

    def u64le(self) -> int:
        return self._uint(8, False)

    def u16be(self) -> int:
        return self._uint(2, True)

    def u32be(self) -> int:
        return self._uint(4, True)

    def u64be(self) -> int:
        return self._uint(8, True)

    # -- strings --------------------------------------------------------
    def cstring(self, max_len: int = DEFAULT_MAX_CSTRING) -> bytes:
        """Read a NUL-terminated string within the reader bounds."""
        if self._pos >= self._end:
            raise TruncatedError(f"string at 0x{self._pos:x} starts at the end of data")
        limit = min(self._end, self._pos + max_len + 1)
        end = self._data.find(b"\x00", self._pos, limit)
        if end < 0:
            if limit < self._end or self._pos + max_len + 1 <= self._end:
                raise LimitError(f"string at 0x{self._pos:x} is longer than {max_len} bytes")
            raise TruncatedError(f"unterminated string at 0x{self._pos:x}")
        out = self._data[self._pos : end]
        self._pos = end + 1
        return out

    def sub(self, length: int) -> "ByteReader":
        """Return a reader over the next *length* bytes and advance past them."""
        self._need(length)
        child = ByteReader(self._data, self._pos, length, big_endian=self.big_endian)
        self._pos += length
        return child

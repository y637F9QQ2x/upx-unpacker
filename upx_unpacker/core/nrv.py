"""NRV2B / NRV2D / NRV2E decompressors (UPX ``b_method`` values 2-10).

A Python adaptation of the decoding side of these bit-stream formats, which
come from Markus F.X.J. Oberhumer's UCL library (GPL-2.0-or-later).  The
decoder follows the UCL decompressors closely; the stream model is described
below.

Stream model
------------
The input interleaves a *bit buffer* with plain bytes.  Whenever a bit is
needed and the current bit buffer is exhausted, the next ``bits/8`` bytes of
the input are loaded as a little-endian word (``bits`` is 8, 16 or 32) and
consumed most-significant bit first.  Literal bytes and offset low bytes are
taken from the input position at the moment they are needed, so bit words and
bytes appear in the stream in exactly the order the decoder requests them.

Each command starts with flag bits:

* ``1`` followed by a byte: a literal.
* ``0``: a match.  An *offset prefix* ``v >= 2`` follows.

  ``v == 2`` reuses the previous match offset.  Otherwise
  ``raw = (v - 3) * 256 + next_byte``; ``raw == 0xFFFFFFFF`` marks the end of
  the stream.  NRV2B uses ``offset = raw + 1``.  NRV2D/NRV2E use
  ``offset = (raw >> 1) + 1`` and take the first length bit from the
  inverted low bit of ``raw``.

* The match copies ``length + 1`` bytes from ``offset`` bytes back (copies may
  overlap their own output).  ``length`` gains one extra unit for "far"
  offsets (``> 0xD00`` for NRV2B, ``> 0x500`` for NRV2D/NRV2E).

Prefix codes
------------
``gamma``: start at ``v = 1``; repeat ``v = 2*v + bit`` until a stop bit of 1.
NRV2B uses it for offsets and lengths.  NRV2D/NRV2E use a variant for
offsets in which every non-final step continues with ``v = 2*(v-1) + bit``.

Safety
------
Output grows incrementally and is bounded by the declared size, which is in
turn bounded by ``max_output``.  Every loop iteration consumes input, so a
corrupt or truncated stream always terminates with a
:class:`~.errors.ParseError` subclass.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Callable, Mapping, Optional, Tuple

from .errors import CancelledError, DecompressionError, LimitError, TruncatedError
from .reader import BytesLike, as_bytes

__all__ = [
    "BIT_WIDTHS",
    "FAR_THRESHOLD",
    "MAX_OUTPUT",
    "VARIANTS",
    "nrv2b_decompress",
    "nrv2d_decompress",
    "nrv2e_decompress",
    "nrv_decompress",
    "nrv_decompress_ex",
]

#: Hard cap on the size of any decompressed buffer (256 MiB).
MAX_OUTPUT = 256 * 1024 * 1024

VARIANTS = ("2b", "2d", "2e")
BIT_WIDTHS = (8, 16, 32)

#: Offsets above this value make every match one byte longer.
FAR_THRESHOLD: Mapping[str, int] = MappingProxyType({"2b": 0xD00, "2d": 0x500, "2e": 0x500})

_EOF_RAW = 0xFFFFFFFF
#: Largest legal offset prefix: (0xFFFFFF << 8 | 0xFF) == _EOF_RAW needs 0xFFFFFF + 3.
_MAX_PREFIX = 0xFFFFFF + 3
#: How many commands are decoded between two cancellation polls.
_CANCEL_MASK = 0x3FFF

CancelCallback = Optional[Callable[[], bool]]
ProgressCallback = Optional[Callable[[int, int], None]]


def nrv2b_decompress(
    src: BytesLike,
    dst_size: int,
    *,
    bits: int = 32,
    max_output: int = MAX_OUTPUT,
    should_cancel: CancelCallback = None,
) -> bytes:
    """Decompress an NRV2B stream that must produce exactly *dst_size* bytes."""
    return nrv_decompress(src, dst_size, "2b", bits=bits, max_output=max_output, should_cancel=should_cancel)


def nrv2d_decompress(
    src: BytesLike,
    dst_size: int,
    *,
    bits: int = 32,
    max_output: int = MAX_OUTPUT,
    should_cancel: CancelCallback = None,
) -> bytes:
    """Decompress an NRV2D stream that must produce exactly *dst_size* bytes."""
    return nrv_decompress(src, dst_size, "2d", bits=bits, max_output=max_output, should_cancel=should_cancel)


def nrv2e_decompress(
    src: BytesLike,
    dst_size: int,
    *,
    bits: int = 32,
    max_output: int = MAX_OUTPUT,
    should_cancel: CancelCallback = None,
) -> bytes:
    """Decompress an NRV2E stream that must produce exactly *dst_size* bytes."""
    return nrv_decompress(src, dst_size, "2e", bits=bits, max_output=max_output, should_cancel=should_cancel)


def nrv_decompress(
    src: BytesLike,
    dst_size: int,
    variant: str,
    *,
    bits: int = 32,
    max_output: int = MAX_OUTPUT,
    should_cancel: CancelCallback = None,
) -> bytes:
    """Decompress *src* with the given NRV *variant* (``"2b"``, ``"2d"``, ``"2e"``)."""
    out, _ = nrv_decompress_ex(
        src, dst_size, variant, bits=bits, max_output=max_output, should_cancel=should_cancel
    )
    return out


def nrv_decompress_ex(
    src: BytesLike,
    dst_size: int,
    variant: str,
    *,
    bits: int = 32,
    max_output: int = MAX_OUTPUT,
    should_cancel: CancelCallback = None,
    exact: bool = True,
    progress: ProgressCallback = None,
    offset: int = 0,
) -> Tuple[bytes, int]:
    """Decompress and also report how many input bytes were consumed.

    The stream starts at *offset* of *src* (read in place, without copying
    the rest of *src*); the consumed count is relative to *offset*.

    With ``exact=True`` (the default) the stream must end with its end marker
    after producing exactly *dst_size* bytes.  With ``exact=False``
    *dst_size* is only an upper bound and the output ends at the end marker;
    this is used to probe streams whose sizes are unknown or untrusted.

    *progress*, when given, is called as ``progress(produced, dst_size)``
    every few thousand commands (together with the cancellation poll).

    Returns ``(output, consumed)``.
    """
    if variant not in FAR_THRESHOLD:
        raise ValueError(f"unknown NRV variant {variant!r}")
    if bits not in BIT_WIDTHS:
        raise ValueError(f"unsupported bit-buffer width {bits!r}")
    if not isinstance(dst_size, int) or isinstance(dst_size, bool):
        raise TypeError("dst_size must be an int")
    if dst_size < 0:
        raise LimitError("negative output size")
    if dst_size > max_output:
        raise LimitError(f"declared output size {dst_size} exceeds the limit of {max_output} bytes")

    data = as_bytes(src)
    n = len(data)
    if not isinstance(offset, int) or isinstance(offset, bool) or not 0 <= offset <= n:
        raise TruncatedError("compressed stream starts past the end of the data")
    width = bits
    nbytes = bits >> 3
    far = FAR_THRESHOLD[variant]
    is_2b = variant == "2b"
    is_2e = variant == "2e"

    # Bit-buffer state lives in closure cells; see the module docstring.
    bb = 0
    bc = 0
    ip = offset

    def refill() -> None:
        nonlocal bb, bc, ip
        nxt = ip + nbytes
        if nxt > n:
            raise TruncatedError("compressed stream ends inside a bit-buffer refill")
        bb = data[ip] if nbytes == 1 else int.from_bytes(data[ip:nxt], "little")
        ip = nxt
        bc = width

    def getbit() -> int:
        nonlocal bc
        if bc == 0:
            refill()
        bc -= 1
        return (bb >> bc) & 1

    def getbyte() -> int:
        nonlocal ip
        if ip >= n:
            raise TruncatedError("compressed stream ends inside a literal or offset byte")
        value = data[ip]
        ip += 1
        return value

    def gamma(limit: int) -> int:
        value = 1
        while True:
            value = (value << 1) | getbit()
            if value > limit:
                raise DecompressionError("prefix-coded value exceeds its legal range")
            if getbit():
                return value

    out = bytearray()
    last_off = 1
    commands = 0
    # Lengths can never legitimately exceed the output size.
    len_limit = dst_size + 4

    while True:
        commands += 1
        if (commands & _CANCEL_MASK) == 0:
            if should_cancel is not None and should_cancel():
                raise CancelledError("decompression cancelled")
            if progress is not None:
                progress(len(out), dst_size)

        # Literal run: every leading 1 bit of the remaining bit buffer is one
        # literal byte, so whole runs are copied with a single slice.
        while True:
            if bc == 0:
                refill()
            mask = (1 << bc) - 1
            stop = (~bb & mask).bit_length()  # 1 + index of the first 0 bit, or 0
            run = bc - stop
            if run:
                room = dst_size - len(out)
                available = n - ip
                if run > room or run > available:
                    # Report whichever error a byte-by-byte decoder would hit first.
                    if room <= available:
                        raise DecompressionError("literal overruns the declared output size")
                    raise TruncatedError("compressed stream ends inside a literal or offset byte")
                out += data[ip : ip + run]
                ip += run
            if stop:
                bc = stop - 1
                break
            bc = 0

        # Offset prefix.
        if is_2b:
            m_off = gamma(_MAX_PREFIX)
        else:
            m_off = 1
            while True:
                m_off = (m_off << 1) | getbit()
                if m_off > _MAX_PREFIX:
                    raise DecompressionError("offset prefix exceeds its legal range")
                if getbit():
                    break
                m_off = ((m_off - 1) << 1) | getbit()
                if m_off > _MAX_PREFIX:
                    raise DecompressionError("offset prefix exceeds its legal range")

        if m_off == 2:
            m_off = last_off
            m_len = 0 if is_2b else getbit()
        else:
            raw = ((m_off - 3) << 8) | getbyte()
            if raw == _EOF_RAW:
                break
            if is_2b:
                m_off = raw + 1
                m_len = 0
            else:
                m_len = (raw & 1) ^ 1
                m_off = (raw >> 1) + 1
            last_off = m_off

        # Match length.
        if is_2b:
            m_len = getbit() << 1
            m_len |= getbit()
            if m_len == 0:
                m_len = gamma(len_limit) + 2
        elif is_2e:
            if m_len:
                m_len = 1 + getbit()
            elif getbit():
                m_len = 3 + getbit()
            else:
                m_len = gamma(len_limit) + 3
        else:
            m_len = (m_len << 1) | getbit()
            if m_len == 0:
                m_len = gamma(len_limit) + 2
        if m_off > far:
            m_len += 1
        count = m_len + 1

        olen = len(out)
        if m_off > olen:
            raise DecompressionError(
                f"match offset {m_off} points before the start of the output ({olen} bytes)"
            )
        if olen + count > dst_size:
            raise DecompressionError("match overruns the declared output size")
        start = olen - m_off
        if m_off >= count:
            out += out[start : start + count]
        else:
            # Overlapping copy == repetition of the last m_off bytes.
            pattern = bytes(out[start:olen])
            reps, rem = divmod(count, m_off)
            out += pattern * reps + pattern[:rem]

    if exact and len(out) != dst_size:
        raise DecompressionError(f"stream produced {len(out)} bytes, expected {dst_size}")
    if progress is not None:
        progress(len(out), dst_size)
    return bytes(out), ip - offset

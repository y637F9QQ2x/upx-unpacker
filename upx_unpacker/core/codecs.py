"""Compression-method dispatch for UPX ``method`` / ``b_method`` values.

Method numbers are the values UPX stores in its headers, as defined in the UPX
source code:

====  ===============  =========================================
 2-4  NRV2B            32-bit LE, 8-bit, 16-bit LE bit buffers
 5-7  NRV2D            same order
8-10  NRV2E            same order
11-13 CL1B             not implemented
  14  LZMA             2-byte property header + raw LZMA1 stream
  15  DEFLATE          raw deflate stream
16-17 ZSTD, BZIP2      not implemented
====  ===============  =========================================

LZMA and DEFLATE are handled with the standard-library :mod:`lzma` and
:mod:`zlib` modules under the same output caps as the NRV decoders.  LZMA
streams with ``lc + lp > 4`` (which liblzma refuses) are decoded by the
pure-Python decoder in :mod:`.lzma_py`, as is every LZMA stream on Python
builds without the optional ``_lzma`` extension.
"""

from __future__ import annotations

import zlib
from types import MappingProxyType
from typing import Callable, Mapping, Optional, Tuple

try:
    import lzma
except ImportError:  # pragma: no cover - depends on the Python build
    lzma = None  # type: ignore[assignment]

from .errors import DecompressionError, LimitError, TruncatedError, UnsupportedError
from .lzma_py import lzma1_decompress
from .nrv import MAX_OUTPUT, nrv_decompress_ex
from .reader import BytesLike, as_bytes

__all__ = [
    "METHOD_DEFLATE",
    "METHOD_LZMA",
    "METHOD_NAMES",
    "METHOD_NRV2B_LE32",
    "METHOD_NRV2D_LE32",
    "METHOD_NRV2E_LE32",
    "NRV_METHODS",
    "SUPPORTED_METHODS",
    "decompress",
    "deflate_decompress",
    "is_known_method",
    "is_supported_method",
    "lzma_compress_upx",
    "lzma_decompress_upx",
    "lzma_properties",
    "method_name",
    "nrv_method",
]

METHOD_NRV2B_LE32 = 2
METHOD_NRV2B_8 = 3
METHOD_NRV2B_LE16 = 4
METHOD_NRV2D_LE32 = 5
METHOD_NRV2D_8 = 6
METHOD_NRV2D_LE16 = 7
METHOD_NRV2E_LE32 = 8
METHOD_NRV2E_8 = 9
METHOD_NRV2E_LE16 = 10
METHOD_LZMA = 14
METHOD_DEFLATE = 15

#: method -> (NRV variant, bit-buffer width)
NRV_METHODS: Mapping[int, Tuple[str, int]] = MappingProxyType({
    METHOD_NRV2B_LE32: ("2b", 32),
    METHOD_NRV2B_8: ("2b", 8),
    METHOD_NRV2B_LE16: ("2b", 16),
    METHOD_NRV2D_LE32: ("2d", 32),
    METHOD_NRV2D_8: ("2d", 8),
    METHOD_NRV2D_LE16: ("2d", 16),
    METHOD_NRV2E_LE32: ("2e", 32),
    METHOD_NRV2E_8: ("2e", 8),
    METHOD_NRV2E_LE16: ("2e", 16),
})

METHOD_NAMES: Mapping[int, str] = MappingProxyType({
    2: "NRV2B_LE32",
    3: "NRV2B_8",
    4: "NRV2B_LE16",
    5: "NRV2D_LE32",
    6: "NRV2D_8",
    7: "NRV2D_LE16",
    8: "NRV2E_LE32",
    9: "NRV2E_8",
    10: "NRV2E_LE16",
    11: "CL1B_LE32",
    12: "CL1B_8",
    13: "CL1B_LE16",
    14: "LZMA",
    15: "DEFLATE",
    16: "ZSTD",
    17: "BZIP2",
})

SUPPORTED_METHODS = frozenset(NRV_METHODS) | {METHOD_LZMA, METHOD_DEFLATE}

#: Upper bound for the LZMA dictionary that is handed to liblzma.
_MAX_LZMA_DICT = 64 * 1024 * 1024
_MIN_LZMA_DICT = 4096


def method_name(method: int) -> str:
    return METHOD_NAMES.get(method, f"method {method}")


def is_known_method(method: int) -> bool:
    return method in METHOD_NAMES


def is_supported_method(method: int) -> bool:
    return method in SUPPORTED_METHODS


def nrv_method(method: int) -> Optional[Tuple[str, int]]:
    """Return ``(variant, bits)`` for an NRV method number, else ``None``."""
    return NRV_METHODS.get(method)


def _check_size(dst_size: int, max_output: int) -> None:
    if not isinstance(dst_size, int) or isinstance(dst_size, bool):
        raise TypeError("dst_size must be an int")
    if dst_size < 0:
        raise LimitError("negative output size")
    if dst_size > max_output:
        raise LimitError(f"declared output size {dst_size} exceeds the limit of {max_output} bytes")


def lzma_properties(src: BytesLike) -> Tuple[int, int, int]:
    """Return ``(lc, lp, pb)`` from a UPX LZMA block header; raise on an invalid header."""
    data = as_bytes(src)
    if len(data) < 3:
        raise DecompressionError("LZMA block is shorter than its header")
    pb = data[0] & 7
    lp = data[1] >> 4
    lc = data[1] & 15
    if pb > 4 or lp > 4 or lc > 8 or (data[0] >> 3) != lc + lp:
        raise DecompressionError("invalid LZMA property header")
    return lc, lp, pb


_PREFIX_CHUNK = 4096


def _lzma_prefix(stream: BytesLike, limit: int, filters: list) -> bytes:
    """Decode as much of a raw LZMA stream as possible (at most *limit* bytes).

    Used when the real end of the stream is unknown: whatever follows the
    stream (for example the loader) eventually makes liblzma fail, and the
    output produced up to that point is kept.
    """
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=filters)
    out = bytearray()
    pos = 0
    while pos < len(stream) and len(out) < limit and not decoder.eof:
        try:
            out += decoder.decompress(stream[pos : pos + _PREFIX_CHUNK], max_length=limit - len(out))
        except lzma.LZMAError:
            break
        pos += _PREFIX_CHUNK
    else:
        return bytes(out)
    # The failing chunk: decode it again byte by byte to keep its good prefix.
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=filters)
    out = bytearray(decoder.decompress(stream[:pos], max_length=limit)) if pos else bytearray()
    for index in range(pos, min(len(stream), pos + _PREFIX_CHUNK)):
        if len(out) >= limit:
            break
        try:
            out += decoder.decompress(stream[index : index + 1], max_length=limit - len(out))
        except lzma.LZMAError:
            break
    return bytes(out)


def lzma_decompress_upx(
    src: BytesLike,
    dst_size: int,
    *,
    max_output: int = MAX_OUTPUT,
    exact: bool = True,
    should_cancel: Optional[Callable[[], bool]] = None,
    offset: int = 0,
) -> bytes:
    """Decode a UPX LZMA block (method 14) that starts at *offset* of *src*.

    Layout: ``byte0 = ((lc + lp) << 3) | pb``, ``byte1 = (lp << 4) | lc``,
    followed by a raw LZMA1 range-coded stream.  The stream may or may not
    carry an end marker; decoding stops after *dst_size* bytes.  With
    ``exact=False`` *dst_size* is an upper bound and a shorter output (ended
    by the end marker or the input) is returned instead of an error.
    A non-zero *offset* reads the stream in place instead of copying the rest
    of *src*.
    """
    _check_size(dst_size, max_output)
    data = as_bytes(src)
    if not 0 <= offset <= len(data):
        raise TruncatedError("LZMA block starts past the end of the data")
    lc, lp, pb = lzma_properties(data[offset : offset + 3])
    if lc + lp > 4 or lzma is None:
        try:
            out = lzma1_decompress(
                data, dst_size, lc, lp, pb, offset=offset + 2, should_cancel=should_cancel, partial=not exact
            )
        except MemoryError:
            raise LimitError("not enough memory for the LZMA decoder") from None
    else:
        dict_size = _MIN_LZMA_DICT
        while dict_size < dst_size and dict_size < _MAX_LZMA_DICT:
            dict_size <<= 1
        filters = [{"id": lzma.FILTER_LZMA1, "lc": lc, "lp": lp, "pb": pb, "dict_size": dict_size}]
        stream = memoryview(data)[offset + 2 :]  # no copy of the (possibly large) rest of the data
        try:
            if exact:
                decoder = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=filters)
                out = decoder.decompress(stream, max_length=dst_size)
            else:
                out = _lzma_prefix(stream, dst_size, filters)
        except lzma.LZMAError as exc:
            raise DecompressionError(f"corrupt LZMA stream: {exc}") from None
        except MemoryError:
            raise LimitError("not enough memory for the LZMA dictionary") from None
    if exact and len(out) != dst_size:
        raise DecompressionError(f"LZMA stream produced {len(out)} bytes, expected {dst_size}")
    return out


def lzma_compress_upx(data: BytesLike, *, lc: int = 3, lp: int = 0, pb: int = 2) -> bytes:
    """Encode *data* as a UPX LZMA block (the inverse of :func:`lzma_decompress_upx`).

    Only ``lc + lp <= 4`` can be produced (a liblzma restriction).
    """
    if lzma is None:
        raise UnsupportedError("the lzma module is not available")
    if not (0 <= lc <= 8 and 0 <= lp <= 4 and 0 <= pb <= 4 and lc + lp <= 4):
        raise ValueError("invalid LZMA lc/lp/pb")
    raw = as_bytes(data)
    dict_size = _MIN_LZMA_DICT
    while dict_size < len(raw) and dict_size < _MAX_LZMA_DICT:
        dict_size <<= 1
    filters = [{"id": lzma.FILTER_LZMA1, "lc": lc, "lp": lp, "pb": pb, "dict_size": dict_size}]
    body = lzma.compress(raw, format=lzma.FORMAT_RAW, filters=filters)
    return bytes((((lc + lp) << 3) | pb, (lp << 4) | lc)) + body


def deflate_decompress(src: BytesLike, dst_size: int, *, max_output: int = MAX_OUTPUT) -> bytes:
    """Decode a raw deflate stream (method 15) that must yield exactly *dst_size* bytes.

    A stream that holds more data than that is rejected, as ``upx -d`` does.
    """
    _check_size(dst_size, max_output)
    data = as_bytes(src)
    try:
        decoder = zlib.decompressobj(-15)
        out = decoder.decompress(data, dst_size) if dst_size else decoder.decompress(data, 1)
        if len(out) != dst_size:
            raise DecompressionError(f"deflate stream produced {len(out)} bytes, expected {dst_size}")
        # Output stopped at max_length: one more byte means the stream is longer than
        # declared; a correct stream only has its end-of-block code left to process.
        if dst_size and not decoder.eof and decoder.decompress(decoder.unconsumed_tail, 1):
            raise DecompressionError(f"deflate stream holds more than {dst_size} bytes")
    except zlib.error as exc:
        raise DecompressionError(f"corrupt deflate stream: {exc}") from None
    except MemoryError:
        raise LimitError("not enough memory for deflate output") from None
    return out


def decompress(
    method: int,
    src: BytesLike,
    dst_size: int,
    *,
    max_output: int = MAX_OUTPUT,
    should_cancel: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> bytes:
    """Decompress *src* with UPX *method* into exactly *dst_size* bytes."""
    nrv = NRV_METHODS.get(method)
    if nrv is not None:
        variant, bits = nrv
        out, _ = nrv_decompress_ex(
            src, dst_size, variant, bits=bits, max_output=max_output, should_cancel=should_cancel, progress=progress
        )
        return out
    if method == METHOD_LZMA:
        out = lzma_decompress_upx(src, dst_size, max_output=max_output, should_cancel=should_cancel)
    elif method == METHOD_DEFLATE:
        out = deflate_decompress(src, dst_size, max_output=max_output)
    else:
        raise UnsupportedError(f"compression method {method_name(method)} is not supported")
    if progress is not None:
        progress(len(out), dst_size)
    return out

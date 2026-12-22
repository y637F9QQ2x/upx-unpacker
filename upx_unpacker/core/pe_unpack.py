"""Unpacking of UPX-packed PE files (``win32/pe``, ``win64/pe``, ``win64/arm64``).

Windows CE files (``arm/pe``) are detected but not unpacked.

Payload layout (one compressed block that starts right after the PackHeader)::

    image bytes from the lowest section RVA ("rvamin") on      (the original sections)
    compressed import table                                     (at cimports)
    compressed relocations                                      (at crelocs)
    stored NT headers (PE\\0\\0 + file header + optional header)   <- extra-info offset
    stored section table (40 bytes per section)
    [cimports:u32, inamespos:u32]     if the original had imports
    [crelocs:u32, big_relocs:u8]      if the original had relocations
    [icondir_count:u16]               if the original had resources
    [exact gaps, flags:u32, gap_size:u32]   only for --exact (header version 14)
    extra-info offset:u32             last four bytes

The restore steps produce the file that ``upx -d`` writes:

1. undo the branch filter over ``[BaseOfCode, +SizeOfCode)``;
2. rebuild the import directory at its original RVA: descriptors at the
   original import-directory RVA, DLL and hint/name strings at ``inamespos``
   (or at their original places), the thunks in the original IAT;
3. undo the relocation preprocessing (byte swap, subtract ImageBase + rvamin)
   and rebuild a standard ``.reloc`` table at the original base-relocation
   RVA;
4. rebuild the export directory when UPX moved it;
5. copy the resources UPX kept uncompressed back to their original RVAs and
   restore the resource directory when UPX cleared it;
6. write the file in the same layout as ``upx -d``: DOS stub, stored
   headers, sections at their original raw offsets, overlay.

When the stored section table cannot be laid out that way, the generic
rebuilder in :mod:`.pe_rebuild` is used instead (with a new import section).
"""

from __future__ import annotations

import heapq
import zlib
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .codecs import NRV_METHODS, METHOD_DEFLATE, METHOD_LZMA, decompress, is_supported_method, lzma_decompress_upx
from .detect import FORMAT_ARM_PE, PackHeader, UPXInfo
from .errors import (
    CancelledError,
    DecompressionError,
    FilterError,
    LimitError,
    NotPackedError,
    ParseError,
    TruncatedError,
    UnsupportedError,
)
from .filters import filter_name, guess_filter, is_supported_filter, unfilter
from .imports import ImportEntry, ordinal_name
from .nrv import nrv_decompress_ex
from .pe import (
    DIR_BASERELOC,
    DIR_BOUND_IMPORT,
    DIR_EXPORT,
    DIR_IAT,
    DIR_IMPORT,
    DIR_RESOURCE,
    NT_HEADERS_SIZE_PE32,
    NT_HEADERS_SIZE_PE32_PLUS,
    OPT_MAGIC_PE32_PLUS,
    SECTION_HEADER_SIZE,
    PEImage,
    Section,
    align_up,
    parse_nt_headers,
    parse_pe,
    parse_section_table,
    pe_checksum,
)
from .pe_rebuild import DEFAULT_CHARACTERISTICS, SectionSpec, rebuild_pe
from .reader import BytesLike, as_bytes, u16_at, u32_at
from .results import Messages, Monitor, UnpackOptions, UnpackResult

__all__ = ["PE_EXACT_VERSION", "build_reloc_table", "decode_relocs", "unpack_pe"]

PE_EXACT_VERSION = 14
_EXACT_RELOCS = 1
_EXACT_IMPORTS = 2
RELOCS_STRIPPED = 0x0001
RT_GROUP_ICON = 14
REL_HIGH, REL_LOW, REL_HIGHLOW, REL_DIR64 = 1, 2, 3, 10

#: NRV methods tried, in order, when the PackHeader sizes are missing or wrong.
_PROBE_ORDER = (8, 2, 5, 9, 3, 6, 10, 4, 7)
#: Methods tried at every offset of the brute-force window (the ones UPX picks for PE files).
_QUICK_PROBE = (8, 2, 5, 14)
_MAX_IMPORT_ENTRIES = 1 << 16
_MAX_DLLS = 4096
_MAX_RES_NODES = 1 << 16
#: Largest rebuilt resource directory (entries plus names): the output limit, and every
#: offset written into it stays below 2**31.
_MAX_RES_DIR = 256 * 1024 * 1024
_MAX_NAME = 4096
#: Export ordinals and name-ordinal indices are 16-bit values, so no real DLL exceeds this.
_MAX_EXPORTS = 1 << 16
#: Base relocations accepted per image (main list and 16-bit lists together).
_MAX_RELOCS = 1 << 22
#: ``PE\0\0`` positions tried as the stored header when a decoded payload is trimmed.
_MAX_TRIM_CANDIDATES = 1024
#: Largest distance from the stored header to the end of the payload: the header,
#: up to 96 section headers, the extra-information fields and room for ``--exact`` gap data.
_MAX_TRAILER_SPAN = 1 << 20
#: Occurrences of a candidate's offset checked as the last word of the payload.
_MAX_TRAILER_HITS = 64


def _adler(data: BytesLike) -> int:
    return zlib.adler32(as_bytes(data)) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Payload location and decompression
# ---------------------------------------------------------------------------


def payload_header_offset(image: bytes) -> Optional[int]:
    """Return the extra-info offset if *image* ends like a UPX PE payload."""
    if len(image) < 4 + NT_HEADERS_SIZE_PE32:
        return None
    skip = u32_at(image, len(image) - 4)
    if skip + NT_HEADERS_SIZE_PE32 > len(image) - 4 or image[skip : skip + 4] != b"PE\x00\x00":
        return None
    return skip


def _plausible_payload_end(out: bytes, end: int) -> bool:
    """True when *out[:end]* ends with an extra-info block whose length is one UPX can write."""
    if end < 8 + NT_HEADERS_SIZE_PE32 or end > len(out):
        return False
    skip = u32_at(out, end - 4)
    if skip + NT_HEADERS_SIZE_PE32 > end - 4 or out[skip : skip + 4] != b"PE\x00\x00":
        return False
    try:
        # parse_nt_headers reads at most NT_HEADERS_SIZE_PE32_PLUS bytes, so a longer slice changes nothing.
        _, nsec, _, _, _, opt = parse_nt_headers(out[skip : min(end - 4, skip + NT_HEADERS_SIZE_PE32_PLUS)])
    except ParseError:
        return False
    hdr = NT_HEADERS_SIZE_PE32_PLUS if opt.is64 else NT_HEADERS_SIZE_PE32
    rest = end - 4 - (skip + hdr + SECTION_HEADER_SIZE * nsec)
    return 0 < nsec <= 96 and (rest in (0, 2, 5, 7, 8, 10, 13, 15) or _looks_exact(out, end - 4 - rest, end))


def _looks_exact(payload: bytes, ext: int, length: Optional[int] = None) -> bool:
    """True when the extra information ends with a consistent ``--exact`` trailer (flags, gap size).

    *length* is where the payload ends inside *payload* (default: all of it).
    """
    end = (len(payload) if length is None else length) - 4
    if end - 8 < ext:
        return False
    flags, gap_size = u32_at(payload, end - 8), u32_at(payload, end - 4)
    if flags & ~(_EXACT_RELOCS | _EXACT_IMPORTS):
        return False
    rest = end - 8 - gap_size - ext - (8 if flags & _EXACT_IMPORTS else 0) - (5 if flags & _EXACT_RELOCS else 0)
    return rest in (0, 2)  # + the icon-directory count when the original had resources


def _trim_payload(out: bytes, should_cancel: Optional[Callable[[], bool]] = None) -> Optional[bytes]:
    """Find where a payload decoded past its real end actually stops.

    The stored header sits at the end of the real payload and only decoder
    overrun follows it, so candidates are tried from the end of *out*.  The
    work is bounded: at most :data:`_MAX_TRIM_CANDIDATES` headers, each
    looked up within :data:`_MAX_TRAILER_SPAN` bytes and with at most
    :data:`_MAX_TRAILER_HITS` candidate ends.
    """
    tried = 0
    pos = out.rfind(b"PE\x00\x00")
    while pos >= 0 and tried < _MAX_TRIM_CANDIDATES:
        tried += 1
        if should_cancel is not None and should_cancel():
            raise CancelledError("unpacking cancelled")
        key = pos.to_bytes(4, "little")
        stop = min(len(out), pos + _MAX_TRAILER_SPAN)
        hit = out.find(key, pos + NT_HEADERS_SIZE_PE32, stop)
        hits = 0
        while hit >= 0 and hits < _MAX_TRAILER_HITS:
            hits += 1
            if _plausible_payload_end(out, hit + 4):
                return out[: hit + 4]
            hit = out.find(key, hit + 1, stop)
        pos = out.rfind(b"PE\x00\x00", 0, pos)
    return None


def _probe_pe_payload(
    buf: bytes, start: int, bound: int, first: Optional[int], monitor: Monitor, methods: Optional[Tuple[int, ...]] = None
) -> Optional[Tuple[bytes, int]]:
    order: List[int] = list(methods) if methods is not None else list(_PROBE_ORDER) + [METHOD_LZMA, METHOD_DEFLATE]
    if first in order:
        order.remove(first)  # type: ignore[arg-type]
        order.insert(0, first)  # type: ignore[arg-type]
    # The stream is read in place: probing calls this for up to ~160 starts,
    # and a copy of the rest of the file for each would dominate the time.
    data = as_bytes(buf)
    if not 0 <= start <= len(data):
        return None
    for method in order:
        monitor.check()
        try:
            if method in NRV_METHODS:
                variant, bits = NRV_METHODS[method]
                out, _ = nrv_decompress_ex(
                    data, bound, variant, bits=bits, max_output=bound,
                    should_cancel=monitor.should_cancel, exact=False, offset=start,
                )
                if payload_header_offset(out) is not None:
                    return out, method
                continue
            if method == METHOD_LZMA:
                out = lzma_decompress_upx(
                    data, bound, max_output=bound, exact=False, should_cancel=monitor.should_cancel, offset=start
                )
            else:
                decoder = zlib.decompressobj(-15)
                out = decoder.decompress(memoryview(data)[start:], bound)
        except (ParseError, zlib.error):
            continue
        except MemoryError:  # pragma: no cover - depends on the host
            continue
        trimmed = _trim_payload(out, monitor.should_cancel)
        if trimmed is not None:
            return trimmed, method
    return None


def _decompress_payload(
    buf: bytes, pe: PEImage, ph: Optional[PackHeader], opts: UnpackOptions, monitor: Monitor, msgs: Messages
) -> Tuple[bytes, int]:
    missing_trailer = False
    if ph is not None:
        if not is_supported_method(ph.method):
            raise UnsupportedError(f"compression method {ph.method_name} is not supported")
        start = ph.data_offset
        if ph.u_len > opts.max_output and ph.checksum_ok:
            raise LimitError(f"payload of {ph.u_len} bytes exceeds the output limit of {opts.max_output} bytes")
        monitor.total = ph.u_len
        try:
            if start + ph.c_len > len(buf):
                raise TruncatedError("compressed payload extends past the end of the file")
            comp = buf[start : start + ph.c_len]
            if _adler(comp) != ph.c_adler:
                if opts.verify_checksums:
                    raise DecompressionError("compressed-data checksum mismatch")
                msgs.note("compressed-data checksum does not match the PackHeader")
            out = decompress(
                ph.method, comp, ph.u_len, max_output=opts.max_output,
                should_cancel=monitor.should_cancel, progress=lambda done, total: monitor.report(done),
            )
            if payload_header_offset(out) is None:  # LZMA cannot tell that it stopped too early
                missing_trailer = True
                raise DecompressionError("the payload does not end with the stored PE header")
            return out, ph.method
        except (DecompressionError, TruncatedError, LimitError) as exc:
            if opts.verify_checksums:
                raise
            msgs.note(f"declared payload sizes are unusable ({exc}); probing the stream")
        first: Optional[int] = ph.method
    else:
        secs = pe.sections
        if len(secs) < 2 or not secs[1].raw_size:
            raise NotPackedError("no PackHeader and no UPX section layout")
        first = None
        bound = min(opts.max_output, max(pe.optional.size_of_image, len(buf)) * 2 + (1 << 20))
        for start in _probe_starts(buf, secs[1].raw_pointer):
            probed = _probe_pe_payload(buf, start, bound, first, monitor)
            if probed is not None:
                msgs.note(f"PackHeader not found; the compressed payload was found at 0x{start:x} by probing")
                return probed
        for start in range(max(0, secs[1].raw_pointer - 64), min(len(buf), secs[1].raw_pointer + 64)):
            probed = _probe_pe_payload(buf, start, bound, None, monitor, _QUICK_PROBE)
            if probed is not None:
                msgs.note(f"PackHeader not found; the compressed payload was found at 0x{start:x} by probing")
                return probed
        raise DecompressionError("the compressed payload could not be decoded with any supported method")
    bound = min(opts.max_output, max(pe.optional.size_of_image, len(buf)) * 2 + (1 << 20))
    probed = _probe_pe_payload(buf, start, bound, first, monitor)
    if probed is None:
        if missing_trailer:
            raise ParseError("payload does not end with a valid extra-information block")
        raise DecompressionError("the compressed payload could not be decoded with any supported method")
    return probed


def _probe_starts(buf: bytes, raw1: int) -> List[int]:
    """Likely starts of the payload near the second section: its start and the ends of wiped areas."""
    starts = [raw1]
    lo, hi = max(0, raw1 - 64), min(len(buf), raw1 + 256)
    pos = lo
    while pos < hi:
        if buf[pos] == 0:
            end = pos
            while end < hi and buf[end] == 0:
                end += 1
            if end - pos >= 8 and end not in starts and end < len(buf):
                starts.append(end)
            pos = end
        else:
            pos += 1
    return starts


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


class _Image:
    """The decompressed image, addressed by RVA (offset 0 is ``rvamin``)."""

    __slots__ = ("data", "rvamin")

    def __init__(self, data: bytearray, rvamin: int) -> None:
        self.data = data
        self.rvamin = rvamin

    def offset(self, rva: int, size: int) -> int:
        off = rva - self.rvamin
        if off < 0 or size < 0 or off + size > len(self.data):
            raise TruncatedError(f"RVA range 0x{rva:x}+0x{size:x} lies outside the unpacked image")
        return off

    def read(self, rva: int, size: int) -> bytes:
        off = self.offset(rva, size)
        return bytes(self.data[off : off + size])

    def write(self, rva: int, blob: bytes) -> None:
        off = self.offset(rva, len(blob))
        self.data[off : off + len(blob)] = blob

    def uint(self, rva: int, size: int) -> int:
        return int.from_bytes(self.read(rva, size), "little")

    def put_uint(self, rva: int, size: int, value: int) -> None:
        self.write(rva, (value & ((1 << (8 * size)) - 1)).to_bytes(size, "little"))


def _packed_cstring(pe: PEImage, rva: int, limit: int = _MAX_NAME) -> bytes:
    try:
        return pe.read_cstring_rva(rva & 0xFFFFFFFF, limit)
    except ParseError:
        raise
    except Exception as exc:  # pragma: no cover - read_cstring_rva only raises ParseError
        raise ParseError(str(exc)) from None


# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------


@dataclass
class _ImportItem:
    kind: str  # "name", "ordinal" or "thunk"
    value: object


def _parse_imports(
    image: _Image,
    offset: int,
    pe: PEImage,
    packed_dir: int,
    thunk: int,
    ord_mask: int,
    msgs: Messages,
    out: Optional[List[Tuple[str, int, List[_ImportItem]]]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> List[Tuple[str, int, List[_ImportItem]]]:
    """Parse the compressed import table at image offset *offset* (relative to rvamin).

    Every completely parsed DLL is appended to *out* (when given) as soon as
    it is complete, so a caller still has them when a later entry is corrupt.
    *should_cancel* is polled every 1024 entries (each thunk entry reads the
    packed file through a section lookup).
    """
    data = image.data
    dlls: List[Tuple[str, int, List[_ImportItem]]] = out if out is not None else []
    pos = offset
    total = 0
    while True:
        if pos + 4 > len(data):
            raise TruncatedError("compressed import table runs past the end of the payload")
        ref = u32_at(data, pos)
        if ref == 0:
            return dlls
        if pos + 8 > len(data):
            raise TruncatedError("compressed import table runs past the end of the payload")
        iat = u32_at(data, pos + 4)
        pos += 8
        if len(dlls) >= _MAX_DLLS:
            raise LimitError(f"more than {_MAX_DLLS} DLLs in the import table")
        name = _packed_cstring(pe, packed_dir + ref).decode("latin-1")
        if not name:
            raise ParseError(f"empty DLL name for import table entry {len(dlls)}")
        items: List[_ImportItem] = []
        while True:
            if pos >= len(data):
                raise TruncatedError("compressed import table runs past the end of the payload")
            kind = data[pos]
            if kind == 0:
                pos += 1
                dlls.append((name, iat, items))
                break
            total += 1
            if total > _MAX_IMPORT_ENTRIES:
                raise LimitError("too many imports in the import table")
            if should_cancel is not None and not total & 0x3FF and should_cancel():
                raise CancelledError("unpacking cancelled")
            if kind == 1:
                end = data.find(b"\x00", pos + 1, pos + 2 + _MAX_NAME)
                if end < 0:
                    raise TruncatedError("unterminated import name in the compressed import table")
                items.append(_ImportItem("name", bytes(data[pos + 1 : end])))
                pos = end + 1
            elif kind == 0xFF:
                if pos + 3 > len(data):
                    raise TruncatedError("truncated ordinal in the compressed import table")
                items.append(_ImportItem("ordinal", u16_at(data, pos + 1)))
                pos += 3
            else:
                if pos + 5 > len(data):
                    raise TruncatedError("truncated thunk reference in the compressed import table")
                ref2 = u32_at(data, pos + 1)
                raw = pe.read_rva((packed_dir + ref2) & 0xFFFFFFFF, thunk)
                items.append(_ImportItem("thunk", int.from_bytes(raw, "little")))
                pos += 5


def _import_entries(dlls: List[Tuple[str, int, List[_ImportItem]]], rvamin: int, ord_mask: int) -> List[ImportEntry]:
    entries = []
    for name, iat, items in dlls:
        names = []
        for item in items:
            if item.kind == "name":
                names.append(bytes(item.value).decode("latin-1"))  # type: ignore[arg-type]
            elif item.kind == "ordinal":
                names.append(ordinal_name(int(item.value)))  # type: ignore[arg-type]
            else:
                value = int(item.value)  # type: ignore[arg-type]
                names.append(ordinal_name(value & 0xFFFF) if value & ord_mask else f"#thunk:0x{value:x}")
        entries.append(ImportEntry(dll=name, names=names, iat_rva=(iat + rvamin) & 0xFFFFFFFF))
    return entries


def _restore_imports(
    image: _Image,
    dlls: List[Tuple[str, int, List[_ImportItem]]],
    import_rva: int,
    inamespos: int,
    thunk: int,
    ord_mask: int,
) -> None:
    """Write descriptors, names and thunks back in place."""
    rvamin = image.rvamin
    sdllnames = align_up(sum(len(name.encode("latin-1")) + 1 for name, _, _ in dlls), 2)
    desc = import_rva
    dllnames = inamespos
    names_start = inamespos + sdllnames
    names = names_start
    for name, iat_off, items in dlls:
        raw_name = name.encode("latin-1") + b"\x00"
        iat = (iat_off + rvamin) & 0xFFFFFFFF
        if inamespos:
            image.write(dllnames, raw_name)
            image.put_uint(desc + 12, 4, dllnames)
            dllnames += len(raw_name)
        else:
            image.write(image.uint(desc + 12, 4), raw_name)
        image.put_uint(desc + 16, 4, iat)
        slot = iat
        for item in items:
            if item.kind == "name":
                text = bytes(item.value) + b"\x00"  # type: ignore[arg-type]
                if inamespos:
                    if (names - names_start) & 1:
                        names -= 1
                    image.write(names + 2, text)
                    image.put_uint(slot, thunk, names)
                    names += 2 + len(text)
                else:
                    image.write(image.uint(slot, thunk) + 2, text)
            elif item.kind == "ordinal":
                image.put_uint(slot, thunk, int(item.value) + ord_mask)  # type: ignore[arg-type]
            else:
                image.put_uint(slot, thunk, int(item.value))  # type: ignore[arg-type]
            slot += thunk
        image.put_uint(slot, thunk, 0)
        desc += 20


# ---------------------------------------------------------------------------
# Relocations
# ---------------------------------------------------------------------------


def decode_relocs(data: BytesLike, offset: int, limit: int, *, max_count: int = 1 << 24) -> Tuple[List[int], int]:
    """Decode UPX's delta-coded fixup list at *offset*; return ``(positions, end_offset)``.

    Codes: a byte below 0xF0 is the delta; ``0xF0 | hi`` + le16 is a 20-bit
    delta; ``0xF0 0x00 0x00`` + le32 is a 32-bit delta; 0 terminates.  The
    first position is ``-4 + delta``.  Positions are relative to rvamin and
    strictly increasing; more than *max_count* of them raise :class:`LimitError`.
    """
    buf = as_bytes(data)
    pos = offset
    pc = -4
    out: List[int] = []
    while True:
        if pos >= len(buf):
            raise TruncatedError("relocation stream runs past the end of the payload")
        code = buf[pos]
        if code == 0:
            return out, pos + 1
        if code < 0xF0:
            delta = code
            pos += 1
        else:
            if pos + 3 > len(buf):
                raise TruncatedError("truncated relocation delta")
            delta = (code & 0x0F) * 0x10000 + u16_at(buf, pos + 1)
            pos += 3
            if delta == 0:
                if pos + 4 > len(buf):
                    raise TruncatedError("truncated relocation delta")
                delta = u32_at(buf, pos)
                pos += 4
        if delta < 4:
            raise ParseError("overlapping fixups in the relocation stream")
        pc += delta
        if pc + 4 > limit:
            raise ParseError(f"relocation at 0x{pc:x} lies outside the image")
        if len(out) >= max_count:
            raise LimitError("too many relocations")
        out.append(pc)


def build_reloc_table(
    relocs: List[Tuple[int, int]], main: Iterable[int] = (), main_type: int = REL_HIGHLOW
) -> bytes:
    """Serialise ``(rva, type)`` pairs as IMAGE_BASE_RELOCATION blocks (sorted, one block per page).

    *main* holds further RVAs of type *main_type*; they must be strictly
    increasing and of a type that *relocs* does not use (the main fixup list
    against the 16-bit lists), which gives the same table as passing them as
    pairs without building a tuple for each of them.
    """
    entries = heapq.merge(sorted(set(relocs)), ((rva, main_type) for rva in main))
    out = bytearray()
    block_start = -1
    page = 0
    for rva, rtype in entries:
        if block_start < 0 or rva - page >= 0x1000:
            if block_start >= 0:
                _finish_block(out, block_start)
            page = rva & ~0xFFF
            block_start = len(out)
            out += page.to_bytes(4, "little") + (8).to_bytes(4, "little")
        out += ((rtype << 12) | (rva & 0xFFF)).to_bytes(2, "little")
    if block_start >= 0:
        _finish_block(out, block_start)
    return bytes(out)


def _finish_block(out: bytearray, start: int) -> None:
    while (len(out) - start) & 3:
        out.append(0)
    out[start + 4 : start + 8] = (len(out) - start).to_bytes(4, "little")


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------


def _rebuild_exports(
    pe: PEImage,
    packed_rva: int,
    packed_size: int,
    new_rva: int,
    should_cancel: Optional[Callable[[], bool]] = None,
    room: Optional[int] = None,
) -> bytes:
    """Parse the packed export directory and serialise it for *new_rva*.

    *room* (when given) is the number of image bytes available at *new_rva*;
    the rebuilt directory is checked against it while the strings are read,
    so a directory whose name pointers all repeat one long string cannot grow
    a blob far larger than the image before it is rejected.
    """
    end = packed_rva + packed_size

    def inside(rva: int, size: int) -> bool:
        return packed_rva <= rva and rva + size <= end

    def poll(index: int) -> None:
        if should_cancel is not None and not index & 0xFFF and should_cancel():
            raise CancelledError("unpacking cancelled")

    raw = pe.read_rva(packed_rva, 40)
    name_rva = u32_at(raw, 12)
    nfuncs, nnames = u32_at(raw, 20), u32_at(raw, 24)
    addr_rva, names_rva, ords_rva = u32_at(raw, 28), u32_at(raw, 32), u32_at(raw, 36)
    if not name_rva or not inside(name_rva, 1):
        raise ParseError("bad export directory name RVA")
    if nfuncs > _MAX_EXPORTS or nnames > _MAX_EXPORTS:
        raise LimitError("export directory is too large")
    if not inside(addr_rva, 4 * nfuncs) or not inside(names_rva, 4 * nnames) or not inside(ords_rva, 2 * nnames):
        raise ParseError("export tables lie outside the export directory")
    functionp = 40
    namep = functionp + 4 * nfuncs
    ordinalp = namep + 4 * nnames
    enamep = ordinalp + 2 * nnames
    cache: Dict[int, bytes] = {}

    def cstring(rva: int) -> bytes:
        nonlocal total
        value = cache.get(rva)
        if value is None:
            value = cache[rva] = _packed_cstring(pe, rva)
        total += len(value) + 1
        if room is not None and total > room:
            raise LimitError("rebuilt export directory does not fit in the unpacked image")
        return value

    total = enamep
    if room is not None and total > room:
        raise LimitError("rebuilt export directory does not fit in the unpacked image")
    dll_name = cstring(name_rva)
    table = pe.read_rva(addr_rva, 4 * nfuncs)
    functions = [u32_at(table, 4 * i) for i in range(nfuncs)]
    name_ptrs = pe.read_rva(names_rva, 4 * nnames)
    names = []
    for i in range(nnames):
        poll(i)
        rva = u32_at(name_ptrs, 4 * i)
        if not inside(rva, 1):
            raise ParseError("export name lies outside the export directory")
        names.append(cstring(rva))
    forwarders: Dict[int, bytes] = {}
    for i, fp in enumerate(functions):
        poll(i)
        if packed_rva <= fp < end:
            forwarders[i] = cstring(fp)
    ordinals = pe.read_rva(ords_rva, 2 * nnames)
    if new_rva + total > 0xFFFFFFFF:
        raise ParseError("export directory RVA out of range")
    cursor = enamep + len(dll_name) + 1
    out = bytearray(raw)
    out[28:32] = (new_rva + functionp).to_bytes(4, "little")
    out[36:40] = (new_rva + ordinalp).to_bytes(4, "little")
    out[12:16] = (new_rva + enamep).to_bytes(4, "little")
    out[32:36] = (new_rva + namep).to_bytes(4, "little")
    body = bytearray(enamep - 40)
    body[ordinalp - 40 : ordinalp - 40 + 2 * nnames] = ordinals
    strings = bytearray(dll_name + b"\x00")
    name_table = bytearray()
    for name in names:
        name_table += (new_rva + cursor).to_bytes(4, "little")
        strings += name + b"\x00"
        cursor += len(name) + 1
    body[namep - 40 : namep - 40 + 4 * nnames] = name_table
    func_table = bytearray()
    for i, fp in enumerate(functions):
        if i in forwarders:
            func_table += (new_rva + cursor).to_bytes(4, "little")
            strings += forwarders[i] + b"\x00"
            cursor += len(forwarders[i]) + 1
        else:
            func_table += fp.to_bytes(4, "little")
    body[functionp - 40 : functionp - 40 + 4 * nfuncs] = func_table
    out += body + strings
    return bytes(out)


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------


@dataclass
class _ResLeaf:
    data: bytes  # the 16-byte IMAGE_RESOURCE_DATA_ENTRY
    type_id: int
    newoffset: int = 0

    @property
    def offset(self) -> int:
        return u32_at(self.data, 0)

    @property
    def size(self) -> int:
        return u32_at(self.data, 4)


@dataclass
class _ResDir:
    header: bytes  # the 16-byte IMAGE_RESOURCE_DIRECTORY
    children: List[Tuple[int, Optional[bytes], object]]  # (tnl, unicode name blob or None, node)


class _ResourceTree:
    """Resource directory parsed from the packed file."""

    def __init__(self, pe: PEImage, rva: int, limit: int, monitor: Optional[Monitor] = None) -> None:
        self.pe = pe
        self.rva = rva
        self.limit = limit  # bytes readable from rva
        self.monitor = monitor
        self.leaves: List[_ResLeaf] = []
        self.dsize = 0
        self.ssize = 0
        self.nodes = 0
        #: Name blobs by offset: entries that share a name share one copy of it.
        self._names: Dict[int, bytes] = {}
        self.root = self._convert(0, 0, 0)

    def _read(self, off: int, size: int) -> bytes:
        if off < 0 or off + size > self.limit:
            raise ParseError("corrupted resources")
        return self.pe.read_rva(self.rva + off, size)

    def _convert(self, off: int, level: int, type_id: int) -> object:
        self.nodes += 1
        if self.nodes > _MAX_RES_NODES:
            raise LimitError("too many resource directory nodes")
        if self.monitor is not None and not self.nodes & 0x3FF:
            self.monitor.check()
        if level == 3:
            leaf = _ResLeaf(self._read(off, 16), type_id)
            self.leaves.append(leaf)
            self.dsize += 16
            return leaf
        header = self._read(off, 16)
        count = u16_at(header, 12) + u16_at(header, 14)
        if count == 0:
            raise ParseError("empty resource directory")
        entries = self._read(off + 16, 8 * count)
        children: List[Tuple[int, Optional[bytes], object]] = []
        for k in range(count):
            tnl = u32_at(entries, 8 * k)
            child = u32_at(entries, 8 * k + 4)
            if bool(child & 0x80000000) == (level == 2):
                raise ParseError("unsupported resource structure")
            name = None
            if tnl & 0x80000000:
                noff = tnl & 0x7FFFFFFF
                name = self._names.get(noff)
                if name is None:
                    length = u16_at(self._read(noff, 2), 0)
                    name = self._names[noff] = self._read(noff, 2 + 2 * length)
                # build() writes the name once per entry, so it counts once per entry.
                self.ssize += len(name)
                if self.dsize + self.ssize > _MAX_RES_DIR:
                    raise LimitError("resource directory is too large")
            node = self._convert(child & 0x7FFFFFFF, level + 1, tnl if level == 0 else type_id)
            children.append((tnl, name, node))
        self.dsize += 16 + 8 * count
        return _ResDir(header, children)

    @property
    def dirsize(self) -> int:
        return align_up(self.dsize + self.ssize, 4)

    def build(self) -> bytes:
        out = bytearray(self.dirsize)
        state = [0, self.dsize]  # bpos, spos

        def emit(node: object, level: int) -> None:
            bpos = state[0]
            if level == 3:
                assert isinstance(node, _ResLeaf)
                blob = bytearray(node.data)
                if node.newoffset:
                    blob[0:4] = node.newoffset.to_bytes(4, "little")
                out[bpos : bpos + 16] = blob
                state[0] += 16
                return
            assert isinstance(node, _ResDir)
            out[bpos : bpos + 16] = node.header
            state[0] += 16 + 8 * len(node.children)
            for k, (tnl, name, child) in enumerate(node.children):
                entry = bpos + 16 + 8 * k
                if name is not None:
                    spos = state[1]
                    out[spos : spos + len(name)] = name
                    tnl = spos | 0x80000000
                    state[1] += len(name)
                out[entry : entry + 4] = tnl.to_bytes(4, "little")
                out[entry + 4 : entry + 8] = (state[0] | (0x80000000 if level < 2 else 0)).to_bytes(4, "little")
                emit(child, level + 1)

        emit(self.root, 0)
        return bytes(out)


# ---------------------------------------------------------------------------
# Stored header editing
# ---------------------------------------------------------------------------


class _Header:
    """Mutable copy of the stored NT headers."""

    def __init__(self, blob: bytes) -> None:
        self.blob = bytearray(blob)
        _, self.nsections, _, self.flags_value, _, self.opt = parse_nt_headers(bytes(blob))
        self.is64 = self.opt.is64
        self.dirs_offset = 24 + (112 if self.is64 else 96)

    def directory(self, index: int) -> Tuple[int, int]:
        base = self.dirs_offset + 8 * index
        return u32_at(self.blob, base), u32_at(self.blob, base + 4)

    def set_directory(self, index: int, rva: int, size: int) -> None:
        base = self.dirs_offset + 8 * index
        self.blob[base : base + 4] = rva.to_bytes(4, "little")
        self.blob[base + 4 : base + 8] = size.to_bytes(4, "little")

    @property
    def flags(self) -> int:
        return u16_at(self.blob, 22)

    @flags.setter
    def flags(self, value: int) -> None:
        self.blob[22:24] = value.to_bytes(2, "little")

    def set_u32(self, offset: int, value: int) -> None:
        self.blob[offset : offset + 4] = (value & 0xFFFFFFFF).to_bytes(4, "little")


def _generic_layout(sections: Sequence[Section], rvamin: int, skip: int) -> Tuple[Optional[str], List[int]]:
    """Check *sections* the way the generic rebuilder will, without copying anything.

    Each section's data is its raw bytes inside the image of *skip* bytes at
    *rvamin*.  Returns ``(problem, keep)``: *problem* is the message of the
    :class:`ParseError` that :func:`.pe_rebuild.rebuild_pe` raises for this
    table (invalid address, or a section overlapping the next one in address
    order), or None; *keep* is, per section, how many of its bytes the
    rebuilder keeps (the rest lies under the following section).  The kept
    ranges are disjoint, so together they never exceed the image.
    """
    for index, section in enumerate(sections):
        if section.virtual_address <= 0 or section.virtual_size < 0 or section.virtual_address > 0xFFFFFFFF:
            return f"section {index} has an invalid virtual address", []
    full = [min(s.raw_size, max(skip - (s.virtual_address - rvamin), 0)) for s in sections]
    keep = list(full)
    order = sorted(range(len(sections)), key=lambda i: sections[i].virtual_address)
    for pos in range(len(order) - 1):
        index = order[pos]
        section = sections[index]
        room = sections[order[pos + 1]].virtual_address - section.virtual_address
        if room <= 0 or room < min(section.virtual_size or full[index], full[index]):
            return f"section {section.name!r} overlaps the following section", []
        keep[index] = min(full[index], room)
    return None, keep


# ---------------------------------------------------------------------------
# The unpacker
# ---------------------------------------------------------------------------


class _PEUnpacker:
    def __init__(self, buf: bytes, info: UPXInfo, opts: UnpackOptions, monitor: Monitor) -> None:
        self.buf = buf
        self.info = info
        self.opts = opts
        self.monitor = monitor
        self.msgs = Messages()
        self.pe = parse_pe(buf)
        self.ph = info.packheader
        self.restored: List[str] = []
        #: Set when the filter was inferred from the code (no PackHeader to read it from).
        self.filter_guessed = False

    def run(self) -> UnpackResult:
        payload, method = _decompress_payload(self.buf, self.pe, self.ph, self.opts, self.monitor, self.msgs)
        skip = payload_header_offset(payload)
        if skip is None:
            raise ParseError("payload does not end with a valid extra-information block")
        magic = u16_at(payload, skip + 24)
        hdr_size = NT_HEADERS_SIZE_PE32_PLUS if magic == OPT_MAGIC_PE32_PLUS else NT_HEADERS_SIZE_PE32
        if skip + hdr_size > len(payload) - 4:
            raise TruncatedError("stored PE header is truncated")
        header = _Header(payload[skip : skip + hdr_size])
        opt = header.opt
        osections = parse_section_table(payload, skip + hdr_size, header.nsections)
        if not osections:
            raise ParseError("stored section table is empty")
        ext = skip + hdr_size + SECTION_HEADER_SIZE * len(osections)
        table = bytes(payload[skip + hdr_size : ext])
        rvamin = osections[0].virtual_address
        if self.ph is not None:
            version = self.ph.version
        else:
            version = PE_EXACT_VERSION if _looks_exact(payload, ext) else 13
            if version == PE_EXACT_VERSION:
                self.msgs.note("the payload carries --exact metadata")
        exact = version == PE_EXACT_VERSION
        end = len(payload) - 4
        exact_flags = 0
        gaps = b""
        if exact:
            if end - 8 < ext:
                raise TruncatedError("exact-mode trailer is missing")
            exact_flags, gap_size = u32_at(payload, end - 8), u32_at(payload, end - 4)
            if exact_flags & ~(_EXACT_RELOCS | _EXACT_IMPORTS) or gap_size > end - 8 - ext:
                raise ParseError("corrupted exact-mode metadata")
            gaps = bytes(payload[end - 8 - gap_size : end - 8])
            end -= 8 + gap_size
        image = _Image(bytearray(payload[:skip]), rvamin)
        is64 = header.is64
        thunk = 8 if is64 else 4
        ord_mask = 1 << (63 if is64 else 31)

        filtered_adler = _adler(payload)
        filter_id = self._unfilter(image, header, rvamin, exact)
        self.monitor.check()
        self._check_u_adler(filtered_adler, image, payload[skip:])

        if not exact and self.pe.characteristics & RELOCS_STRIPPED:
            header.flags = header.flags | RELOCS_STRIPPED
        if not exact and header.flags & RELOCS_STRIPPED:
            if header.directory(DIR_BASERELOC)[1]:
                self.msgs.note("base relocations were stripped when the file was packed and cannot be restored")
            header.set_directory(DIR_BASERELOC, 0, 0)

        # 1. imports (consumes [cimports, inamespos])
        imports: List[ImportEntry] = []
        fallback = False
        imp_rva, imp_size = header.directory(DIR_IMPORT)
        if exact:
            if exact_flags & _EXACT_IMPORTS:
                ext += 8
        elif imp_rva and imp_size > 20:
            if ext + 8 > end:
                self.msgs.issue("import information is missing from the payload")
            else:
                cimports, inamespos = u32_at(payload, ext), u32_at(payload, ext + 4)
                ext += 8
                if self.opts.rebuild_imports:
                    dlls, imports = self._imports(image, cimports, thunk, ord_mask)
                    if dlls:
                        snapshot = bytes(image.data)
                        try:
                            _restore_imports(image, dlls, imp_rva, inamespos, thunk, ord_mask)
                            self.restored.append("imports")
                        except ParseError as exc:
                            image.data[:] = snapshot
                            self.msgs.note(f"import table could not be written back in place ({exc})")
                            fallback = True
        self.monitor.check()
        # 2. relocations (consume [crelocs, big])
        res_extra = 0
        if not exact and header.directory(DIR_RESOURCE)[1] and self.pe.optional.directory(DIR_RESOURCE)[1]:
            res_extra = 2
        ext = self._relocs(image, header, payload, ext, end, res_extra, exact, exact_flags)
        self.monitor.check()
        # 3. exports and resources (consume [icondir_count])
        if not exact:
            self._exports(image, header)
            ext = self._resources(image, header, payload, ext, end)
            if header.directory(DIR_BOUND_IMPORT)[1]:
                self.msgs.note("the bound-import directory was cleared (it does not match the rebuilt imports)")
            header.set_directory(DIR_IAT, 0, 0)
            header.set_directory(DIR_BOUND_IMPORT, 0, 0)
        self.monitor.check()
        data = None if fallback else self._write(image, header, table, osections, exact, gaps)
        if data is None:
            return self._generic(image, header, osections, imports, method, filter_id, payload)
        result = UnpackResult(
            data=data,
            container="pe",
            info=self.info,
            oep=opt.address_of_entry_point,
            image_base=opt.image_base,
            method=method,
            filter_id=filter_id,
            imports=imports,
            sections=[s.name for s in osections],
            decompressed_size=len(payload),
            reference_layout=True,
            filter_guessed=self.filter_guessed,
        )
        result.restored.extend(self.restored)
        return self.msgs.apply(result)

    # -- steps ------------------------------------------------------------
    def _unfilter(self, image: _Image, header: _Header, rvamin: int, exact: bool) -> int:
        opt = header.opt
        ph = self.ph
        codebase = rvamin if exact and opt.base_of_code == 0 else opt.base_of_code
        start = codebase - rvamin
        stop = min(len(image.data), start + opt.size_of_code)
        if ph is None:
            if 0 <= start < stop:
                guessed = guess_filter(
                    bytes(image.data[start:stop]), start, self.pe.machine, should_cancel=self.monitor.should_cancel
                )
                if guessed is not None:
                    fid, cto8, data = guessed
                    image.data[start:stop] = data
                    self.filter_guessed = True
                    self.msgs.note(
                        f"filter information unavailable; detected filter {filter_name(fid)} from the code "
                        "(a guess: if it is wrong, some branch targets are wrong)"
                    )
                    return fid
            self.msgs.issue("filter information unavailable; branch targets may still be filtered")
            return 0
        fid = ph.filter_id
        if not fid:
            return 0
        if not is_supported_filter(fid):
            self.msgs.issue(f"filter {filter_name(fid)} is not supported; branch targets were left filtered")
            return fid
        if start < 0 or start >= stop:
            self.msgs.issue("filtered code range lies outside the payload; filter not undone")
            return fid
        if start + opt.size_of_code > len(image.data):
            self.msgs.note("filtered code range extends past the payload; filtered the available part")
        try:
            image.data[start:stop] = unfilter(
                bytes(image.data[start:stop]), fid, start, ph.filter_cto, should_cancel=self.monitor.should_cancel
            )
        except (FilterError, LimitError) as exc:
            self.msgs.issue(f"filter {filter_name(fid)} could not be undone: {exc}")
        return fid

    def _check_u_adler(self, filtered: int, image: _Image, tail: bytes) -> None:
        ph = self.ph
        if ph is None:
            return
        if ph.u_adler in (filtered, zlib.adler32(tail, zlib.adler32(bytes(image.data))) & 0xFFFFFFFF):
            return
        if self.opts.verify_checksums:
            raise DecompressionError("uncompressed-data checksum mismatch")
        self.msgs.issue("uncompressed-data checksum does not match the PackHeader")

    def _imports(
        self, image: _Image, cimports: int, thunk: int, ord_mask: int
    ) -> Tuple[List[Tuple[str, int, List[_ImportItem]]], List[ImportEntry]]:
        packed_dir = self.pe.optional.directory(DIR_IMPORT)[0]
        dlls: List[Tuple[str, int, List[_ImportItem]]] = []
        try:
            _parse_imports(image, cimports, self.pe, packed_dir, thunk, ord_mask, self.msgs, out=dlls,
                           should_cancel=self.monitor.should_cancel)
        except ParseError as exc:
            if not dlls:
                self.msgs.issue(f"import table not rebuilt: {exc}")
                return [], []
            self.msgs.issue(
                f"import table is damaged after {len(dlls)} DLL(s) ({exc}); only those DLLs were restored"
            )
        entries = _import_entries(dlls, image.rvamin, ord_mask)
        bad = [n for e in entries for n in e.names if n.startswith("#thunk:")]
        if bad:
            self.msgs.issue(f"{len(bad)} import(s) reference thunks without an ordinal")
        return dlls, entries

    def _relocs(
        self,
        image: _Image,
        header: _Header,
        payload: bytes,
        ext: int,
        end: int,
        res_extra: int,
        exact: bool,
        exact_flags: int,
    ) -> int:
        if exact and not exact_flags & _EXACT_RELOCS:
            return ext
        rva, size = header.directory(DIR_BASERELOC)
        if not rva or not size or header.flags & RELOCS_STRIPPED:
            return ext
        if size == 8:
            try:
                image.write(rva, b"\x00\x00\x00\x00\x08\x00\x00\x00")
            except ParseError:
                self.msgs.issue("relocation directory lies outside the image")
            return ext
        available = end - ext - res_extra
        if available < 5:
            self.msgs.issue("compressed relocations are missing; base relocations were not rebuilt")
            return ext
        crelocs, big = u32_at(payload, ext), payload[ext + 4]
        ext += 5
        bits = 64 if header.is64 else 32
        width = bits // 8
        limit = len(image.data)
        try:
            positions, pos = decode_relocs(image.data, crelocs, limit, max_count=_MAX_RELOCS)
            # decode_relocs returns strictly increasing positions: the last one is the highest.
            if positions and image.rvamin + positions[-1] > 0xFFFFFFFF:
                raise ParseError("relocations lie beyond 4 GiB")
            small: List[Tuple[int, int]] = []
            if big & 6:
                lists = [REL_LOW if big & 4 else REL_HIGH]
                if big & 6 == 6:
                    lists.append(REL_HIGH)
                for rtype in lists:
                    while True:
                        if pos + 4 > limit:
                            raise TruncatedError("16-bit relocation list runs past the payload")
                        value = u32_at(image.data, pos)
                        pos += 4
                        if value == 0:
                            break
                        if len(positions) + len(small) >= _MAX_RELOCS:
                            raise LimitError("too many relocations")
                        small.append(((value + image.rvamin) & 0xFFFFFFFF, rtype))
            # Validate every position before the first pointer is rewritten, so a failure leaves the image as it was.
            outside = next((p for p in positions if p + width > limit), None)
            if outside is not None:
                raise ParseError(f"relocation at 0x{outside:x} lies outside the image")
            add = header.opt.image_base + image.rvamin
            mask = (1 << bits) - 1
            for index, p in enumerate(positions):
                if not index & 0xFFFF:
                    self.monitor.check()
                raw = image.data[p : p + width]
                value = int.from_bytes(raw, "big")  # undo the byte swap
                image.data[p : p + width] = ((value + add) & mask).to_bytes(width, "little")
        except ParseError as exc:
            self.msgs.issue(f"base relocations could not be decoded: {exc}")
            return ext
        if exact:
            self.restored.append("relocated pointers")
            return ext
        main_type = REL_DIR64 if bits == 64 else REL_HIGHLOW
        table = build_reloc_table(small, (image.rvamin + p for p in positions), main_type)
        try:
            image.write(rva, table)
        except ParseError:
            self.msgs.issue("rebuilt relocation table does not fit at its original RVA")
            return ext
        header.set_directory(DIR_BASERELOC, rva, len(table))
        self.restored.append(f"base relocations ({len(positions) + len(small)})")
        return ext

    def _exports(self, image: _Image, header: _Header) -> None:
        o_rva, o_size = header.directory(DIR_EXPORT)
        p_rva, p_size = self.pe.optional.directory(DIR_EXPORT)
        if not o_size or o_rva == p_rva:
            return
        if not p_rva or not p_size:
            self.msgs.issue("the export directory was not found in the packed file")
            return
        try:
            room = len(image.data) - (o_rva - image.rvamin)
            if o_rva < image.rvamin or room <= 0:
                raise TruncatedError(f"RVA 0x{o_rva:x} lies outside the unpacked image")
            blob = _rebuild_exports(self.pe, p_rva, p_size, o_rva, self.monitor.should_cancel, room)
            image.write(o_rva, blob)
        except ParseError as exc:
            self.msgs.issue(f"export directory not rebuilt: {exc}")
            return
        self.restored.append("exports")

    def _resources(self, image: _Image, header: _Header, payload: bytes, ext: int, end: int) -> int:
        o_rva, o_size = header.directory(DIR_RESOURCE)
        p_rva, p_size = self.pe.optional.directory(DIR_RESOURCE)
        if not o_size or not p_size:
            return ext
        if ext + 2 > end:
            self.msgs.issue("resource information is missing from the payload")
            return ext
        icondir_count = u16_at(payload, ext)
        ext += 2
        last = self.pe.sections[-1] if self.pe.sections else None
        if last is None or p_rva < last.virtual_address:
            self.msgs.issue("the packed resource directory is not in the last section; resources not restored")
            return ext
        limit = last.virtual_address + last.raw_size - p_rva
        snapshot = bytes(image.data)  # roll back leaves already copied if a later one fails
        try:
            tree = _ResourceTree(self.pe, p_rva, limit, self.monitor)
            # Leaves may share one data entry: copy each (offset, size) once, and
            # never more resource data in total than twice the image size.
            copied = set()
            total = 0
            for index, leaf in enumerate(tree.leaves):
                if not index & 0xFF:
                    self.monitor.check()
                if leaf.offset > p_rva:
                    orig = u32_at(self.pe.read_rva(leaf.offset - 4, 4), 0)
                    leaf.newoffset = orig
                    size = align_up(leaf.size, 4)
                    if leaf.offset + size > last.virtual_address + last.raw_size:
                        raise ParseError("resource data lies outside the packed resource section")
                    key = (leaf.offset, size)
                    if key not in copied:
                        copied.add(key)
                        total += size
                        if total > 2 * len(image.data):
                            raise LimitError("resource data exceeds twice the image size")
                        image.write(orig, self.pe.read_rva(leaf.offset, size))
                    if icondir_count and leaf.type_id == RT_GROUP_ICON:
                        image.put_uint(orig + 4, 2, icondir_count)
                        icondir_count = 0
            if tree.dirsize:
                if image.uint(o_rva + 12, 4) == 0:
                    image.offset(o_rva, tree.dirsize)  # must fit before build() allocates it
                    image.write(o_rva, tree.build())
        except ParseError as exc:
            image.data[:] = snapshot
            self.msgs.issue(f"resources not restored: {exc}")
            return ext
        self.restored.append("resources")
        return ext

    # -- output -------------------------------------------------------------
    def _write(
        self, image: _Image, header: _Header, table: bytes, osections: Tuple[Section, ...], exact: bool, gaps: bytes
    ) -> Optional[bytes]:
        pe = self.pe
        stub = self.buf[: pe.e_lfanew]
        if len(stub) < 0x40:
            self.msgs.note("DOS stub of the packed file is unusable")
            return None
        opt = header.opt
        fa = opt.file_alignment
        if fa == 0 or fa & (fa - 1):
            self.msgs.note(f"stored FileAlignment 0x{fa:x} is invalid")
            return None
        previous_end = image.rvamin
        for s in osections:
            if s.virtual_address < previous_end:
                self.msgs.note(f"stored section {s.name!r} overlaps the previous section")
                return None
            previous_end = s.virtual_address + (s.virtual_size or s.raw_size)
        overlay = self._overlay()
        # The raw offsets and sizes come from the stored section table: every
        # allocation below is checked against the output limit first.  The
        # overlay is copied from the input, which is already size-limited.
        if exact:
            out = bytearray(stub) + header.blob + table
            gap_used = 0
            for s in sorted((s for s in osections if s.raw_pointer), key=lambda s: s.raw_pointer):
                if len(out) > s.raw_pointer:
                    self.msgs.note("raw sections overlap")
                    return None
                gap = s.raw_pointer - len(out)
                self._check_size(s.raw_pointer + s.raw_size)
                if gap > len(gaps) - gap_used:
                    self.msgs.note("exact-mode gap data is too short")
                    return None
                out += gaps[gap_used : gap_used + gap]
                gap_used += gap
                out += self._section_bytes(image, s, s.raw_size)
            out += overlay
            return bytes(out)
        headersize = align_up(len(stub) + len(header.blob) + len(table), fa)
        header.set_u32(24 + 60, headersize)
        header.set_u32(24 + 64, 0)
        raw = [s for s in osections if s.raw_pointer]
        if not raw:
            self.msgs.note("no section with raw data")
            return None
        out = bytearray(stub) + header.blob + table
        first = raw[0].raw_pointer
        if first < len(out):
            self.msgs.note("the first raw section overlaps the headers")
            return None
        self._check_size(first)
        out += bytes(first - len(out))
        for s in raw:
            if len(out) != s.raw_pointer:
                self.msgs.note("sections are not stored contiguously in section order")
                return None
            self._check_size(s.raw_pointer + align_up(s.raw_size, fa))
            out += self._section_bytes(image, s, align_up(s.raw_size, fa))
        out += overlay
        checksum_offset = len(stub) + 24 + 64
        out[checksum_offset : checksum_offset + 4] = pe_checksum(out, checksum_offset).to_bytes(4, "little")
        return bytes(out)

    def _check_size(self, end: int) -> None:
        """Refuse an output file that would end at *end* when that exceeds the output limit."""
        if end > self.opts.max_output:
            raise LimitError(f"unpacked file of {end} bytes exceeds the output limit of {self.opts.max_output} bytes")

    def _section_bytes(self, image: _Image, s: Section, size: int) -> bytes:
        off = s.virtual_address - image.rvamin
        chunk = bytes(image.data[max(off, 0) : max(off, 0) + size]) if off >= 0 else b""
        if len(chunk) < size:
            if size > self.opts.max_output:
                raise LimitError(f"section {s.name!r} is larger than the output limit")
            chunk += bytes(size - len(chunk))
        return chunk

    def _overlay(self) -> bytes:
        pe = self.pe
        if not pe.sections:
            return b""
        last = pe.sections[-1]
        fa = pe.optional.file_alignment or 1
        end = align_up(last.raw_pointer + last.raw_size, fa) if fa & (fa - 1) == 0 else last.raw_pointer + last.raw_size
        return self.buf[end:] if end < len(self.buf) else b""

    def _generic(
        self,
        image: _Image,
        header: _Header,
        osections: Tuple[Section, ...],
        imports: List[ImportEntry],
        method: int,
        filter_id: int,
        payload: bytes,
    ) -> UnpackResult:
        """Fallback: lay the sections out afresh and add a new import section."""
        rvamin = image.rvamin
        skip = len(image.data)
        kept: List[Section] = []
        for section in osections:
            if section.virtual_address - rvamin < 0 or section.raw_size > self.opts.max_output:
                self.msgs.issue(f"section {section.name!r} lies outside the payload; skipped")
                continue
            kept.append(section)
        overlay = self.buf[self.pe.overlay_offset :]
        oep = header.opt.address_of_entry_point
        blob = bytes(header.blob)
        cancel = self.monitor.should_cancel
        specs: List[SectionSpec] = []
        # The stored table is checked before anything is copied: up to 1024 overlapping
        # sections would otherwise each hold a copy of most of the image.
        problem, keep = _generic_layout(kept, rvamin, skip)
        if problem is None:
            specs = self._generic_specs(image, kept, keep)
            self.monitor.check()
            try:
                out = rebuild_pe(self.buf, specs, oep, imports, original_header=blob, overlay=overlay, should_cancel=cancel)
            except ParseError as exc:
                problem = str(exc)
        if problem is not None:
            self.msgs.issue(f"section table unusable ({problem}); emitting one flat section")
            self.monitor.check()
            flat = SectionSpec(".upx", max(rvamin, 0x1000), bytes(image.data), align_up(skip, 0x1000), DEFAULT_CHARACTERISTICS)
            specs = [flat]
            out = rebuild_pe(self.buf, specs, oep, imports, original_header=blob, overlay=overlay, should_cancel=cancel)
        result = UnpackResult(
            data=out,
            container="pe",
            info=self.info,
            oep=oep,
            image_base=header.opt.image_base,
            method=method,
            filter_id=filter_id,
            imports=imports,
            sections=[spec.name for spec in specs],
            decompressed_size=len(payload),
            reference_layout=False,
            filter_guessed=self.filter_guessed,
        )
        result.restored.extend(self.restored)
        return self.msgs.apply(result)

    def _generic_specs(self, image: _Image, sections: Sequence[Section], keep: Sequence[int]) -> List[SectionSpec]:
        """Copy the *keep* bytes of every section out of the image (see :func:`_generic_layout`)."""
        specs: List[SectionSpec] = []
        total = 0
        with memoryview(image.data) as view:
            for index, (section, size) in enumerate(zip(sections, keep)):
                if not index & 0x3F:
                    self.monitor.check()
                total += size
                if total > self.opts.max_output:
                    raise LimitError(f"sections of more than {self.opts.max_output} bytes in total")
                start = section.virtual_address - image.rvamin
                data = bytes(view[start : start + size]) if size else b""
                specs.append(
                    SectionSpec(section.name, section.virtual_address, data, section.virtual_size, section.characteristics)
                )
        return specs


def unpack_pe(
    buf: bytes,
    info: UPXInfo,
    opts: Optional[UnpackOptions] = None,
    monitor: Optional[Monitor] = None,
) -> UnpackResult:
    """Unpack a UPX-packed PE file described by *info* (see the module docstring)."""
    if info.embedded:
        raise UnsupportedError(info.unpack_support()[1])
    if info.format == FORMAT_ARM_PE:
        raise UnsupportedError("Windows CE (arm/pe) files are not supported")
    return _PEUnpacker(as_bytes(buf), info, opts or UnpackOptions(), monitor or Monitor()).run()

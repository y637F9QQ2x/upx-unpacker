"""Unpacking of UPX-packed ELF files.

Packed file layout (``PackLinuxElf``, UPX 3.9x - 5.x)::

    packed Ehdr + Phdrs (+ an uncompressed prefix up to xct_off for shared libraries)
    l_info, p_info
    b_info + data ...   PT_LOAD extents, in program-header order
    loader              (``l_info.l_lsize`` bytes, starts with a few header words)
    b_info + data ...   gap extents: the bytes between and after the PT_LOAD segments
    b_info end marker   sz_unc == 0, sz_cpr == "UPX!" (always little endian)
    PackHeader, u32 offset of l_info + 12

Each ``b_info`` holds at most ``p_info.p_blocksize`` uncompressed bytes and
carries its own method, filter id and filter marker; filtered blocks are
unfiltered with a filter base of 0.

Executables: the first block decompresses to the original ELF header and
program headers and belongs to the first PT_LOAD.  For every PT_LOAD, in
program-header order, ``p_filesz`` bytes of the block stream are written at
``p_offset``; afterwards every gap (from the end of a PT_LOAD to the next
PT_LOAD at or above it, or to the end of the file) is filled from the gap
extents.  This mirrors ``PackLinuxElf{32,64}::unpack`` of the reference
unpacker, so the output is byte-identical to ``upx -d`` for regular files.

Shared libraries (a ``PT_DYNAMIC`` without ``DF_1_PIE``) keep the bytes below
``xct_off`` uncompressed; writable PT_LOADs are stored uncompressed and the
stub is reached through a hijacked ``DT_INIT`` (or ``DT_INIT_ARRAY[0]``),
whose original value is restored from the loader header words.

The older whole-file stream formats (``linux/i386``, ``linux/sh386``,
``bsd/i386``, ``bsd/sh386``) are simply the concatenated blocks.
"""

from __future__ import annotations

import zlib
from typing import Callable, Dict, List, Optional, Tuple

from .codecs import decompress, is_supported_method
from .detect import BInfo, PackHeader, UPXInfo, parse_b_info, parse_l_info
from .elf import (
    PHDR_SIZE,
    PT_DYNAMIC,
    PT_LOAD,
    ElfHeader,
    ProgramHeader,
    parse_elf_header,
    parse_program_headers,
)
from .errors import DecompressionError, FilterError, LimitError, NotPackedError, ParseError, TruncatedError, UnsupportedError
from .filters import filter_name, is_supported_filter, unfilter
from .reader import check_range, u32_at, u64_at
from .results import Messages, Monitor, UnpackOptions, UnpackResult

__all__ = ["STREAM_FORMATS", "load_gaps", "unpack_elf"]

#: Formats whose payload is the original file as one block stream.
STREAM_FORMATS = frozenset({10, 14, 24, 26})

PF_X = 1
PF_W = 2
DT_NULL = 0
DT_INIT = 12
DT_SYMTAB = 6
DT_INIT_ARRAY = 25
DT_PREINIT_ARRAY = 32
DT_FLAGS_1 = 0x6FFFFFFB
DF_1_PIE = 0x08000000
EM_386 = 3
EM_ARM = 40
EM_MIPS = 8
EM_PPC = 20
EM_PPC64 = 21
EM_X86_64 = 62
EM_AARCH64 = 183
EM_RISCV = 243

#: Largest block accepted when p_info's block size is missing or implausible.
_MAX_BLOCKSIZE = 64 * 1024 * 1024
_MAX_DYNAMIC = 1 << 16
_RELATIVE = {EM_386: 8, EM_ARM: 23, EM_X86_64: 8, EM_AARCH64: 1027, EM_PPC64: 22, EM_RISCV: 3, EM_PPC: 22}
_ABSOLUTE = {EM_386: 1, EM_ARM: 2, EM_X86_64: 1, EM_AARCH64: 257, EM_RISCV: 2}


def _up4(value: int) -> int:
    return (value + 3) & ~3


def load_gaps(phdrs: List[ProgramHeader], file_size: int) -> List[Tuple[int, int, int]]:
    """Return ``(phdr_index, offset, size)`` of every gap extent, in phdr order.

    A gap runs from the end of a PT_LOAD to the lowest PT_LOAD that starts at
    or above that end (or to *file_size*), like ``find_LOAD_gap``.
    """
    loads = [(i, p) for i, p in enumerate(phdrs) if p.p_type == PT_LOAD and p.p_filesz]
    gaps: List[Tuple[int, int, int]] = []
    for index, seg in loads:
        hi = seg.p_offset + seg.p_filesz
        if hi > file_size:
            raise ParseError(f"PT_LOAD {index} ends beyond the original file size")
        lo = file_size
        for other_index, other in loads:
            if other_index != index and hi <= other.p_offset < lo:
                lo = other.p_offset
        if lo > hi:
            gaps.append((index, hi, lo - hi))
    return gaps


class _Stream:
    """Sequential reader of ``b_info`` blocks with checksum accounting."""

    def __init__(
        self,
        buf: bytes,
        big_endian: bool,
        blocksize: int,
        opts: UnpackOptions,
        monitor: Monitor,
        msgs: Messages,
        default_method: int = 0,
    ) -> None:
        self.buf = buf
        self.default_method = default_method
        self.be = big_endian
        self.blocksize = blocksize
        self.opts = opts
        self.monitor = monitor
        self.msgs = msgs
        self.c_adler = 1
        self.u_adler = 1
        self.methods: Dict[int, int] = {}
        self.filters: Dict[int, int] = {}
        self.unsupported_filters: Dict[int, int] = {}
        self.blocks = 0
        self.largest = 0
        self.produced = 0

    def header(self, offset: int) -> Optional[BInfo]:
        try:
            return parse_b_info(self.buf, offset, self.be)
        except ParseError:
            return None

    def plausible(self, b: Optional[BInfo]) -> bool:
        if b is None or b.sz_unc == 0 or b.sz_cpr == 0 or b.sz_cpr > b.sz_unc or b.sz_unc > self.blocksize:
            return False
        if b.data_offset + b.sz_cpr > len(self.buf):
            return False
        return b.sz_cpr == b.sz_unc or is_supported_method(self.method_of(b))

    def method_of(self, b: BInfo) -> int:
        """The block's method; a zeroed method byte falls back to the PackHeader's method."""
        return b.method or self.default_method

    def block(self, offset: int, account: bool = True) -> Tuple[BInfo, bytes]:
        self.monitor.check()
        b = self.header(offset)
        if b is None:
            raise TruncatedError(f"block header at 0x{offset:x} lies outside the file")
        if b.sz_unc == 0:
            raise DecompressionError(f"unexpected end-of-blocks marker at 0x{offset:x}")
        if b.sz_cpr == 0 or b.sz_cpr > b.sz_unc or b.sz_unc > self.blocksize:
            raise DecompressionError(f"corrupt block header at 0x{offset:x}")
        if b.data_offset + b.sz_cpr > len(self.buf):
            raise TruncatedError(f"block at 0x{offset:x} extends past the end of the file")
        if self.blocks >= self.opts.max_blocks:
            raise LimitError(f"more than {self.opts.max_blocks} blocks")
        raw = self.buf[b.data_offset : b.data_offset + b.sz_cpr]
        if b.sz_cpr < b.sz_unc:
            progress = self._progress_sink() if account else None
            method = self.method_of(b)
            data = decompress(
                method, raw, b.sz_unc, max_output=self.opts.max_output,
                should_cancel=self.monitor.should_cancel, progress=progress,
            )
            if account:
                self.methods[method] = self.methods.get(method, 0) + 1
            if b.ftid:
                if is_supported_filter(b.ftid):
                    try:
                        data = unfilter(data, b.ftid, 0, b.cto8)
                    except FilterError as exc:
                        self.msgs.issue(f"block at 0x{offset:x}: {exc}")
                    else:
                        if account:
                            self.filters[b.ftid] = self.filters.get(b.ftid, 0) + 1
                elif account:
                    self.unsupported_filters[b.ftid] = self.unsupported_filters.get(b.ftid, 0) + 1
        else:
            data = raw
        if account:
            self.c_adler = zlib.adler32(raw, self.c_adler)
            self.u_adler = zlib.adler32(data, self.u_adler)
            self.blocks += 1
            self.produced += len(data)
            self.largest = max(self.largest, b.sz_unc)
            if self.produced > self.opts.max_output:
                raise LimitError("decompressed ELF data exceeds the output limit")
            self.monitor.report(self.produced)
        return b, data

    def _progress_sink(self) -> Optional[Callable[[int, int], None]]:
        if self.monitor.progress is None:
            return None
        base = self.produced
        return lambda done, _total: self.monitor.report(base + done)

    def extent(self, offset: int, wanted: int) -> Tuple[bytes, int]:
        """Read blocks until exactly *wanted* bytes were produced."""
        parts: List[bytes] = []
        while wanted > 0:
            b, data = self.block(offset)
            if b.sz_unc > wanted:
                raise DecompressionError(
                    f"block at 0x{offset:x} holds {b.sz_unc} bytes but only {wanted} belong to this extent"
                )
            parts.append(data)
            wanted -= b.sz_unc
            offset = b.next_offset
        return b"".join(parts), offset


def _place(out: bytearray, offset: int, data: bytes, limit: int) -> None:
    end = offset + len(data)
    if end > limit:
        raise LimitError(f"extent ends at 0x{end:x}, beyond the size limit")
    if len(out) < end:
        out += bytes(end - len(out))
    out[offset:end] = data


def _dynamic(buf: bytes, hdr: ElfHeader, phdrs: List[ProgramHeader]) -> Tuple[Optional[int], List[Tuple[int, int]]]:
    """Return ``(phdr_index, [(tag, value), ...])`` of the packed file's PT_DYNAMIC."""
    for index, p in enumerate(phdrs):
        if p.p_type != PT_DYNAMIC:
            continue
        entry = 16 if hdr.is64 else 8
        size = min(p.p_filesz, _MAX_DYNAMIC * entry, max(0, len(buf) - p.p_offset))
        entries = []
        for pos in range(p.p_offset, p.p_offset + size - entry + 1, entry):
            if hdr.is64:
                tag, val = u64_at(buf, pos, hdr.big_endian), u64_at(buf, pos + 8, hdr.big_endian)
            else:
                tag, val = u32_at(buf, pos, hdr.big_endian), u32_at(buf, pos + 4, hdr.big_endian)
            entries.append((tag, val))
            if tag == DT_NULL:
                break
        return index, entries
    return None, []


def _is_shlib(buf: bytes, hdr: ElfHeader, phdrs: List[ProgramHeader]) -> bool:
    index, entries = _dynamic(buf, hdr, phdrs)
    if index is None:
        return False
    flags = next((val for tag, val in entries if tag == DT_FLAGS_1), 0)
    return not flags & DF_1_PIE


def _check_header(packed: ElfHeader, unpacked: ElfHeader) -> None:
    if unpacked.is64 != packed.is64 or unpacked.big_endian != packed.big_endian:
        raise ParseError("unpacked ELF header class or byte order differs from the packed file")
    if unpacked.e_machine != packed.e_machine:
        raise ParseError("unpacked ELF header machine differs from the packed file")


def _offset_of_va(phdrs: List[ProgramHeader], va: int) -> Optional[int]:
    for p in phdrs:
        if p.p_type == PT_LOAD and p.p_vaddr <= va < p.p_vaddr + p.p_filesz:
            return va - p.p_vaddr + p.p_offset
    return None


def _old_style_d_info(machine: int) -> int:
    return {EM_X86_64: 8, EM_AARCH64: 16, EM_PPC64: 12, EM_386: 8, EM_ARM: 16, EM_PPC: 12, EM_MIPS: 4}.get(machine, 24)


class _ElfUnpacker:
    def __init__(self, buf: bytes, info: UPXInfo, opts: UnpackOptions, monitor: Monitor) -> None:
        if info.p_info is None or info.first_block is None or info.l_info_offset is None:
            raise NotPackedError("no p_info / b_info chain was found")
        self.buf = buf
        self.info = info
        self.opts = opts
        self.monitor = monitor
        self.msgs = Messages()
        self.packed = parse_elf_header(buf)
        self.packed_phdrs = parse_program_headers(buf, self.packed)
        self.be = info.big_endian
        pinfo = info.p_info
        if 0 < pinfo.blocksize <= _MAX_BLOCKSIZE:
            blocksize = max(pinfo.blocksize, info.first_block.sz_unc)
        else:
            self.msgs.note(f"block size {pinfo.blocksize} from p_info is implausible; using {_MAX_BLOCKSIZE}")
            blocksize = _MAX_BLOCKSIZE
        ph = info.packheader
        default = ph.method if ph is not None else info.method
        self.stream = _Stream(buf, self.be, blocksize, opts, monitor, self.msgs, default)
        try:
            self.lsize = parse_l_info(buf, info.l_info_offset, self.be).lsize
        except ParseError:  # pragma: no cover - detection already parsed it
            self.lsize = 0
        self.file_size: Optional[int] = None

    # -- sizes ------------------------------------------------------------
    def choose_file_size(self, phdrs: List[ProgramHeader]) -> None:
        """Pick the original file size (p_info, else the trailer PackHeader); None if both are unusable."""
        needed = max([p.p_offset + p.p_filesz for p in phdrs if p.p_type == PT_LOAD] + [1])
        candidates = [self.info.p_info.filesize]  # type: ignore[union-attr]
        ph = self.info.packheader
        if ph is not None and ph.checksum_ok:
            candidates.append(ph.u_file_size)
        for size in candidates:
            if needed <= size <= self.opts.max_output and (size >> 8) <= len(self.buf):
                if size != candidates[0]:
                    self.msgs.note("the original file size in p_info is implausible; using the PackHeader value")
                self.file_size = size
                self.monitor.total = size
                return
        if needed > self.opts.max_output:
            raise LimitError(f"segments end at 0x{needed:x}, beyond the output limit")
        self.msgs.note("the original file size is missing or implausible; the end of the file was derived from the data")
        self.monitor.total = needed

    # -- the header block ---------------------------------------------------
    def header_block(self) -> Tuple[BInfo, bytes, ElfHeader, List[ProgramHeader]]:
        b, data = self.stream.block(self.info.first_block.offset, account=False)  # type: ignore[union-attr]
        header = parse_elf_header(data)
        _check_header(self.packed, header)
        phdrs = parse_program_headers(data, header)
        return b, data, header, phdrs

    # -- gap extents --------------------------------------------------------
    def _gap_block_ok(self, offset: int, expected: Tuple[int, ...]) -> bool:
        b = self.stream.header(offset)
        if b is None or b.sz_unc not in expected or not self.stream.plausible(b):
            return False
        if b.sz_cpr == b.sz_unc:
            return b.method == 0 and b.ftid == 0 and b.cto8 == 0
        if b.ftid or b.cto8:
            return False
        try:
            decompress(self.stream.method_of(b), self.buf[b.data_offset : b.data_offset + b.sz_cpr], b.sz_unc,
                       max_output=self.opts.max_output, should_cancel=self.monitor.should_cancel)
        except ParseError:
            return False
        return True

    def _first_gap_sizes(self, gap: int) -> Tuple[int, ...]:
        """Plausible sizes of the first gap block (the block size in p_info may be tampered)."""
        sizes = {min(gap, self.stream.blocksize)}
        if self.stream.largest:
            sizes.add(min(gap, self.stream.largest))
        pinfo = self.info.p_info
        if pinfo is not None and 0 < pinfo.blocksize:
            sizes.add(min(gap, pinfo.blocksize))
        return tuple(sorted(sizes))

    def _locate_gaps(self, pos: int, expected: Tuple[int, ...], hints: List[int]) -> int:
        for candidate in hints + [pos, _up4(pos)]:
            if 0 <= candidate and self._gap_block_ok(candidate, expected):
                return candidate
        # Recovery: search forward for the first gap block (the loader size can vary).
        hits = []
        for size in expected:
            key = size.to_bytes(4, "big" if self.be else "little")
            hit = self.buf.find(key, pos)
            while hit >= 0:
                if self._gap_block_ok(hit, expected):
                    hits.append(hit)
                    break
                hit = self.buf.find(key, hit + 1)
        if hits:
            hit = min(hits)
            self.msgs.note(f"gap data located at 0x{hit:x} by searching past the loader")
            return hit
        raise DecompressionError("the compressed data between and after the segments was not found")

    def _loader_hints(self, after_loads: int) -> List[int]:
        phdrs = self.packed_phdrs
        hints: List[int] = []
        if (
            len(phdrs) >= 2
            and phdrs[0].p_filesz == 0x1000
            and phdrs[0].p_offset == 0
            and phdrs[1].p_offset == 0
            and phdrs[1].p_filesz == phdrs[1].p_memsz
        ):
            hints.append(_up4(phdrs[1].p_memsz))
        off_entry = _offset_of_va(phdrs, self.packed.e_entry)
        if off_entry is not None and self.lsize:
            if off_entry + _up4(self.lsize) + 36 < _up4(len(self.buf)):
                old_style = bool(phdrs and phdrs[0].p_flags & PF_X)
                d_info = _old_style_d_info(self.packed.e_machine) if old_style else 24
                hints.append(off_entry - d_info + self.lsize)
        if self.lsize:
            hints.append(_up4(after_loads) + self.lsize)
        return hints

    def gaps(self, out: bytearray, phdrs: List[ProgramHeader], pos: int, hints: List[int]) -> None:
        """Fill the gap extents; *pos* is the end of the PT_LOAD blocks, *hints* where the gaps may start."""
        known = self.file_size is not None
        size = self.file_size if known else self._derived_size(phdrs)
        gap_list = load_gaps(phdrs, size)  # type: ignore[arg-type]
        if gap_list:
            pos = self._locate_gaps(pos, self._first_gap_sizes(gap_list[0][2]), hints)
            for _, offset, length in gap_list:
                data, pos = self.stream.extent(pos, length)
                _place(out, offset, data, self.opts.max_output)
            hints = [pos]
        if not known:
            pos = self._trailing_blocks(out, pos, hints, size)  # type: ignore[arg-type]
            hints = [pos]
        self.end_marker(hints + [pos])

    def _trailing_blocks(self, out: bytearray, pos: int, hints: List[int], end: int) -> int:
        """Without a usable file size, append blocks up to the end marker at the end of the segments."""
        start = next((h for h in hints + [pos] if self.stream.plausible(self.stream.header(h))), None)
        if start is None:
            return pos
        pos = start
        while True:
            b = self.stream.header(pos)
            if not self.stream.plausible(b):
                return pos
            b, data = self.stream.block(pos)
            _place(out, end, data, self.opts.max_output)
            end += len(data)
            pos = b.next_offset

    def _derived_size(self, phdrs: List[ProgramHeader]) -> int:
        ends = [p.p_offset + p.p_filesz for p in phdrs if p.p_type == PT_LOAD]
        return max(ends + [0])

    def end_marker(self, candidates: List[int]) -> None:
        for candidate in candidates:
            if self._is_end_marker(candidate):
                return
        start = min(c for c in candidates if c >= 0) if any(c >= 0 for c in candidates) else 0
        hit = self.buf.find(b"\x00\x00\x00\x00UPX!", start)
        if hit < 0 or not self._is_end_marker(hit):
            self.msgs.note("the end marker after the last block was not found")

    def _is_end_marker(self, offset: int) -> bool:
        b = self.stream.header(offset)
        return b is not None and b.sz_unc == 0 and self.buf[offset + 4 : offset + 8] == b"UPX!"

    # -- checksums ----------------------------------------------------------
    def checksums(self) -> None:
        ph: Optional[PackHeader] = self.info.packheader
        if ph is None or not ph.checksum_ok:
            return
        bad = []
        if (ph.c_adler & 0xFFFFFFFF) != self.stream.c_adler:
            bad.append("compressed")
        if (ph.u_adler & 0xFFFFFFFF) != self.stream.u_adler:
            bad.append("uncompressed")
        if bad:
            message = f"{' and '.join(bad)}-data checksum does not match the PackHeader"
            if self.opts.verify_checksums:
                raise DecompressionError(message)
            self.msgs.issue(message)

    # -- executables --------------------------------------------------------
    def unpack_exec(self) -> Tuple[bytearray, ElfHeader]:
        _, _, header, phdrs = self.header_block()
        self.choose_file_size(phdrs)
        out = bytearray(self.file_size or 0)
        pos = self.info.first_block.offset  # type: ignore[union-attr]
        for p in phdrs:
            if p.p_type != PT_LOAD or p.p_filesz == 0:
                continue
            data, pos = self.stream.extent(pos, p.p_filesz)
            _place(out, p.p_offset, data, self.opts.max_output)
        self.gaps(out, phdrs, pos, self._loader_hints(pos))
        return out, header

    # -- shared libraries ---------------------------------------------------
    def unpack_shlib(self) -> Tuple[bytearray, ElfHeader]:
        buf = self.buf
        packed = self.packed
        xct_off = self.info.l_info_offset  # type: ignore[assignment]
        sz_elf_hdrs = packed.e_ehsize + packed.e_phnum * PHDR_SIZE[packed.is64]
        self._reject_android(packed)
        # Peek the first block(s): the original ELF headers (new style) or [0, xct_off) (old style).
        pos = self.info.first_block.offset  # type: ignore[union-attr]
        block1 = b""
        while len(block1) < sz_elf_hdrs:
            b, data = self.stream.block(pos)
            block1 += data
            pos = b.next_offset
        if block1[:4] != b"\x7fELF":
            raise UnsupportedError(
                "this shared library uses an older UPX layout (the first block is not the ELF header); "
                "it is not supported"
            )
        header = parse_elf_header(block1)
        _check_header(packed, header)
        phdrs = parse_program_headers(block1, header)
        self.choose_file_size(phdrs)
        out = bytearray(self.file_size or 0)
        _place(out, 0, block1, self.opts.max_output)
        total_out = len(block1)
        first = True
        for p in phdrs:
            if p.p_type != PT_LOAD or p.p_flags & PF_W:
                continue
            offset, wanted = p.p_offset, p.p_filesz
            if first:
                first = False
                wanted -= len(block1)
                if len(block1) > sz_elf_hdrs:  # old style
                    offset += len(block1)
                else:  # new style: [sz_elf_hdrs, xct_off) is stored uncompressed
                    length = xct_off - sz_elf_hdrs
                    if length < 0 or xct_off > len(buf):
                        raise ParseError("the uncompressed prefix of the shared library is inconsistent")
                    _place(out, sz_elf_hdrs, buf[sz_elf_hdrs:xct_off], self.opts.max_output)
                    total_out += length
                    wanted = 0 if wanted < length else wanted - length
                    if total_out == p.p_filesz:
                        continue
                    offset = total_out
            if wanted < 0:
                raise ParseError("PT_LOAD is smaller than the compressed header block")
            data, pos = self.stream.extent(pos, wanted)
            _place(out, offset, data, self.opts.max_output)
        loader_offset = _up4(pos)
        # Writable PT_LOADs are stored uncompressed at the packed file's offsets.
        for index, p in enumerate(phdrs):
            if p.p_type != PT_LOAD or not p.p_flags & PF_W or not p.p_filesz:
                continue
            if index >= len(self.packed_phdrs):
                raise ParseError("writable PT_LOAD has no counterpart in the packed file")
            source = self.packed_phdrs[index].p_offset
            check_range(len(buf), source, p.p_filesz)
            _place(out, p.p_offset, buf[source : source + p.p_filesz], self.opts.max_output)
        old_dtinit, asl = self._d_info(loader_offset)
        if asl:
            raise UnsupportedError("Android shared-library layout (--android-shlib) is not supported")
        self.gaps(out, phdrs, loader_offset, [loader_offset + self.lsize] if self.lsize else [])
        self._restore_init(out, header, phdrs, old_dtinit)
        return out, header

    def _reject_android(self, packed: ElfHeader) -> None:
        if not (packed.e_shoff and packed.e_shnum):
            return
        if packed.e_shoff + packed.e_shnum * packed.e_shentsize + 36 >= len(self.buf):
            return
        pos = packed.e_entry - 20
        if 0 <= pos <= len(self.buf) - 4 and u32_at(self.buf, pos, self.be) & 1:
            raise UnsupportedError("Android shared-library layout (--android-shlib) is not supported")

    def _d_info(self, offset: int) -> Tuple[int, bool]:
        words = []
        for k in range(6):
            pos = offset + 4 * k
            words.append(u32_at(self.buf, pos, self.be) if pos + 4 <= len(self.buf) else 0)
        shift = 1 if words[0] == 0 else 0
        return words[2 + shift], bool(words[0 + shift] & 1)

    def _restore_init(self, out: bytearray, header: ElfHeader, phdrs: List[ProgramHeader], old_dtinit: int) -> None:
        index, entries = _dynamic(self.buf, self.packed, self.packed_phdrs)
        if index is None or index >= len(phdrs):
            self.msgs.issue("PT_DYNAMIC not found; the original DT_INIT was not restored")
            return
        tags = {tag for tag, _ in entries}
        upx_dt_init = DT_INIT if DT_INIT in tags else DT_PREINIT_ARRAY if DT_PREINIT_ARRAY in tags else (
            DT_INIT_ARRAY if DT_INIT_ARRAY in tags else 0
        )
        entry = 16 if header.is64 else 8
        size = 8 if header.is64 else 4
        order = "big" if header.big_endian else "little"
        dyn_off = phdrs[index].p_offset
        new_entries = list(entries)
        for k, (tag, val) in enumerate(entries):
            if tag != upx_dt_init:
                continue
            if tag == DT_INIT:
                new_entries[k] = (DT_INIT, old_dtinit) if old_dtinit else (DT_NULL, 0)
                self.msgs.note(
                    f"restored DT_INIT = 0x{old_dtinit:x}" if old_dtinit else "removed the DT_INIT entry added by UPX"
                )
            else:
                self._restore_init_array(out, header, phdrs, entries, new_entries)
            break
        for k, (tag, val) in enumerate(new_entries):
            pos = dyn_off + k * entry
            if pos + entry > len(out):
                break
            out[pos : pos + size] = tag.to_bytes(size, order)
            out[pos + size : pos + 2 * size] = (val & ((1 << (8 * size)) - 1)).to_bytes(size, order)

    def _restore_init_array(
        self,
        out: bytearray,
        header: ElfHeader,
        phdrs: List[ProgramHeader],
        entries: List[Tuple[int, int]],
        new_entries: List[Tuple[int, int]],
    ) -> None:
        """Undo the DT_INIT_ARRAY[0] hook (relocation saved in dynsym[0], hint in DT_NULL.d_val)."""
        null_index = next((k for k, (tag, _) in enumerate(entries) if tag == DT_NULL), None)
        if null_index is None:
            self.msgs.issue("DT_INIT_ARRAY hook not undone: the dynamic section has no DT_NULL")
            return
        rel_off = entries[null_index][1]
        new_entries[null_index] = (DT_NULL, 0)
        symtab = dict(entries).get(DT_SYMTAB)
        is64, be = header.is64, header.big_endian
        order = "big" if be else "little"
        rel_size = 24 if is64 else 8
        sym_size = 24 if is64 else 16
        sym_off = _offset_of_va(phdrs, symtab) if symtab is not None else None
        if not rel_off or sym_off is None or rel_off + rel_size > len(out) or sym_off + sym_size > len(out):
            self.msgs.issue("DT_INIT_ARRAY hook not undone: the saved relocation could not be located")
            return
        sym = bytes(out[sym_off : sym_off + sym_size])
        if is64:
            r_va = int.from_bytes(sym[0:4], order)
            r_info = int.from_bytes(sym[8:16], order)
            r_addend = int.from_bytes(sym[16:24], order)
            current = int.from_bytes(out[rel_off : rel_off + 8], order)
        else:
            r_va = int.from_bytes(sym[0:4], order)
            r_info = int.from_bytes(sym[4:8], order)
            r_addend = 0
            current = int.from_bytes(out[rel_off : rel_off + 4], order)
        if current != r_va:
            self.msgs.issue("DT_INIT_ARRAY hook not undone: the saved relocation does not match")
            return
        slot = _offset_of_va(phdrs, r_va)
        if is64:
            out[rel_off + 8 : rel_off + 16] = r_info.to_bytes(8, order)
            out[rel_off + 16 : rel_off + 24] = r_addend.to_bytes(8, order)
            r_type = r_info & 0xFFFFFFFF
            value = r_addend if r_type == _RELATIVE.get(header.e_machine) else 0
        else:
            out[rel_off + 4 : rel_off + 8] = r_info.to_bytes(4, order)
            r_type = r_info & 0xFF
            init_pos = self.packed.e_entry - 12
            init_rva = u32_at(self.buf, init_pos, be) if 0 <= init_pos <= len(self.buf) - 4 else 0
            value = init_rva if r_type == _RELATIVE.get(header.e_machine) else 0
        out[sym_off : sym_off + sym_size] = bytes(sym_size)
        if slot is not None and slot + (8 if is64 else 4) <= len(out):
            out[slot : slot + (8 if is64 else 4)] = value.to_bytes(8 if is64 else 4, order)
        self.msgs.note("restored the DT_INIT_ARRAY[0] relocation hooked by UPX")

    # -- whole-file streams -------------------------------------------------
    def unpack_stream(self) -> Tuple[bytearray, Optional[ElfHeader]]:
        pos = self.info.first_block.offset  # type: ignore[union-attr]
        out = bytearray()
        while True:
            b = self.stream.header(pos)
            if b is None or not (b.sz_unc == 0 or self.stream.plausible(b)):
                self.msgs.note("the end marker after the last block was not found")
                break
            if b.sz_unc == 0:
                if self.buf[pos + 4 : pos + 8] != b"UPX!":
                    self.msgs.note("the end marker after the last block does not carry the UPX! magic")
                break
            b, data = self.stream.block(pos)
            out += data
            pos = b.next_offset
        if not out:
            raise DecompressionError("the block chain contains no data")
        expected = self.info.p_info.filesize  # type: ignore[union-attr]
        if expected != len(out):
            self.msgs.issue(f"the original file had {expected} bytes but the blocks hold {len(out)}")
        if out[:4] != b"\x7fELF":
            self.msgs.note("the original file is not an ELF file (for example a shell script)")
            return out, None
        header = parse_elf_header(out)
        _check_header(self.packed, header)
        return out, header

    # -- driver -----------------------------------------------------------
    def run(self) -> UnpackResult:
        info = self.info
        fmt = info.format
        layout = "stream"
        if fmt in STREAM_FORMATS:
            out, header = self.unpack_stream()
        elif _is_shlib(self.buf, self.packed, self.packed_phdrs):
            layout = "shared library"
            out, header = self.unpack_shlib()
        else:
            layout = "executable"
            out, header = self.unpack_exec()
        if self.file_size is not None and len(out) < self.file_size:
            out += bytes(self.file_size - len(out))
        self.checksums()
        for fid, count in sorted(self.stream.unsupported_filters.items()):
            self.msgs.issue(f"filter {filter_name(fid)} is not supported; branch targets in {count} block(s) were left filtered")
        methods = self.stream.methods
        method = max(methods, key=lambda m: (methods[m], -m)) if methods else 0
        filters = self.stream.filters
        result = UnpackResult(
            data=bytes(out),
            container="elf",
            info=info,
            oep=header.e_entry if header is not None else 0,
            image_base=0,
            method=method,
            filter_id=max(filters, key=lambda f: (filters[f], -f)) if filters else 0,
            imports=[],
            sections=[],
            decompressed_size=self.stream.produced,
            reference_layout=True,
        )
        result.restored.append(f"{layout} layout")
        return self.msgs.apply(result)


def unpack_elf(
    buf: bytes,
    info: UPXInfo,
    opts: Optional[UnpackOptions] = None,
    monitor: Optional[Monitor] = None,
) -> UnpackResult:
    """Unpack a UPX-packed ELF file described by *info* (see the module docstring)."""
    return _ElfUnpacker(buf, info, opts or UnpackOptions(), monitor or Monitor()).run()


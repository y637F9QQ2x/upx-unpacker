"""Programmatic ELF fixtures: an original-file builder and a UPX-style packer.

The packer writes the layout of real UPX 3.9x-5.x output for executables
(``PackLinuxElf::pack2/pack3``), worked out independently of the unpacker
under test and checked against real UPX output in ``tests/corpus``:

* packed ELF header + two program headers (a ``C_BASE`` PT_LOAD and a
  ``C_TEXT`` PT_LOAD that covers the compressed data and the loader);
* ``l_info``, ``p_info``;
* the PT_LOAD extents in program-header order: first the ELF headers as one
  block, then the rest of every PT_LOAD split into ``blocksize`` blocks (only
  the largest executable PT_LOAD is filtered);
* padding to 4, the two loader header words, the loader (``l_lsize`` bytes);
* the gap extents (from the end of a PT_LOAD to the next PT_LOAD above it or
  to the end of the file), in program-header order;
* the end marker (``sz_unc == 0``, ``sz_cpr == "UPX!"`` little endian),
  padding, the trailing PackHeader and the offset of ``p_info``.

With ``loader_between=False`` the older contiguous layout is produced
(gaps right after the PT_LOAD extents, loader at the end).
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from _pe_builder import compress_method, packheader
from upx_unpacker.core.errors import FilterError
from upx_unpacker.core.filters import cto_filter_apply

PF_X, PF_W, PF_R = 1, 2, 4
PAGE = 0x1000


def align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass
class BuiltELF:
    data: bytes
    entry: int
    segments: List[Tuple[int, int, int, int]]  # offset, vaddr, filesz, flags


def build_elf(
    segments: Sequence[Tuple[bytes, int]],
    entry_offset: int = 0,
    *,
    is64: bool = True,
    big_endian: bool = False,
    machine: Optional[int] = None,
    base: Optional[int] = None,
    trailing: bytes = b"",
    section_headers: bool = False,
    gap: int = 0,
    e_type: int = 2,
    extra_phdrs: Sequence[Tuple[int, int, int, int, int]] = (),
) -> BuiltELF:
    """Build an ELF file; each segment is ``(data, flags)``.

    The first segment starts at file offset 0 and also covers the headers.
    *extra_phdrs* adds non-PT_LOAD program headers ``(type, flags, offset, vaddr, size)``.
    """
    e = ">" if big_endian else "<"
    if machine is None:
        machine = 62 if is64 else 3
    if base is None:
        base = 0x400000 if is64 else 0x8048000
    ehsize = 64 if is64 else 52
    phentsize = 56 if is64 else 32
    phnum = len(segments) + len(extra_phdrs)
    head = ehsize + phentsize * phnum
    layout = []
    offset = 0
    for index, (data, flags) in enumerate(segments):
        if index == 0:
            filesz = head + len(data)
            vaddr = base
            layout.append((0, vaddr, filesz, flags, data))
            offset = filesz
        else:
            offset = align(offset + gap, PAGE) + (index * 0x10) % PAGE
            vaddr = base + 0x100000 * index + offset % PAGE
            layout.append((offset, vaddr, len(data), flags, data))
            offset += len(data)
    body = bytearray(offset)
    for seg_off, vaddr, filesz, flags, data in layout:
        start = seg_off + (head if seg_off == 0 else 0)
        body[start : start + len(data)] = data
    shoff = shnum = shstrndx = 0
    tail = bytearray(trailing)
    if section_headers:
        shstr = b"\x00.text\x00.shstrtab\x00"
        str_off = len(body) + len(tail)
        tail += shstr
        tail += bytes(align(len(body) + len(tail), 8) - (len(body) + len(tail)))
        shoff = len(body) + len(tail)
        shentsize = 64 if is64 else 40
        shnum, shstrndx = 3, 2
        entries = [bytes(shentsize)]
        text_off, text_vaddr, text_size = head, base + head, len(segments[0][0])
        for name_off, sh_type, flags, addr, off, size in ((1, 1, 6, text_vaddr, text_off, text_size), (7, 3, 0, 0, str_off, len(shstr))):
            if is64:
                entries.append(struct.pack(e + "IIQQQQIIQQ", name_off, sh_type, flags, addr, off, size, 0, 0, 1, 0))
            else:
                entries.append(struct.pack(e + "IIIIIIIIII", name_off, sh_type, flags, addr, off, size, 0, 0, 1, 0))
        tail += b"".join(entries)
    entry = base + head + entry_offset
    ident = b"\x7fELF" + bytes((2 if is64 else 1, 2 if big_endian else 1, 1, 0)) + bytes(8)
    if is64:
        ehdr = ident + struct.pack(e + "HHIQQQIHHHHHH", e_type, machine, 1, entry, ehsize, shoff, 0, ehsize, phentsize, phnum, 64 if section_headers else 0, shnum, shstrndx)
    else:
        ehdr = ident + struct.pack(e + "HHIIIIIHHHHHH", e_type, machine, 1, entry, ehsize, shoff, 0, ehsize, phentsize, phnum, 40 if section_headers else 0, shnum, shstrndx)
    phdrs = b""
    for seg_off, vaddr, filesz, flags, data in layout:
        phdrs += _phdr(e, is64, 1, flags, seg_off, vaddr, filesz, filesz + 0x80, PAGE)
    for p_type, flags, off, vaddr, size in extra_phdrs:
        phdrs += _phdr(e, is64, p_type, flags, off, vaddr, size, size, 8)
    body[0:head] = ehdr + phdrs
    data = bytes(body) + bytes(tail)
    return BuiltELF(data, entry, [(l[0], l[1], l[2], l[3]) for l in layout])


def _phdr(e: str, is64: bool, p_type: int, flags: int, off: int, vaddr: int, filesz: int, memsz: int, align_: int) -> bytes:
    if is64:
        return struct.pack(e + "IIQQQQQQ", p_type, flags, off, vaddr, vaddr, filesz, memsz, align_)
    return struct.pack(e + "IIIIIIII", p_type, off, vaddr, vaddr, filesz, memsz, flags, align_)


def _parse(original: bytes):
    """``(is64, endian, machine, headers_end, loads sorted by offset)`` - kept for older tests."""
    is64, e, machine, head, phdrs = _parse_phdrs(original)
    loads = sorted((off, filesz, flags) for p_type, flags, off, filesz in phdrs if p_type == 1 and filesz)
    return is64, e, machine, head, loads


def _parse_phdrs(original: bytes):
    is64 = original[4] == 2
    e = ">" if original[5] == 2 else "<"
    if is64:
        (_, machine, _, _, phoff, _, _, _, phentsize, phnum) = struct.unpack_from(e + "HHIQQQIHHH", original, 16)
    else:
        (_, machine, _, _, phoff, _, _, _, phentsize, phnum) = struct.unpack_from(e + "HHIIIIIHHH", original, 16)
    phdrs = []
    for index in range(phnum):
        base = phoff + phentsize * index
        if is64:
            p_type, flags, off, _, _, filesz = struct.unpack_from(e + "IIQQQQ", original, base)
        else:
            p_type, off, _, _, filesz, _, flags = struct.unpack_from(e + "IIIIIII", original, base)
        phdrs.append((p_type, flags, off, filesz))
    return is64, e, machine, phoff + phentsize * phnum, phdrs


def gap_extents(phdrs, file_size: int) -> List[Tuple[int, int]]:
    """``(offset, size)`` of every gap, in phdr order (independent re-statement of the UPX rule)."""
    loads = [(off, filesz) for p_type, _, off, filesz in phdrs if p_type == 1 and filesz]
    out = []
    for off, filesz in loads:
        hi = off + filesz
        above = [o for o, _ in loads if o >= hi]
        lo = min(above + [file_size])
        if lo > hi:
            out.append((hi, lo - hi))
    return out


@dataclass
class PackedELF:
    data: bytes
    original: bytes
    l_info_offset: int
    p_info_offset: int
    blocks: int
    gap_offset: int = 0


def pack_elf(
    original: bytes,
    method: int = 8,
    *,
    blocksize: int = 0x800,
    filter_id: int = 0,
    fmt: Optional[int] = None,
    version: int = 13,
    wipe_magic: bool = False,
    strip_trailer: bool = False,
    store_all: bool = False,
    no_eof: bool = False,
    zero_b_method: bool = False,
    loader_between: bool = True,
    lsize: int = 0x180,
    p_filesize: Optional[int] = None,
    p_blocksize: Optional[int] = None,
) -> PackedELF:
    is64, e, machine, head, phdrs = _parse_phdrs(original)
    be = e == ">"
    if fmt is None:
        fmt = (137 if be else 22) if is64 or be else 12
    loads = [(index, off, filesz, flags) for index, (p_type, flags, off, filesz) in enumerate(phdrs) if p_type == 1 and filesz]
    executable = [item for item in loads if item[3] & PF_X]
    filtered_index = max(executable, key=lambda item: item[2])[0] if executable else -1

    def blocks_for(lo: int, hi: int, filterable: bool, whole: bool = False):
        pieces = [(lo, hi)] if whole else [(p, min(p + blocksize, hi)) for p in range(lo, hi, blocksize)]
        out = []
        for a, b in pieces:
            chunk = original[a:b]
            ftid = cto8 = 0
            payload = chunk
            if filterable and filter_id:
                try:
                    res = cto_filter_apply(chunk, filter_id, 0)
                    payload, ftid, cto8 = res.data, filter_id, res.cto8
                except FilterError:
                    pass
            comp = compress_method(payload, method)
            if store_all or len(comp) >= len(chunk):
                comp, ftid, cto8 = chunk, 0, 0
                b_method = 0
            else:
                b_method = 0 if zero_b_method else method
            out.append((len(chunk), comp, b_method, ftid, cto8, chunk))
        return out

    chain1 = []
    first = True
    for index, off, filesz, flags in loads:
        if first:
            chain1 += blocks_for(0, head, False, whole=True)
            chain1 += blocks_for(head, off + filesz, index == filtered_index)
            first = False
        else:
            chain1 += blocks_for(off, off + filesz, index == filtered_index)
    chain2 = []
    for off, size in gap_extents(phdrs, len(original)):
        chain2 += blocks_for(off, off + size, False)

    def serialise(blocks) -> bytes:
        out = bytearray()
        for sz_unc, comp, b_method, ftid, cto8, _ in blocks:
            out += struct.pack(e + "II", sz_unc, len(comp)) + bytes((b_method, ftid, cto8, 0)) + comp
        return bytes(out)

    u_adler = c_adler = 1
    for _, comp, _, _, _, chunk in chain1 + chain2:
        c_adler = zlib.adler32(comp, c_adler)
        u_adler = zlib.adler32(chunk, u_adler)

    ehsize = 64 if is64 else 52
    phentsize = 56 if is64 else 32
    nph = 2 if loader_between else 1
    hdrs = ehsize + phentsize * nph
    l_off = hdrs
    p_off = l_off + 12
    magic = b"\x00\x00\x00\x00" if wipe_magic else b"UPX!"
    loader = bytes((k * 37 + 11) & 0xFF for k in range(lsize))
    l_info = struct.pack(e + "I", zlib.adler32(loader) & 0xFFFFFFFF) + magic + struct.pack(e + "H", lsize) + bytes((version, fmt))
    p_info = struct.pack(e + "III", 0, len(original) if p_filesize is None else p_filesize,
                         blocksize if p_blocksize is None else p_blocksize)
    body = bytearray(bytes(hdrs) + l_info + p_info)
    body += serialise(chain1)
    body += bytes(align(len(body), 4) - len(body))
    eof = b"" if no_eof else struct.pack(e + "I", 0) + b"UPX!" + bytes(4)
    if loader_between:
        if len(body) & 4:
            body += bytes(4)
        body += struct.pack(e + "II", p_off + 12, len(body))
        sz_pack2 = len(body)
        loader_start = len(body)
        body += loader
        gap_offset = len(body)
        body += serialise(chain2) + eof
    else:
        gap_offset = len(body)
        body += serialise(chain2) + eof
        body += bytes(align(len(body), 4) - len(body))
        loader_start = len(body)
        body += loader
        sz_pack2 = loader_start
    body += bytes(align(len(body), 4) - len(body))
    trailer = b""
    if not strip_trailer:
        ph = packheader(version, fmt, method, 8, u_adler & 0xFFFFFFFF, c_adler & 0xFFFFFFFF,
                        sum(len(b[5]) for b in chain1 + chain2), sum(len(b[1]) for b in chain1 + chain2),
                        len(original), 0, 0, magic=magic, big=fmt >= 128)
        trailer = ph + struct.pack(e + "I", p_off)
    total = len(body) + len(trailer)
    base = 0x800000 if is64 else 0xC000000
    ident = b"\x7fELF" + bytes((2 if is64 else 1, 2 if be else 1, 1, 0)) + bytes(8)
    if loader_between:
        text_va = base + 0x100000
        entry = text_va + loader_start + 24
        phdr_bytes = _phdr(e, is64, 1, PF_R | PF_W, 0, base, 0x1000, 0x80000, PAGE)
        phdr_bytes += _phdr(e, is64, 1, PF_R | PF_X, 0, text_va, sz_pack2 + lsize, sz_pack2 + lsize, PAGE)
    else:
        entry = base + loader_start + 8
        phdr_bytes = _phdr(e, is64, 1, PF_R | PF_X, 0, base, total, total, PAGE)
    if is64:
        ehdr = ident + struct.pack(e + "HHIQQQIHHHHHH", 2, machine, 1, entry, ehsize, 0, 0, ehsize, phentsize, nph, 0, 0, 0)
    else:
        ehdr = ident + struct.pack(e + "HHIIIIIHHHHHH", 2, machine, 1, entry, ehsize, 0, 0, ehsize, phentsize, nph, 0, 0, 0)
    body[0:hdrs] = ehdr + phdr_bytes
    data = bytes(body) + trailer + bytes(16)
    return PackedELF(data, original, l_off, p_off, len(chain1) + len(chain2), gap_offset)


# ---------------------------------------------------------------------------
# Shared libraries and whole-file streams
# ---------------------------------------------------------------------------

DT_NULL, DT_INIT, DT_SYMTAB, DT_RELA, DT_RELASZ, DT_REL, DT_RELSZ = 0, 12, 6, 7, 8, 17, 18
DT_INIT_ARRAY, DT_INIT_ARRAYSZ, DT_FLAGS_1, DF_1_PIE = 25, 27, 0x6FFFFFFB, 0x08000000
XCT_OFF = 0x1000
DYN_VA = 0x4000  # the writable segment is mapped at 0x4000 but stored at a different file offset


@dataclass
class BuiltShlib:
    data: bytes
    is64: bool
    big_endian: bool
    init_array: bool
    init_va: int


def build_shlib(*, is64: bool = True, big_endian: bool = False, init_array: bool = False,
                code_size: int = 0x1800, pie: bool = False) -> BuiltShlib:
    """A small ET_DYN with r--, r-x and rw- PT_LOADs, a PT_DYNAMIC and DT_INIT (or DT_INIT_ARRAY)."""
    e = ">" if big_endian else "<"
    word = 8 if is64 else 4
    machine = 62 if is64 else 3
    ehsize, phentsize = (64, 56) if is64 else (52, 32)
    init_va = 0x1020
    code_end = XCT_OFF + code_size
    w_off = align(code_end + 0x400, PAGE)
    out = bytearray(w_off + 0x300)
    out[XCT_OFF:code_end] = bytes((k * 7 + 3) & 0xFF for k in range(code_size))
    out[code_end : code_end + 32] = b"GAP-DATA-BETWEEN-THE-SEGMENTS..."
    out[w_off + 0x200 : w_off + 0x240] = b"TRAILING-SECTION-DATA" + bytes(43)
    # rtld data in the first segment: dynsym[0] (zero) + dynsym[1], and one relocation.
    sym_off, rel_off = 0x200, 0x300
    sym_size = 24 if is64 else 16
    out[sym_off + sym_size : sym_off + sym_size + 4] = struct.pack(e + "I", 1)
    if is64:
        out[rel_off : rel_off + 24] = struct.pack(e + "QQq", DYN_VA, 8, init_va)  # R_X86_64_RELATIVE
    else:
        out[rel_off : rel_off + 8] = struct.pack(e + "II", DYN_VA, 8)  # R_386_RELATIVE
    # writable segment: init_array[0] at +0, .dynamic at +0x40
    out[w_off : w_off + word] = init_va.to_bytes(word, "big" if big_endian else "little")
    dyn = [(DT_SYMTAB, sym_off)]
    if init_array:
        dyn += [(DT_INIT_ARRAY, DYN_VA), (DT_INIT_ARRAYSZ, word)]
        dyn += [(DT_RELA, rel_off), (DT_RELASZ, 24)] if is64 else [(DT_REL, rel_off), (DT_RELSZ, 8)]
    else:
        dyn += [(DT_INIT, init_va)]
    if pie:
        dyn += [(DT_FLAGS_1, DF_1_PIE)]
    dyn += [(DT_NULL, 0), (DT_NULL, 0)]
    fmt = e + ("QQ" if is64 else "II")
    for k, (tag, val) in enumerate(dyn):
        struct.pack_into(fmt, out, w_off + 0x40 + k * 2 * word, tag, val)
    dyn_size = len(dyn) * 2 * word
    phdrs = [
        (1, PF_R, 0, 0, XCT_OFF, XCT_OFF),
        (1, PF_R | PF_X, XCT_OFF, XCT_OFF, code_size, code_size),
        (1, PF_R | PF_W, w_off, DYN_VA, 0x200, 0x200),
        (2, PF_R | PF_W, w_off + 0x40, DYN_VA + 0x40, dyn_size, dyn_size),
    ]
    ident = b"\x7fELF" + bytes((2 if is64 else 1, 2 if big_endian else 1, 1, 0)) + bytes(8)
    if is64:
        ehdr = ident + struct.pack(e + "HHIQQQIHHHHHH", 3, machine, 1, 0x1000, ehsize, 0, 0, ehsize, phentsize, len(phdrs), 0, 0, 0)
    else:
        ehdr = ident + struct.pack(e + "HHIIIIIHHHHHH", 3, machine, 1, 0x1000, ehsize, 0, 0, ehsize, phentsize, len(phdrs), 0, 0, 0)
    table = b"".join(_phdr(e, is64, t, f, o, v, fs, ms, 8) for t, f, o, v, fs, ms in phdrs)
    out[0 : len(ehdr) + len(table)] = ehdr + table
    return BuiltShlib(bytes(out), is64, big_endian, init_array, init_va)


@dataclass
class PackedShlib:
    data: bytes
    original: bytes
    p_info_offset: int
    loader_offset: int


def pack_shlib(lib: BuiltShlib, method: int = 8, *, blocksize: int = 0x800, old_style: bool = False,
               android: bool = False, asl_bit: bool = False, lsize: int = 0x100,
               mismatched_rela: bool = False, no_null: bool = False) -> PackedShlib:
    """Pack *lib* like ``PackLinuxElf{32,64}::pack2_shlib``/``pack3`` (new or old style)."""
    original = lib.data
    is64, be = lib.is64, lib.big_endian
    e = ">" if be else "<"
    word = 8 if is64 else 4
    order = "big" if be else "little"
    _, _, _, head, phdrs = _parse_phdrs(original)
    fmt = (140 if is64 else 132) if be else (22 if is64 else 12)

    def blocks(lo, hi, whole=False):
        pieces = [(lo, hi)] if whole else [(p, min(p + blocksize, hi)) for p in range(lo, hi, blocksize)]
        out = []
        for a, b in pieces:
            chunk = original[a:b]
            comp = compress_method(chunk, method)
            if len(comp) >= len(chunk):
                out.append((len(chunk), chunk, 0, chunk))
            else:
                out.append((len(chunk), comp, method, chunk))
        return out

    chain1 = blocks(0, XCT_OFF if old_style else head, whole=True)
    code = [p for p in phdrs if p[0] == 1 and p[1] & PF_X][0]
    chain1 += blocks(code[2], code[2] + code[3])
    gaps = []
    for off, size in gap_extents(phdrs, len(original)):
        gaps += blocks(off, off + size)

    def serialise(items) -> bytes:
        return b"".join(struct.pack(e + "II", n, len(c)) + bytes((m, 0, 0, 0)) + c for n, c, m, _ in items)

    cpr_entry = 0x1F00
    packed = bytearray(original[:XCT_OFF])
    w_load = [p for p in phdrs if p[0] == 1 and p[1] & PF_W][0]
    wdata = bytearray(original[w_load[2] : w_load[2] + w_load[3]])
    dyn_rel = 0x40
    entries = [int.from_bytes(wdata[dyn_rel + k * word : dyn_rel + (k + 1) * word], order) for k in range(32)]
    tags = entries[0::2]
    if lib.init_array:
        wdata[0:word] = cpr_entry.to_bytes(word, order)
        null_k = tags.index(DT_NULL)
        if no_null:
            for k in range(null_k, len(tags)):
                wdata[dyn_rel + 2 * k * word : dyn_rel + (2 * k + 1) * word] = (0x99).to_bytes(word, order)
        else:
            pos = dyn_rel + (2 * null_k + 1) * word
            wdata[pos : pos + word] = (0x300).to_bytes(word, order)
        shift = 8 if mismatched_rela else 0
        if is64:
            packed[0x300:0x318] = struct.pack(e + "QQq", DYN_VA + shift, 8, cpr_entry)
            packed[0x200:0x218] = struct.pack(e + "IIQQ", DYN_VA, 0, 8, lib.init_va)
        else:
            packed[0x300:0x308] = struct.pack(e + "II", DYN_VA + shift, 8)
            packed[0x200:0x210] = struct.pack(e + "IIII", DYN_VA, 8, 0, 0)
    else:
        k = tags.index(DT_INIT)
        pos = dyn_rel + (2 * k + 1) * word
        wdata[pos : pos + word] = cpr_entry.to_bytes(word, order)
    l_off = XCT_OFF
    p_off = l_off + 12
    u_adler = c_adler = 1
    for _, comp, _, chunk in chain1 + gaps:
        c_adler = zlib.adler32(comp, c_adler)
        u_adler = zlib.adler32(chunk, u_adler)
    body = bytearray(serialise(chain1))
    pos = p_off + 12 + len(body)
    pad = align(pos, 4) - pos
    body += bytes(pad)
    pos += pad
    loader_offset = pos
    loader = bytearray()
    if (pos & 4) == 0:  # pack3: t = (4 & len) ^ 4 for shared libraries
        loader += bytes(4)
    words = [p_off + 12 + (1 if asl_bit else 0), pos, lib.init_va, XCT_OFF, l_off]
    loader += b"".join(struct.pack(e + "I", w) for w in words)
    sz_pack2 = loader_offset + len(loader)
    loader += bytes((k * 13) & 0xFF for k in range(lsize - len(loader)))
    body += loader + serialise(gaps) + struct.pack(e + "I", 0) + b"UPX!" + bytes(4)
    l_info = struct.pack(e + "I", 0) + b"UPX!" + struct.pack(e + "H", lsize) + bytes((13, fmt))
    p_info = struct.pack(e + "III", 0, len(original), blocksize)
    packed += l_info + p_info + body
    packed += bytes(align(len(packed), 16) - len(packed))
    w_off_packed = len(packed)
    packed += wdata
    packed += bytes(align(len(packed), 4) - len(packed))
    trailer = packheader(13, fmt, method, 8, u_adler, c_adler, 0x10000, 0x8000, len(original), 0, 0, big=fmt >= 128)
    packed += trailer + struct.pack(e + "I", p_off)
    ehsize, phentsize = (64, 56) if is64 else (52, 32)
    packed[24 : 24 + word] = sz_pack2.to_bytes(word, order)  # e_entry: the debugging aid UPX writes
    for index, (p_type, flags, _, _) in enumerate(phdrs):
        base = ehsize + phentsize * index
        if p_type == 1 and flags & PF_W:
            new = w_off_packed
        elif p_type == 2:
            new = w_off_packed + dyn_rel
        else:
            continue
        struct.pack_into(e + ("Q" if is64 else "I"), packed, base + (8 if is64 else 4), new)
    if android:  # section headers present and the low bit of the 5th word before e_entry set
        struct.pack_into(e + ("Q" if is64 else "I"), packed, 40 if is64 else 32, 0x40)
        struct.pack_into(e + "HH", packed, 58 if is64 else 46, 64 if is64 else 40, 1)
        struct.pack_into(e + "I", packed, sz_pack2 - 20, 1)
    return PackedShlib(bytes(packed), original, p_off, loader_offset)


def pack_stream(original: bytes, method: int = 8, *, fmt: int = 10, blocksize: int = 0x800,
                is64: bool = False, big_endian: bool = False, eof: bool = True) -> bytes:
    """Whole-file stream formats (linux/i386, linux/sh386, bsd/i386): blocks of the whole file."""
    e = ">" if big_endian else "<"
    head = 64 + 56 if is64 else 52 + 32
    p_off = head + 12
    chain = bytearray()
    u_adler = c_adler = 1
    for a in range(0, len(original), blocksize):
        chunk = original[a : a + blocksize]
        comp = compress_method(chunk, method)
        b_method = method
        if len(comp) >= len(chunk):
            comp, b_method = chunk, 0
        chain += struct.pack(e + "II", len(chunk), len(comp)) + bytes((b_method, 0, 0, 0)) + comp
        c_adler = zlib.adler32(comp, c_adler)
        u_adler = zlib.adler32(chunk, u_adler)
    if eof:
        chain += struct.pack(e + "I", 0) + b"UPX!" + bytes(4)
    body = bytearray(bytes(head))
    body += struct.pack(e + "I", 0) + b"UPX!" + struct.pack(e + "H", 0x80) + bytes((13, fmt))
    body += struct.pack(e + "III", 0, len(original), blocksize) + chain
    body += bytes(align(len(body), 4) - len(body))
    body += packheader(13, fmt, method, 8, u_adler, c_adler, len(original), len(chain), len(original), 0, 0,
                       big=fmt >= 128) + struct.pack(e + "I", p_off)
    ident = b"\x7fELF" + bytes((2 if is64 else 1, 2 if big_endian else 1, 1, 0)) + bytes(8)
    machine = 62 if is64 else 3
    total = len(body)
    if is64:
        ehdr = ident + struct.pack(e + "HHIQQQIHHHHHH", 2, machine, 1, 0x400000 + head, 64, 0, 0, 64, 56, 1, 0, 0, 0)
        phdr = _phdr(e, True, 1, PF_R | PF_X, 0, 0x400000, total, total, PAGE)
    else:
        ehdr = ident + struct.pack(e + "HHIIIIIHHHHHH", 2, machine, 1, 0x8048000 + head, 52, 0, 0, 52, 32, 1, 0, 0, 0)
        phdr = _phdr(e, False, 1, PF_R | PF_X, 0, 0x8048000, total, total, PAGE)
    body[0:head] = ehdr + phdr
    return bytes(body)

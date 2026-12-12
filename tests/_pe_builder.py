"""Programmatic PE fixtures: an original-image builder and a UPX-style packer.

The packer produces the container layout documented in
``upx_unpacker/core/unpack.py`` / ``detect.py``.  It parses its input with
``struct`` on its own so it does not share code with the parser under test.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import _nrv_ref as nrvref
from upx_unpacker.core.codecs import NRV_METHODS, lzma_compress_upx
from upx_unpacker.core.filters import cto_filter_apply
from upx_unpacker.core.imports import ImportEntry, build_upx_imports, ordinal_of

FA = 0x200
SA = 0x1000
CODE = 0x60000020
DATA = 0xC0000040
RDATA = 0x40000040


def align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass
class BuiltPE:
    data: bytes
    entry: int
    image_base: int
    sections: List[Tuple[str, int, bytes, int, int]]  # name, rva, raw data, vsize, characteristics
    imports: List[Tuple[str, List[str], int]] = field(default_factory=list)  # dll, names, iat rva
    is64: bool = False


def _import_blob(imports: Sequence[Tuple[str, Sequence[Union[str, int]]]], base: int, is64: bool):
    """Return (blob, descriptors_size, [(dll, names, iat_rva)])."""
    thunk = 8 if is64 else 4
    flag = 1 << 63 if is64 else 1 << 31
    n = len(imports)
    cursor = 20 * (n + 1)
    ilt, iat = [], []
    for _, names in imports:
        ilt.append(cursor)
        cursor += thunk * (len(names) + 1)
    for _, names in imports:
        iat.append(cursor)
        cursor += thunk * (len(names) + 1)
    hints = []
    for _, names in imports:
        offs = []
        for name in names:
            if isinstance(name, int):
                offs.append(None)
            else:
                offs.append(cursor)
                cursor += align(2 + len(name) + 1, 2)
        hints.append(offs)
    dlls = []
    for dll, _ in imports:
        dlls.append(cursor)
        cursor += len(dll) + 1
    blob = bytearray(align(cursor, 16))
    info = []
    for index, (dll, names) in enumerate(imports):
        values = []
        rendered = []
        for name, off in zip(names, hints[index]):
            if isinstance(name, int):
                values.append(flag | name)
                rendered.append(f"#{name}")
            else:
                blob[off + 2 : off + 2 + len(name)] = name.encode()
                values.append(base + off)
                rendered.append(name)
        values.append(0)
        table = b"".join(v.to_bytes(thunk, "little") for v in values)
        blob[ilt[index] : ilt[index] + len(table)] = table
        blob[iat[index] : iat[index] + len(table)] = table
        blob[dlls[index] : dlls[index] + len(dll)] = dll.encode()
        struct.pack_into("<IIIII", blob, 20 * index, base + ilt[index], 0, 0, base + dlls[index], base + iat[index])
        info.append((dll, rendered, base + iat[index]))
    return bytes(blob), 20 * (n + 1), info


def build_pe(
    sections: Sequence[Tuple[str, bytes, int]],
    entry_offset: int = 0,
    imports: Sequence[Tuple[str, Sequence[Union[str, int]]]] = (),
    *,
    is64: bool = False,
    image_base: Optional[int] = None,
    vsizes: Optional[Sequence[int]] = None,
    extra_dirs: Optional[Dict[int, Tuple[int, int]]] = None,
    overlay: bytes = b"",
) -> BuiltPE:
    """Build a valid PE.  The entry point is *entry_offset* bytes into the first section."""
    if image_base is None:
        image_base = 0x140000000 if is64 else 0x400000
    layout = []
    rva = SA
    for index, (name, data, chars) in enumerate(sections):
        vsize = vsizes[index] if vsizes else max(len(data), 1)
        layout.append([name, rva, data, vsize, chars])
        rva = align(rva + max(vsize, len(data), 1), SA)
    import_dir = (0, 0)
    iat_dir = (0, 0)
    import_info = []
    if imports:
        blob, desc_size, import_info = _import_blob(imports, rva, is64)
        layout.append([".idata", rva, blob, len(blob), DATA])
        import_dir = (rva, desc_size)
        first_iat = min(i[2] for i in import_info)
        iat_dir = (first_iat, sum((len(i[1]) + 1) * (8 if is64 else 4) for i in import_info))
        rva = align(rva + len(blob), SA)
    size_of_image = rva
    opt_size = 240 if is64 else 224
    lfanew = 0x80
    headers = lfanew + 4 + 20 + opt_size + 40 * len(layout)
    size_of_headers = align(headers, FA)
    out = bytearray(size_of_headers)
    out[0:2] = b"MZ"
    struct.pack_into("<I", out, 0x3C, lfanew)
    out[0x40:0x40 + 13] = b"builder stub\x00"
    out[lfanew : lfanew + 4] = b"PE\x00\x00"
    machine = 0x8664 if is64 else 0x14C
    struct.pack_into("<HHIIIHH", out, lfanew + 4, machine, len(layout), 0x5F000000, 0, 0, opt_size, 0x0102 if not is64 else 0x0022)
    opt = lfanew + 24
    code = [l for l in layout if l[4] & 0x20]
    base_of_code = code[0][1] if code else SA
    size_of_code = sum(align(len(l[2]), FA) for l in code)
    struct.pack_into("<HBB", out, opt, 0x20B if is64 else 0x10B, 14, 0)
    struct.pack_into("<IIIII", out, opt + 4, size_of_code, 0, 0, layout[0][1] + entry_offset, base_of_code)
    if is64:
        struct.pack_into("<Q", out, opt + 24, image_base)
    else:
        struct.pack_into("<II", out, opt + 24, layout[-1][1], image_base)
    struct.pack_into("<IIHHHHHHI", out, opt + 32, SA, FA, 6, 0, 0, 0, 6, 0, 0)
    struct.pack_into("<IIIHH", out, opt + 56, size_of_image, size_of_headers, 0, 3, 0x8140)
    if is64:
        struct.pack_into("<QQQQII", out, opt + 72, 0x100000, 0x1000, 0x100000, 0x1000, 0, 16)
        dirs = opt + 112
    else:
        struct.pack_into("<IIIIII", out, opt + 72, 0x100000, 0x1000, 0x100000, 0x1000, 0, 16)
        dirs = opt + 96
    all_dirs = dict(extra_dirs or {})
    all_dirs[1] = import_dir
    all_dirs[12] = iat_dir
    for index, (d_rva, d_size) in all_dirs.items():
        struct.pack_into("<II", out, dirs + 8 * index, d_rva, d_size)
    table = opt + opt_size
    raw = size_of_headers
    body = bytearray()
    for index, (name, s_rva, data, vsize, chars) in enumerate(layout):
        raw_size = align(len(data), FA)
        struct.pack_into(
            "<8sIIIIIIHHI", out, table + 40 * index, name.encode()[:8], vsize, s_rva, raw_size,
            raw if raw_size else 0, 0, 0, 0, 0, chars,
        )
        body += data.ljust(raw_size, b"\x00")
        raw += raw_size
    out += body + overlay
    built_sections = [(l[0], l[1], l[2], l[3], l[4]) for l in layout]
    return BuiltPE(bytes(out), layout[0][1] + entry_offset, image_base, built_sections, import_info, is64)


# ---------------------------------------------------------------------------
# UPX-style packer
# ---------------------------------------------------------------------------


def _parse(original: bytes):
    lfanew = struct.unpack_from("<I", original, 0x3C)[0]
    machine, nsec = struct.unpack_from("<HH", original, lfanew + 4)
    opt_size = struct.unpack_from("<H", original, lfanew + 20)[0]
    opt = lfanew + 24
    magic = struct.unpack_from("<H", original, opt)[0]
    is64 = magic == 0x20B
    size_of_code, entry, boc = struct.unpack_from("<I", original, opt + 4)[0], *struct.unpack_from("<II", original, opt + 16)
    size_of_image = struct.unpack_from("<I", original, opt + 56)[0]
    image_base = struct.unpack_from("<Q", original, opt + 24)[0] if is64 else struct.unpack_from("<I", original, opt + 28)[0]
    dirs = opt + (112 if is64 else 96)
    imp_rva, imp_size = struct.unpack_from("<II", original, dirs + 8)
    reloc = struct.unpack_from("<II", original, dirs + 40)
    sections = []
    for index in range(nsec):
        base = opt + opt_size + 40 * index
        name, vsize, va, rsize, rptr = struct.unpack_from("<8sIIII", original, base)
        chars = struct.unpack_from("<I", original, base + 36)[0]
        sections.append((name.rstrip(b"\x00").decode(), vsize, va, rsize, rptr, chars, base))
    return {
        "lfanew": lfanew, "machine": machine, "is64": is64, "size_of_code": size_of_code, "entry": entry,
        "boc": boc, "size_of_image": size_of_image, "imp": (imp_rva, imp_size), "sections": sections,
        "opt": opt, "opt_size": opt_size, "image_base": image_base, "reloc": reloc,
    }


def _rva_off(info, rva: int) -> int:
    for name, vsize, va, rsize, rptr, chars, base in info["sections"]:
        if va <= rva < va + rsize:
            return rptr + rva - va
    raise KeyError(hex(rva))


def _cstr(data: bytes, off: int) -> str:
    return data[off : data.index(b"\x00", off)].decode()


def original_imports(original: bytes) -> List[ImportEntry]:
    info = _parse(original)
    imp_rva, _ = info["imp"]
    if not imp_rva:
        return []
    thunk = 8 if info["is64"] else 4
    flag = 1 << 63 if info["is64"] else 1 << 31
    out = []
    pos = _rva_off(info, imp_rva)
    while True:
        oft, _, _, name_rva, ft = struct.unpack_from("<IIIII", original, pos)
        if not name_rva:
            break
        names = []
        tpos = _rva_off(info, oft or ft)
        while True:
            value = int.from_bytes(original[tpos : tpos + thunk], "little")
            if not value:
                break
            if value & flag:
                names.append(f"#{value & 0xFFFF}")
            else:
                names.append(_cstr(original, _rva_off(info, value) + 2))
            tpos += thunk
        out.append(ImportEntry(_cstr(original, _rva_off(info, name_rva)), names, ft))
        pos += 20
    return out


def reloc_table(fixups: Sequence[int], is64: bool) -> bytes:
    """IMAGE_BASE_RELOCATION blocks for the fixup RVAs (one block per page, sorted, padded to 4 bytes)."""
    kind = 10 if is64 else 3
    pages: Dict[int, List[int]] = {}
    for rva in sorted(set(fixups)):
        pages.setdefault(rva & ~0xFFF, []).append((kind << 12) | (rva & 0xFFF))
    out = bytearray()
    for page, entries in sorted(pages.items()):
        if len(entries) % 2:
            entries.append(0)
        out += struct.pack("<II", page, 8 + 2 * len(entries)) + struct.pack(f"<{len(entries)}H", *entries)
    return bytes(out)


def encode_reloc_stream(positions: Sequence[int]) -> bytes:
    """The delta-coded fixup list of the payload (see ``pe_unpack.decode_relocs`` for the codes)."""
    out = bytearray()
    previous = -4
    for pos in positions:
        delta = pos - previous
        previous = pos
        assert delta >= 4, "fixups must not overlap"
        if delta < 0xF0:
            out.append(delta)
        elif delta < 0x100000:
            out += bytes((0xF0 | delta >> 16,)) + (delta & 0xFFFF).to_bytes(2, "little")
        else:
            out += b"\xf0\x00\x00" + delta.to_bytes(4, "little")
    return bytes(out) + b"\x00"


def compress_method(data: bytes, method: int) -> bytes:
    if method in NRV_METHODS:
        variant, bits = NRV_METHODS[method]
        return nrvref.compress(data, variant, bits)
    if method == 14:
        return lzma_compress_upx(data)
    if method == 15:
        co = zlib.compressobj(9, zlib.DEFLATED, -15)
        return co.compress(data) + co.flush()
    raise ValueError(method)


def packheader(version, fmt, method, level, u_adler, c_adler, u_len, c_len, u_file, filt, cto, n_mru=0, *, magic=b"UPX!", big=False) -> bytes:
    if big:  # big-endian formats store the lengths before the checksums
        fields = struct.pack(">IIIII", u_len, c_len, u_adler, c_adler, u_file)
    else:
        fields = struct.pack("<IIIII", u_adler, c_adler, u_len, c_len, u_file)
    block = bytearray(magic + bytes((version, fmt, method, level)) + fields + bytes((filt, cto, n_mru, 0)))
    block[31] = sum(block[4:31]) % 251
    return bytes(block)


@dataclass
class PackedPE:
    data: bytes
    original: bytes
    payload: bytes
    packheader_offset: int
    cto8: int
    method: int
    filter_id: int


def pack_pe(
    original: bytes,
    method: int = 8,
    filter_id: int = 0,
    *,
    version: int = 13,
    wipe_magic: bool = False,
    strip_packheader: bool = False,
    bad_sizes: bool = False,
    overlay: bytes = b"",
    adler_of_filtered: bool = False,
    payload_hook=None,
    relocs: Sequence[int] = (),
    exact: bool = False,
) -> PackedPE:
    """Pack *original*; *relocs* lists the RVAs of the original's HIGHLOW (DIR64) fixups.

    With *relocs*, the pointers are stored byte-swapped minus ``ImageBase +
    rvamin``, the fixup positions go into the payload as a delta stream and
    the original ``.reloc`` table is zeroed in the image, so the unpacker has
    to rebuild it.  *exact* writes the ``--exact`` layout (header version 14):
    the import tables stay in the image as they are, the bytes between the
    section table and the first section are stored as gap data and the DOS
    header of the original is kept, so the unpacked file is the original.
    """
    if exact:
        version = 14
    info = _parse(original)
    sections = info["sections"]
    rvamin = sections[0][2]
    span = info["size_of_image"] - rvamin
    image = bytearray(span)
    for name, vsize, va, rsize, rptr, chars, base in sections:
        chunk = original[rptr : rptr + rsize]
        image[va - rvamin : va - rvamin + len(chunk)] = chunk
    positions = sorted(rva - rvamin for rva in set(relocs))
    if positions:
        width = 8 if info["is64"] else 4
        bias = info["image_base"] + rvamin
        for pos in positions:
            value = int.from_bytes(image[pos : pos + width], "little")
            image[pos : pos + width] = ((value - bias) & ((1 << (8 * width)) - 1)).to_bytes(width, "big")
        reloc_rva, reloc_size = info["reloc"]
        image[reloc_rva - rvamin : reloc_rva - rvamin + reloc_size] = bytes(reloc_size)
    unfiltered = bytes(image)
    cto8 = 0
    if filter_id:
        start = info["boc"] - rvamin
        region = bytes(image[start : start + info["size_of_code"]])
        res = cto_filter_apply(region, filter_id, start)
        image[start : start + len(region)] = res.data
        cto8 = res.cto8

    imports = original_imports(original)
    # Packed import section: descriptors + one thunk per DLL + DLL names.
    is64 = info["is64"]
    thunk = 8 if is64 else 4
    n = len(imports)
    upx0_va = rvamin
    upx1_va = align(upx0_va + span, SA)

    obuf = bytearray(image)
    idata_off = len(obuf)
    dll_refs: Dict[str, int] = {}
    names_start = 20 * (n + 1) + 4 * thunk * n
    cursor = names_start
    for entry in imports:
        if entry.dll not in dll_refs:
            dll_refs[entry.dll] = cursor
            cursor += len(entry.dll) + 1
    stored = [ImportEntry(e.dll, list(e.names), e.iat_rva - rvamin) for e in imports]
    if imports and not exact:
        obuf += build_upx_imports(stored, dll_refs=dll_refs)
    crelocs = len(obuf)
    if positions:
        obuf += encode_reloc_stream(positions)
    skip = len(obuf)
    hdr_size = 264 if is64 else 248
    obuf += original[info["lfanew"] : info["lfanew"] + hdr_size]
    obuf += original[info["opt"] + info["opt_size"] : info["opt"] + info["opt_size"] + 40 * len(sections)]
    if info["imp"][0] and not exact:
        obuf += struct.pack("<II", idata_off, 0)
    if positions:
        obuf += struct.pack("<IB", crelocs, 0)
    if exact:
        table_end = info["opt"] + info["opt_size"] + 40 * len(sections)
        first_raw = min(rptr for _, _, _, rsize, rptr, _, _ in sections if rsize)
        gaps = original[table_end:first_raw]
        obuf += gaps + struct.pack("<II", 0, len(gaps))  # flags: imports and relocations not touched
    obuf += struct.pack("<I", skip)
    if payload_hook is not None:
        payload_hook(obuf, {"skip": skip, "hdr_size": hdr_size, "rvamin": rvamin, "nsec": len(sections)})
    payload = bytes(obuf)
    compressed = compress_method(payload, method)
    stub = b"\x60\xbe\x00\x00\x00\x00\x8d\xbe" + b"\xcc" * 56
    upx1_data = compressed + stub
    upx2_va = align(upx1_va + len(upx1_data), SA)

    # UPX2: packed import directory with one import per DLL.
    upx2 = bytearray(align(cursor + 64, 16))
    hint_cursor = cursor
    for index, entry in enumerate(imports):
        ilt = 20 * (n + 1) + 2 * thunk * index
        iat = 20 * (n + 1) + 2 * thunk * n + 2 * thunk * index
        first = entry.names[0] if entry.names else "#1"
        ordinal = ordinal_of(first)
        if ordinal is not None:
            value = (1 << (63 if is64 else 31)) | ordinal
        else:
            hint_cursor = align(hint_cursor, 2)
            upx2[hint_cursor + 2 : hint_cursor + 2 + len(first)] = first.encode()
            value = upx2_va + hint_cursor
            hint_cursor += 2 + len(first) + 1
        if hint_cursor + 16 > len(upx2):
            upx2 += bytes(hint_cursor + 16 - len(upx2))
        upx2[ilt : ilt + thunk] = value.to_bytes(thunk, "little")
        upx2[iat : iat + thunk] = value.to_bytes(thunk, "little")
        struct.pack_into("<IIIII", upx2, 20 * index, upx2_va + ilt, 0, 0, upx2_va + dll_refs[entry.dll], upx2_va + iat)
    for dll, ref in dll_refs.items():
        upx2[ref : ref + len(dll)] = dll.encode()
    upx2 = bytes(upx2)

    lfanew = 0x80
    opt_size = 240 if is64 else 224
    header_size = 0x400
    out = bytearray(header_size)
    out[0:2] = b"MZ"
    if exact:
        out[0:lfanew] = original[: info["lfanew"]].ljust(lfanew, b"\x00")[:lfanew]
    struct.pack_into("<I", out, 0x3C, lfanew)
    out[lfanew : lfanew + 4] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", out, lfanew + 4, info["machine"], 3, 0x5F000000, 0, 0, opt_size, 0x0102 if not is64 else 0x0022)
    opt = lfanew + 24
    size_of_image = align(upx2_va + len(upx2), SA)
    entry_rva = upx1_va + len(compressed)
    struct.pack_into("<HBB", out, opt, 0x20B if is64 else 0x10B, 14, 0)
    struct.pack_into("<IIIII", out, opt + 4, len(upx1_data), 0, span, entry_rva, upx1_va)
    if is64:
        struct.pack_into("<Q", out, opt + 24, 0x140000000)
    else:
        struct.pack_into("<II", out, opt + 24, upx2_va, 0x400000)
    struct.pack_into("<IIHHHHHHI", out, opt + 32, SA, FA, 6, 0, 0, 0, 6, 0, 0)
    struct.pack_into("<IIIHH", out, opt + 56, size_of_image, header_size, 0, 3, 0x8140)
    dirs = opt + (112 if is64 else 96)
    struct.pack_into("<I", out, dirs - 4, 16)
    if imports:
        struct.pack_into("<II", out, dirs + 8, upx2_va, 20 * (n + 1))
    table = opt + opt_size
    raw1 = header_size
    raw1_size = align(len(upx1_data), FA)
    raw2 = raw1 + raw1_size
    raw2_size = align(len(upx2), FA)
    struct.pack_into("<8sIIIIIIHHI", out, table, b"UPX0", span, upx0_va, 0, raw1, 0, 0, 0, 0, 0xE0000080)
    struct.pack_into("<8sIIIIIIHHI", out, table + 40, b"UPX1", align(len(upx1_data), SA), upx1_va, raw1_size, raw1, 0, 0, 0, 0, 0xE0000040)
    struct.pack_into("<8sIIIIIIHHI", out, table + 80, b"UPX2", align(len(upx2), SA), upx2_va, raw2_size, raw2, 0, 0, 0, 0, 0xC0000040)
    fmt = 36 if is64 else 9
    u_adler = zlib.adler32(payload if adler_of_filtered or not filter_id else unfiltered + payload[len(unfiltered):])
    c_len = len(compressed)
    u_len = len(payload)
    if bad_sizes:
        c_len, u_len = c_len + 7, u_len - 3
    ph = packheader(version, fmt, method, 8, u_adler & 0xFFFFFFFF, zlib.adler32(compressed) & 0xFFFFFFFF, u_len, c_len, len(original), filter_id, cto8, magic=b"\x00\x00\x00\x00" if wipe_magic else b"UPX!")
    if strip_packheader:
        ph = bytes(32)
    ph_off = raw1 - 32
    out[ph_off - 5 : ph_off] = b"4.24\x00"
    out[ph_off:raw1] = ph
    out += upx1_data.ljust(raw1_size, b"\x00")
    out += upx2.ljust(raw2_size, b"\x00")
    out += overlay
    return PackedPE(bytes(out), original, payload, ph_off, cto8, method, filter_id)

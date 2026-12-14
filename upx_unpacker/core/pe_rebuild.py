"""Reconstruct a PE file from unpacked section contents.

:func:`rebuild_pe` lays the sections out at file offsets aligned to
``FileAlignment``, writes a fresh import directory (in a new section) for the
recovered imports, sets ``AddressOfEntryPoint`` to the original entry point,
recomputes ``SizeOfImage``/``SizeOfHeaders`` and finally stores the PE
checksum.

Imports: every DLL gets an import descriptor and an import lookup table in
the new section.  When an :class:`~.imports.ImportEntry` carries the RVA of
its original import address table and that range lies inside raw section
data, the thunks are written there (so code that calls through the original
IAT slots resolves to the right imports); otherwise a new IAT is placed in the
import section.

Data directories copied from the original header are kept when they point
inside the rebuilt image; the certificate, base-relocation and bound-import
directories are always cleared because their contents are not reconstructed.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .errors import CancelledError, LimitError, ParseError
from .imports import ImportEntry, ordinal_of
from .pe import (
    DIR_BASERELOC,
    DIR_BOUND_IMPORT,
    DIR_IAT,
    DIR_IMPORT,
    DIR_SECURITY,
    FILE_HEADER_SIZE,
    NUM_DIRS,
    OptionalHeader,
    PE_SIGNATURE,
    SECTION_HEADER_SIZE,
    align_up,
    parse_nt_headers,
    parse_pe,
    pe_checksum,
)
from .reader import BytesLike, as_bytes

__all__ = [
    "DEFAULT_CHARACTERISTICS",
    "IDATA_CHARACTERISTICS",
    "SectionSpec",
    "build_import_section",
    "rebuild_pe",
]

DEFAULT_CHARACTERISTICS = 0xE0000060  # code | initialized data | RWX
IDATA_CHARACTERISTICS = 0xC0000040  # initialized data | read | write
MAX_IMAGE_SIZE = 512 * 1024 * 1024
_OPT_SIZE: Mapping[bool, int] = MappingProxyType({False: 224, True: 240})
_DIRS_OFFSET: Mapping[bool, int] = MappingProxyType({False: 96, True: 112})
_ORDINAL_FLAG: Mapping[bool, int] = MappingProxyType({False: 1 << 31, True: 1 << 63})
_MAX_DOS_STUB = 0x800


@dataclass
class SectionSpec:
    name: str
    virtual_address: int
    data: bytes
    virtual_size: int = 0
    characteristics: int = DEFAULT_CHARACTERISTICS


SectionInput = Union[SectionSpec, bytes, bytearray, memoryview]


def _valid_alignment(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def _alignments(opt: OptionalHeader) -> Tuple[int, int]:
    sa, fa = opt.section_alignment, opt.file_alignment
    if not _valid_alignment(fa) or not 0x200 <= fa <= 0x10000:
        fa = 0x200
    if not _valid_alignment(sa) or sa < fa:
        sa = max(0x1000, fa)
    return sa, fa


def _normalize_sections(items: Sequence[SectionInput], first_rva: int, sa: int) -> List[SectionSpec]:
    specs: List[SectionSpec] = []
    next_rva = first_rva
    for index, item in enumerate(items):
        if isinstance(item, SectionSpec):
            spec = SectionSpec(
                name=item.name,
                virtual_address=item.virtual_address,
                data=as_bytes(item.data),
                virtual_size=item.virtual_size,
                characteristics=item.characteristics,
            )
        elif isinstance(item, (bytes, bytearray, memoryview)):
            data = as_bytes(item)
            spec = SectionSpec(name=f".sect{index}", virtual_address=next_rva, data=data, virtual_size=len(data))
        else:
            raise TypeError("sections must be SectionSpec or bytes-like objects")
        if spec.virtual_address <= 0 or spec.virtual_size < 0 or spec.virtual_address > 0xFFFFFFFF:
            raise ParseError(f"section {index} has an invalid virtual address")
        next_rva = align_up(spec.virtual_address + max(spec.virtual_size, len(spec.data), 1), sa)
        specs.append(spec)
    specs.sort(key=lambda s: s.virtual_address)
    for index, spec in enumerate(specs):
        if not spec.virtual_size:
            spec.virtual_size = len(spec.data) or sa
        if index + 1 < len(specs):
            room = specs[index + 1].virtual_address - spec.virtual_address
            if room < min(spec.virtual_size, len(spec.data)) or room <= 0:
                raise ParseError(f"section {spec.name!r} overlaps the following section")
            if len(spec.data) > room:
                spec.data = spec.data[:room]
            spec.virtual_size = min(max(spec.virtual_size, len(spec.data)), room)
        else:
            spec.virtual_size = max(spec.virtual_size, len(spec.data))
    return specs


def _find_backing(specs: Sequence[SectionSpec], rva: int, size: int) -> Optional[SectionSpec]:
    for spec in specs:
        if spec.virtual_address <= rva and rva + size <= spec.virtual_address + len(spec.data):
            return spec
    return None


def build_import_section(
    imports: Sequence[ImportEntry],
    section_rva: int,
    is64: bool,
    sections: Sequence[SectionSpec] = (),
) -> Tuple[bytes, Tuple[int, int], Tuple[int, int], List[Tuple[int, bytes]]]:
    """Build an import section placed at *section_rva*.

    Returns ``(data, import_directory, iat_directory, patches)`` where each
    patch is ``(rva, bytes)`` to be written over existing section data (the
    in-place IATs).
    """
    thunk = 8 if is64 else 4
    flag = _ORDINAL_FLAG[is64]
    count = len(imports)
    desc_size = 20 * (count + 1)

    # Decide where each IAT lives.
    in_place: List[bool] = []
    claimed: List[Tuple[int, int]] = []
    for entry in imports:
        size = thunk * (len(entry.names) + 1)
        ok = entry.iat_rva > 0 and _find_backing(sections, entry.iat_rva, size) is not None
        if ok and any(entry.iat_rva < end and start < entry.iat_rva + size for start, end in claimed):
            ok = False
        if ok:
            claimed.append((entry.iat_rva, entry.iat_rva + size))
        in_place.append(ok)

    cursor = desc_size
    ilt_offsets: List[int] = []
    for entry in imports:
        ilt_offsets.append(cursor)
        cursor += thunk * (len(entry.names) + 1)
    iat_offsets: List[Optional[int]] = []
    for entry, placed in zip(imports, in_place):
        if placed:
            iat_offsets.append(None)
        else:
            iat_offsets.append(cursor)
            cursor += thunk * (len(entry.names) + 1)
    hint_offsets: List[List[Optional[int]]] = []
    for entry in imports:
        offsets: List[Optional[int]] = []
        for name in entry.names:
            if ordinal_of(name) is not None:
                offsets.append(None)
            else:
                offsets.append(cursor)
                cursor += align_up(2 + len(name.encode("latin-1")) + 1, 2)
        hint_offsets.append(offsets)
    dll_offsets: List[int] = []
    for entry in imports:
        dll_offsets.append(cursor)
        cursor += len(entry.dll.encode("latin-1")) + 1
    total = align_up(cursor, 4)
    if total > MAX_IMAGE_SIZE:
        raise LimitError("import section is too large")

    out = bytearray(total)
    patches: List[Tuple[int, bytes]] = []
    iat_ranges: List[Tuple[int, int]] = []
    for index, entry in enumerate(imports):
        values: List[int] = []
        for name, hint_off in zip(entry.names, hint_offsets[index]):
            ordinal = ordinal_of(name)
            if ordinal is not None:
                values.append(flag | ordinal)
            else:
                assert hint_off is not None
                raw = name.encode("latin-1")
                out[hint_off + 2 : hint_off + 2 + len(raw)] = raw
                values.append(section_rva + hint_off)
        values.append(0)
        table = b"".join(value.to_bytes(thunk, "little") for value in values)
        ilt = ilt_offsets[index]
        out[ilt : ilt + len(table)] = table
        iat_off = iat_offsets[index]
        if iat_off is None:
            iat_rva = entry.iat_rva
            patches.append((iat_rva, table))
        else:
            out[iat_off : iat_off + len(table)] = table
            iat_rva = section_rva + iat_off
        iat_ranges.append((iat_rva, iat_rva + len(table)))
        dll_raw = entry.dll.encode("latin-1")
        out[dll_offsets[index] : dll_offsets[index] + len(dll_raw)] = dll_raw
        desc = 20 * index
        out[desc : desc + 4] = (section_rva + ilt).to_bytes(4, "little")
        out[desc + 12 : desc + 16] = (section_rva + dll_offsets[index]).to_bytes(4, "little")
        out[desc + 16 : desc + 20] = iat_rva.to_bytes(4, "little")

    iat_dir = (0, 0)
    if iat_ranges:
        lo = min(start for start, _ in iat_ranges)
        hi = max(end for _, end in iat_ranges)
        if all(start >= section_rva for start, _ in iat_ranges):
            iat_dir = (lo, hi - lo)
        else:
            owners = [_find_backing(sections, start, end - start) for start, end in iat_ranges]
            if all(owner is not None for owner in owners) and len({id(owner) for owner in owners}) == 1:
                iat_dir = (lo, hi - lo)
    return bytes(out), (section_rva, desc_size), iat_dir, patches


def _minimal_dos_header() -> bytes:
    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    dos[0x3C:0x40] = (0x40).to_bytes(4, "little")
    return bytes(dos)


def rebuild_pe(
    packed_data: BytesLike,
    unpacked_sections: Sequence[SectionInput],
    oep: int,
    imports: Sequence[ImportEntry],
    *,
    original_header: Optional[BytesLike] = None,
    overlay: BytesLike = b"",
    import_section_name: str = ".idata",
    should_cancel: Optional[Callable[[], bool]] = None,
) -> bytes:
    """Build a PE file.

    *packed_data* supplies the DOS stub and, unless *original_header* (a
    ``PE\\0\\0`` + file header + optional header blob) is given, the header
    fields.  *unpacked_sections* are :class:`SectionSpec` objects or plain
    bytes (laid out consecutively from the first section RVA of the packed
    file).  *oep* is the entry-point RVA.  *should_cancel* is polled while
    the in-place import address tables are written; returning True raises
    :class:`~.errors.CancelledError`.
    """
    packed_buf = as_bytes(packed_data)
    packed = parse_pe(packed_buf)
    if original_header is not None:
        blob = as_bytes(original_header)
        machine, _, timestamp, characteristics, _, opt = parse_nt_headers(blob)
        opt_source = blob[4 + FILE_HEADER_SIZE :]
    else:
        machine, timestamp, characteristics = packed.machine, packed.timestamp, packed.characteristics
        opt = packed.optional
        opt_source = packed_buf[opt.offset : opt.offset + packed.size_of_optional_header]
    is64 = opt.is64
    opt_size = _OPT_SIZE[is64]
    opt_buf = bytearray(opt_source[:opt_size].ljust(opt_size, b"\x00"))
    sa, fa = _alignments(opt)
    if not 0 <= oep <= 0xFFFFFFFF:
        raise ParseError("entry point RVA out of range")

    first_rva = packed.sections[0].virtual_address if packed.sections else sa
    specs = _normalize_sections(unpacked_sections, max(first_rva, sa), sa)

    patches: List[Tuple[int, bytes]] = []
    import_dir = (0, 0)
    iat_dir = (0, 0)
    end_rva = max((s.virtual_address + s.virtual_size for s in specs), default=sa)
    # SizeOfImage is at least this much, so this is the same limit as below; checking it
    # first keeps every RVA written from here on (import section included) below 4 GiB.
    if align_up(end_rva, sa) > MAX_IMAGE_SIZE:
        raise LimitError(f"SizeOfImage 0x{align_up(end_rva, sa):x} exceeds the limit")
    if imports:
        idata_rva = align_up(end_rva, sa)
        idata, import_dir, iat_dir, patches = build_import_section(imports, idata_rva, is64, specs)
        name = import_section_name.encode("latin-1")[:8].decode("latin-1")
        specs.append(SectionSpec(name, idata_rva, idata, len(idata), IDATA_CHARACTERISTICS))
    # Every section that holds in-place IATs is copied once, patched, and converted back once
    # (one copy per patch would cost the section size per DLL, up to 4096 times).
    patched: Dict[int, Tuple[SectionSpec, bytearray]] = {}
    for index, (rva, blob_patch) in enumerate(patches):
        if should_cancel is not None and not index & 0xFF and should_cancel():
            raise CancelledError("unpacking cancelled")
        owner = _find_backing(specs, rva, len(blob_patch))
        if owner is None:  # pragma: no cover - guaranteed by build_import_section
            raise ParseError("import address table lies outside the section data")
        entry = patched.get(id(owner))
        if entry is None:
            entry = patched[id(owner)] = (owner, bytearray(owner.data))
        start = rva - owner.virtual_address
        entry[1][start : start + len(blob_patch)] = blob_patch
    for owner, data in patched.values():
        owner.data = bytes(data)

    size_of_image = align_up(max(s.virtual_address + s.virtual_size for s in specs) if specs else sa, sa)
    if size_of_image > MAX_IMAGE_SIZE:
        raise LimitError(f"SizeOfImage 0x{size_of_image:x} exceeds the limit")

    dos = packed_buf[: packed.e_lfanew] if 0x40 <= packed.e_lfanew <= _MAX_DOS_STUB else _minimal_dos_header()
    lowest_rva = min((s.virtual_address for s in specs), default=size_of_image)

    def header_size(dos_len: int) -> int:
        nt_off = align_up(dos_len, 8)
        return nt_off + 4 + FILE_HEADER_SIZE + opt_size + SECTION_HEADER_SIZE * len(specs)

    if align_up(header_size(len(dos)), fa) > lowest_rva:
        dos = _minimal_dos_header()
    raw_headers = header_size(len(dos))
    size_of_headers = align_up(raw_headers, fa)
    if size_of_headers > lowest_rva:
        raise ParseError("the section table does not fit in front of the first section")

    nt_off = align_up(len(dos), 8)
    dos_buf = bytearray(dos.ljust(nt_off, b"\x00"))
    dos_buf[0x3C:0x40] = nt_off.to_bytes(4, "little")

    # Optional header fields.
    opt_buf[16:20] = oep.to_bytes(4, "little")
    opt_buf[32:36] = sa.to_bytes(4, "little")
    opt_buf[36:40] = fa.to_bytes(4, "little")
    opt_buf[56:60] = size_of_image.to_bytes(4, "little")
    opt_buf[60:64] = size_of_headers.to_bytes(4, "little")
    opt_buf[64:68] = b"\x00\x00\x00\x00"
    dirs_off = _DIRS_OFFSET[is64]
    opt_buf[dirs_off - 4 : dirs_off] = NUM_DIRS.to_bytes(4, "little")
    for index in range(NUM_DIRS):
        rva, size = opt.directory(index)
        if index == DIR_IMPORT:
            rva, size = import_dir
        elif index == DIR_IAT:
            rva, size = iat_dir
        elif index in (DIR_SECURITY, DIR_BASERELOC, DIR_BOUND_IMPORT):
            rva, size = 0, 0
        elif rva == 0 or size == 0 or rva + size > size_of_image:
            rva, size = 0, 0
        base = dirs_off + 8 * index
        opt_buf[base : base + 4] = rva.to_bytes(4, "little")
        opt_buf[base + 4 : base + 8] = size.to_bytes(4, "little")

    file_header = bytearray(FILE_HEADER_SIZE)
    file_header[0:2] = machine.to_bytes(2, "little")
    file_header[2:4] = len(specs).to_bytes(2, "little")
    file_header[4:8] = timestamp.to_bytes(4, "little")
    file_header[16:18] = opt_size.to_bytes(2, "little")
    file_header[18:20] = characteristics.to_bytes(2, "little")

    table = bytearray()
    body = bytearray()
    raw_cursor = size_of_headers
    for spec in specs:
        raw_size = align_up(len(spec.data), fa)
        raw_ptr = raw_cursor if raw_size else 0
        header = bytearray(SECTION_HEADER_SIZE)
        header[0:8] = spec.name.encode("latin-1", "replace")[:8].ljust(8, b"\x00")
        header[8:12] = spec.virtual_size.to_bytes(4, "little")
        header[12:16] = spec.virtual_address.to_bytes(4, "little")
        header[16:20] = raw_size.to_bytes(4, "little")
        header[20:24] = raw_ptr.to_bytes(4, "little")
        header[36:40] = (spec.characteristics & 0xFFFFFFFF).to_bytes(4, "little")
        table += header
        if raw_size:
            body += spec.data.ljust(raw_size, b"\x00")
            raw_cursor += raw_size
        if raw_cursor > MAX_IMAGE_SIZE:
            raise LimitError("rebuilt file is too large")

    headers = bytes(dos_buf) + PE_SIGNATURE + bytes(file_header) + bytes(opt_buf) + bytes(table)
    out = bytearray(headers.ljust(size_of_headers, b"\x00"))
    out += body
    out += as_bytes(overlay)
    checksum_offset = nt_off + 4 + FILE_HEADER_SIZE + 64
    out[checksum_offset : checksum_offset + 4] = pe_checksum(out, checksum_offset).to_bytes(4, "little")
    return bytes(out)

"""Minimal, defensive PE/COFF header parser (PE32 and PE32+).

Only the structures needed to locate and rebuild UPX payloads are parsed:
DOS header, file header, optional header (including data directories) and
the section table.  Every field read is bounds checked.
"""

from __future__ import annotations

import array
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .errors import LimitError, ParseError, TruncatedError
from .reader import BytesLike, as_bytes, check_range, cstring_at, u16_at, u32_at, u64_at

__all__ = [
    "DIR_BASERELOC",
    "DIR_BOUND_IMPORT",
    "DIR_IAT",
    "DIR_IMPORT",
    "DIR_SECURITY",
    "MAX_SECTIONS",
    "OPT_MAGIC_PE32",
    "OPT_MAGIC_PE32_PLUS",
    "OptionalHeader",
    "PEImage",
    "Section",
    "align_up",
    "is_pe",
    "parse_nt_headers",
    "parse_optional_header",
    "parse_pe",
    "parse_section_table",
    "pe_checksum",
]

PE_SIGNATURE = b"PE\x00\x00"
OPT_MAGIC_PE32 = 0x10B
OPT_MAGIC_PE32_PLUS = 0x20B
SECTION_HEADER_SIZE = 40
FILE_HEADER_SIZE = 20
#: Fixed size of a stored "PE header" blob (signature + file header + optional header).
NT_HEADERS_SIZE_PE32 = 4 + FILE_HEADER_SIZE + 224
NT_HEADERS_SIZE_PE32_PLUS = 4 + FILE_HEADER_SIZE + 240

DIR_EXPORT = 0
DIR_IMPORT = 1
DIR_RESOURCE = 2
DIR_EXCEPTION = 3
DIR_SECURITY = 4
DIR_BASERELOC = 5
DIR_DEBUG = 6
DIR_TLS = 9
DIR_LOAD_CONFIG = 10
DIR_BOUND_IMPORT = 11
DIR_IAT = 12
DIR_DELAY_IMPORT = 13
DIR_CLR = 14
NUM_DIRS = 16

MAX_SECTIONS = 1024
MAX_LFANEW = 0x10000000
#: Bytes summed per step by :func:`pe_checksum` (rounded down to whole 16-bit words).
_CHECKSUM_CHUNK = 1 << 22


def align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class Section:
    name: str
    virtual_size: int
    virtual_address: int
    raw_size: int
    raw_pointer: int
    characteristics: int
    header_offset: int = 0
    raw_name: bytes = b""

    @property
    def virtual_end(self) -> int:
        return self.virtual_address + max(self.virtual_size, self.raw_size)

    def contains_rva(self, rva: int) -> bool:
        return self.virtual_address <= rva < self.virtual_end


@dataclass(frozen=True)
class OptionalHeader:
    magic: int
    is64: bool
    size_of_code: int
    address_of_entry_point: int
    base_of_code: int
    image_base: int
    section_alignment: int
    file_alignment: int
    size_of_image: int
    size_of_headers: int
    checksum: int
    subsystem: int
    dll_characteristics: int
    number_of_rva_and_sizes: int
    data_directories: Tuple[Tuple[int, int], ...]
    offset: int = 0
    size: int = 0

    @property
    def checksum_offset(self) -> int:
        return self.offset + 64

    def directory(self, index: int) -> Tuple[int, int]:
        if 0 <= index < len(self.data_directories):
            return self.data_directories[index]
        return (0, 0)


@dataclass(frozen=True)
class PEImage:
    e_lfanew: int
    machine: int
    number_of_sections: int
    timestamp: int
    characteristics: int
    size_of_optional_header: int
    optional: OptionalHeader
    sections: Tuple[Section, ...]
    section_table_offset: int
    raw: bytes = field(repr=False, default=b"")

    @property
    def is64(self) -> bool:
        return self.optional.is64

    @property
    def headers_end(self) -> int:
        return self.section_table_offset + SECTION_HEADER_SIZE * len(self.sections)

    def section_for_rva(self, rva: int) -> Optional[Section]:
        for section in self.sections:
            if section.contains_rva(rva):
                return section
        return None

    def rva_to_offset(self, rva: int) -> Optional[int]:
        """Map *rva* to a file offset, or ``None`` if it has no file backing."""
        if rva < 0:
            return None
        for section in self.sections:
            delta = rva - section.virtual_address
            if 0 <= delta < section.raw_size:
                offset = section.raw_pointer + delta
                return offset if offset < len(self.raw) else None
        if rva < min(self.optional.size_of_headers, len(self.raw)):
            return rva
        return None

    def read_rva(self, rva: int, size: int) -> bytes:
        """Read *size* bytes at *rva*; parts without file backing read as zero."""
        if size < 0 or size > 256 * 1024 * 1024 or rva < 0:
            raise LimitError("RVA read out of range")
        out = bytearray(size)
        end = rva + size
        raw_len = len(self.raw)
        header_end = min(self.optional.size_of_headers, raw_len)
        if rva < header_end:
            stop = min(end, header_end)
            out[0 : stop - rva] = self.raw[rva:stop]
        for section in self.sections:
            lo = max(rva, section.virtual_address)
            hi = min(end, section.virtual_address + section.raw_size)
            if lo >= hi:
                continue
            src = section.raw_pointer + (lo - section.virtual_address)
            avail = max(0, min(hi - lo, raw_len - src))
            out[lo - rva : lo - rva + avail] = self.raw[src : src + avail]
        return bytes(out)

    def read_cstring_rva(self, rva: int, max_len: int = 256) -> bytes:
        offset = self.rva_to_offset(rva)
        if offset is None:
            raise TruncatedError(f"RVA 0x{rva:x} has no file backing")
        return cstring_at(self.raw, offset, max_len)

    @property
    def overlay_offset(self) -> int:
        end = self.headers_end
        for section in self.sections:
            if section.raw_size:
                end = max(end, section.raw_pointer + section.raw_size)
        return min(end, len(self.raw))


def is_pe(data: BytesLike) -> bool:
    buf = as_bytes(data)
    if len(buf) < 0x40 or buf[:2] != b"MZ":
        return False
    lfanew = u32_at(buf, 0x3C)
    return lfanew <= MAX_LFANEW and buf[lfanew : lfanew + 4] == PE_SIGNATURE


def parse_optional_header(data: bytes, offset: int, size: int) -> OptionalHeader:
    """Parse an optional header of *size* bytes at *offset*."""
    check_range(len(data), offset, 2)
    magic = u16_at(data, offset)
    if magic == OPT_MAGIC_PE32:
        is64 = False
        fixed = 96
    elif magic == OPT_MAGIC_PE32_PLUS:
        is64 = True
        fixed = 112
    else:
        raise ParseError(f"unknown optional header magic 0x{magic:x}")
    if size < fixed:
        raise ParseError(f"optional header of {size} bytes is too small")
    check_range(len(data), offset, fixed)
    size_of_code = u32_at(data, offset + 4)
    entry = u32_at(data, offset + 16)
    base_of_code = u32_at(data, offset + 20)
    image_base = u64_at(data, offset + 24) if is64 else u32_at(data, offset + 28)
    section_alignment = u32_at(data, offset + 32)
    file_alignment = u32_at(data, offset + 36)
    size_of_image = u32_at(data, offset + 56)
    size_of_headers = u32_at(data, offset + 60)
    checksum = u32_at(data, offset + 64)
    subsystem = u16_at(data, offset + 68)
    dll_characteristics = u16_at(data, offset + 70)
    count = u32_at(data, offset + fixed - 4)
    available = (min(size, len(data) - offset) - fixed) // 8
    count_used = max(0, min(count, NUM_DIRS, available))
    dirs = tuple(
        (u32_at(data, offset + fixed + 8 * i), u32_at(data, offset + fixed + 8 * i + 4)) for i in range(count_used)
    )
    dirs = dirs + ((0, 0),) * (NUM_DIRS - len(dirs))
    return OptionalHeader(
        magic=magic,
        is64=is64,
        size_of_code=size_of_code,
        address_of_entry_point=entry,
        base_of_code=base_of_code,
        image_base=image_base,
        section_alignment=section_alignment,
        file_alignment=file_alignment,
        size_of_image=size_of_image,
        size_of_headers=size_of_headers,
        checksum=checksum,
        subsystem=subsystem,
        dll_characteristics=dll_characteristics,
        number_of_rva_and_sizes=count,
        data_directories=dirs,
        offset=offset,
        size=size,
    )


def parse_section_table(data: bytes, offset: int, count: int) -> Tuple[Section, ...]:
    if count < 0 or count > MAX_SECTIONS:
        raise LimitError(f"section count {count} exceeds the limit of {MAX_SECTIONS}")
    check_range(len(data), offset, SECTION_HEADER_SIZE * count)
    sections: List[Section] = []
    for index in range(count):
        base = offset + SECTION_HEADER_SIZE * index
        raw_name = data[base : base + 8]
        name = raw_name.split(b"\x00", 1)[0].decode("latin-1")
        sections.append(
            Section(
                name=name,
                virtual_size=u32_at(data, base + 8),
                virtual_address=u32_at(data, base + 12),
                raw_size=u32_at(data, base + 16),
                raw_pointer=u32_at(data, base + 20),
                characteristics=u32_at(data, base + 36),
                header_offset=base,
                raw_name=raw_name,
            )
        )
    return tuple(sections)


def parse_nt_headers(blob: BytesLike, offset: int = 0) -> Tuple[int, int, int, int, int, OptionalHeader]:
    """Parse ``PE\\0\\0`` + file header + optional header at *offset* of *blob*.

    Returns ``(machine, number_of_sections, timestamp, characteristics,
    size_of_optional_header, optional_header)``.  The section table is not
    required to follow, which makes this usable for header copies that UPX
    stores inside the compressed payload.
    """
    data = as_bytes(blob)
    check_range(len(data), offset, 4 + FILE_HEADER_SIZE)
    if data[offset : offset + 4] != PE_SIGNATURE:
        raise ParseError("missing PE signature")
    fh = offset + 4
    machine = u16_at(data, fh)
    nsections = u16_at(data, fh + 2)
    timestamp = u32_at(data, fh + 4)
    opt_size = u16_at(data, fh + 16)
    characteristics = u16_at(data, fh + 18)
    opt_offset = fh + FILE_HEADER_SIZE
    optional = parse_optional_header(data, opt_offset, opt_size)
    return machine, nsections, timestamp, characteristics, opt_size, optional


def parse_pe(data: BytesLike) -> PEImage:
    """Parse the headers and section table of a PE file."""
    buf = as_bytes(data)
    check_range(len(buf), 0, 0x40)
    if buf[:2] != b"MZ":
        raise ParseError("missing MZ signature")
    lfanew = u32_at(buf, 0x3C)
    if lfanew > MAX_LFANEW:
        raise ParseError("e_lfanew is implausibly large")
    machine, nsections, timestamp, characteristics, opt_size, optional = parse_nt_headers(buf, lfanew)
    table = lfanew + 4 + FILE_HEADER_SIZE + opt_size
    sections = parse_section_table(buf, table, nsections)
    return PEImage(
        e_lfanew=lfanew,
        machine=machine,
        number_of_sections=nsections,
        timestamp=timestamp,
        characteristics=characteristics,
        size_of_optional_header=opt_size,
        optional=optional,
        sections=sections,
        section_table_offset=table,
        raw=buf,
    )


def pe_checksum(data: BytesLike, checksum_offset: int) -> int:
    """Compute the PE image checksum (the value stored in ``OptionalHeader.CheckSum``).

    The file is summed as little-endian 16-bit words with end-around carry,
    treating the four checksum bytes as zero, and the file length is added.
    The words are summed in chunks, so no copy of the whole file is made.
    """
    buf = data if isinstance(data, (bytes, bytearray)) else as_bytes(data)
    length = len(buf)
    even = length - (length & 1)
    step = max(2, _CHECKSUM_CHUNK - (_CHECKSUM_CHUNK & 1))
    total = 0
    for lo in range(0, even, step):
        words = array.array("H")
        words.frombytes(buf[lo : min(even, lo + step)])
        if sys.byteorder == "big":
            words.byteswap()
        total += sum(words)
    if length & 1:
        total += buf[length - 1]  # the last byte is the low half of a zero-padded word
    if 0 <= checksum_offset <= length - 4:
        # Treat the checksum field as zero: take its bytes out of the exact (unfolded) sum.
        for pos in range(checksum_offset, checksum_offset + 4):
            total -= buf[pos] << (8 * (pos & 1))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return (total + length) & 0xFFFFFFFF

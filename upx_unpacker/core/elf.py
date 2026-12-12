"""Minimal, defensive ELF header and program-header parser (32/64-bit, LE/BE)."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import List, Mapping, Optional, Tuple

from .errors import LimitError, ParseError
from .reader import BytesLike, as_bytes, check_range, u16_at, u32_at, u64_at

__all__ = [
    "ELF_MAGIC",
    "ElfHeader",
    "MAX_PHNUM",
    "PT_LOAD",
    "ProgramHeader",
    "PAGE_MASK",
    "is_elf",
    "link_base",
    "pack_elf_header",
    "pack_program_header",
    "parse_elf_header",
    "parse_program_headers",
]

ELF_MAGIC = b"\x7fELF"
ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2
PT_NULL = 0
PT_LOAD = 1
PT_DYNAMIC = 2
PT_INTERP = 3
PT_NOTE = 4
PT_PHDR = 6

MAX_PHNUM = 1024
#: Clears the offset inside a 4 KiB page (ELF images are loaded and rebased in whole pages).
PAGE_MASK = ~0xFFF
EHDR_SIZE: Mapping[bool, int] = MappingProxyType({False: 52, True: 64})
PHDR_SIZE: Mapping[bool, int] = MappingProxyType({False: 32, True: 56})
SHDR_SIZE: Mapping[bool, int] = MappingProxyType({False: 40, True: 64})


@dataclass(frozen=True)
class ElfHeader:
    is64: bool
    big_endian: bool
    osabi: int
    e_type: int
    e_machine: int
    e_version: int
    e_entry: int
    e_phoff: int
    e_shoff: int
    e_flags: int
    e_ehsize: int
    e_phentsize: int
    e_phnum: int
    e_shentsize: int
    e_shnum: int
    e_shstrndx: int
    ident: bytes = b""

    @property
    def phdr_table_end(self) -> int:
        return self.e_phoff + self.e_phentsize * self.e_phnum

    @property
    def headers_end(self) -> int:
        return max(self.e_ehsize, self.phdr_table_end if self.e_phnum else 0)


@dataclass(frozen=True)
class ProgramHeader:
    p_type: int
    p_flags: int
    p_offset: int
    p_vaddr: int
    p_paddr: int
    p_filesz: int
    p_memsz: int
    p_align: int

    @property
    def file_end(self) -> int:
        return self.p_offset + self.p_filesz


def is_elf(data: BytesLike) -> bool:
    buf = as_bytes(data)
    return len(buf) >= 16 and buf[:4] == ELF_MAGIC


def parse_elf_header(data: BytesLike) -> ElfHeader:
    buf = as_bytes(data)
    check_range(len(buf), 0, 16)
    if buf[:4] != ELF_MAGIC:
        raise ParseError("missing ELF magic")
    ei_class = buf[4]
    ei_data = buf[5]
    if ei_class not in (ELFCLASS32, ELFCLASS64):
        raise ParseError(f"invalid ELF class {ei_class}")
    if ei_data not in (ELFDATA2LSB, ELFDATA2MSB):
        raise ParseError(f"invalid ELF data encoding {ei_data}")
    is64 = ei_class == ELFCLASS64
    be = ei_data == ELFDATA2MSB
    size = EHDR_SIZE[is64]
    check_range(len(buf), 0, size)
    if is64:
        entry = u64_at(buf, 24, be)
        phoff = u64_at(buf, 32, be)
        shoff = u64_at(buf, 40, be)
        rest = 48
    else:
        entry = u32_at(buf, 24, be)
        phoff = u32_at(buf, 28, be)
        shoff = u32_at(buf, 32, be)
        rest = 36
    header = ElfHeader(
        is64=is64,
        big_endian=be,
        osabi=buf[7],
        e_type=u16_at(buf, 16, be),
        e_machine=u16_at(buf, 18, be),
        e_version=u32_at(buf, 20, be),
        e_entry=entry,
        e_phoff=phoff,
        e_shoff=shoff,
        e_flags=u32_at(buf, rest, be),
        e_ehsize=u16_at(buf, rest + 4, be),
        e_phentsize=u16_at(buf, rest + 6, be),
        e_phnum=u16_at(buf, rest + 8, be),
        e_shentsize=u16_at(buf, rest + 10, be),
        e_shnum=u16_at(buf, rest + 12, be),
        e_shstrndx=u16_at(buf, rest + 14, be),
        ident=buf[:16],
    )
    if header.e_phnum and header.e_phentsize < PHDR_SIZE[is64]:
        raise ParseError(f"program header entry size {header.e_phentsize} is too small")
    if header.e_phnum > MAX_PHNUM:
        raise LimitError(f"{header.e_phnum} program headers exceed the limit of {MAX_PHNUM}")
    return header


def parse_program_headers(data: BytesLike, header: ElfHeader) -> List[ProgramHeader]:
    buf = as_bytes(data)
    be = header.big_endian
    out: List[ProgramHeader] = []
    if header.e_phnum == 0:
        return out
    check_range(len(buf), header.e_phoff, header.e_phentsize * header.e_phnum)
    for index in range(header.e_phnum):
        base = header.e_phoff + header.e_phentsize * index
        if header.is64:
            out.append(
                ProgramHeader(
                    p_type=u32_at(buf, base, be),
                    p_flags=u32_at(buf, base + 4, be),
                    p_offset=u64_at(buf, base + 8, be),
                    p_vaddr=u64_at(buf, base + 16, be),
                    p_paddr=u64_at(buf, base + 24, be),
                    p_filesz=u64_at(buf, base + 32, be),
                    p_memsz=u64_at(buf, base + 40, be),
                    p_align=u64_at(buf, base + 48, be),
                )
            )
        else:
            out.append(
                ProgramHeader(
                    p_type=u32_at(buf, base, be),
                    p_offset=u32_at(buf, base + 4, be),
                    p_vaddr=u32_at(buf, base + 8, be),
                    p_paddr=u32_at(buf, base + 12, be),
                    p_filesz=u32_at(buf, base + 16, be),
                    p_memsz=u32_at(buf, base + 20, be),
                    p_flags=u32_at(buf, base + 24, be),
                    p_align=u32_at(buf, base + 28, be),
                )
            )
    return out


def _put(value: int, size: int, be: bool) -> bytes:
    return (value & ((1 << (8 * size)) - 1)).to_bytes(size, "big" if be else "little")


def pack_elf_header(header: ElfHeader) -> bytes:
    """Serialise *header* (inverse of :func:`parse_elf_header`)."""
    be = header.big_endian
    word = 8 if header.is64 else 4
    if header.ident:
        ident = bytearray(header.ident[:16].ljust(16, b"\x00"))
    else:
        ident = bytearray(16)
        ident[6] = 1  # EV_CURRENT
    ident[0:4] = ELF_MAGIC
    ident[4] = ELFCLASS64 if header.is64 else ELFCLASS32
    ident[5] = ELFDATA2MSB if be else ELFDATA2LSB
    ident[7] = header.osabi & 0xFF
    parts = [
        bytes(ident),
        _put(header.e_type, 2, be),
        _put(header.e_machine, 2, be),
        _put(header.e_version, 4, be),
        _put(header.e_entry, word, be),
        _put(header.e_phoff, word, be),
        _put(header.e_shoff, word, be),
        _put(header.e_flags, 4, be),
        _put(header.e_ehsize, 2, be),
        _put(header.e_phentsize, 2, be),
        _put(header.e_phnum, 2, be),
        _put(header.e_shentsize, 2, be),
        _put(header.e_shnum, 2, be),
        _put(header.e_shstrndx, 2, be),
    ]
    return b"".join(parts)


def pack_program_header(ph: ProgramHeader, is64: bool, big_endian: bool) -> bytes:
    be = big_endian
    if is64:
        fields: Tuple[Tuple[int, int], ...] = (
            (ph.p_type, 4),
            (ph.p_flags, 4),
            (ph.p_offset, 8),
            (ph.p_vaddr, 8),
            (ph.p_paddr, 8),
            (ph.p_filesz, 8),
            (ph.p_memsz, 8),
            (ph.p_align, 8),
        )
    else:
        fields = (
            (ph.p_type, 4),
            (ph.p_offset, 4),
            (ph.p_vaddr, 4),
            (ph.p_paddr, 4),
            (ph.p_filesz, 4),
            (ph.p_memsz, 4),
            (ph.p_flags, 4),
            (ph.p_align, 4),
        )
    return b"".join(_put(value, size, be) for value, size in fields)


def link_base(data: BytesLike) -> Optional[int]:
    """Page-aligned lowest ``PT_LOAD`` address: where the image sits when it is not relocated.

    *data* needs to hold the ELF header and the program header table only.
    Returns ``None`` when they cannot be parsed or there is no ``PT_LOAD``.
    """
    try:
        header = parse_elf_header(data)
        loads = [ph.p_vaddr for ph in parse_program_headers(data, header) if ph.p_type == PT_LOAD]
    except ParseError:
        return None
    return min(loads) & PAGE_MASK if loads else None

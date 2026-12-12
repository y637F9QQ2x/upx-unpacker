"""Reconstruct an ELF file from the decompressed UPX block stream.

The stream starts with the original ELF header and program-header table.  Two
layouts are recognised:

* **flat** - the stream is the complete original file (its length equals the
  original file size recorded in ``p_info``); it is used as is.
* **extents** - after the headers come the file contents of the ``PT_LOAD``
  segments in file-offset order (parts already covered by earlier data, such
  as the headers at the start of the first segment, are not repeated),
  followed by any remaining data that belongs after the last segment.  Gaps
  between segments are zero filled.

Afterwards the entry point can be overridden and a section-header table that
does not fit in the rebuilt file is dropped, so the result always has
consistent program headers.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional

from .elf import (
    EHDR_SIZE,
    PT_LOAD,
    SHDR_SIZE,
    ElfHeader,
    ProgramHeader,
    pack_elf_header,
    parse_elf_header,
    parse_program_headers,
)
from .errors import LimitError, ParseError, TruncatedError
from .nrv import MAX_OUTPUT
from .reader import BytesLike, as_bytes

__all__ = ["MAX_ELF_SIZE", "place_extents", "rebuild_elf"]

#: Largest rebuilt file: the same cap as every decompressed buffer (256 MiB).
MAX_ELF_SIZE = MAX_OUTPUT


def place_extents(stream: bytes, header: ElfHeader, phdrs: List[ProgramHeader], max_size: int = MAX_ELF_SIZE) -> bytearray:
    """Lay out an *extents*-style stream (see the module docstring)."""
    head_end = header.headers_end
    if head_end > len(stream):
        raise TruncatedError("stream is shorter than the ELF headers it describes")
    out = bytearray(stream[:head_end])
    src = head_end
    cursor = head_end
    loads = sorted((p for p in phdrs if p.p_type == PT_LOAD and p.p_filesz > 0), key=lambda p: p.p_offset)
    for seg in loads:
        end = seg.p_offset + seg.p_filesz
        if end > max_size:
            raise LimitError(f"segment ends at 0x{end:x}, beyond the size limit")
        start = max(seg.p_offset, cursor)
        if end <= start:
            continue
        length = end - start
        if src + length > len(stream):
            raise TruncatedError(
                f"stream ends inside the segment at file offset 0x{seg.p_offset:x}"
            )
        if len(out) < start:
            out += bytes(start - len(out))
        out[start:end] = stream[src : src + length]
        src += length
        cursor = end
    rest = len(stream) - src
    if rest:
        if cursor + rest > max_size:
            raise LimitError("trailing data exceeds the size limit")
        out += stream[src:]
    return out


def rebuild_elf(
    packed_data: BytesLike,
    unpacked_data: BytesLike,
    oep: Optional[int] = None,
    *,
    file_size: Optional[int] = None,
    max_size: int = MAX_ELF_SIZE,
) -> bytes:
    """Rebuild the original ELF file.

    *packed_data* is the packed file (used to check that class, byte order
    and machine agree), *unpacked_data* the concatenated decompressed blocks
    and *oep* an optional entry point that replaces ``e_entry``.
    *file_size* is the original size from ``p_info`` when known.
    """
    packed_header = parse_elf_header(packed_data)
    stream = as_bytes(unpacked_data)
    header = parse_elf_header(stream)
    if header.is64 != packed_header.is64 or header.big_endian != packed_header.big_endian:
        raise ParseError("unpacked ELF header class or byte order differs from the packed file")
    if header.e_machine != packed_header.e_machine:
        raise ParseError("unpacked ELF header machine differs from the packed file")
    phdrs = parse_program_headers(stream, header)
    if file_size is not None and not 0 < file_size <= max_size:
        raise LimitError(f"original file size {file_size} is out of range")
    if len(stream) > max_size:
        raise LimitError("unpacked stream exceeds the size limit")

    if file_size is not None and len(stream) == file_size:
        out = bytearray(stream)
    else:
        out = place_extents(stream, header, phdrs, max_size)
        if file_size is not None:
            needed = max([p.file_end for p in phdrs if p.p_type == PT_LOAD] + [header.headers_end])
            if len(out) < file_size:
                out += bytes(file_size - len(out))
            elif len(out) > file_size >= needed:
                del out[file_size:]

    updates = {}
    if oep is not None:
        limit = (1 << 64) if header.is64 else (1 << 32)
        if not 0 <= oep < limit:
            raise ParseError("entry point out of range")
        updates["e_entry"] = oep
    shdr_min = SHDR_SIZE[header.is64]
    if header.e_shoff or header.e_shnum:
        table_end = header.e_shoff + header.e_shnum * header.e_shentsize
        if (
            header.e_shoff == 0
            or header.e_shentsize < shdr_min
            or table_end > len(out)
            or header.e_shstrndx >= max(header.e_shnum, 1)
        ):
            updates.update(e_shoff=0, e_shnum=0, e_shstrndx=0)
    if updates:
        new_header = replace(header, **updates)
        packed = pack_elf_header(new_header)
        out[: EHDR_SIZE[header.is64]] = packed
    return bytes(out)

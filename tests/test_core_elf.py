from __future__ import annotations

import struct
from dataclasses import replace

import pytest

import _elf_builder as eb
from _samples import elf_sample
from upx_unpacker.core import elf as E
from upx_unpacker.core.elf_rebuild import place_extents, rebuild_elf
from upx_unpacker.core.errors import LimitError, ParseError, TruncatedError

CASES = [(True, False), (False, False), (True, True), (False, True)]


@pytest.mark.parametrize("is64,be", CASES)
def test_parse_header_and_program_headers(is64, be):
    built = elf_sample(is64, be)
    hdr = E.parse_elf_header(built.data)
    assert (hdr.is64, hdr.big_endian, hdr.e_type) == (is64, be, 2)
    assert hdr.e_machine == (62 if is64 else 3) and hdr.e_entry == built.entry
    assert hdr.e_ehsize == (64 if is64 else 52) and hdr.e_phnum == 2
    assert hdr.headers_end == hdr.phdr_table_end == hdr.e_ehsize + 2 * hdr.e_phentsize
    phdrs = E.parse_program_headers(built.data, hdr)
    assert [(p.p_offset, p.p_vaddr, p.p_filesz, p.p_flags) for p in phdrs] == built.segments
    assert all(p.p_type == E.PT_LOAD and p.p_align == 0x1000 for p in phdrs)
    assert E.is_elf(built.data) and not E.is_elf(b"\x7fEL")


@pytest.mark.parametrize("is64,be", CASES)
def test_header_serialisation_round_trip(is64, be):
    data = elf_sample(is64, be).data
    hdr = E.parse_elf_header(data)
    assert E.pack_elf_header(hdr) == data[: hdr.e_ehsize]
    for index, ph in enumerate(E.parse_program_headers(data, hdr)):
        start = hdr.e_phoff + index * hdr.e_phentsize
        assert E.pack_program_header(ph, is64, be) == data[start : start + hdr.e_phentsize]
    fresh = replace(hdr, ident=b"")
    assert E.pack_elf_header(fresh)[6] == 1


def test_parse_errors():
    data = elf_sample(True, False).data
    with pytest.raises(TruncatedError):
        E.parse_elf_header(data[:10])
    with pytest.raises(ParseError):
        E.parse_elf_header(b"\x7fELG" + data[4:])
    for index, value in ((4, 3), (5, 0)):
        bad = bytearray(data)
        bad[index] = value
        with pytest.raises(ParseError):
            E.parse_elf_header(bytes(bad))
    with pytest.raises(TruncatedError):
        E.parse_elf_header(data[:40])
    small = bytearray(data)
    struct.pack_into("<H", small, 54, 8)  # e_phentsize too small
    with pytest.raises(ParseError):
        E.parse_elf_header(bytes(small))
    many = bytearray(data)
    struct.pack_into("<H", many, 56, 5000)
    with pytest.raises(LimitError):
        E.parse_elf_header(bytes(many))
    far = bytearray(data)
    struct.pack_into("<Q", far, 32, len(data))  # e_phoff past the end
    with pytest.raises(TruncatedError):
        E.parse_program_headers(bytes(far), E.parse_elf_header(bytes(far)))
    none = bytearray(data)
    struct.pack_into("<H", none, 56, 0)
    assert E.parse_program_headers(bytes(none), E.parse_elf_header(bytes(none))) == []


def _stream(original: bytes) -> bytes:
    """Build the extents stream the same way the packer does."""
    is64, e, machine, head, loads = eb._parse(original)
    parts = [original[:head]]
    cursor = head
    for off, filesz, flags in loads:
        start, end = max(off, cursor), off + filesz
        if end > start:
            parts.append(original[start:end])
            cursor = end
    parts.append(original[cursor:])
    return b"".join(parts)


@pytest.mark.parametrize("is64,be", CASES)
def test_rebuild_extents_layout(is64, be):
    original = elf_sample(is64, be).data
    stream = _stream(original)
    assert len(stream) < len(original)  # the 0x300-byte gap is not in the stream
    packed = eb.pack_elf(original, 2).data
    assert rebuild_elf(packed, stream, file_size=len(original)) == original
    assert rebuild_elf(packed, stream) == original  # size inferred from the stream
    assert rebuild_elf(packed, original, file_size=len(original)) == original  # flat layout


def test_rebuild_entry_override_and_section_header_drop():
    built = elf_sample(True, False)
    packed = eb.pack_elf(built.data, 2).data
    stream = _stream(built.data)
    out = rebuild_elf(packed, stream, 0x401234, file_size=len(built.data))
    hdr = E.parse_elf_header(out)
    assert hdr.e_entry == 0x401234 and hdr.e_shnum == 3
    truncated = rebuild_elf(packed, stream[:-40], file_size=None)
    hdr = E.parse_elf_header(truncated)
    assert (hdr.e_shoff, hdr.e_shnum, hdr.e_shstrndx) == (0, 0, 0)
    with pytest.raises(ParseError):
        rebuild_elf(packed, stream, -5)


def test_rebuild_padding_and_truncation_to_file_size():
    built = elf_sample(False, False)
    packed = eb.pack_elf(built.data, 2).data
    stream = _stream(built.data)
    padded = rebuild_elf(packed, stream, file_size=len(built.data) + 64)
    assert padded == built.data + bytes(64)
    trimmed = rebuild_elf(packed, stream + b"extra", file_size=len(built.data))
    assert trimmed == built.data


def test_rebuild_mismatch_and_limits():
    elf64 = elf_sample(True, False).data
    elf32 = elf_sample(False, False).data
    packed64 = eb.pack_elf(elf64, 2).data
    with pytest.raises(ParseError, match="class"):
        rebuild_elf(packed64, _stream(elf32))
    other_machine = bytearray(_stream(elf64))
    struct.pack_into("<H", other_machine, 18, 183)
    with pytest.raises(ParseError, match="machine"):
        rebuild_elf(packed64, bytes(other_machine))
    with pytest.raises(TruncatedError):
        rebuild_elf(packed64, _stream(elf64)[:3000])
    with pytest.raises(LimitError):
        rebuild_elf(packed64, _stream(elf64), file_size=0)
    with pytest.raises(LimitError):
        rebuild_elf(packed64, _stream(elf64), max_size=1000)
    with pytest.raises(ParseError):
        rebuild_elf(b"MZ" + bytes(100), _stream(elf64))


def test_place_extents_rejects_short_headers_and_huge_segments():
    data = elf_sample(True, False).data
    hdr = E.parse_elf_header(data)
    phdrs = E.parse_program_headers(data, hdr)
    with pytest.raises(TruncatedError):
        place_extents(data[:100], hdr, phdrs)
    big = [replace(phdrs[1], p_offset=1 << 40)]
    with pytest.raises(LimitError):
        place_extents(data, hdr, big)
    with pytest.raises(LimitError):
        place_extents(data, hdr, [], max_size=200)


@pytest.mark.parametrize("is64", [False, True])
@pytest.mark.parametrize("be", [False, True])
def test_link_base_is_the_page_aligned_lowest_load_address(is64, be):
    built = eb.build_elf([(b"\x90" * 64, eb.PF_R | eb.PF_X), (b"data" * 16, eb.PF_R | eb.PF_W)], 0x10, is64=is64, big_endian=be)
    header = E.parse_elf_header(built.data)
    loads = [ph.p_vaddr for ph in E.parse_program_headers(built.data, header) if ph.p_type == E.PT_LOAD]
    assert E.link_base(built.data) == min(loads) & ~0xFFF
    # Only the header and the program header table are needed.
    assert E.link_base(built.data[: header.phdr_table_end]) == E.link_base(built.data)


def test_link_base_without_usable_program_headers():
    built = eb.build_elf([(b"\x90" * 64, eb.PF_R | eb.PF_X)], 0x10, is64=True)
    header = E.parse_elf_header(built.data)
    assert E.link_base(b"") is None  # truncated
    assert E.link_base(b"MZ" + bytes(100)) is None  # not ELF
    assert E.link_base(built.data[: header.phdr_table_end - 1]) is None  # table cut short
    no_load = bytearray(built.data)
    for index in range(header.e_phnum):
        at = header.e_phoff + index * header.e_phentsize
        no_load[at : at + 4] = bytes(4)  # PT_NULL
    assert E.link_base(bytes(no_load)) is None
    shifted = bytearray(built.data)
    first = header.e_phoff + 16  # p_vaddr of the first entry (64-bit little endian)
    struct.pack_into("<Q", shifted, first, 0x400123)
    assert E.link_base(bytes(shifted)) == 0x400000

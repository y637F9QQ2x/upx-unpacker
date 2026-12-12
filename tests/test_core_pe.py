from __future__ import annotations

import os
import random
import struct

import pytest

import _pe_builder as pb
from _samples import pe_sample
from upx_unpacker.core import pe as P
from upx_unpacker.core.errors import LimitError, ParseError, TruncatedError


@pytest.mark.parametrize("is64", [False, True])
def test_parse_builder_pe(is64):
    built = pe_sample(is64)
    img = P.parse_pe(built.data)
    assert img.is64 == is64 and img.machine == (0x8664 if is64 else 0x14C)
    assert img.optional.magic == (P.OPT_MAGIC_PE32_PLUS if is64 else P.OPT_MAGIC_PE32)
    assert img.optional.address_of_entry_point == built.entry
    assert img.optional.image_base == built.image_base
    assert (img.optional.section_alignment, img.optional.file_alignment) == (0x1000, 0x200)
    assert img.optional.number_of_rva_and_sizes == 16 and len(img.optional.data_directories) == 16
    assert [s.name for s in img.sections] == [s[0] for s in built.sections]
    for section, (name, rva, data, vsize, chars) in zip(img.sections, built.sections):
        assert (section.virtual_address, section.virtual_size, section.characteristics) == (rva, vsize, chars)
        assert img.read_rva(rva, len(data)) == data
        assert section.contains_rva(rva) and not section.contains_rva(rva - 1)
    assert img.optional.directory(P.DIR_IMPORT)[0] == built.sections[-1][1]
    assert img.optional.directory(99) == (0, 0)
    assert img.section_for_rva(built.sections[1][1] + 1).name == ".rdata"
    assert img.section_for_rva(0x7FFFFFFF) is None
    assert img.overlay_offset == len(built.data)
    assert P.is_pe(built.data)


def test_rva_mapping_and_strings():
    built = pe_sample(False)
    img = P.parse_pe(built.data)
    assert img.rva_to_offset(0) == 0  # headers map 1:1
    assert img.rva_to_offset(-1) is None
    assert img.rva_to_offset(0x7FFFFFF0) is None
    data_section = img.sections[2]
    # Bytes past the raw data (but inside VirtualSize) are zero-filled.
    tail = img.read_rva(data_section.virtual_address + data_section.raw_size, 16)
    assert tail == bytes(16)
    assert img.read_cstring_rva(built.sections[1][1]) == b"Hello from the original image"
    with pytest.raises(TruncatedError):
        img.read_cstring_rva(0x7FFFFFF0)
    with pytest.raises(LimitError):
        img.read_rva(0, -1)


def test_parse_errors():
    good = pe_sample(False).data
    with pytest.raises(TruncatedError):
        P.parse_pe(good[:0x20])
    with pytest.raises(ParseError):
        P.parse_pe(b"ZM" + good[2:])
    lfanew = struct.unpack_from("<I", good, 0x3C)[0]
    bad_sig = bytearray(good)
    bad_sig[lfanew] = 0
    with pytest.raises(ParseError):
        P.parse_pe(bytes(bad_sig))
    bad_magic = bytearray(good)
    bad_magic[lfanew + 24] = 0x55
    with pytest.raises(ParseError):
        P.parse_pe(bytes(bad_magic))
    small_opt = bytearray(good)
    struct.pack_into("<H", small_opt, lfanew + 20, 16)
    with pytest.raises(ParseError):
        P.parse_pe(bytes(small_opt))
    many = bytearray(good)
    struct.pack_into("<H", many, lfanew + 6, 2000)
    with pytest.raises(LimitError):
        P.parse_pe(bytes(many))
    huge = bytearray(good)
    struct.pack_into("<I", huge, 0x3C, 0x7FFFFFFF)
    with pytest.raises(ParseError):
        P.parse_pe(bytes(huge))
    assert not P.is_pe(bytes(huge)) and not P.is_pe(b"MZ") and not P.is_pe(b"")


def test_parse_nt_headers_blob():
    built = pe_sample(True)
    lfanew = struct.unpack_from("<I", built.data, 0x3C)[0]
    blob = built.data[lfanew : lfanew + P.NT_HEADERS_SIZE_PE32_PLUS]
    machine, nsections, _, characteristics, opt_size, opt = P.parse_nt_headers(blob)
    assert (machine, nsections, opt_size, opt.is64) == (0x8664, 4, 240, True)
    with pytest.raises(ParseError):
        P.parse_nt_headers(b"XX\x00\x00" + blob[4:])


def test_checksum_matches_pefile_reference():
    pefile = pytest.importorskip("pefile")
    for is64 in (False, True):
        data = pe_sample(is64).data
        img = P.parse_pe(data)
        expected = pefile.PE(data=data).generate_checksum()
        assert P.pe_checksum(data, img.optional.checksum_offset) == expected
    odd = pe_sample(False).data + b"\x01"
    assert P.pe_checksum(odd, P.parse_pe(odd).optional.checksum_offset) == pefile.PE(data=odd).generate_checksum()


def _system_images():
    root = os.environ.get("SystemRoot", r"C:\Windows")
    names = ("kernel32.dll", "ntdll.dll", "user32.dll", "notepad.exe")
    paths = [os.path.join(root, "System32", name) for name in names]
    return [p for p in paths if os.path.isfile(p)]


@pytest.mark.skipif(not os.environ.get("UPX_UNPACKER_REAL_BINARIES"), reason="opt-in: parses uncontrolled system binaries")
@pytest.mark.skipif(not _system_images(), reason="no Windows system images available")
def test_checksum_known_answers_from_signed_system_images():
    """Microsoft-linked system images carry a valid CheckSum field: an authoritative vector."""
    checked = 0
    for path in _system_images():
        with open(path, "rb") as handle:
            data = handle.read()
        img = P.parse_pe(data)
        if img.optional.checksum:
            assert P.pe_checksum(data, img.optional.checksum_offset) == img.optional.checksum, path
            checked += 1
    assert checked


def test_checksum_small_known_answer():
    # Words 0x0201 + 0x0403 = 0x0604, plus the length 4 (checksum field outside the data).
    assert P.pe_checksum(b"\x01\x02\x03\x04", 100) == 0x0604 + 4
    # End-around carry: 0xFFFF + 0x0002 -> 0x0002, plus length 4.
    assert P.pe_checksum(b"\xff\xff\x02\x00", 100) == 0x0002 + 4
    # The checksum field itself is ignored.
    assert P.pe_checksum(b"\xff\xff\xff\xff", 0) == 4


def _one_shot_checksum(data: bytes, checksum_offset: int) -> int:
    """The checksum computed over one zero-padded copy of the whole file (the formula itself)."""
    buf = bytearray(data)
    if 0 <= checksum_offset <= len(buf) - 4:
        buf[checksum_offset : checksum_offset + 4] = bytes(4)
    if len(buf) % 2:
        buf.append(0)
    total = sum(struct.unpack(f"<{len(buf) // 2}H", bytes(buf)))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return (total + len(data)) & 0xFFFFFFFF


@pytest.mark.parametrize("chunk", [2, 6, 7, 1 << 22])
def test_checksum_in_chunks_equals_the_one_shot_formula(monkeypatch, chunk):
    monkeypatch.setattr(P, "_CHECKSUM_CHUNK", chunk)
    rng = random.Random(chunk)
    for _ in range(200):
        size = rng.randrange(0, 160)
        data = bytes(rng.randrange(256) for _ in range(size))
        for offset in (-1, 0, 1, size - 5, size - 4, size - 3, rng.randrange(max(1, size)), size + 2):
            expected = _one_shot_checksum(data, offset)
            assert P.pe_checksum(data, offset) == expected, (size, offset)
            assert P.pe_checksum(bytearray(data), offset) == P.pe_checksum(memoryview(data), offset) == expected


def test_align_up():
    assert P.align_up(0, 0x200) == 0 and P.align_up(1, 0x200) == 0x200 and P.align_up(0x200, 0x200) == 0x200
    assert P.align_up(5, 1) == 5 and P.align_up(5, 0) == 5


def test_builder_layout_is_valid_for_pefile():
    pefile = pytest.importorskip("pefile")
    built = pb.build_pe([(".text", b"\xc3" * 10, pb.CODE)], 0, imports=[("a.dll", ["f", 7])])
    pe = pefile.PE(data=built.data)
    assert [(e.dll, [i.name or i.ordinal for i in e.imports]) for e in pe.DIRECTORY_ENTRY_IMPORT] == [(b"a.dll", [b"f", 7])]

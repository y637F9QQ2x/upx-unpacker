from __future__ import annotations

import json
import random
import struct
import zlib

import pytest

import _elf_builder as eb
import _pe_builder as pb
from _samples import elf_sample, packed_elf, packed_pe, pe_sample
from upx_unpacker.core import detect as D
from upx_unpacker.core.errors import ParseError, TruncatedError, UnsupportedError


def test_adler32_known_answer():
    # PackHeader checksums of the payload use Adler-32 (RFC 1950); reference value
    # for "Wikipedia" is 0x11E60398.
    assert zlib.adler32(b"Wikipedia") == 0x11E60398


def test_packheader_checksum_known_answer():
    block = pb.packheader(13, 9, 8, 8, 0x01020304, 0, 0x100, 0x80, 0x200, 0x26, 0x01)
    # 13+9+8+8 + (4+3+2+1) + 0 + 1 + 0x80 + 2 + 0x26 + 1 + 0 = 218
    assert block[31] == 218 == D.packheader_checksum(block)
    ph = D.parse_packheader(block, 0)
    assert (ph.version, ph.format, ph.method, ph.level) == (13, 9, 8, 8)
    assert (ph.u_adler, ph.c_adler, ph.u_len, ph.c_len, ph.u_file_size) == (0x01020304, 0, 0x100, 0x80, 0x200)
    assert (ph.filter_id, ph.filter_cto, ph.n_mru) == (0x26, 1, 0)
    assert ph.checksum_ok and ph.magic_ok and not ph.big_endian
    assert ph.data_offset == 32 and ph.method_name == "NRV2E_LE32" and ph.format_name == "win32/pe"


def test_packheader_big_endian_and_errors():
    block = pb.packheader(13, 137, 2, 8, 1, 2, 3, 4, 5, 0, 0, big=True)
    ph = D.parse_packheader(block, 0)
    assert ph.big_endian and (ph.u_adler, ph.c_adler, ph.u_len, ph.c_len, ph.u_file_size) == (1, 2, 3, 4, 5)
    tampered = bytearray(block)
    tampered[20] ^= 0xFF
    assert not D.parse_packheader(bytes(tampered), 0).checksum_ok
    wiped = b"\x00" * 4 + block[4:]
    with pytest.raises(ParseError):
        D.parse_packheader(wiped, 0)
    assert not D.parse_packheader(wiped, 0, require_magic=False).magic_ok
    with pytest.raises(UnsupportedError):
        D.parse_packheader(b"UPX!" + bytes((9, 9, 2, 8)) + bytes(24), 0)
    with pytest.raises(UnsupportedError):
        D.parse_packheader(b"UPX!" + bytes((13, 1, 2, 8)) + bytes(24), 0)
    with pytest.raises(TruncatedError):
        D.parse_packheader(block[:20], 0)
    with pytest.raises(TruncatedError):
        D.parse_packheader(block, 30)


def test_find_packheaders_with_and_without_magic():
    good = pb.packheader(13, 9, 8, 8, 1, 2, 0x100, 0x80, 0x200, 0, 0)
    noise = b"UPX!" + b"\xff" * 28  # magic but implausible fields
    blob = b"\x00" * 7 + noise + good + b"\x00" * 9
    hits = D.find_packheaders(blob)
    assert [h.offset for h in hits] == [7 + 32]
    wiped = blob.replace(b"UPX!" + good[4:8], b"\x00\x00\x00\x00" + good[4:8])
    assert D.find_packheaders(wiped) == []
    strict = D.find_packheaders(wiped, require_magic=False)
    assert [h.offset for h in strict] == [39]
    assert not strict[0].magic_ok


def test_l_p_b_info_parsers():
    raw = struct.pack(">I", 0xAABBCCDD) + b"UPX!" + struct.pack(">H", 0x123) + bytes((13, 22))
    li = D.parse_l_info(raw, 0, True)
    assert (li.checksum, li.magic_ok, li.lsize, li.version, li.format) == (0xAABBCCDD, True, 0x123, 13, 22)
    pi = D.parse_p_info(struct.pack("<III", 7, 1000, 512), 0)
    assert (pi.progid, pi.filesize, pi.blocksize) == (7, 1000, 512)
    bi = D.parse_b_info(struct.pack("<II", 100, 60) + bytes((8, 0x49, 3, 0)), 0)
    assert (bi.sz_unc, bi.sz_cpr, bi.method, bi.ftid, bi.cto8, bi.unused) == (100, 60, 8, 0x49, 3, 0)
    assert bi.data_offset == 12 and bi.next_offset == 72 and not bi.is_eof and not bi.is_stored
    assert D.parse_b_info(struct.pack("<II", 5, 5) + bytes(4), 0).is_stored
    assert D.parse_b_info(bytes(12), 0).is_eof
    for parser in (D.parse_l_info, D.parse_p_info, D.parse_b_info):
        with pytest.raises(TruncatedError):
            parser(bytes(11), 0)


@pytest.mark.parametrize("is64", [False, True])
def test_detect_intact_pe(is64):
    packed = packed_pe(is64, 8, 0x26)
    info = D.detect_upx(packed.data)
    assert info is not None and info.is_pe and not info.is_elf
    assert (info.version, info.method, info.format) == (13, 8, 36 if is64 else 9)
    assert info.packheader.offset == packed.packheader_offset
    assert info.l_info_offset is None and info.magic_intact and info.unpackable
    assert info.confidence == 100
    assert "packheader-checksum-ok" in info.evidence and "section-layout" in info.evidence
    assert info.container == "pe" and info.method_name == "NRV2E_LE32"
    json.dumps(info.to_dict())


def test_detect_pe_with_wiped_or_missing_header():
    original = pe_sample(False).data
    wiped = pb.pack_pe(original, 2, 0, wipe_magic=True)
    info = D.detect_upx(wiped.data)
    assert info.packheader is not None and not info.magic_intact
    assert info.packheader.offset == wiped.packheader_offset
    assert "packheader-magic-wiped" in info.evidence and info.confidence >= 70
    stripped = pb.pack_pe(original, 2, 0, strip_packheader=True)
    info = D.detect_upx(stripped.data)
    assert info.packheader is None and info.version == 0 and info.method_name == "unknown"
    assert info.unpackable and "section-layout" in info.evidence
    renamed = stripped.data.replace(b"UPX0", b".bss\x00"[:4]).replace(b"UPX1", b"text").replace(b"UPX2", b"rsrc")
    info = D.detect_upx(renamed)
    assert info is not None and info.confidence == 25  # layout only


def test_detect_rejects_clean_files():
    assert D.detect_upx(pe_sample(False).data) is None
    assert D.detect_upx(elf_sample(True, False).data) is None
    assert D.detect_upx(b"") is None
    rng = random.Random(1)
    assert D.detect_upx(bytes(rng.randrange(256) for _ in range(4096))) is None
    fake = bytearray(pe_sample(False).data)
    fake[0x300:0x320] = b"UPX!" + bytes(28)  # magic with nonsense fields
    assert D.detect_upx(bytes(fake)) is None


@pytest.mark.parametrize("is64,be", [(True, False), (False, False), (True, True), (False, True)])
def test_detect_elf(is64, be):
    packed = packed_elf(is64, be, 8, 0x49)
    info = D.detect_upx(packed.data)
    assert info is not None and info.is_elf and not info.is_pe
    assert info.l_info_offset == packed.l_info_offset
    assert info.p_info.offset == packed.p_info_offset
    assert info.first_block.offset == packed.p_info_offset + 12
    assert info.big_endian == be and info.version == 13 and info.method == 8
    assert info.packheader is not None and info.packheader.checksum_ok
    assert "first-block-is-elf-header" in info.evidence and info.unpackable
    assert info.confidence == 100


def test_detect_elf_without_magic_or_trailer():
    original = elf_sample(True, False).data
    wiped = eb.pack_elf(original, 5, wipe_magic=True)
    info = D.detect_upx(wiped.data)
    assert info.l_info_offset == wiped.l_info_offset and not info.magic_intact
    assert any("magic-wiped" in item for item in info.evidence)
    bare = eb.pack_elf(original, 5, wipe_magic=True, strip_trailer=True)
    info = D.detect_upx(bare.data)
    assert info.l_info_offset == bare.l_info_offset and info.packheader is None
    assert "structure-scan" in info.evidence and info.method == 5


def test_find_trailer_packheader():
    packed = packed_elf(True, False, 8, 0)
    found = D.find_trailer_packheader(packed.data)
    assert found is not None and found[1] == packed.p_info_offset
    assert D.find_trailer_packheader(packed.data + bytes(100))[1] == packed.p_info_offset
    assert D.find_trailer_packheader(b"\x00" * 64) is None
    assert D.find_trailer_packheader(elf_sample(True, False).data) is None


@pytest.mark.parametrize("padding", [0, 7, 8, 9, 100])
def test_trailer_padding_is_stripped_window_by_window(monkeypatch, padding):
    packed = packed_elf(True, False, 8, 0).data + bytes(padding)
    expected = D.find_trailer_packheader(packed)
    assert expected is not None and expected[1] == packed_elf(True, False, 8, 0).p_info_offset
    monkeypatch.setattr(D, "_STRIP_WINDOW", 8)
    assert D.find_trailer_packheader(packed) == expected
    for size in (0, 1, 8, 9, 100):
        assert D.find_trailer_packheader(bytes(size)) is None


def test_elf_trailer_without_chain_is_reported():
    packed = bytearray(packed_elf(True, False, 8, 0).data)
    p_off = D.find_trailer_packheader(bytes(packed))[1]
    packed[p_off - 12 : p_off + 24] = bytes(36)  # destroy l_info, p_info and the first b_info
    info = D.detect_upx(bytes(packed))
    assert info is not None and info.p_info is None and "no-block-chain" in info.evidence
    assert not info.unpackable


def test_generic_blob_with_packheader():
    blob = b"\x00" * 100 + pb.packheader(13, 29, 14, 8, 1, 2, 300, 200, 500, 0, 0) + b"\x00" * 50
    info = D.detect_upx(blob)
    assert info is not None and not info.is_pe and not info.is_elf
    assert info.format_name == "macho/i386" and info.method_name == "LZMA" and not info.unpackable
    assert info.container == "unknown"

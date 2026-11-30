from __future__ import annotations

import struct

import pytest

import _elf_builder as eb
import _pe_builder as pb
from _samples import IMPORTS, elf_sample, packed_elf, packed_pe, pe_sample
from upx_unpacker.core import pe as P
from upx_unpacker.core.detect import detect_upx
from upx_unpacker.core.errors import (
    CancelledError,
    DecompressionError,
    NotPackedError,
    ParseError,
    UnsupportedError,
)
from upx_unpacker.core.report import detection_markdown, detection_summary, unpack_markdown, unpack_summary
from upx_unpacker.core.unpack import UnpackOptions, unpack, unpack_elf, unpack_pe

PE_METHODS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15]
FILTERS = [0, 0x26, 0x49, 0x46, 0x13, 0x16]


def _check_pe(result, built):
    img = P.parse_pe(result.data)
    assert result.container == "pe"
    assert img.optional.address_of_entry_point == built.entry == result.oep
    assert result.oep_address == built.image_base + built.entry
    assert img.optional.image_base == built.image_base
    for name, rva, data, vsize, chars in built.sections:
        if name == ".idata":
            continue
        section = img.section_for_rva(rva)
        assert section is not None and section.name == name and section.characteristics == chars
        assert img.read_rva(rva, len(data)) == data
    assert P.pe_checksum(result.data, img.optional.checksum_offset) == img.optional.checksum
    imports = [(e.dll, e.names, e.iat_rva) for e in result.imports]
    assert imports == [(dll, names, rva) for dll, names, rva in built.imports]


@pytest.mark.parametrize("is64", [False, True])
@pytest.mark.parametrize("method", PE_METHODS)
def test_pe_round_trip_all_methods(is64, method):
    packed = packed_pe(is64, method, 0x26)
    result = unpack(packed.data)
    assert result.method == method and result.filter_id == 0x26 and result.warnings == []
    assert result.decompressed_size == len(packed.payload)
    _check_pe(result, pe_sample(is64))


@pytest.mark.parametrize("filter_id", FILTERS)
def test_pe_round_trip_all_filters(filter_id):
    packed = packed_pe(False, 8, filter_id)
    result = unpack(packed.data)
    assert result.filter_id == filter_id and result.warnings == []
    _check_pe(result, pe_sample(False))


def test_pe_imports_are_resolvable_by_pefile():
    pefile = pytest.importorskip("pefile")
    result = unpack(packed_pe(False, 2, 0x26).data)
    pe = pefile.PE(data=result.data)
    found = [
        (e.dll.decode(), [f"#{i.ordinal}" if i.import_by_ordinal else i.name.decode() for i in e.imports])
        for e in pe.DIRECTORY_ENTRY_IMPORT
    ]
    assert found == [(dll, [n if isinstance(n, str) else f"#{n}" for n in names]) for dll, names in IMPORTS]
    assert pe.OPTIONAL_HEADER.CheckSum == pe.generate_checksum()


def test_pe_tampered_headers():
    original = pe_sample(False).data
    wiped = unpack(pb.pack_pe(original, 5, 0x26, wipe_magic=True).data)
    assert wiped.warnings == []
    _check_pe(wiped, pe_sample(False))
    bad = unpack(pb.pack_pe(original, 5, 0x26, bad_sizes=True).data)
    assert any("probing" in w for w in bad.warnings)
    _check_pe(bad, pe_sample(False))
    stripped = unpack(pb.pack_pe(original, 5, 0, strip_packheader=True).data)
    assert stripped.method == 5 and any("PackHeader not found" in w for w in stripped.warnings)
    _check_pe(stripped, pe_sample(False))
    adler = unpack(pb.pack_pe(original, 8, 0x26, adler_of_filtered=True).data)
    assert adler.warnings == []


def test_pe_overlay_is_preserved():
    packed = pb.pack_pe(pe_sample(False).data, 8, 0, overlay=b"OVERLAY!" * 8)
    assert unpack(packed.data).data.endswith(b"OVERLAY!" * 8)


def test_pe_checksum_verification():
    packed = bytearray(packed_pe(False, 8, 0x26).data)
    ph = detect_upx(bytes(packed)).packheader
    packed[ph.data_offset + ph.c_len - 1] ^= 0x01  # flip a bit in the payload
    with pytest.raises(ParseError):
        unpack(bytes(packed), UnpackOptions(verify_checksums=True))
    good = bytearray(packed_pe(False, 8, 0x26).data)
    struct.pack_into("<I", good, ph.offset + 8, 0x12345678)  # wrong u_adler
    good[ph.offset + 31] = sum(good[ph.offset + 4 : ph.offset + 31]) % 251
    relaxed = unpack(bytes(good))
    assert any("uncompressed-data checksum" in w for w in relaxed.warnings)
    with pytest.raises(DecompressionError):
        unpack(bytes(good), UnpackOptions(verify_checksums=True))


def test_pe_unsupported_method_and_undecodable_payload():
    packed = bytearray(packed_pe(False, 8, 0).data)
    ph = detect_upx(bytes(packed)).packheader
    packed[ph.offset + 6] = 11  # CL1B
    packed[ph.offset + 31] = sum(packed[ph.offset + 4 : ph.offset + 31]) % 251
    with pytest.raises(UnsupportedError):
        unpack(bytes(packed))
    garbage = bytearray(packed_pe(False, 8, 0).data)
    garbage[ph.data_offset : ph.data_offset + ph.c_len] = bytes(ph.c_len)
    with pytest.raises(DecompressionError):
        unpack(bytes(garbage))


def test_pe_unsupported_filter_is_reported():
    packed = bytearray(packed_pe(False, 8, 0).data)
    ph = detect_upx(bytes(packed)).packheader
    packed[ph.offset + 28] = 0x1A  # 32-bit swap trick: never used for PE, not implemented
    packed[ph.offset + 31] = sum(packed[ph.offset + 4 : ph.offset + 31]) % 251
    result = unpack(bytes(packed))
    assert any("0x1a" in w and "not supported" in w for w in result.issues)
    assert not result.complete


@pytest.mark.parametrize("is64,be", [(True, False), (False, False), (True, True), (False, True)])
@pytest.mark.parametrize("method", [2, 5, 8, 3, 9, 14, 15])
def test_elf_round_trip(is64, be, method):
    packed = packed_elf(is64, be, method, 0x49)
    result = unpack(packed.data)
    built = elf_sample(is64, be)
    assert result.data == built.data
    assert result.container == "elf" and result.oep == result.oep_address == built.entry
    assert result.warnings == [] and result.method == method and result.filter_id in (0, 0x49)


@pytest.mark.parametrize(
    "flags",
    [
        dict(filter_id=0x46), dict(loader_between=False), dict(store_all=True), dict(zero_b_method=True),
        dict(wipe_magic=True), dict(wipe_magic=True, strip_trailer=True), dict(blocksize=0x10000),
    ],
)
def test_elf_layout_variants(flags):
    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 8, **flags)
    result = unpack(packed.data)
    assert result.data == original


def test_elf_missing_end_marker_and_bad_blocks():
    original = elf_sample(True, False).data
    no_eof = unpack(eb.pack_elf(original, 2, no_eof=True).data)
    assert no_eof.data == original and any("end marker" in w for w in no_eof.warnings)
    packed = bytearray(packed_elf(True, False, 8, 0).data)
    info = detect_upx(bytes(packed))
    second = info.first_block.next_offset
    struct.pack_into("<I", packed, second + 4, 0x7FFFFFFF)  # absurd sz_cpr
    with pytest.raises(ParseError):
        unpack(bytes(packed))


def test_elf_options_and_cancellation():
    packed = packed_elf(True, False, 8, 0).data
    info = detect_upx(packed)
    with pytest.raises(CancelledError):
        unpack_elf(packed, info, should_cancel=lambda: True)
    blocks = packed_elf(True, False, 8, 0).blocks
    limited = unpack_elf(packed, info, UnpackOptions(max_blocks=blocks))
    assert limited.data == elf_sample(True, False).data
    assert limited.warnings == []  # exactly at the limit is fine
    with pytest.raises(ParseError, match="more than"):
        unpack_elf(packed, info, UnpackOptions(max_blocks=blocks - 1))
    with pytest.raises(ParseError):
        unpack_elf(packed, info, UnpackOptions(max_blocks=2))
    with pytest.raises(ParseError):
        unpack_elf(packed, info, UnpackOptions(max_output=1000))


def test_not_packed_and_unsupported_containers():
    with pytest.raises(NotPackedError):
        unpack(pe_sample(False).data)
    with pytest.raises(NotPackedError):
        unpack(b"")
    blob = b"\x00" * 64 + pb.packheader(13, 29, 8, 8, 1, 2, 300, 200, 500, 0, 0)
    with pytest.raises(UnsupportedError):
        unpack(blob)
    stripped = pb.pack_pe(pe_sample(False).data, 8, 0, strip_packheader=True).data
    info = detect_upx(stripped)
    with pytest.raises(DecompressionError):
        unpack_pe(pe_sample(False).data, info)  # nothing decodable at the second section
    single = pb.build_pe([(".text", b"\xc3" * 32, pb.CODE)], 0).data
    with pytest.raises(NotPackedError):
        unpack_pe(single, info)
    elf_info = detect_upx(packed_elf(True, False, 8, 0).data)
    from dataclasses import replace

    with pytest.raises(NotPackedError):
        unpack_elf(packed_elf(True, False, 8, 0).data, replace(elf_info, p_info=None))


def test_reports_render():
    packed = packed_pe(False, 8, 0x26)
    result = unpack(packed.data)
    text = unpack_summary(result, "out.exe")
    assert "PE" in text and "out.exe" in text and f"0x{result.oep_address:x}" in text
    md = unpack_markdown(result, "out.exe")
    assert "KERNEL32.dll" in md and "## Problems that affect the output" in md and "- none" in md
    assert "| Status | complete |" in md and "| Original entry point (RVA) |" in md
    assert "-packed PE" in detection_summary(result.info) and "can be unpacked" in detection_summary(result.info)
    assert "| Method | NRV2E_LE32 |" in detection_markdown(result.info, "sample.exe")
    assert detection_summary(None) == "No UPX packing detected."
    assert "No UPX structures" in detection_markdown(None)
    elf_result = unpack(packed_elf(True, False, 8, 0x49).data)
    assert "p_info offset" in detection_markdown(elf_result.info)
    many = unpack(pb.pack_pe(pb.build_pe([(".t", b"\xc3" * 64, pb.CODE)], 0, imports=[("x.dll", [f"f{i}" for i in range(25)])]).data, 2).data)
    assert " ..." in unpack_markdown(many)
    warned = unpack(pb.pack_pe(pe_sample(False).data, 5, 0, strip_packheader=True).data)
    assert "PackHeader not found" in unpack_markdown(warned)
    assert "unknown" in detection_markdown(warned.info)

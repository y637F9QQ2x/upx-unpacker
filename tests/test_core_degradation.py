"""Graceful degradation: inconsistent but decodable payloads still produce output."""

from __future__ import annotations

import lzma
import struct
import zlib

import pytest

import _pe_builder as pb
from _samples import pe_sample
from upx_unpacker.core import codecs, detect, pe_rebuild
from upx_unpacker.core import pe as P
from upx_unpacker.core.errors import LimitError, ParseError
from upx_unpacker.core.imports import ImportEntry
from upx_unpacker.core.unpack import UnpackResult, unpack


def _unpack_with(hook, method=2, filter_id=0x26):
    return unpack(pb.pack_pe(pe_sample(False).data, method, filter_id, payload_hook=hook).data)


def _section_va(meta, index):
    return meta["skip"] + meta["hdr_size"] + 40 * index + 12


def test_overlapping_section_table_falls_back_to_one_flat_section():
    def hook(obuf, meta):
        first = struct.unpack_from("<I", obuf, _section_va(meta, 0))[0]
        struct.pack_into("<I", obuf, _section_va(meta, 1), first + 0x10)

    result = _unpack_with(hook)
    assert result.sections == [".upx"]
    assert any("one flat section" in w for w in result.warnings)
    img = P.parse_pe(result.data)
    built = pe_sample(False)
    text = built.sections[0]
    assert img.read_rva(text[1], len(text[2])) == text[2]
    assert img.optional.address_of_entry_point == built.entry


def test_section_below_rvamin_is_skipped():
    def hook(obuf, meta):
        struct.pack_into("<I", obuf, _section_va(meta, 2), 0x10)

    result = _unpack_with(hook)
    assert any("lies outside the payload" in w for w in result.warnings)
    assert ".data" not in result.sections


def test_filtered_code_range_outside_payload_is_reported():
    def hook(obuf, meta):
        struct.pack_into("<I", obuf, meta["skip"] + 24 + 20, 0x7FFFFFF0)  # BaseOfCode

    result = _unpack_with(hook)
    assert any("filtered code range" in w for w in result.warnings)


def test_missing_import_information_is_reported():
    def hook(obuf, meta):
        del obuf[-12:-4]

    result = _unpack_with(hook, filter_id=0)
    assert result.imports == [] and any("import information is missing" in w for w in result.warnings)


def test_corrupt_import_table_is_reported():
    def hook(obuf, meta):
        idata = struct.unpack_from("<I", obuf, len(obuf) - 12)[0]
        obuf[idata + 8] = 0x42  # UPX reads any other type byte as a 5-byte thunk reference

    result = _unpack_with(hook, filter_id=0)
    assert not result.complete
    assert any("thunks without an ordinal" in w or "import table" in w for w in result.issues)

    def truncate(obuf, meta):
        idata = struct.unpack_from("<I", obuf, len(obuf) - 12)[0]
        obuf[idata] = 0x7F  # the first DLL name reference points far outside the packed import area

    damaged = _unpack_with(truncate, filter_id=0)
    assert damaged.imports == [] and any("import table not rebuilt" in w for w in damaged.issues)


def test_empty_stored_section_table_is_rejected():
    def hook(obuf, meta):
        struct.pack_into("<H", obuf, meta["skip"] + 6, 0)

    with pytest.raises(ParseError, match="section table is empty"):
        _unpack_with(hook, filter_id=0)


def test_truncated_stored_pe32_plus_header_is_rejected():
    def hook(obuf, meta):
        tail = bytearray(b"PE\x00\x00" + bytes(20))
        tail += struct.pack("<H", P.OPT_MAGIC_PE32_PLUS) + bytes(P.NT_HEADERS_SIZE_PE32 - len(tail) - 2)
        obuf[:] = obuf[: meta["skip"]] + tail + struct.pack("<I", meta["skip"])

    with pytest.raises(ParseError, match="truncated"):
        _unpack_with(hook, filter_id=0)


def test_payload_without_extra_information_is_rejected():
    def hook(obuf, meta):
        obuf[-4:] = struct.pack("<I", 0)

    with pytest.raises(ParseError, match="extra-information"):
        _unpack_with(hook, filter_id=0)
    with pytest.raises(ParseError):
        unpack(pb.pack_pe(pe_sample(False).data, 2, 0, payload_hook=lambda o, m: o.__delitem__(slice(8, None))).data)


def test_result_method_name():
    info = detect.detect_upx(pb.pack_pe(pe_sample(False).data, 2, 0).data)
    assert UnpackResult(b"", "pe", info, 0, method=2).method_name == "NRV2B_LE32"
    assert UnpackResult(b"", "elf", info, 0, method=0).method_name == "stored"
    assert detect.UPXInfo(0, 0, False, False, None).format_name == "unknown"


def test_memory_errors_become_limit_errors(monkeypatch):
    class Exploding:
        def __init__(self, *args, **kwargs):
            raise MemoryError

    monkeypatch.setattr(lzma, "LZMADecompressor", Exploding)
    with pytest.raises(LimitError):
        codecs.lzma_decompress_upx(codecs.lzma_compress_upx(b"x" * 10), 10)
    monkeypatch.setattr(zlib, "decompressobj", Exploding)
    with pytest.raises(LimitError):
        codecs.deflate_decompress(b"\x03\x00", 0)


def test_rebuild_size_limits(monkeypatch):
    template = pb.build_pe([(".t", b"\xc3" * 16, pb.CODE)], 0).data
    monkeypatch.setattr(pe_rebuild, "MAX_IMAGE_SIZE", 0x3000)
    with pytest.raises(LimitError):
        pe_rebuild.build_import_section([ImportEntry("a.dll", ["f" * 0x4000])], 0x1000, False)
    assert pe_rebuild.rebuild_pe(template, [pe_rebuild.SectionSpec(".t", 0x1000, b"\x00" * 0x1000, 0x1000)], 0x1000, [])
    with pytest.raises(LimitError):
        pe_rebuild.rebuild_pe(template, [pe_rebuild.SectionSpec(".t", 0x1000, b"\x00" * 0x4000, 0x1000)], 0x1000, [])


def test_payload_larger_than_the_limit_is_refused_early():
    from upx_unpacker.core.unpack import UnpackOptions

    packed = pb.pack_pe(pe_sample(False).data, 2, 0).data
    with pytest.raises(LimitError, match="output limit"):
        unpack(packed, UnpackOptions(max_output=4096))


def test_implausible_elf_original_size_is_ignored():
    import _elf_builder as eb
    from _samples import elf_sample

    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 2)
    data = bytearray(packed.data)
    struct.pack_into("<I", data, packed.p_info_offset + 4, 0x7FFFFFF0)  # p_filesize
    info = detect.detect_upx(bytes(data))
    assert info is not None and info.p_info.filesize == 0x7FFFFFF0
    result = unpack(bytes(data), info=info)
    assert result.data == original
    assert any("implausible" in w for w in result.warnings)


@pytest.mark.parametrize("filesize,blocksize", [(0, 0), (0x7FFFFFF0, 0xFFFFFFFF), (0, 0x800)])
def test_tampered_p_info_values_do_not_block_unpacking(filesize, blocksize):
    """Zeroed or inflated p_filesize / p_blocksize (a known anti-unpacking trick)."""
    import _elf_builder as eb
    from _samples import elf_sample

    original = elf_sample(True, False).data
    for wipe in (False, True):
        packed = eb.pack_elf(original, 8, filter_id=0x49, wipe_magic=wipe)
        data = bytearray(packed.data)
        struct.pack_into("<II", data, packed.p_info_offset + 4, filesize, blocksize)
        info = detect.detect_upx(bytes(data))
        assert info is not None and info.l_info_offset == packed.l_info_offset
        assert "p_info-implausible" in info.evidence and "first-block-is-elf-header" in info.evidence
        result = unpack(bytes(data), info=info)
        assert result.data == original
        assert any("implausible" in w for w in result.warnings)

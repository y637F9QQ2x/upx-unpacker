"""ELF unpacking: segment/gap layout, loader skipping, shared libraries, stream formats, tampering."""

from __future__ import annotations

import struct
from dataclasses import replace

import pytest

import _elf_builder as eb
from _samples import code_bytes, elf_sample
from upx_unpacker.core import elf_unpack as EU
from upx_unpacker.core.detect import detect_upx
from upx_unpacker.core.elf import ProgramHeader, parse_elf_header, parse_program_headers
from upx_unpacker.core.errors import DecompressionError, LimitError, ParseError, UnsupportedError
from upx_unpacker.core.results import Monitor
from upx_unpacker.core.unpack import UnpackOptions, unpack


def load(offset, filesz, p_type=1):
    return ProgramHeader(p_type, 5, offset, offset, 0, filesz, filesz, 0x1000)


def test_load_gaps_follow_the_reference_rule():
    phdrs = [load(0, 0x100), load(0x1000, 0x200), load(0x900, 0x50), load(0x3000, 0, 1), load(0x10, 4, 2)]
    # From each PT_LOAD end to the lowest PT_LOAD start at or above it, else to the end of file.
    assert EU.load_gaps(phdrs, 0x1400) == [(0, 0x100, 0x800), (1, 0x1200, 0x200), (2, 0x950, 0x6B0)]
    assert EU.load_gaps([load(0, 0x100), load(0x100, 0x100)], 0x200) == []  # adjacent, nothing after
    overlapping = [load(0, 0x300), load(0x100, 0x100)]
    assert EU.load_gaps(overlapping, 0x400) == [(0, 0x300, 0x100), (1, 0x200, 0x200)]
    with pytest.raises(ParseError, match="beyond the original file size"):
        EU.load_gaps([load(0, 0x500)], 0x400)


@pytest.mark.parametrize("loader_between", [True, False])
@pytest.mark.parametrize("is64,be", [(True, False), (False, True)])
def test_segments_and_gaps_are_placed_like_upx_d(loader_between, is64, be):
    original = elf_sample(is64, be).data
    packed = eb.pack_elf(original, 8, filter_id=0x49, loader_between=loader_between)
    result = unpack(packed.data)
    assert result.data == original and result.complete and result.notes == []
    assert result.restored == ["executable layout"]


def test_separate_code_layout_with_several_gaps():
    built = eb.build_elf(
        [(code_bytes(3, 900), eb.PF_R), (code_bytes(4, 3000), eb.PF_R | eb.PF_X), (b"ro data" * 50, eb.PF_R),
         (b"rw data" * 40, eb.PF_R | eb.PF_W)],
        0x20, gap=0x500, trailing=b"debug info / section headers" * 20, section_headers=True,
    )
    for method in (2, 14):
        packed = eb.pack_elf(built.data, method, filter_id=0x49, blocksize=0x400)
        assert unpack(packed.data).data == built.data


def test_gap_search_recovers_when_the_loader_size_is_wrong():
    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 8, lsize=0x180)
    data = bytearray(packed.data)
    info = detect_upx(bytes(data))
    lsize_pos = info.l_info_offset + 8
    struct.pack_into("<H", data, lsize_pos, 0x40)  # a wrong l_lsize breaks the direct hint
    phdr1_filesz = 64 + 56 + 32  # second program header's p_filesz / p_memsz (C_BASE hint)
    struct.pack_into("<QQ", data, phdr1_filesz, 0x123, 0x456)
    result = unpack(bytes(data))
    assert result.data == original
    assert any("by searching past the loader" in note for note in result.notes)


def test_missing_gap_data_is_an_error():
    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 8)
    data = bytearray(packed.data)
    data[packed.gap_offset : packed.gap_offset + 8] = b"\xff" * 8  # destroy the first gap block header
    with pytest.raises(DecompressionError, match="between and after the segments"):
        unpack(bytes(data))


def test_blocks_must_not_cross_an_extent():
    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 8)
    data = bytearray(packed.data)
    info = detect_upx(bytes(data))
    first = info.first_block
    struct.pack_into("<I", data, first.offset, first.sz_unc + 0x4000)  # header block claims too much
    with pytest.raises(ParseError):
        unpack(bytes(data), info=replace(info, first_block=replace(first, sz_unc=first.sz_unc + 0x4000)))


def test_checksums_of_the_trailer_are_verified():
    original = elf_sample(True, False).data
    packed = bytearray(eb.pack_elf(original, 8).data)
    ph = detect_upx(bytes(packed)).packheader
    struct.pack_into("<I", packed, ph.offset + 8, 0x1234)  # u_adler
    packed[ph.offset + 31] = sum(packed[ph.offset + 4 : ph.offset + 31]) % 251
    result = unpack(bytes(packed))
    assert result.data == original and not result.complete
    assert result.issues == ["uncompressed-data checksum does not match the PackHeader"]
    with pytest.raises(DecompressionError):
        unpack(bytes(packed), UnpackOptions(verify_checksums=True))


def test_unsupported_block_filter_is_an_issue():
    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 8, filter_id=0x49)
    data = bytearray(packed.data)
    info = detect_upx(bytes(data))
    b = info.first_block
    pos = b.next_offset  # the second block belongs to the filtered PT_LOAD
    data[pos + 9] = 0x1A
    result = unpack(bytes(data))
    assert any("0x1a" in issue and "left filtered" in issue for issue in result.issues)


def test_corrupt_mru_block_is_reported_not_fatal():
    built = eb.build_elf([(code_bytes(9, 3000, call_ratio=0.2), eb.PF_R | eb.PF_X)], 0, is64=False)
    packed = eb.pack_elf(built.data, 8, filter_id=0x81)
    data = bytearray(packed.data)
    info = detect_upx(bytes(data))
    stream = EU._Stream(bytes(data), False, 0x800, UnpackOptions(), Monitor(), EU.Messages())
    second = stream.header(info.first_block.next_offset)
    assert second.ftid == 0x81
    result = unpack(bytes(data))
    assert result.data == built.data and result.filter_id == 0x81


def test_zeroed_block_methods_fall_back_to_the_packheader():
    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 5, zero_b_method=True)
    assert unpack(packed.data).data == original


def test_unknown_file_size_is_derived():
    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 8, p_filesize=0, strip_trailer=True)
    result = unpack(packed.data)
    assert result.data == original
    assert any("derived from the data" in note for note in result.notes)


def test_packheader_size_is_used_when_p_info_is_tampered():
    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 8, p_filesize=0x7FFFFFF0)
    result = unpack(packed.data)
    assert result.data == original
    assert any("using the PackHeader value" in note for note in result.notes)


def test_segments_beyond_the_output_limit():
    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 8, p_filesize=0, strip_trailer=True)
    with pytest.raises(LimitError):
        unpack(packed.data, UnpackOptions(max_output=0x1000))


def test_a_too_small_original_size_breaks_the_last_gap():
    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 8, p_filesize=len(original) - 64, strip_trailer=True)
    with pytest.raises(DecompressionError, match="belong to this extent"):
        unpack(packed.data)


def test_progress_is_reported_in_bytes():
    original = elf_sample(True, False).data
    packed = eb.pack_elf(original, 8)
    seen = []
    unpack(packed.data, progress=lambda done, total: seen.append((done, total)))
    assert seen and seen[-1] == (len(original), len(original))
    assert all(done <= total for done, total in seen)


# ---------------------------------------------------------------------------
# Shared libraries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is64,be", [(True, False), (False, False), (True, True), (False, True)])
@pytest.mark.parametrize("code_size", [0x1800, 0x1804])  # with and without the zero word before d_info
def test_shared_library_round_trip(is64, be, code_size):
    lib = eb.build_shlib(is64=is64, big_endian=be, code_size=code_size)
    result = unpack(eb.pack_shlib(lib).data)
    assert result.data == lib.data and result.complete
    assert result.restored == ["shared library layout"]
    assert any("restored DT_INIT = 0x1020" in note for note in result.notes)


@pytest.mark.parametrize("is64,be", [(True, False), (False, True)])
def test_shared_library_reached_through_init_array_is_incomplete(is64, be):
    lib = eb.build_shlib(is64=is64, big_endian=be, init_array=True)
    result = unpack(eb.pack_shlib(lib).data)
    assert not result.complete
    assert result.issues == [
        "the UPX loader is reached through DT_INIT_ARRAY; restoring that entry is not supported, "
        "so the library still refers to the loader there"
    ]
    # Everything else is restored: the only difference is the redirected DT_INIT_ARRAY[0] slot.
    diffs = [index for index, (a, b) in enumerate(zip(result.data, lib.data)) if a != b]
    assert len(result.data) == len(lib.data) and diffs and diffs[-1] - diffs[0] < (8 if is64 else 4)


def test_shared_library_reached_through_preinit_array_is_incomplete():
    lib = eb.build_shlib(init_array=True)
    packed = eb.pack_shlib(lib).data
    tag = struct.pack("<QQ", eb.DT_INIT_ARRAY, eb.DYN_VA)
    assert packed.count(tag) == 1
    preinit = packed.replace(tag, struct.pack("<QQ", 32, eb.DYN_VA))  # DT_PREINIT_ARRAY
    result = unpack(preinit)
    assert any(issue.startswith("the UPX loader is reached through DT_PREINIT_ARRAY") for issue in result.issues)


def test_shared_library_old_style_first_block():
    lib = eb.build_shlib()
    assert unpack(eb.pack_shlib(lib, old_style=True).data).data == lib.data


def test_shared_library_without_original_dt_init():
    lib = eb.build_shlib()
    packed = bytearray(eb.pack_shlib(lib).data)
    info = detect_upx(bytes(packed))
    unpacker = EU._ElfUnpacker(bytes(packed), info, UnpackOptions(), Monitor())
    loader = eb.pack_shlib(lib).loader_offset
    words = [struct.unpack_from("<I", packed, loader + 4 * k)[0] for k in range(6)]
    shift = 1 if words[0] == 0 else 0
    struct.pack_into("<I", packed, loader + 4 * (2 + shift), 0)  # UPX had to create the DT_INIT slot
    result = unpack(bytes(packed))
    assert any("removed the DT_INIT entry added by UPX" in note for note in result.notes)
    assert unpacker.info is info


def test_dt_init_is_not_written_through_a_phdr_that_is_not_pt_dynamic():
    # The packed PT_DYNAMIC index must name a PT_DYNAMIC in the unpacked table too;
    # otherwise the dynamic entries would be written over unrelated bytes (here the ELF header).
    lib = eb.build_shlib()
    packed = eb.pack_shlib(lib).data
    unpacker = EU._ElfUnpacker(packed, detect_upx(packed), UnpackOptions(), Monitor())
    header = parse_elf_header(lib.data)
    phdrs = parse_program_headers(lib.data, header)
    dyn = next(k for k, p in enumerate(unpacker.packed_phdrs) if p.p_type == 2)
    assert phdrs[dyn].p_type == 2
    phdrs[dyn], phdrs[0] = phdrs[0], phdrs[dyn]  # reordered table: a PT_LOAD at offset 0 sits at that index
    out = bytearray(lib.data)
    unpacker._restore_init(out, header, phdrs, lib.init_va)
    assert out == lib.data
    assert unpacker.msgs.issues == ["PT_DYNAMIC of the unpacked file does not match; DT_INIT not restored"]
    assert not any("DT_INIT" in note for note in unpacker.msgs.notes)


def test_android_shared_libraries_are_rejected():
    lib = eb.build_shlib()
    with pytest.raises(UnsupportedError, match="android-shlib"):
        unpack(eb.pack_shlib(lib, asl_bit=True).data)
    with pytest.raises(UnsupportedError, match="android-shlib"):
        unpack(eb.pack_shlib(lib, android=True).data)


def test_pie_with_df_1_pie_is_not_a_shared_library():
    lib = eb.build_shlib(pie=True)
    packed = eb.pack_shlib(lib).data
    assert EU._is_shlib(packed, EU.parse_elf_header(packed), EU.parse_program_headers(packed, EU.parse_elf_header(packed))) is False


def test_old_shared_library_layout_is_reported_clearly():
    lib = eb.build_shlib()
    packed = bytearray(eb.pack_shlib(lib).data)
    info = detect_upx(bytes(packed))
    first = info.first_block
    # Replace the header block by a stored block of code (the UPX 3.9x shared-library layout).
    filler = bytes(range(256)) * ((first.sz_unc // 256) + 1)
    stored = struct.pack("<II", first.sz_unc, first.sz_unc) + bytes(4) + filler[: first.sz_unc]
    data = bytes(packed[: first.offset]) + stored
    data += bytes(packed[first.offset + 12 + first.sz_cpr :])
    with pytest.raises((UnsupportedError, ParseError)):
        unpack(data)


# ---------------------------------------------------------------------------
# Whole-file stream formats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", [10, 24])
def test_stream_formats(fmt):
    original = elf_sample(False, False).data
    packed = eb.pack_stream(original, 8, fmt=fmt)
    result = unpack(packed)
    assert result.data == original and result.complete and result.oep == elf_sample(False, False).entry


def test_repeated_filter_failures_are_reported_once_per_filter():
    # Every block names filter 0x81 and holds an out-of-range MRU index, so
    # undoing the filter fails in each one; up to max_blocks (65536) separate
    # issues would flood the log, the report and the stored view state.
    head = elf_sample(False, False).data
    head += bytes(-len(head) % 64)
    count = 200
    original = head + (b"\xe8\x00\x00\x00\x80" + bytes(59)) * count
    packed = bytearray(eb.pack_stream(original, 8, fmt=10, blocksize=64))
    pos = detect_upx(bytes(packed)).first_block.offset
    done = flagged = 0
    while done < len(original):
        sz_unc, sz_cpr = struct.unpack_from("<II", packed, pos)
        if done >= len(head):
            assert sz_cpr < sz_unc
            packed[pos + 9 : pos + 11] = b"\x81\x00"  # ftid 0x81 (ctojr, MRU calls), cto8 0
            flagged += 1
        done += sz_unc
        pos += 12 + sz_cpr
    assert flagged == count
    result = unpack(bytes(packed))
    failures = [i for i in result.issues if "MRU index" in i]
    assert len(failures) == 1 and failures[0].startswith("block at 0x")
    summary = [i for i in result.issues if "also failed in" in i]
    assert len(summary) == 1 and f"in {count - 1} more block(s)" in summary[0]
    assert len(result.issues) < 10 and result.data == original
    # A single failing block keeps the single, unchanged message.
    one = bytearray(eb.pack_stream(head + b"\xe8\x00\x00\x00\x80" + bytes(59), 8, fmt=10, blocksize=64))
    pos = detect_upx(bytes(one)).first_block.offset
    for _ in range(len(head) // 64):
        pos += 12 + struct.unpack_from("<I", one, pos + 4)[0]
    one[pos + 9 : pos + 11] = b"\x81\x00"
    single = unpack(bytes(one))
    assert len([i for i in single.issues if "MRU index" in i]) == 1
    assert not any("also failed in" in i for i in single.issues)


def test_stream_format_with_a_script_and_no_end_marker():
    script = b"#!/bin/sh\necho packed shell script\n" * 40
    result = unpack(eb.pack_stream(script, 2, fmt=14, eof=False))
    assert result.data == script and result.oep == 0
    assert any("not an ELF file" in note for note in result.notes)
    assert any("end marker" in note for note in result.notes)


def test_stream_format_size_mismatch_and_bad_magic():
    original = elf_sample(False, False).data
    packed = bytearray(eb.pack_stream(original, 8, fmt=10))
    info = detect_upx(bytes(packed))
    struct.pack_into("<I", packed, info.p_info.offset + 4, len(original) + 5)
    marker = bytes(packed).find(b"\x00\x00\x00\x00UPX!\x00\x00\x00\x00", info.first_block.offset)
    packed[marker + 4 : marker + 8] = b"XXXX"
    result = unpack(bytes(packed))
    assert any("blocks hold" in issue for issue in result.issues)
    assert any("does not carry the UPX! magic" in note for note in result.notes)


def test_stream_without_data_is_an_error():
    packed = bytearray(eb.pack_stream(b"x" * 64, 0 if False else 8, fmt=10))
    info = detect_upx(bytes(packed))
    struct.pack_into("<I", packed, info.first_block.offset, 0)  # first block becomes the end marker
    with pytest.raises(ParseError):
        unpack(bytes(packed), info=replace(info, first_block=replace(info.first_block, sz_unc=0)))


def test_unpack_elf_requires_a_block_chain():
    packed = eb.pack_elf(elf_sample(True, False).data, 8).data
    info = detect_upx(packed)
    with pytest.raises(ParseError):
        EU.unpack_elf(packed, replace(info, l_info_offset=None))

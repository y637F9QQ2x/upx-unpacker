"""Hostile inputs: crafted files that used to exhaust time or memory.

Every case must end quickly with a result or a ParseError subclass.  The
30-second bounds only catch algorithmic regressions (quadratic scans, copies
per entry); they are far above the time any of these takes.  The wall-clock
benchmark at the end is opt-in (``UPX_UNPACKER_PERF=1``).
"""

from __future__ import annotations

import os
import struct
import time
from dataclasses import replace

import pytest

import _elf_builder as eb
import _pe_builder as pb
from _samples import elf_sample, packed_elf, packed_pe, pe_sample
from upx_unpacker.core import detect as D
from upx_unpacker.core import elf_unpack as EU
from upx_unpacker.core import pe as P
from upx_unpacker.core import pe_unpack as PU
from upx_unpacker.core.errors import CancelledError, DecompressionError, LimitError
from upx_unpacker.core.results import Messages, Monitor
from upx_unpacker.core.unpack import UnpackOptions, unpack

BOUND = 30.0
ONE_MIB = 1 << 20


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
        return False


# ---------------------------------------------------------------------------
# PE: stored section table with huge raw offsets or sizes
# ---------------------------------------------------------------------------


def _section_table_hook(pointer_delta=0, last_raw_size=None):
    """A pack_pe payload hook that edits the stored section table."""

    def hook(obuf, ctx):
        table = ctx["skip"] + ctx["hdr_size"]
        for index in range(ctx["nsec"]):
            entry = table + 40 * index
            pointer = struct.unpack_from("<I", obuf, entry + 20)[0]
            if pointer and pointer_delta:
                struct.pack_into("<I", obuf, entry + 20, pointer + pointer_delta)
            if last_raw_size is not None and index == ctx["nsec"] - 1:
                struct.pack_into("<I", obuf, entry + 16, last_raw_size)

    return hook


def test_stored_raw_offsets_beyond_the_output_limit():
    original = pe_sample(False).data
    moved = pb.pack_pe(original, 8, 0x26, payload_hook=_section_table_hook(pointer_delta=32 * ONE_MIB)).data
    with Timer() as timer, pytest.raises(LimitError, match="exceeds the output limit"):
        unpack(moved, UnpackOptions(max_output=ONE_MIB))
    assert timer.elapsed < BOUND
    # The same file with its real offsets fits the limit.
    result = unpack(pb.pack_pe(original, 8, 0x26).data, UnpackOptions(max_output=ONE_MIB))
    assert result.complete and result.reference_layout


@pytest.mark.parametrize("raw_size", [2 * ONE_MIB, ONE_MIB - 0x200])
def test_stored_raw_size_beyond_the_output_limit(raw_size):
    # ONE_MIB - 0x200: the section alone fits, but the file would end past the limit.
    original = pe_sample(False).data
    grown = pb.pack_pe(original, 8, 0x26, payload_hook=_section_table_hook(last_raw_size=raw_size)).data
    with pytest.raises(LimitError, match="exceeds the output limit"):
        unpack(grown, UnpackOptions(max_output=ONE_MIB))


@pytest.mark.parametrize("exact", [True, False])
def test_write_checks_the_output_limit_in_both_layouts(exact):
    packed = packed_pe(False, 8, 0x26).data
    info = D.detect_upx(packed)
    unpacker = PU._PEUnpacker(packed, info, UnpackOptions(max_output=ONE_MIB), Monitor())
    payload, _ = PU._decompress_payload(packed, unpacker.pe, info.packheader, UnpackOptions(), Monitor(), Messages())
    skip = PU.payload_header_offset(payload)
    header = PU._Header(payload[skip : skip + P.NT_HEADERS_SIZE_PE32])
    sections = P.parse_section_table(payload, skip + P.NT_HEADERS_SIZE_PE32, header.nsections)
    table = payload[skip + P.NT_HEADERS_SIZE_PE32 : skip + P.NT_HEADERS_SIZE_PE32 + 40 * len(sections)]
    image = PU._Image(bytearray(payload[:skip]), sections[0].virtual_address)
    far = tuple(replace(s, raw_pointer=s.raw_pointer + 32 * ONE_MIB) for s in sections)
    with pytest.raises(LimitError, match="exceeds the output limit"):
        unpacker._write(image, header, table, far, exact, b"")


# ---------------------------------------------------------------------------
# PE: payload trimming, exports, resources
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("blob", [
    b"PE\x00\x00" * (1 << 18),
    (b"\x00" * 1020 + b"PE\x00\x00") * 4096,
], ids=["1MiB-of-signatures", "4MiB-signature-every-KiB"])
def test_payload_trimming_is_bounded(blob):
    with Timer() as timer:
        assert PU._trim_payload(blob) is None
    assert timer.elapsed < BOUND


def _export_directory(nfuncs):
    """An export directory whose function table runs past the file (read as zeros)."""
    exp_rva = 0x1000
    body = bytearray(40) + b"lib.dll\x00"
    table = exp_rva + len(body)
    struct.pack_into("<IIHHIIIIIII", body, 0, 0, 0, 0, 0, exp_rva + 40, 1, nfuncs, 0, table, table, table)
    img = P.parse_pe(pb.build_pe([(".edata", bytes(body).ljust(0x200, b"\x00"), pb.DATA)], 0).data)
    return img, exp_rva, len(body) + 4 * nfuncs


def test_export_rebuild_of_the_largest_table_is_linear():
    img, rva, size = _export_directory(1 << 16)
    with Timer() as timer:
        out = PU._rebuild_exports(img, rva, size, 0x8000)
    assert timer.elapsed < BOUND
    assert struct.unpack_from("<I", out, 20)[0] == 1 << 16 and len(out) == 40 + 4 * (1 << 16) + len(b"lib.dll\x00")
    img, rva, size = _export_directory((1 << 16) + 1)
    with pytest.raises(LimitError, match="too large"):
        PU._rebuild_exports(img, rva, size, 0x8000)


RES_RVAMIN = 0x100000
RES_IMAGE = 0xC000


def _resource_section(languages, distinct, data_size):
    """root -> type 16 -> name 1 -> *languages* entries, each with its own data entry or all sharing one."""
    base = 0x1000  # build_pe places the only section here
    blob = bytearray()
    blob += struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + struct.pack("<II", 16, 0x80000000 | 24)
    blob += struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + struct.pack("<II", 1, 0x80000000 | 48)
    blob += struct.pack("<IIHHHH", 0, 0, 0, 0, 0, languages)
    leaves_at = 48 + 16 + 8 * languages
    entries = languages if distinct else 1
    for index in range(languages):
        blob += struct.pack("<II", 0x400 + index, leaves_at + 16 * (index if distinct else 0))
    data_at = leaves_at + 16 * entries + 4  # UPX keeps the original RVA in the word before the data
    for index in range(entries):
        blob += struct.pack("<IIII", base + data_at + 4 * index, data_size, 0, 0)
    if distinct:  # overlapping data: every word is a valid original RVA
        blob += struct.pack("<I", RES_RVAMIN) * ((data_size + 4 * entries + 4) // 4)
    else:
        blob += struct.pack("<I", RES_RVAMIN) + b"\xab" * data_size
    return bytes(blob)


def _restore_resources(languages, distinct, data_size, should_cancel=None):
    blob = _resource_section(languages, distinct, data_size)
    packed = pb.build_pe([(".rsrc", blob, pb.DATA)], 0, extra_dirs={P.DIR_RESOURCE: (0x1000, len(blob))}).data
    sample = packed_pe(False, 8, 0x26)
    unpacker = PU._PEUnpacker(packed, D.detect_upx(sample.data), UnpackOptions(), Monitor(should_cancel))
    skip = PU.payload_header_offset(sample.payload)
    header = PU._Header(sample.payload[skip : skip + P.NT_HEADERS_SIZE_PE32])
    header.set_directory(P.DIR_RESOURCE, RES_RVAMIN, 0x100)
    image = PU._Image(bytearray(RES_IMAGE), RES_RVAMIN)
    extra = b"\x00\x00"  # icon-directory count
    assert unpacker._resources(image, header, extra, 0, len(extra)) == 2
    return unpacker, image


def test_resource_leaves_sharing_one_data_entry_are_copied_once():
    with Timer() as timer:
        many, many_image = _restore_resources(5000, False, RES_IMAGE - 0x1000)
    assert timer.elapsed < BOUND
    one, one_image = _restore_resources(1, False, RES_IMAGE - 0x1000)
    assert many.restored == one.restored == ["resources"] and not many.msgs.issues
    assert many_image.data == one_image.data
    assert many_image.data[: RES_IMAGE - 0x1000] == b"\xab" * (RES_IMAGE - 0x1000)


def test_resource_data_is_limited_to_twice_the_image():
    with Timer() as timer:
        unpacker, _ = _restore_resources(5000, True, RES_IMAGE - 0x2000)
    assert timer.elapsed < BOUND
    assert unpacker.msgs.issues == ["resources not restored: resource data exceeds twice the image size"]
    assert "resources" not in unpacker.restored


def test_resource_restore_can_be_cancelled():
    with pytest.raises(CancelledError):
        _restore_resources(5000, False, 0x100, should_cancel=lambda: True)


# ---------------------------------------------------------------------------
# ELF: detection candidates, gap search, trailer padding
# ---------------------------------------------------------------------------


def _lzma_candidates(count):
    """An ELF file full of l_info + p_info + b_info chains whose first block is LZMA with lc + lp > 4."""
    out = bytearray(b"\x7fELF" + bytes(60))
    for index in range(count):
        data = bytes((0x2A, 0x05, 0x00)) + bytes((index * 7 + k) & 0xFF for k in range(61))  # lc 5, lp 0, pb 2
        out += struct.pack("<I", 0) + b"UPX!" + struct.pack("<HBB", 0, 13, 22)
        out += struct.pack("<III", 0, 0x10000, 0x10000)
        out += struct.pack("<II", 0x1000, len(data)) + bytes((14, 0, 0, 0)) + data
    return bytes(out)


def test_detection_probes_a_bounded_number_of_candidates(monkeypatch):
    calls = []
    real = D.decompress

    def counting(*args, **kwargs):
        calls.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(D, "decompress", counting)
    with Timer() as timer:
        info = D.detect_upx(_lzma_candidates(200))
    assert timer.elapsed < BOUND
    assert info is not None and info.is_elf
    assert 0 < len(calls) <= D._MAX_PROBES


def test_detection_can_be_cancelled():
    with pytest.raises(CancelledError):
        D.detect_upx(_lzma_candidates(3), should_cancel=lambda: True)
    with pytest.raises(CancelledError):
        D.detect_upx(packed_elf(True, False, 8, 0x49).data, should_cancel=lambda: True)
    assert D.detect_upx(packed_elf(True, False, 8, 0x49).data, should_cancel=lambda: False) is not None


def _gap_search_input():
    """A packed ELF with 1 MiB of the first gap block's size word in front of its gap data."""
    packed = eb.pack_elf(elf_sample(True, False).data, 8)
    gap = packed.gap_offset
    key = packed.data[gap : gap + 4]
    return packed.data[:gap] + key * (ONE_MIB // 4) + packed.data[gap:], gap, key


def test_gap_search_is_capped():
    data, _, _ = _gap_search_input()
    with Timer() as timer, pytest.raises(DecompressionError, match="was not found"):
        unpack(data)
    assert timer.elapsed < BOUND


def test_gap_search_can_be_cancelled():
    data, gap, key = _gap_search_input()
    unpacker = EU._ElfUnpacker(data, D.detect_upx(data), UnpackOptions(), Monitor(lambda: True))
    with pytest.raises(CancelledError):
        unpacker._locate_gaps(gap, (struct.unpack("<I", key)[0],), [])


@pytest.mark.skipif(not os.environ.get("UPX_UNPACKER_PERF"), reason="opt-in wall-clock benchmark")
def test_trailer_padding_of_256_mib_is_skipped_quickly():
    packed = packed_elf(True, False, 8, 0).data
    padded = packed + bytes(256 * ONE_MIB)
    with Timer() as timer:
        found = D.find_trailer_packheader(padded)
    assert found == D.find_trailer_packheader(packed)
    assert timer.elapsed < 5.0

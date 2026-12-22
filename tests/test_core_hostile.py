"""Hostile inputs: crafted files that used to exhaust time or memory.

Every case must end quickly with a result or a ParseError subclass.  The
30-second bounds only catch algorithmic regressions (quadratic scans, copies
per entry); they are far above the time any of these takes.  Like the
wall-clock benchmark at the end, they are opt-in (``UPX_UNPACKER_PERF=1``).
"""

from __future__ import annotations

import functools
import os
import struct
import time
import tracemalloc
from dataclasses import replace

import pytest

import _elf_builder as eb
import _pe_builder as pb
from _samples import elf_sample, packed_elf, packed_pe, pe_sample
from upx_unpacker.core import detect as D
from upx_unpacker.core import elf_unpack as EU
from upx_unpacker.core import pe as P
from upx_unpacker.core import pe_rebuild
from upx_unpacker.core import pe_unpack as PU
from upx_unpacker.core.errors import CancelledError, DecompressionError, LimitError, ParseError
from upx_unpacker.core.results import Messages, Monitor
from upx_unpacker.core.unpack import UnpackOptions, unpack

BOUND = 30.0
#: Clock comparisons run only on request; the work and functional asserts always run.
PERF = bool(os.environ.get("UPX_UNPACKER_PERF"))
ONE_MIB = 1 << 20


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
        return False


class CpuTimer:
    """CPU time of the block, so a busy machine does not trip an algorithmic bound."""

    def __enter__(self):
        self.start = time.process_time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.process_time() - self.start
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
    if PERF:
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
    if PERF:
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
    if PERF:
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
    if PERF:
        assert timer.elapsed < BOUND
    one, one_image = _restore_resources(1, False, RES_IMAGE - 0x1000)
    assert many.restored == one.restored == ["resources"] and not many.msgs.issues
    assert many_image.data == one_image.data
    assert many_image.data[: RES_IMAGE - 0x1000] == b"\xab" * (RES_IMAGE - 0x1000)


def test_resource_data_is_limited_to_twice_the_image():
    with Timer() as timer:
        unpacker, _ = _restore_resources(5000, True, RES_IMAGE - 0x2000)
    if PERF:
        assert timer.elapsed < BOUND
    assert unpacker.msgs.issues == ["resources not restored: resource data exceeds twice the image size"]
    assert "resources" not in unpacker.restored


def test_resource_restore_can_be_cancelled():
    with pytest.raises(CancelledError):
        _restore_resources(5000, False, 0x100, should_cancel=lambda: True)


NAME_CHARS = 0xFFFF  # the longest name a u16 length describes: 2 + 2 * 65535 = 131,072 bytes


def _shared_name_section(roots, wide=1):
    """A resource directory where every entry is named, all with one 65,535-character name.

    root: *roots* entries -> one shared type directory with *wide* entries -> one shared
    name directory with one entry -> one data entry (at RVA 0, so no data is copied).
    """
    types = 16 + 8 * roots
    names = types + 16 + 8 * wide
    leaf = names + 24
    name = (leaf + 16) | 0x80000000
    blob = bytearray(struct.pack("<IIHHHH", 0, 0, 0, 0, roots, 0))
    blob += struct.pack("<II", name, types | 0x80000000) * roots
    blob += struct.pack("<IIHHHH", 0, 0, 0, 0, wide, 0) + struct.pack("<II", name, names | 0x80000000) * wide
    blob += struct.pack("<IIHHHH", 0, 0, 0, 0, 1, 0) + struct.pack("<II", name, leaf)
    blob += struct.pack("<IIII", 0, 4, 0, 0)
    blob += struct.pack("<H", NAME_CHARS) + "A".encode("utf-16-le") * NAME_CHARS
    return bytes(blob)


def _traced_resource_restore(blob):
    """Restore the resources of a packed file whose resource section is *blob* (see _restore_resources).

    Returns the unpacker, the image, the peak of the memory traced during the restore and its CPU time.
    """
    packed = pb.build_pe([(".rsrc", blob, pb.DATA)], 0, extra_dirs={P.DIR_RESOURCE: (0x1000, len(blob))}).data
    sample = packed_pe(False, 8, 0x26)
    unpacker = PU._PEUnpacker(packed, D.detect_upx(sample.data), UnpackOptions(), Monitor())
    skip = PU.payload_header_offset(sample.payload)
    header = PU._Header(sample.payload[skip : skip + P.NT_HEADERS_SIZE_PE32])
    header.set_directory(P.DIR_RESOURCE, RES_RVAMIN, 0x100)
    image = PU._Image(bytearray(RES_IMAGE), RES_RVAMIN)
    extra = b"\x00\x00"  # icon-directory count
    with CpuTimer() as timer:
        tracemalloc.start()
        try:
            assert unpacker._resources(image, header, extra, 0, len(extra)) == 2
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return unpacker, image, peak, timer.elapsed


@pytest.mark.parametrize("roots,wide", [(21845, 1), (256, 256)], ids=["65536-nodes", "256x256"])
def test_resource_names_shared_by_every_entry_are_read_once(roots, wide):
    # 21,845 roots: exactly the 65,536-node limit, with 65,535 names of 128 KiB each.  Every
    # entry used to read its own copy of the name (8 GiB) and the rebuilt directory took 16 GiB
    # more; 256x256 reached about 8 GiB before the node limit stopped it.
    unpacker, image, peak, elapsed = _traced_resource_restore(_shared_name_section(roots, wide))
    assert unpacker.msgs.issues == ["resources not restored: resource directory is too large"]
    assert "resources" not in unpacker.restored and image.data == bytearray(RES_IMAGE)
    assert peak < 32 * ONE_MIB
    if PERF:
        assert elapsed < BOUND


def test_resource_directory_larger_than_the_image_is_not_built():
    # 300 names of 128 KiB make a 39 MB directory for a 48 KiB image: it is refused before
    # build() allocates it (the write used to fail only after the allocation).
    unpacker, image, peak, elapsed = _traced_resource_restore(_shared_name_section(100))
    [issue] = unpacker.msgs.issues
    assert issue.startswith("resources not restored: RVA range 0x100000+") and issue.endswith("outside the unpacked image")
    assert image.data == bytearray(RES_IMAGE)
    assert peak < 8 * ONE_MIB
    if PERF:
        assert elapsed < BOUND


def test_resource_directory_size_limit_is_a_parse_error():
    img = P.parse_pe(pb.build_pe([(".rsrc", _shared_name_section(256, 256), pb.DATA)], 0).data)
    with pytest.raises(LimitError, match="resource directory is too large") as caught:
        PU._ResourceTree(img, 0x1000, img.sections[0].raw_size)
    assert isinstance(caught.value, ParseError)  # never OverflowError or MemoryError
    assert PU._MAX_RES_DIR < 1 << 31  # every offset build() writes fits its 31 bits


def _two_named_types(shared):
    """root -> two named types -> one name directory each -> one leaf each; the names share one blob or not."""
    blob = bytearray(struct.pack("<IIHHHH", 0, 0, 0, 0, 2, 0) + bytes(16))
    types, dirs, leaves, names = [], [], [], []
    for _ in range(2):
        types.append(len(blob))
        blob += struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + bytes(8)
    for _ in range(2):
        dirs.append(len(blob))
        blob += struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + bytes(8)
    for k in range(2):
        leaves.append(len(blob))
        blob += struct.pack("<IIII", 0x1000 + 0x100 * k, 6 + k, 0, 0)
    for _ in range(1 if shared else 2):
        names.append(len(blob))
        blob += struct.pack("<H", 4) + "ICON".encode("utf-16-le")
    for k in range(2):
        struct.pack_into("<II", blob, 16 + 8 * k, names[0 if shared else k] | 0x80000000, types[k] | 0x80000000)
        struct.pack_into("<II", blob, types[k] + 16, 1, dirs[k] | 0x80000000)
        struct.pack_into("<II", blob, dirs[k] + 16, 0x409, leaves[k])
    return P.parse_pe(pb.build_pe([(".rsrc", bytes(blob).ljust(0x200, b"\x00"), pb.DATA)], 0).data)


def test_shared_resource_names_are_written_once_per_entry():
    shared = PU._ResourceTree(_two_named_types(True), 0x1000, 0x200)
    distinct = PU._ResourceTree(_two_named_types(False), 0x1000, 0x200)
    name = struct.pack("<H", 4) + "ICON".encode("utf-16-le")
    assert shared.ssize == distinct.ssize == 2 * len(name)
    rebuilt = shared.build()
    assert rebuilt == distinct.build() and rebuilt.count(name) == 2
    img = P.parse_pe(pb.build_pe([(".rsrc", rebuilt.ljust(0x200, b"\x00"), pb.DATA)], 0).data)
    again = PU._ResourceTree(img, 0x1000, 0x200)
    assert (again.dsize, again.ssize) == (shared.dsize, shared.ssize)
    assert [(l.offset, l.size) for l in again.leaves] == [(l.offset, l.size) for l in shared.leaves]


# ---------------------------------------------------------------------------
# PE: thousands of import address tables inside one large section
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _iats_in_one_section(text_size, dlls=4096):
    """A packed PE with *dlls* imports whose IATs all lie in one .text of *text_size* bytes.

    The stored FileAlignment is 0, so the generic layout writes every IAT back in place.
    """
    imports = [(f"D{k:05d}.dll", ["f"]) for k in range(dlls)]
    original = pb.build_pe([(".text", bytes(text_size), pb.CODE)], 0, imports=imports).data

    def hook(obuf, meta):
        skip = meta["skip"]
        struct.pack_into("<I", obuf, skip + 24 + 36, 0)
        pos = struct.unpack_from("<I", obuf, skip + meta["hdr_size"] + 40 * meta["nsec"])[0]  # cimports
        for k in range(dlls):
            struct.pack_into("<I", obuf, pos + 4, 16 * k)  # IAT at .text + 16 * k (stored relative to rvamin)
            pos += 8 + 3 + 1  # DLL reference and IAT, b"\x01f\x00", end of the DLL
        assert struct.unpack_from("<I", obuf, pos)[0] == 0

    return pb.pack_pe(original, 15, 0, payload_hook=hook).data


def test_iats_of_4096_dlls_in_one_large_section_are_patched_quickly(monkeypatch):
    # Every in-place IAT used to copy its 16 MiB section twice: 128 GiB of copying here.
    big_writes = []

    class CountingSpec(pe_rebuild.SectionSpec):
        def __setattr__(self, field, value):
            if field == "data" and len(value) >= ONE_MIB:
                big_writes.append(len(value))
            super().__setattr__(field, value)

    monkeypatch.setattr(PU, "SectionSpec", CountingSpec)
    monkeypatch.setattr(pe_rebuild, "SectionSpec", CountingSpec)
    data = _iats_in_one_section(16 * ONE_MIB)
    with CpuTimer() as timer:
        result = unpack(data)
    if PERF:
        assert timer.elapsed < BOUND
    # The section data is set when it is cut from the image, when it is laid out and once
    # with all 4096 IATs patched in: never once per DLL.
    assert len(big_writes) <= 3
    assert not result.reference_layout and len(result.imports) == 4096
    img = P.parse_pe(result.data)
    for k in (0, 1, 2047, 4095):
        assert (result.imports[k].dll, result.imports[k].iat_rva) == (f"D{k:05d}.dll", 0x1000 + 16 * k)
        thunk = struct.unpack("<I", img.read_rva(0x1000 + 16 * k, 4))[0]
        assert img.read_cstring_rva(thunk + 2) == b"f"


def test_iat_patching_can_be_cancelled(monkeypatch):
    state = {"cancel": False}
    real = PU.rebuild_pe

    def entering(*args, **kwargs):
        state["cancel"] = True
        return real(*args, **kwargs)

    monkeypatch.setattr(PU, "rebuild_pe", entering)
    with pytest.raises(CancelledError):
        unpack(_iats_in_one_section(ONE_MIB), should_cancel=lambda: state["cancel"])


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
    if PERF:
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
    if PERF:
        assert timer.elapsed < BOUND


def test_gap_search_can_be_cancelled():
    data, gap, key = _gap_search_input()
    unpacker = EU._ElfUnpacker(data, D.detect_upx(data), UnpackOptions(), Monitor(lambda: True))
    with pytest.raises(CancelledError):
        unpacker._locate_gaps(gap, (struct.unpack("<I", key)[0],), [])


def _planted_gap_headers(count):
    """A packed ELF with *count* copies of its first gap block header, each followed by junk, before the gap data."""
    packed = eb.pack_elf(elf_sample(True, False).data, 8)
    gap = packed.gap_offset
    planted = (packed.data[gap : gap + 12] + b"\xff" * 4) * count
    return packed.data[:gap] + planted + packed.data[gap:], gap, packed.data[gap : gap + 4]


def test_gap_search_trial_decodes_share_one_budget(monkeypatch):
    # Each planted header passes the cheap checks and costs a full trial
    # decode of a whole block; with 64 MiB blocks that is about 0.1 s each,
    # so 4096 hits per expected size could take many minutes.
    data, gap, key = _planted_gap_headers(300)
    size = struct.unpack("<I", key)[0]
    decoded = []
    real = EU.decompress

    def counting(method, buf, sz_unc, **kwargs):
        decoded.append(sz_unc)
        return real(method, buf, sz_unc, **kwargs)

    monkeypatch.setattr(EU, "decompress", counting)
    monkeypatch.setattr(EU, "_MIN_GAP_BUDGET", 0)  # the budget is then four blocks
    unpacker = EU._ElfUnpacker(data, D.detect_upx(data), UnpackOptions(), Monitor())
    with pytest.raises(DecompressionError, match="gave up"):
        unpacker._locate_gaps(gap, (size,), [])
    # The four-block budget, plus the two unbudgeted direct tries at pos and its 4-aligned value.
    assert sum(decoded) <= (4 + 2) * size
    # A budget that still covers the real block finds it after the planted ones.
    monkeypatch.undo()
    clean, gap2, key2 = _planted_gap_headers(3)
    unpacker = EU._ElfUnpacker(clean, D.detect_upx(clean), UnpackOptions(), Monitor())
    assert unpacker._locate_gaps(gap2, (struct.unpack("<I", key2)[0],), []) == gap2 + 3 * 16


def test_gap_search_keeps_a_hit_found_before_the_budget_ran_out(monkeypatch):
    # The first expected size finds the real block after three planted headers
    # (four trial decodes use the whole four-block budget); the next size's
    # candidate then exceeds the budget.  The search stops there and returns
    # the hit it already has (the earliest one) instead of failing.
    clean, gap, key = _planted_gap_headers(3)
    size = struct.unpack("<I", key)[0]
    other = size - 4
    header = bytearray(clean[gap + 16 : gap + 28])  # a planted copy of the real header
    assert struct.unpack_from("<I", header, 4)[0] <= other  # sz_cpr: still a plausible header
    struct.pack_into("<I", header, 0, other)
    data = clean[:gap] + bytes(header) + b"\xff" * 4 + clean[gap:]
    real_block = gap + 16 + 3 * 16
    limits = []
    real_ok = EU._ElfUnpacker._gap_block_ok

    def recording(self, offset, expected, budget=None):
        try:
            return real_ok(self, offset, expected, budget)
        except LimitError:
            limits.append(offset)
            raise

    monkeypatch.setattr(EU._ElfUnpacker, "_gap_block_ok", recording)
    monkeypatch.setattr(EU, "_MIN_GAP_BUDGET", 0)  # the budget is then four blocks of *size*
    unpacker = EU._ElfUnpacker(data, D.detect_upx(data), UnpackOptions(), Monitor())
    assert unpacker._locate_gaps(gap, (size, other), []) == real_block
    assert limits == [gap]  # the second size's first candidate hit the budget
    assert any(f"gap data located at 0x{real_block:x}" in note for note in unpacker.msgs.notes)
    # With room to spare the full search gives the same answer.
    monkeypatch.undo()
    unpacker = EU._ElfUnpacker(data, D.detect_upx(data), UnpackOptions(), Monitor())
    assert unpacker._locate_gaps(gap, (size, other), []) == real_block


def test_gap_search_polls_cancellation_before_every_trial_decode(monkeypatch):
    data, gap, key = _planted_gap_headers(300)
    decoded = []
    real = EU.decompress
    monkeypatch.setattr(EU, "decompress", lambda *a, **k: decoded.append(1) or real(*a, **k))
    polls = []
    unpacker = EU._ElfUnpacker(data, D.detect_upx(data), UnpackOptions(),
                               Monitor(lambda: polls.append(1) or len(polls) > 3))
    with pytest.raises(CancelledError):
        unpacker._locate_gaps(gap, (struct.unpack("<I", key)[0],), [])
    assert len(decoded) <= 4  # not the 256 trial decodes between polls of before


@pytest.mark.skipif(not os.environ.get("UPX_UNPACKER_PERF"), reason="opt-in wall-clock benchmark")
def test_trailer_padding_of_256_mib_is_skipped_quickly():
    packed = packed_elf(True, False, 8, 0).data
    padded = packed + bytes(256 * ONE_MIB)
    with Timer() as timer:
        found = D.find_trailer_packheader(padded)
    assert found == D.find_trailer_packheader(packed)
    assert timer.elapsed < 5.0


def test_probe_cap_is_reported_in_the_evidence():
    info = D.detect_upx(_lzma_candidates(D._MAX_PROBES + 10))
    assert info is not None and D.EVIDENCE_PROBES_CAPPED in info.evidence
    few = D.detect_upx(_lzma_candidates(3))
    assert few is not None and D.EVIDENCE_PROBES_CAPPED not in few.evidence

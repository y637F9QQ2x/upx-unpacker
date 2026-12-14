"""Graceful degradation: inconsistent but decodable payloads still produce output."""

from __future__ import annotations

import lzma
import random
import struct
import tracemalloc
import zlib
from dataclasses import replace

import pytest

import _pe_builder as pb
from _samples import packed_pe, pe_sample
from upx_unpacker.core import codecs, detect, pe_rebuild
from upx_unpacker.core import pe as P
from upx_unpacker.core import pe_unpack as PU
from upx_unpacker.core.errors import CancelledError, LimitError, ParseError
from upx_unpacker.core.imports import ImportEntry
from upx_unpacker.core.results import Messages, Monitor
from upx_unpacker.core.unpack import UnpackOptions, UnpackResult, unpack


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


# ---------------------------------------------------------------------------
# Generic layout: stored section tables that used to cost one image copy per section
# ---------------------------------------------------------------------------

ONE_MIB = 1 << 20


def _big_image_pe(size):
    """An original PE with one compressible code section of *size* bytes and no imports."""
    return pb.build_pe([(".text", (bytes(range(256)) * (size // 256 + 1))[:size], pb.CODE)], 0).data


def _stored_table_hook(count, spacing, vsize, *, file_alignment=None, base=None):
    """A pack_pe payload hook that stores *count* copies of the first section header.

    Copy *i* is at ``base + spacing * i`` (default base: the first stored RVA), with
    VirtualSize *vsize* and a SizeOfRawData that covers the whole image.
    """

    def hook(obuf, meta):
        skip = meta["skip"]
        table = skip + meta["hdr_size"]
        old = bytes(obuf[table : table + 40 * meta["nsec"]])
        first = struct.unpack_from("<I", old, 12)[0] if base is None else base
        entries = bytearray()
        for index in range(count):
            entry = bytearray(old[:40])
            struct.pack_into("<III", entry, 8, vsize, first + spacing * index, skip)
            entries += entry
        obuf[table : table + len(old)] = entries
        struct.pack_into("<H", obuf, skip + 6, count)
        if file_alignment is not None:
            struct.pack_into("<I", obuf, skip + 24 + 36, file_alignment)

    return hook


def _image_of(packed):
    """The image part of a pack_pe payload (everything before the stored header)."""
    return packed.payload[: struct.unpack_from("<I", packed.payload, len(packed.payload) - 4)[0]]


def _traced_unpack(data):
    """unpack() *data*; return the result and the peak of the memory traced while it ran."""
    info = detect.detect_upx(data)
    tracemalloc.start()
    try:
        result = unpack(data, info=info)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return result, peak


def test_overlapping_stored_sections_are_not_copied_per_section():
    # 1024 sections at rvamin, each declaring the whole image as raw data.  With one copy per
    # section made before the overlap was found, this held 1024 copies of the image (2 GiB).
    packed = pb.pack_pe(_big_image_pe(2 * ONE_MIB), 15, 0, payload_hook=_stored_table_hook(1024, 0, 2 * ONE_MIB))
    image = _image_of(packed)
    result, peak = _traced_unpack(packed.data)
    assert result.sections == [".upx"]
    assert any("one flat section" in w for w in result.warnings)
    assert peak < 8 * len(image) + 16 * ONE_MIB
    assert P.parse_pe(result.data).read_rva(0x1000, len(image)) == image


def test_disjoint_stored_sections_keep_only_the_room_before_the_next():
    # 1024 sections 0x1000 apart, each declaring the rest of the image as raw data, and stored
    # FileAlignment 0 (generic layout).  Each section keeps the bytes up to the next one, as the
    # rebuilder always did, but only those bytes are copied (it used to copy about 2 GiB here).
    base = 0x10000  # the 1024 section headers fit in front of the first section
    hook = _stored_table_hook(1024, 0x1000, 1, file_alignment=0, base=base)
    packed = pb.pack_pe(_big_image_pe(4 * ONE_MIB), 15, 0, payload_hook=hook)
    image = _image_of(packed)
    result, peak = _traced_unpack(packed.data)
    assert not result.reference_layout and len(result.sections) == 1024
    assert peak < 8 * len(image) + 16 * ONE_MIB
    img = P.parse_pe(result.data)
    assert [s.virtual_address for s in img.sections] == [base + 0x1000 * i for i in range(1024)]
    for index, section in enumerate(img.sections):
        expected = image[0x1000 * index : 0x1000 * (index + 1)]
        assert section.virtual_size == max(len(expected), 1)
        assert img.read_rva(section.virtual_address, len(expected)) == expected


def _full_copy_reference(unpacker, image, header, sections, imports):
    """``(data, section names, issues)`` as _generic produced them when it copied every section in full."""
    rvamin, skip = image.rvamin, len(image.data)
    specs, issues = [], []
    for s in sections:
        start = s.virtual_address - rvamin
        if start < 0 or s.raw_size > unpacker.opts.max_output:
            issues.append(f"section {s.name!r} lies outside the payload; skipped")
            continue
        data = bytes(image.data[start : start + s.raw_size]) if start < skip else b""
        specs.append(pe_rebuild.SectionSpec(s.name, s.virtual_address, data, s.virtual_size, s.characteristics))
    oep = header.opt.address_of_entry_point
    kwargs = {"original_header": bytes(header.blob), "overlay": unpacker.buf[unpacker.pe.overlay_offset :]}
    try:
        return pe_rebuild.rebuild_pe(unpacker.buf, specs, oep, imports, **kwargs), [s.name for s in specs], issues
    except ParseError as exc:
        issues.append(f"section table unusable ({exc}); emitting one flat section")
    flat = pe_rebuild.SectionSpec(
        ".upx", max(rvamin, 0x1000), bytes(image.data), P.align_up(skip, 0x1000), pe_rebuild.DEFAULT_CHARACTERISTICS
    )
    return pe_rebuild.rebuild_pe(unpacker.buf, [flat], oep, imports, **kwargs), [".upx"], issues


def _outcome(func):
    try:
        return func()
    except ParseError as exc:
        return type(exc), str(exc)


@pytest.mark.parametrize("spacing,file_alignment", [(0x1000, 0), (0, None)], ids=["disjoint", "overlapping"])
def test_generic_output_for_small_hostile_tables_is_unchanged(monkeypatch, spacing, file_alignment):
    packed = pb.pack_pe(
        _big_image_pe(0x10000), 15, 0, payload_hook=_stored_table_hook(8, spacing, 1, file_alignment=file_alignment)
    )
    seen = []
    real = PU._PEUnpacker._generic

    def spy(self, image, header, osections, imports, *rest):
        seen.append(_full_copy_reference(self, image, header, osections, imports))
        return real(self, image, header, osections, imports, *rest)

    monkeypatch.setattr(PU._PEUnpacker, "_generic", spy)
    result = unpack(packed.data)
    [(data, names, issues)] = seen
    assert (result.data, result.sections, result.issues) == (data, names, issues)
    assert len(names) == (8 if spacing else 1)


def test_generic_layout_matches_one_full_copy_per_section():
    """Random stored tables: the checked, clamped copies give exactly the old output and messages."""
    packed = packed_pe(False, 8, 0x26).data
    info = detect.detect_upx(packed)
    payload, _ = PU._decompress_payload(packed, P.parse_pe(packed), info.packheader, UnpackOptions(), Monitor(), Messages())
    skip = PU.payload_header_offset(payload)
    blob = payload[skip : skip + P.NT_HEADERS_SIZE_PE32]
    stored = P.parse_section_table(payload, skip + P.NT_HEADERS_SIZE_PE32, PU._Header(blob).nsections)
    rng = random.Random(1234)
    layouts = set()
    for _ in range(300):
        rvamin = rng.choice((0x1000, 0x1000, 0x400, 0))
        size = rng.choice((skip, 0x3000, 0x100, 0))
        image_bytes = (payload[:skip] * 2)[:size]
        sections = []
        for k in range(rng.randint(1, 12)):
            tmpl = stored[k % len(stored)]
            va = rng.choice((
                rvamin + rng.randrange(size + 0x2000),
                rvamin + 0x1000 * k,
                rvamin + rng.choice((0, 0x10, 0x1000)),
                max(0, rvamin - rng.randrange(0x2000)),
                0,
                tmpl.virtual_address,
            ))
            vsize = rng.choice((0, 1, 0x10, 0x1000, rng.randrange(0x5000), tmpl.virtual_size))
            raw = rng.choice((0, 1, 0x1000, size, rng.randrange(0x6000), tmpl.raw_size, 1 << 21))
            sections.append(replace(tmpl, name=f"s{k}", virtual_address=va, virtual_size=vsize, raw_size=raw))
        imports = []
        if rng.random() < 0.3:
            imports = [
                ImportEntry(f"d{k}.dll", ["f", "#3"], rng.choice((0, rvamin + 0x10 * k, rvamin + rng.randrange(0x4000))))
                for k in range(rng.randint(1, 5))
            ]
        # unpack() never has an image larger than the output limit (the payload is capped first).
        opts = UnpackOptions(max_output=rng.choice((1 << 28, max(0x1800, size))))
        unpacker = PU._PEUnpacker(packed, info, opts, Monitor())
        header = PU._Header(blob)
        image = PU._Image(bytearray(image_bytes), rvamin)
        expected = _outcome(lambda: _full_copy_reference(unpacker, image, header, tuple(sections), imports))
        got = _outcome(lambda: unpacker._generic(image, header, tuple(sections), imports, 8, 0, payload))
        if isinstance(got, UnpackResult):
            got = (got.data, got.sections, got.issues)
            layouts.add("flat" if got[1] == [".upx"] else "sections")
        assert got == expected
    assert layouts == {"flat", "sections"}


@pytest.mark.parametrize("spacing,file_alignment", [(0, None), (0x1000, 0)], ids=["overlapping", "disjoint"])
def test_generic_layout_can_be_cancelled(monkeypatch, spacing, file_alignment):
    hook = _stored_table_hook(256, spacing, 1, file_alignment=file_alignment)
    packed = pb.pack_pe(_big_image_pe(ONE_MIB), 15, 0, payload_hook=hook)
    state = {"cancel": False}
    real = PU._PEUnpacker._generic

    def entering(self, *args):
        state["cancel"] = True
        return real(self, *args)

    copied, rebuilt = [], []
    monkeypatch.setattr(PU._PEUnpacker, "_generic", entering)
    monkeypatch.setattr(PU, "SectionSpec", lambda *args: copied.append(args) or pe_rebuild.SectionSpec(*args))
    monkeypatch.setattr(PU, "rebuild_pe", lambda *args, **kwargs: rebuilt.append(args))
    with pytest.raises(CancelledError):
        unpack(packed.data, should_cancel=lambda: state["cancel"])
    assert copied == [] and rebuilt == []  # stopped before the first section copy


def test_generic_copies_never_exceed_the_output_limit():
    # unpack() cannot get here (the image is part of a payload already capped at max_output);
    # a direct call with an image larger than the limit hits the running total instead.
    packed = packed_pe(False, 8, 0x26).data
    info = detect.detect_upx(packed)
    payload, _ = PU._decompress_payload(packed, P.parse_pe(packed), info.packheader, UnpackOptions(), Monitor(), Messages())
    skip = PU.payload_header_offset(payload)
    header = PU._Header(payload[skip : skip + P.NT_HEADERS_SIZE_PE32])
    template = P.parse_section_table(payload, skip + P.NT_HEADERS_SIZE_PE32, header.nsections)[0]
    sections = tuple(
        replace(template, virtual_address=0x1000 * (i + 1), virtual_size=0x1000, raw_size=0x1000) for i in range(3)
    )
    unpacker = PU._PEUnpacker(packed, info, UnpackOptions(max_output=0x1800), Monitor())
    with pytest.raises(LimitError, match="in total"):
        unpacker._generic(PU._Image(bytearray(0x3000), 0x1000), header, sections, [], 8, 0, payload)

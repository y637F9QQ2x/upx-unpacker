from __future__ import annotations

import os
import struct
import time

import pytest

import _pe_builder as pb
from _samples import pe_sample
from upx_unpacker.core import pe as P
from upx_unpacker.core import pe_rebuild
from upx_unpacker.core.errors import CancelledError, LimitError, ParseError
from upx_unpacker.core.imports import ImportEntry
from upx_unpacker.core.pe_rebuild import SectionSpec, build_import_section, rebuild_pe


def _walk_imports(data: bytes):
    """Independent import-directory walker (struct based)."""
    img = P.parse_pe(data)
    thunk = 8 if img.is64 else 4
    flag = 1 << (63 if img.is64 else 31)
    rva, _ = img.optional.directory(P.DIR_IMPORT)
    out = []
    pos = rva
    while True:
        oft, _, _, name, ft = struct.unpack("<IIIII", img.read_rva(pos, 20))
        if not name:
            return out
        names = []
        tpos = oft
        while True:
            value = int.from_bytes(img.read_rva(tpos, thunk), "little")
            iat_value = int.from_bytes(img.read_rva(ft + (tpos - oft), thunk), "little")
            assert value == iat_value  # IAT mirrors the lookup table on disk
            if not value:
                break
            names.append(f"#{value & 0xFFFF}" if value & flag else img.read_cstring_rva(value + 2).decode())
            tpos += thunk
        out.append((img.read_cstring_rva(name).decode(), names, ft))
        pos += 20


def _template(is64=False):
    return pb.build_pe([(".stub", b"\xc3" * 16, pb.CODE)], 0, is64=is64).data


@pytest.mark.parametrize("is64", [False, True])
def test_rebuild_headers_and_layout(is64):
    specs = [
        SectionSpec(".text", 0x1000, b"\x90" * 0x1234, 0x1234, pb.CODE),
        SectionSpec(".data", 0x3000, b"\x01" * 0x10, 0x2000, pb.DATA),
        SectionSpec(".bss", 0x5000, b"", 0x800, 0xC0000080),
    ]
    out = rebuild_pe(_template(is64), specs, 0x1010, [], overlay=b"OVL")
    img = P.parse_pe(out)
    assert img.is64 == is64 and img.number_of_sections == 3
    assert img.optional.address_of_entry_point == 0x1010
    assert img.optional.size_of_image == 0x6000
    assert img.optional.size_of_headers % 0x200 == 0 and img.optional.size_of_headers <= 0x1000
    for section, spec in zip(img.sections, specs):
        assert (section.name, section.virtual_address, section.characteristics) == (
            spec.name, spec.virtual_address, spec.characteristics)
        assert section.raw_pointer % 0x200 == 0 and section.raw_size % 0x200 == 0
        assert img.read_rva(spec.virtual_address, len(spec.data)) == spec.data
    assert img.sections[2].raw_size == 0 and img.sections[2].raw_pointer == 0
    assert img.optional.directory(P.DIR_IMPORT) == (0, 0)
    assert out.endswith(b"OVL")
    assert P.pe_checksum(out, img.optional.checksum_offset) == img.optional.checksum != 0


def test_rebuild_with_imports_in_place_and_new():
    text = bytearray(0x400)
    entries = [
        ImportEntry("KERNEL32.dll", ["LoadLibraryA", "#5", "GetProcAddress"], 0x1100),  # IAT inside .text data
        ImportEntry("USER32.dll", ["MessageBoxA"], 0),  # no original IAT: new one
        ImportEntry("OLE32.dll", ["CoInitialize"], 0x9000),  # IAT outside every section: new one
    ]
    out = rebuild_pe(_template(), [SectionSpec(".text", 0x1000, bytes(text), 0x1000, pb.CODE)], 0x1000, entries)
    walked = _walk_imports(out)
    assert [(dll, names) for dll, names, _ in walked] == [(e.dll, e.names) for e in entries]
    assert walked[0][2] == 0x1100
    img = P.parse_pe(out)
    idata = img.sections[-1]
    assert idata.name == ".idata" and idata.virtual_address == 0x2000
    assert all(idata.contains_rva(ft) for _, _, ft in walked[1:])
    assert img.optional.directory(P.DIR_IAT) == (0, 0)  # mixed placement
    pefile = pytest.importorskip("pefile")
    pe = pefile.PE(data=out)
    assert [e.dll.decode() for e in pe.DIRECTORY_ENTRY_IMPORT] == ["KERNEL32.dll", "USER32.dll", "OLE32.dll"]


def test_iat_directory_when_all_iats_share_a_placement():
    entries = [ImportEntry("a.dll", ["f"], 0), ImportEntry("b.dll", ["g", "h"], 0)]
    data, import_dir, iat_dir, patches = build_import_section(entries, 0x5000, False)
    assert import_dir == (0x5000, 60) and patches == []
    assert iat_dir[0] >= 0x5000 and iat_dir[1] == 4 * 2 + 4 * 3
    spec = SectionSpec(".rdata", 0x1000, bytes(0x100))
    placed = [ImportEntry("a.dll", ["f"], 0x1000), ImportEntry("b.dll", ["g"], 0x1010)]
    _, _, iat_dir, patches = build_import_section(placed, 0x5000, True, [spec])
    assert iat_dir == (0x1000, 0x20) and [p[0] for p in patches] == [0x1000, 0x1010]
    overlapping = [ImportEntry("a.dll", ["f", "g"], 0x1000), ImportEntry("b.dll", ["h"], 0x1008)]
    _, _, _, patches = build_import_section(overlapping, 0x5000, True, [spec])
    assert [p[0] for p in patches] == [0x1000]  # the overlapping second IAT is relocated


def test_rebuild_from_plain_bytes_and_original_header():
    built = pe_sample(False)
    lfanew = struct.unpack_from("<I", built.data, 0x3C)[0]
    header = built.data[lfanew : lfanew + P.NT_HEADERS_SIZE_PE32]
    out = rebuild_pe(built.data, [b"\xcc" * 0x1500, b"\x00" * 0x10], built.entry, [], original_header=header)
    img = P.parse_pe(out)
    assert [s.name for s in img.sections] == [".sect0", ".sect1"]
    assert [s.virtual_address for s in img.sections] == [0x1000, 0x3000]
    assert img.optional.image_base == built.image_base and img.timestamp == 0x5F000000


def test_directory_filtering():
    built = pb.build_pe(
        [(".text", b"\xc3" * 0x100, pb.CODE)], 0,
        extra_dirs={0: (0x1010, 0x20), 2: (0x9000, 0x10), 4: (0x400, 0x100), 5: (0x1000, 8), 11: (0x1000, 8)},
    )
    lfanew = struct.unpack_from("<I", built.data, 0x3C)[0]
    header = built.data[lfanew : lfanew + P.NT_HEADERS_SIZE_PE32]
    out = rebuild_pe(built.data, [SectionSpec(".text", 0x1000, b"\xc3" * 0x100)], 0x1000, [], original_header=header)
    dirs = P.parse_pe(out).optional.data_directories
    assert dirs[0] == (0x1010, 0x20)  # export directory inside the image is kept
    assert dirs[2] == (0, 0)  # resource directory outside SizeOfImage is dropped
    assert dirs[4] == dirs[5] == dirs[11] == (0, 0)  # certificate, relocations, bound imports cleared


def test_invalid_section_tables():
    template = _template()
    with pytest.raises(ParseError, match="overlaps"):
        rebuild_pe(template, [SectionSpec("a", 0x1000, bytes(0x2000), 0x2000), SectionSpec("b", 0x1800, b"x")], 0, [])
    with pytest.raises(ParseError, match="virtual address"):
        rebuild_pe(template, [SectionSpec("a", 0, b"x")], 0, [])
    with pytest.raises(ParseError, match="entry point"):
        rebuild_pe(template, [SectionSpec("a", 0x1000, b"x")], -1, [])
    low = [SectionSpec(f"s{i}", 0x100 * (i + 1), b"x", 0x100) for i in range(4)]
    with pytest.raises(ParseError, match="does not fit"):
        rebuild_pe(template, low, 0x100, [])
    with pytest.raises(TypeError):
        rebuild_pe(template, ["text"], 0, [])  # type: ignore[list-item]


@pytest.mark.parametrize("rva", [0xFFFFF000, 0xFFFFFFFF, 0x80000000, 0x20000000])
def test_sections_ending_beyond_the_image_limit(rva):
    # With imports the new import section would start above 4 GiB (this raised OverflowError).
    spec = SectionSpec(".a", rva, b"x", 0x10000)
    with pytest.raises(LimitError, match="SizeOfImage"):
        rebuild_pe(_template(), [spec], 0, [ImportEntry("k.dll", ["f"], 0)])
    with pytest.raises(LimitError, match="SizeOfImage"):
        rebuild_pe(_template(), [spec], 0, [])


def test_data_longer_than_room_is_trimmed():
    specs = [SectionSpec("a", 0x1000, b"\x11" * 0x1800, 0x800), SectionSpec("b", 0x2000, b"\x22")]
    img = P.parse_pe(rebuild_pe(_template(), specs, 0x1000, []))
    assert img.sections[0].virtual_size == 0x1000
    assert img.read_rva(0x1000, 0x1000) == b"\x11" * 0x1000 and img.read_rva(0x2000, 1) == b"\x22"


def test_in_place_iat_patches_copy_each_section_once():
    # 4096 IATs in one 32 MiB section: one copy of the section per patch took minutes.
    entries = [ImportEntry(f"D{k:05d}.dll", ["f"], 0x1000 + 16 * k) for k in range(4096)]
    spec = SectionSpec(".text", 0x1000, bytes(32 << 20), 32 << 20, pb.CODE)
    start = time.process_time()
    out = rebuild_pe(_template(), [spec], 0x1000, entries)
    if os.environ.get("UPX_UNPACKER_PERF"):
        assert time.process_time() - start < 30.0  # CPU time: an algorithmic bound, not a benchmark
    walked = _walk_imports(out)
    assert [(dll, names, ft) for dll, names, ft in walked] == [(e.dll, ["f"], e.iat_rva) for e in entries]


def test_in_place_iat_patches_replace_the_section_data_once(monkeypatch):
    writes = []

    class CountingSpec(SectionSpec):
        def __setattr__(self, field, value):
            if field == "data" and self.name == ".text":
                writes.append(len(value))
            super().__setattr__(field, value)

    monkeypatch.setattr(pe_rebuild, "SectionSpec", CountingSpec)
    text = CountingSpec(".text", 0x1000, bytes(0x10000), 0x10000, pb.CODE)
    entries = [ImportEntry(f"D{k:05d}.dll", ["f"], 0x1000 + 16 * k) for k in range(4096)]
    del writes[:]
    out = rebuild_pe(_template(), [text], 0x1000, entries)
    assert writes == [0x10000, 0x10000]  # laid out, then patched once (not once per DLL)
    assert [ft for _, _, ft in _walk_imports(out)] == [e.iat_rva for e in entries]


def test_rebuild_pe_polls_cancellation():
    spec = SectionSpec(".text", 0x1000, bytes(0x4000), 0x4000, pb.CODE)
    entries = [ImportEntry(f"D{k:03d}.dll", ["Sleep"], 0x1000 + 16 * k) for k in range(600)]
    with pytest.raises(CancelledError) as caught:
        rebuild_pe(_template(), [spec], 0x1000, entries, should_cancel=lambda: True)
    assert not isinstance(caught.value, ParseError)  # a fallback on ParseError must not swallow it
    calls = []
    polled = rebuild_pe(_template(), [spec], 0x1000, entries, should_cancel=lambda: calls.append(1) or False)
    assert len(calls) == 3  # every 256 in-place IATs
    assert polled == rebuild_pe(_template(), [spec], 0x1000, entries)


def test_minimal_dos_header_fallback():
    template = bytearray(_template())
    struct.pack_into("<I", template, 0x3C, 0x80)
    out = rebuild_pe(bytes(template), [SectionSpec("a", 0x1000, b"x")], 0x1000, [])
    assert P.parse_pe(out).e_lfanew == 0x80
    big_stub = pb.build_pe([(".t", b"\xc3", pb.CODE)], 0).data
    img = P.parse_pe(big_stub)
    assert img.e_lfanew == 0x80

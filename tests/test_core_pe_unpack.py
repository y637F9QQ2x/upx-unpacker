"""PE unpacking internals: relocations, resources, exports, imports, layout and recovery paths."""

from __future__ import annotations

import struct

import pytest

import _pe_builder as pb
from _corpus import BY_NAME, load, normalized_hash
from _samples import packed_pe, pe_sample
from upx_unpacker.core import pe as P
from upx_unpacker.core import pe_unpack as PU
from upx_unpacker.core.detect import detect_upx
from upx_unpacker.core.errors import LimitError, ParseError, TruncatedError
from upx_unpacker.core.filters import stub_filter_hint
from upx_unpacker.core.report import unpack_status
from upx_unpacker.core.results import Messages, Monitor
from upx_unpacker.core.unpack import UnpackOptions, unpack

CORPUS = BY_NAME


def corpus(name):
    return load(CORPUS[name])


# ---------------------------------------------------------------------------
# Relocations
# ---------------------------------------------------------------------------


def test_decode_relocs_known_stream():
    # deltas: 0x14 (pos 0x10), 0xF0|0x01 + 0x2345 = 0x12345 (pos 0x12355), 0xF0 00 00 + le32 0x01000000.
    stream = b"\x14" + b"\xf1\x45\x23" + b"\xf0\x00\x00" + struct.pack("<I", 0x01000000) + b"\x00"
    positions, end = PU.decode_relocs(b"\xee" * 3 + stream, 3, 0x2000000)
    assert positions == [0x10, 0x12355, 0x1012355] and end == 3 + len(stream)


@pytest.mark.parametrize(
    "stream,error,match",
    [
        (b"", TruncatedError, "runs past"),
        (b"\x14", TruncatedError, "runs past"),
        (b"\xf1\x00", TruncatedError, "truncated"),
        (b"\xf0\x00\x00\x01\x00", TruncatedError, "truncated"),
        (b"\x08\x02\x00", ParseError, "overlapping"),
        (b"\x80\x00", ParseError, "outside the image"),
    ],
)
def test_decode_relocs_errors(stream, error, match):
    with pytest.raises(error, match=match):
        PU.decode_relocs(stream, 0, 0x40)


def test_build_reloc_table_matches_the_pe_format():
    table = PU.build_reloc_table([(0x1010, 3), (0x1008, 3), (0x1010, 3), (0x2FFC, 3), (0x3000, 10), (0x1100, 2)])
    # Page 0x1000: three entries + one padding entry -> 8 + 4 * 2 = 16 bytes.
    assert table[:16] == struct.pack("<II", 0x1000, 16) + struct.pack("<HHHH", 0x3008, 0x3010, 0x2100, 0)
    assert table[16:28] == struct.pack("<II", 0x2000, 12) + struct.pack("<HH", 0x3FFC, 0)
    assert table[28:] == struct.pack("<II", 0x3000, 12) + struct.pack("<HH", 0xA000, 0)
    assert PU.build_reloc_table([]) == b""


def test_relocation_rebuild_on_real_files_matches_the_original():
    for name in ("w32_exe.exe__5.3.1__def", "w64_dll.dll__4.2.4__nrv2d"):
        result = unpack(corpus(name))
        img = P.parse_pe(result.data)
        rva, size = img.optional.directory(P.DIR_BASERELOC)
        table = img.read_rva(rva, size)
        assert size == len(table) and struct.unpack_from("<I", table, 4)[0] <= size
        assert any(r.startswith("base relocations") for r in result.restored)


def test_stripped_relocations_stay_stripped():
    result = unpack(corpus("w32_fixed.exe__4.2.4__def"))
    img = P.parse_pe(result.data)
    assert img.optional.directory(P.DIR_BASERELOC) == (0, 0)
    assert img.characteristics & PU.RELOCS_STRIPPED


# ---------------------------------------------------------------------------
# Resources and exports (synthetic packed views)
# ---------------------------------------------------------------------------


def _resource_dir(rva, leaves, *, names=False):
    """A three-level directory: type 14 (icon group) and 16 (version), one name each, one language."""
    blob = bytearray()
    root = struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 2)
    blob += root + bytes(16)
    offsets = {}

    def dir_with(entries):
        start = len(blob)
        blob.extend(struct.pack("<IIHHHH", 0, 0, 0, 0, 0, len(entries)) + bytes(8 * len(entries)))
        return start

    type_dirs = []
    for type_id in (14, 16):
        type_dirs.append((type_id, dir_with([1])))
    name_dirs = []
    for _, tdir in type_dirs:
        name_dirs.append(dir_with([1]))
    leaf_offsets = []
    for index, (data_rva, size) in enumerate(leaves):
        leaf_offsets.append(len(blob))
        blob.extend(struct.pack("<IIII", data_rva, size, 0, 0))
    name_blob = len(blob)
    blob.extend(struct.pack("<H", 3) + "ABC".encode("utf-16-le"))
    struct.pack_into("<II", blob, 16, (name_blob | 0x80000000) if names else 14, type_dirs[0][1] | 0x80000000)
    struct.pack_into("<II", blob, 24, 16, type_dirs[1][1] | 0x80000000)
    for (type_id, tdir), ndir in zip(type_dirs, name_dirs):
        struct.pack_into("<II", blob, tdir + 16, 1, ndir | 0x80000000)
    for ndir, leaf in zip(name_dirs, leaf_offsets):
        struct.pack_into("<II", blob, ndir + 16, 0x409, leaf)
    offsets["leaves"] = leaf_offsets
    return bytes(blob), offsets


def test_resource_tree_build_round_trips_the_directory():
    base = 0x5000
    blob, _ = _resource_dir(base, [(base + 0x200, 6), (base + 0x300, 12)], names=True)
    built = pb.build_pe([(".rsrc", blob.ljust(0x400, b"\x00"), pb.DATA)], 0)
    img = P.parse_pe(built.data)
    rva = img.sections[0].virtual_address
    blob, _ = _resource_dir(rva, [(rva + 0x200, 6), (rva + 0x300, 12)], names=True)
    built = pb.build_pe([(".rsrc", blob.ljust(0x400, b"\x00"), pb.DATA)], 0)
    tree = PU._ResourceTree(P.parse_pe(built.data), rva, 0x400)
    assert [leaf.type_id for leaf in tree.leaves] == [0x80000000 | (len(blob) - 8), 16]
    # root (16 + 2 entries) + 2 type and 2 name directories (16 + 1 entry) + 2 leaves, then "ABC" (2 + 6).
    assert (tree.dsize, tree.ssize, tree.dirsize) == (160, 8, 168)
    rebuilt = tree.build()
    reparsed = PU._ResourceTree(P.parse_pe(pb.build_pe([(".rsrc", rebuilt.ljust(0x400, b"\x00"), pb.DATA)], 0).data),
                                rva, 0x400)
    assert [(l.offset, l.size) for l in reparsed.leaves] == [(l.offset, l.size) for l in tree.leaves]


def test_resource_tree_errors():
    rva = 0x1000
    empty = struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 0)
    img = P.parse_pe(pb.build_pe([(".rsrc", empty.ljust(0x200, b"\x00"), pb.DATA)], 0).data)
    with pytest.raises(ParseError, match="empty resource directory"):
        PU._ResourceTree(img, rva, 0x200)
    bad = struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + struct.pack("<II", 1, 0x20)  # level 0 entry without subdir bit
    img = P.parse_pe(pb.build_pe([(".rsrc", bad.ljust(0x200, b"\x00"), pb.DATA)], 0).data)
    with pytest.raises(ParseError, match="unsupported resource structure"):
        PU._ResourceTree(img, rva, 0x200)
    with pytest.raises(ParseError, match="corrupted resources"):
        PU._ResourceTree(img, rva, 8)


def test_export_rebuild_relocates_every_table():
    exp_rva = 0x1000
    names = [b"alpha", b"beta"]
    forward = b"OTHER.func"
    table = bytearray(40)
    funcs = exp_rva + 40
    nameptrs = funcs + 12
    ords = nameptrs + 8
    strings = ords + 4
    pool = bytearray(b"lib.dll\x00")
    name_rvas = []
    for n in names:
        name_rvas.append(strings + len(pool))
        pool += n + b"\x00"
    fwd_rva = strings + len(pool)
    pool += forward + b"\x00"
    struct.pack_into("<IIHHIIIIIII", table, 0, 0, 0, 0, 0, strings, 1, 3, 2, funcs, nameptrs, ords)
    body = table + struct.pack("<III", 0x2000, fwd_rva, 0x2010) + struct.pack("<II", *name_rvas)
    body += struct.pack("<HH", 0, 2) + pool
    img = P.parse_pe(pb.build_pe([(".edata", bytes(body).ljust(0x200, b"\x00"), pb.DATA)], 0).data)
    out = PU._rebuild_exports(img, exp_rva, len(body), 0x8000)
    assert struct.unpack_from("<I", out, 12)[0] > 0x8000  # name RVA rebased
    funcs_new = struct.unpack_from("<I", out, 28)[0] - 0x8000
    assert struct.unpack_from("<III", out, funcs_new) [0] == 0x2000
    fwd_new = struct.unpack_from("<III", out, funcs_new)[1] - 0x8000
    assert out[fwd_new : fwd_new + len(forward)] == forward  # forwarder string moved too
    ords_new = struct.unpack_from("<I", out, 36)[0] - 0x8000
    assert out[ords_new : ords_new + 4] == struct.pack("<HH", 0, 2)
    with pytest.raises(ParseError, match="name RVA"):
        PU._rebuild_exports(img, exp_rva, 8, 0x8000)
    huge = bytearray(body)
    struct.pack_into("<I", huge, 20, 1 << 21)
    img2 = P.parse_pe(pb.build_pe([(".edata", bytes(huge).ljust(0x200, b"\x00"), pb.DATA)], 0).data)
    with pytest.raises(LimitError):
        PU._rebuild_exports(img2, exp_rva, len(body), 0x8000)
    outside = bytearray(body)
    struct.pack_into("<I", outside, 28, 0x7000)
    img3 = P.parse_pe(pb.build_pe([(".edata", bytes(outside).ljust(0x200, b"\x00"), pb.DATA)], 0).data)
    with pytest.raises(ParseError, match="outside the export directory"):
        PU._rebuild_exports(img3, exp_rva, len(body), 0x8000)
    stray = bytearray(body)
    struct.pack_into("<I", stray, nameptrs - exp_rva, 0x7000)
    img4 = P.parse_pe(pb.build_pe([(".edata", bytes(stray).ljust(0x200, b"\x00"), pb.DATA)], 0).data)
    with pytest.raises(ParseError, match="export name"):
        PU._rebuild_exports(img4, exp_rva, len(body), 0x8000)


# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------


def _import_fixture():
    """A packed import area (DLL names + one kernel32 thunk) and a compressed table using all entry kinds."""
    area = bytearray(0x100)
    area[0x10:0x1D] = b"KERNEL32.DLL\x00"
    area[0x20:0x2A] = b"USER32.dll\x00"
    struct.pack_into("<I", area, 0x40, (1 << 31) | 39)  # thunk with the ordinal flag
    struct.pack_into("<I", area, 0x44, 0x1234)  # thunk without it
    img = P.parse_pe(pb.build_pe([(".imp", bytes(area), pb.DATA)], 0).data)
    table = struct.pack("<II", 0x10, 0x100) + b"\x01ExitProcess\x00" + b"\xfe" + struct.pack("<I", 0x40) + b"\xff"
    table += struct.pack("<H", 7) + b"\x00"
    table += struct.pack("<II", 0x20, 0x180) + b"\x01MessageBoxA\x00\x00" + struct.pack("<I", 0)
    return img, table


def test_compressed_imports_with_kernel32_ordinal_thunks():
    img, table = _import_fixture()
    image = PU._Image(bytearray(table + bytes(0x400)), 0x1000)
    dlls = PU._parse_imports(image, 0, img, 0x1000, 4, 1 << 31, Messages())
    entries = PU._import_entries(dlls, 0x1000, 1 << 31)
    assert [(e.dll, e.names, e.iat_rva) for e in entries] == [
        ("KERNEL32.DLL", ["ExitProcess", "#39", "#7"], 0x1100),
        ("USER32.dll", ["MessageBoxA"], 0x1180),
    ]
    bad = table.replace(b"\xfe" + struct.pack("<I", 0x40), b"\xfe" + struct.pack("<I", 0x44))
    flagged = PU._import_entries(PU._parse_imports(PU._Image(bytearray(bad + bytes(64)), 0x1000), 0, img, 0x1000, 4,
                                                   1 << 31, Messages()), 0x1000, 1 << 31)
    assert flagged[0].names[1] == "#thunk:0x1234"


@pytest.mark.parametrize("cut", [2, 6, 9, 14, 19, 22])
def test_compressed_import_truncation(cut):
    img, table = _import_fixture()
    with pytest.raises(ParseError):
        PU._parse_imports(PU._Image(bytearray(table[:cut]), 0x1000), 0, img, 0x1000, 4, 1 << 31, Messages())


def test_compressed_import_name_errors():
    img, table = _import_fixture()
    nameless = struct.pack("<II", 0x30, 0x100) + b"\x00" + bytes(4)  # points at an empty string
    with pytest.raises(ParseError, match="empty DLL name"):
        PU._parse_imports(PU._Image(bytearray(nameless), 0x1000), 0, img, 0x1000, 4, 1 << 31, Messages())
    unterminated = struct.pack("<II", 0x10, 0x100) + b"\x01" + b"A" * 5000
    with pytest.raises(TruncatedError, match="unterminated"):
        PU._parse_imports(PU._Image(bytearray(unterminated), 0x1000), 0, img, 0x1000, 4, 1 << 31, Messages())


def test_restore_imports_into_a_names_area():
    img, table = _import_fixture()
    image = PU._Image(bytearray(0x400), 0x1000)
    dlls = PU._parse_imports(PU._Image(bytearray(table + bytes(64)), 0x1000), 0, img, 0x1000, 4, 1 << 31, Messages())
    PU._restore_imports(image, dlls, 0x1200, 0x1280, 4, 1 << 31, set_oft=True)
    desc = image.read(0x1200, 40)
    oft, _, _, name, iat = struct.unpack_from("<IIIII", desc, 0)
    assert (oft, name, iat) == (0x1100, 0x1280, 0x1100)
    assert image.read(0x1280, 13) == b"KERNEL32.DLL\x00"
    first = struct.unpack_from("<I", image.data, 0x100)[0]
    assert image.read(first + 2, 12) == b"ExitProcess\x00"
    assert struct.unpack_from("<III", image.data, 0x104) == ((1 << 31) | 39, (1 << 31) | 7, 0)
    with pytest.raises(TruncatedError):
        PU._restore_imports(PU._Image(bytearray(0x100), 0x1000), dlls, 0x1200, 0x1280, 4, 1 << 31, set_oft=False)


# ---------------------------------------------------------------------------
# End-to-end recovery paths on real files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", [n for n, e in CORPUS.items() if e["container"] == "pe"])
@pytest.mark.parametrize("fill", [b"\x00", b"\xa5"])
def test_real_files_without_a_packheader(name, fill):
    data = bytearray(corpus(name))
    ph = detect_upx(bytes(data)).packheader
    data[ph.offset : ph.offset + 32] = fill * 32
    result = unpack(bytes(data))
    entry = CORPUS[name]
    assert normalized_hash(result.data, entry["normalize"]) == entry["expected_sha256"]
    assert any("by probing" in note for note in result.notes)
    assert any("detected filter" in note for note in result.notes)
    # The exact id is recovered (0x11 is not mistaken for 0x13, 0x25 not for 0x26), and flagged as a guess.
    assert result.filter_id == ph.filter_id
    assert result.filter_guessed and result.complete
    assert unpack_status(result) == "complete, filter guessed"


def test_filter_from_the_packheader_is_not_a_guess():
    result = unpack(corpus("w32_exe.exe__5.3.1__f11"))
    assert result.filter_id == 0x11 and not result.filter_guessed
    assert unpack_status(result) == "complete"


def test_single_opcode_loader_loops_of_real_files():
    """The i386 loaders of the corpus name their filter family exactly."""
    expected = {0x11: (0x14, 0x11), 0x12: (0x15, 0x12), 0x14: (0x14, 0x11), 0x25: (0x25,), 0x26: (0x26,), 0x46: (0x46,)}
    seen = set()
    for name, entry in CORPUS.items():
        if entry["format"] != "win32/pe":
            continue
        packed = corpus(name)
        info = detect_upx(packed)
        unpacker = PU._PEUnpacker(packed, info, UnpackOptions(), Monitor())
        hint = stub_filter_hint(unpacker._loader_code(), unpacker.pe.machine)
        fid = info.packheader.filter_id
        assert hint.confirmed and hint.candidates == expected[fid], name
        assert (hint.cto8 is not None) == (fid in (0x25, 0x26, 0x46)), name
        if hint.cto8 is not None:
            assert hint.cto8 == info.packheader.filter_cto, name
        seen.add(fid)
    assert {0x11, 0x12, 0x25, 0x26} <= seen


def test_unrecognised_loader_code_still_finds_a_marker_filter(monkeypatch):
    data = bytearray(corpus("w32_exe.exe__5.3.1__def"))
    ph = detect_upx(bytes(data)).packheader
    data[ph.offset : ph.offset + 32] = bytes(32)
    monkeypatch.setattr(PU._PEUnpacker, "_loader_code", lambda self: b"\x90" * 64)  # a modified loader
    result = unpack(bytes(data))
    assert result.filter_id == 0x26 and result.filter_guessed
    assert normalized_hash(result.data, ["checksum"]) == CORPUS["w32_exe.exe__5.3.1__def"]["expected_sha256"]


def test_tampered_sizes_are_probed_for_every_method():
    original = pe_sample(False).data
    reference = unpack(packed_pe(False, 8, 0x26).data).data
    for method in (2, 8, 14, 15):
        result = unpack(pb.pack_pe(original, method, 0x26, bad_sizes=True).data)
        assert result.method == method and result.data == reference
        assert any("probing the stream" in note for note in result.notes)


def test_payload_trimming_rejects_garbage():
    assert PU._trim_payload(b"no header here") is None
    assert not PU._plausible_payload_end(b"short", 4)
    assert PU._looks_exact(b"\x00" * 8, 100) is False


def test_generic_layout_is_used_when_the_reference_layout_does_not_fit(monkeypatch):
    packed = corpus("w32_exe.exe__5.3.1__def")
    reference = unpack(packed)
    monkeypatch.setattr(PU._PEUnpacker, "_write", lambda self, *args: None)
    result = unpack(packed)
    assert not result.reference_layout and result.complete
    img, ref = P.parse_pe(result.data), P.parse_pe(reference.data)
    code = ref.sections[0]  # the code section does not hold the import tables
    assert img.read_rva(code.virtual_address, code.raw_size) == ref.read_rva(code.virtual_address, code.raw_size)
    assert [s.name for s in img.sections][-1] == ".idata"  # the imports get a new section
    assert [(e.dll, e.names) for e in result.imports] == [(e.dll, e.names) for e in reference.imports]


def test_import_write_back_failure_falls_back(monkeypatch):
    packed = corpus("w32_exe.exe__5.3.1__def")

    def fail(*args, **kwargs):
        raise TruncatedError("descriptor area outside the image")

    monkeypatch.setattr(PU, "_restore_imports", fail)
    result = unpack(packed)
    assert not result.reference_layout
    assert any("could not be written back in place" in note for note in result.notes)
    names = {e.dll.lower() for e in result.imports}
    assert {"kernel32.dll", "user32.dll", "ws2_32.dll"} <= names


def test_write_rejects_unusable_layouts():
    packed = corpus("w32_exe.exe__5.3.1__def")
    info = detect_upx(packed)
    unpacker = PU._PEUnpacker(packed, info, UnpackOptions(), PU.Monitor())
    payload, _ = PU._decompress_payload(packed, unpacker.pe, info.packheader, UnpackOptions(), PU.Monitor(), Messages())
    skip = PU.payload_header_offset(payload)
    header = PU._Header(payload[skip : skip + P.NT_HEADERS_SIZE_PE32])
    sections = P.parse_section_table(payload, skip + P.NT_HEADERS_SIZE_PE32, header.nsections)
    table = payload[skip + P.NT_HEADERS_SIZE_PE32 : skip + P.NT_HEADERS_SIZE_PE32 + 40 * len(sections)]
    image = PU._Image(bytearray(payload[:skip]), sections[0].virtual_address)
    assert unpacker._write(image, header, table, sections, False, b"") is not None
    bad_fa = PU._Header(bytes(header.blob))
    bad_fa.set_u32(24 + 36, 0x300)
    bad_fa.opt = P.parse_nt_headers(bytes(bad_fa.blob))[5]
    assert unpacker._write(image, bad_fa, table, sections, False, b"") is None
    from dataclasses import replace

    shifted = (sections[0], replace(sections[1], raw_pointer=sections[1].raw_pointer + 0x200)) + sections[2:]
    assert unpacker._write(image, header, table, shifted, False, b"") is None
    no_raw = tuple(replace(s, raw_pointer=0) for s in sections)
    assert unpacker._write(image, header, table, no_raw, False, b"") is None
    early = (replace(sections[0], raw_pointer=0x10),) + sections[1:]
    assert unpacker._write(image, header, table, early, False, b"") is None
    exact_gaps = unpacker._write(image, header, table, sections, True, b"")
    assert exact_gaps is None  # the exact layout needs the stored gaps
    unpacker.buf = packed[:0x30]
    assert unpacker._write(image, header, table, sections, False, b"") is None
    assert any("unusable" in n or "invalid" in n or "overlap" in n for n in unpacker.msgs.notes)


def test_section_bytes_are_padded_and_bounded():
    packed = corpus("w32_exe.exe__5.3.1__def")
    info = detect_upx(packed)
    unpacker = PU._PEUnpacker(packed, info, UnpackOptions(max_output=0x100), PU.Monitor())
    image = PU._Image(bytearray(16), 0x1000)
    section = P.Section(".x", 0x10, 0x1000, 0x20, 0x400, 0)
    assert unpacker._section_bytes(image, section, 0x40) == bytes(16) + bytes(0x30)
    below = P.Section(".y", 0x10, 0x800, 0x20, 0x400, 0)
    assert unpacker._section_bytes(image, below, 8) == bytes(8)
    with pytest.raises(LimitError):
        unpacker._section_bytes(image, section, 0x1000)


def test_missing_import_and_resource_information_is_reported():
    packed = corpus("w32_exe.exe__5.3.1__def")
    info = detect_upx(packed)
    unpacker = PU._PEUnpacker(packed, info, UnpackOptions(), PU.Monitor())
    payload, _ = PU._decompress_payload(packed, unpacker.pe, info.packheader, UnpackOptions(), PU.Monitor(), Messages())
    skip = PU.payload_header_offset(payload)
    header = PU._Header(payload[skip : skip + P.NT_HEADERS_SIZE_PE32])
    image = PU._Image(bytearray(payload[:skip]), 0x1000)
    end = len(payload) - 4
    assert unpacker._resources(image, header, payload, end - 1, end) == end - 1
    assert any("resource information is missing" in i for i in unpacker.msgs.issues)
    ext = unpacker._relocs(image, header, payload, end - 2, end, 0, False, 0)
    assert ext == end - 2 and any("compressed relocations are missing" in i for i in unpacker.msgs.issues)
    eight = PU._Header(bytes(header.blob))
    rva = header.directory(P.DIR_BASERELOC)[0]
    eight.set_directory(P.DIR_BASERELOC, rva, 8)
    assert unpacker._relocs(image, eight, payload, 0, end, 0, False, 0) == 0
    assert image.read(rva, 8) == b"\x00\x00\x00\x00\x08\x00\x00\x00"
    far = PU._Header(bytes(header.blob))
    far.set_directory(P.DIR_BASERELOC, 0x7FFF0000, 8)
    unpacker._relocs(image, far, payload, 0, end, 0, False, 0)
    assert any("outside the image" in i for i in unpacker.msgs.issues)


def test_reloc_and_export_failures_become_issues():
    packed = corpus("w32_dll.dll__5.3.1__def")
    info = detect_upx(packed)
    unpacker = PU._PEUnpacker(packed, info, UnpackOptions(), PU.Monitor())
    payload, _ = PU._decompress_payload(packed, unpacker.pe, info.packheader, UnpackOptions(), PU.Monitor(), Messages())
    skip = PU.payload_header_offset(payload)
    header = PU._Header(payload[skip : skip + P.NT_HEADERS_SIZE_PE32])
    image = PU._Image(bytearray(payload[:skip]), 0x1000)
    end = len(payload) - 4
    broken = bytearray(payload)
    struct.pack_into("<I", broken, end - 7, 0x7FFFFFF0)  # crelocs (before big_relocs and icondir_count)
    unpacker._relocs(image, header, bytes(broken), end - 7, end, 2, False, 0)
    assert any("could not be decoded" in i for i in unpacker.msgs.issues)
    moved = PU._Header(bytes(header.blob))
    moved.set_directory(P.DIR_EXPORT, 0x7FFFF000, 0x100)
    unpacker._exports(image, moved)
    assert any("export directory not rebuilt" in i for i in unpacker.msgs.issues)
    unpacker.pe = P.parse_pe(pb.build_pe([(".t", b"\xc3" * 16, pb.CODE)], 0).data)
    unpacker._exports(image, moved)
    assert any("not found in the packed file" in i for i in unpacker.msgs.issues)


def test_loader_code_window():
    packed = corpus("w32_exe.exe__5.3.1__def")
    unpacker = PU._PEUnpacker(packed, detect_upx(packed), UnpackOptions(), PU.Monitor())
    assert b"\x80\x3f" in unpacker._loader_code()
    single = pb.build_pe([(".t", b"\xc3" * 16, pb.CODE)], 0).data
    unpacker.pe = P.parse_pe(single)
    assert unpacker._loader_code() == b""


def _unpacker_and_payload(name):
    packed = corpus(name)
    info = detect_upx(packed)
    unpacker = PU._PEUnpacker(packed, info, UnpackOptions(), PU.Monitor())
    payload, _ = PU._decompress_payload(packed, unpacker.pe, info.packheader, UnpackOptions(), PU.Monitor(), Messages())
    skip = PU.payload_header_offset(payload)
    size = P.NT_HEADERS_SIZE_PE32_PLUS if payload[skip + 24 : skip + 26] == b"\x0b\x02" else P.NT_HEADERS_SIZE_PE32
    header = PU._Header(payload[skip : skip + size])
    sections = P.parse_section_table(payload, skip + size, header.nsections)
    return packed, unpacker, payload, header, PU._Image(bytearray(payload[:skip]), sections[0].virtual_address)


def test_sixteen_bit_relocation_lists():
    _, unpacker, _, header, image = _unpacker_and_payload("w32_exe.exe__5.3.1__def")
    rvamin = image.rvamin
    stream_at = 0x400
    image.data[stream_at : stream_at + 2] = b"\x14\x00"  # one HIGHLOW fixup at rvamin + 0x10
    image.data[stream_at + 2 : stream_at + 18] = struct.pack("<IIII", 0x20, 0, 0x30, 0)  # LOW list, HIGH list
    image.data[0x10:0x14] = struct.pack(">I", 0x1234)  # stored byte swapped, minus ImageBase + rvamin
    extra = struct.pack("<IB", stream_at, 6) + b"\x00\x00"
    unpacker._relocs(image, header, extra + b"\x00" * 4, 0, len(extra), 0, False, 0)
    rva, size = header.directory(P.DIR_BASERELOC)
    table = image.read(rva, size)
    count = (struct.unpack_from("<I", table, 4)[0] - 8) // 2
    entries = sorted(struct.unpack_from("<H", table, 8 + 2 * k)[0] for k in range(count))
    assert struct.unpack_from("<I", table, 0)[0] == rvamin
    assert [e for e in entries if e] == [0x1030, 0x2020, 0x3010]  # HIGH 0x30, LOW 0x20, HIGHLOW 0x10
    assert struct.unpack_from("<I", image.data, 0x10)[0] == 0x1234 + header.opt.image_base + rvamin
    image.data[-3:] = b"\x00\x00\x00"
    truncated = struct.pack("<IB", len(image.data) - 3, 2)
    unpacker._relocs(image, header, truncated + b"\x00" * 4, 0, len(truncated), 0, False, 0)
    assert any("could not be decoded" in i for i in unpacker.msgs.issues)


def test_relocation_table_that_does_not_fit():
    _, unpacker, payload, header, image = _unpacker_and_payload("w32_exe.exe__5.3.1__def")
    end = len(payload) - 4
    moved = PU._Header(bytes(header.blob))
    moved.set_directory(P.DIR_BASERELOC, image.rvamin + len(image.data) - 4, 0x100)
    unpacker._relocs(image, moved, payload, end - 7, end, 2, False, 0)
    assert any("does not fit at its original RVA" in i for i in unpacker.msgs.issues)


def _replace_dir(img, index, value):
    from dataclasses import replace

    dirs = list(img.optional.data_directories)
    dirs[index] = value
    return replace(img, optional=replace(img.optional, data_directories=tuple(dirs)))


def test_resource_restore_problems_are_issues():
    packed, unpacker, payload, header, image = _unpacker_and_payload("w32_exe.exe__5.3.1__def")
    end = len(payload) - 4
    p_rva, _ = unpacker.pe.optional.directory(P.DIR_RESOURCE)
    tree = PU._ResourceTree(unpacker.pe, p_rva, 0x10000)
    leaf = next(item for item in tree.leaves if item.offset > p_rva)
    data = bytearray(packed)
    pos = data.find(leaf.data)
    struct.pack_into("<I", data, pos + 4, 0x7FFFF)  # size far beyond the section
    broken = PU._PEUnpacker(bytes(data), detect_upx(bytes(data)), UnpackOptions(), PU.Monitor())
    broken._resources(image, header, payload, end - 2, end)
    assert any("resources not restored" in i for i in broken.msgs.issues)
    other = P.parse_pe(pb.build_pe([(".t", b"\xc3" * 16, pb.CODE), (".r", b"\x00" * 64, pb.DATA)], 0).data)
    unpacker.pe = _replace_dir(other, P.DIR_RESOURCE, (0x1000, 0x40))
    unpacker._resources(image, PU._Header(bytes(header.blob)), payload, end - 2, end)
    assert any("not in the last section" in i for i in unpacker.msgs.issues)


def test_imports_before_a_damaged_entry_are_kept(monkeypatch):
    _, unpacker, _, _, _ = _unpacker_and_payload("w32_exe.exe__5.3.1__def")
    names = {1: b"KERNEL32.dll", 2: b"USER32.dll"}
    monkeypatch.setattr(PU, "_packed_cstring", lambda pe, rva: names[rva - unpacker.pe.optional.directory(P.DIR_IMPORT)[0]])
    table = struct.pack("<II", 1, 0x10) + b"\x01Sleep\x00" + b"\xff\x05\x00" + b"\x00"
    table += struct.pack("<II", 2, 0x20) + b"\x01MessageBoxA"  # name never terminated
    image = PU._Image(bytearray(table), 0x1000)
    dlls, entries = unpacker._imports(image, 0, 4, 0x80000000)
    assert [e.dll for e in entries] == ["KERNEL32.dll"] and entries[0].names == ["Sleep", "#5"]
    assert entries[0].iat_rva == 0x1010 and len(dlls) == 1
    assert any("damaged after 1 DLL(s)" in i and "only those DLLs were restored" in i for i in unpacker.msgs.issues)

"""PE unpacking internals: relocations, resources, exports, imports, layout and recovery paths."""

from __future__ import annotations

import random
import struct

import pytest

import _pe_builder as pb
from _samples import IMPORTS, packed_pe, pe_sample, pe_with_relocs
from upx_unpacker.core import filters as F
from upx_unpacker.core import pe as P
from upx_unpacker.core import pe_unpack as PU
from upx_unpacker.core.detect import detect_upx
from upx_unpacker.core.errors import CancelledError, LimitError, ParseError, TruncatedError, UnsupportedError
from upx_unpacker.core.report import unpack_status
from upx_unpacker.core.results import Messages, Monitor
from upx_unpacker.core.unpack import UnpackOptions, unpack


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


def test_build_reloc_table_with_a_separate_main_list_is_identical():
    rng = random.Random(7)
    for _ in range(300):
        small = [(rng.randrange(1 << 20), rng.choice((PU.REL_HIGH, PU.REL_LOW))) for _ in range(rng.randrange(40))]
        main = sorted({rng.randrange(1 << 20) for _ in range(rng.randrange(60))})
        main_type = rng.choice((PU.REL_HIGHLOW, PU.REL_DIR64))
        expected = PU.build_reloc_table(small + [(rva, main_type) for rva in main])
        assert PU.build_reloc_table(small, main=main, main_type=main_type) == expected
        assert PU.build_reloc_table(small, iter(main), main_type) == expected  # a generator works too
    assert PU.build_reloc_table([], main=[0x1004, 0x1008]) == struct.pack("<IIHH", 0x1000, 12, 0x3004, 0x3008)


def test_decode_relocs_count_limit():
    stream = b"\x04" * 9 + b"\x00"
    assert PU.decode_relocs(stream, 0, 0x100, max_count=9)[0] == list(range(0, 36, 4))
    with pytest.raises(LimitError, match="too many relocations"):
        PU.decode_relocs(stream, 0, 0x100, max_count=8)


@pytest.mark.parametrize("is64", [False, True])
@pytest.mark.parametrize("filter_id", [0, 0x26, 0x49])
def test_relocations_are_restored_and_the_table_rebuilt(is64, filter_id):
    built, fixups = pe_with_relocs(is64)
    packed = pb.pack_pe(built.data, 8, filter_id, relocs=fixups)
    result = unpack(packed.data)
    assert result.complete and result.reference_layout, result.issues
    assert f"base relocations ({len(fixups)})" in result.restored
    img = P.parse_pe(result.data)
    original = P.parse_pe(built.data)
    for name, rva, data, _, _ in built.sections:
        assert img.read_rva(rva, len(data)) == data, name  # pointers and the .reloc table as in the original
    assert img.optional.directory(P.DIR_BASERELOC) == original.optional.directory(P.DIR_BASERELOC)
    table = img.read_rva(*img.optional.directory(P.DIR_BASERELOC))
    assert table == pb.reloc_table(fixups, is64)


@pytest.mark.parametrize("is64,filter_id", [(False, 0x26), (True, 0x49)])
def test_exact_layout_gives_back_the_original_file(is64, filter_id):
    original = pe_sample(is64).data
    packed = pb.pack_pe(original, 8, filter_id, exact=True)
    result = unpack(packed.data)
    assert result.info.version == PU.PE_EXACT_VERSION and result.reference_layout
    assert result.complete and result.data == original
    # Without the PackHeader the --exact metadata is recognised from the payload itself.
    data = bytearray(packed.data)
    data[packed.packheader_offset : packed.packheader_offset + 32] = bytes(32)
    probed = unpack(bytes(data))
    assert "the payload carries --exact metadata" in probed.notes
    assert probed.data == original and probed.filter_id == filter_id and probed.filter_guessed


def test_exact_layout_problems_fall_back_or_are_rejected():
    original = pe_sample(False).data
    short_gaps = pb.pack_pe(original, 8, 0x26, exact=True, payload_hook=_exact_gap_hook(-4)).data
    result = unpack(short_gaps)
    assert not result.reference_layout and any("gap data is too short" in note for note in result.notes)
    with pytest.raises(ParseError, match="exact-mode metadata"):
        unpack(pb.pack_pe(original, 8, 0x26, exact=True, payload_hook=_exact_flags_hook(0x80)).data)


def _exact_gap_hook(delta):
    """Shrink the stored gap data by *delta* bytes (negative: shorter) while keeping the trailer consistent."""

    def hook(obuf, ctx):
        end = len(obuf) - 4  # the extra-information offset comes last
        flags, gap_size = struct.unpack_from("<II", obuf, end - 8)
        start = end - 8 - gap_size
        gaps, tail = bytes(obuf[start : start + gap_size + delta]), bytes(obuf[end:])
        del obuf[start:]
        obuf += gaps + struct.pack("<II", flags, len(gaps)) + tail

    return hook


def _exact_flags_hook(flags):
    def hook(obuf, ctx):
        struct.pack_into("<I", obuf, len(obuf) - 12, flags)

    return hook


def test_relocation_stream_with_far_deltas():
    positions = [0x10, 0x10 + 0xEF, 0x10 + 0xEF + 0xF0, 0x10 + 0xEF + 0xF0 + 0x123456]
    stream = pb.encode_reloc_stream(positions)
    assert PU.decode_relocs(stream, 0, 1 << 24) == (positions, len(stream))


def test_stripped_relocations_stay_stripped():
    built, _ = pe_with_relocs(False)
    original = bytearray(built.data)
    lfanew = struct.unpack_from("<I", original, 0x3C)[0]
    flags = struct.unpack_from("<H", original, lfanew + 22)[0]
    struct.pack_into("<H", original, lfanew + 22, flags | PU.RELOCS_STRIPPED)
    result = unpack(pb.pack_pe(bytes(original), 8, 0x26).data)  # no relocation stream in the payload
    img = P.parse_pe(result.data)
    assert img.optional.directory(P.DIR_BASERELOC) == (0, 0)
    assert img.characteristics & PU.RELOCS_STRIPPED
    assert any("stripped when the file was packed" in note for note in result.notes) and result.complete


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
    # A stored export RVA near 4 GiB: the rebuilt directory would not fit below it.
    with pytest.raises(ParseError, match="out of range"):
        PU._rebuild_exports(img, exp_rva, len(body), 0xFFFFFFF0)
    assert PU._rebuild_exports(img, exp_rva, len(body), 0xFFFFFFFF - len(out)) is not None  # just fits
    with pytest.raises(CancelledError):
        PU._rebuild_exports(img, exp_rva, len(body), 0x8000, should_cancel=lambda: True)
    assert PU._rebuild_exports(img, exp_rva, len(body), 0x8000, should_cancel=lambda: False) == out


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


def test_compressed_import_parsing_polls_cancellation():
    # Thousands of thunk entries each search the packed sections: the loop
    # must stay cancellable (up to 65536 entries x 1024 sections otherwise).
    img, _ = _import_fixture()
    count = 5000
    table = struct.pack("<II", 0x10, 0x100) + (b"\xfe" + struct.pack("<I", 0x40)) * count + b"\x00" + bytes(4)
    image = PU._Image(bytearray(table + bytes(64)), 0x1000)
    polls = []
    with pytest.raises(CancelledError):
        PU._parse_imports(image, 0, img, 0x1000, 4, 1 << 31, Messages(), should_cancel=lambda: polls.append(1) or True)
    assert polls == [1]  # the first poll, after 1024 entries, stops it
    polls.clear()
    dlls = PU._parse_imports(image, 0, img, 0x1000, 4, 1 << 31, Messages(),
                             should_cancel=lambda: polls.append(1) or False)
    assert len(dlls[0][2]) == count and len(polls) == count // 1024
    # The unpacker passes its own cancel hook, and cancellation is not turned into an issue.
    area = bytearray(0x100)
    area[0x10:0x1D] = b"KERNEL32.DLL\x00"
    struct.pack_into("<I", area, 0x40, 0x1234)
    _, unpacker, _, _, _ = _unpacker_and_payload()
    raw = bytearray(pb.build_pe([(".imp", bytes(area), pb.DATA)], 0).data)
    struct.pack_into("<II", raw, P.parse_pe(bytes(raw)).optional.offset + 96 + 8 * P.DIR_IMPORT, 0x1000, 0x100)
    unpacker.pe = P.parse_pe(bytes(raw))
    assert unpacker.pe.optional.directory(P.DIR_IMPORT) == (0x1000, 0x100)
    unpacker.monitor.should_cancel = lambda: True
    with pytest.raises(CancelledError):
        unpacker._imports(image, 0, 4, 1 << 31)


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
    PU._restore_imports(image, dlls, 0x1200, 0x1280, 4, 1 << 31)
    desc = image.read(0x1200, 40)
    oft, _, _, name, iat = struct.unpack_from("<IIIII", desc, 0)
    assert (oft, name, iat) == (0, 0x1280, 0x1100)  # OriginalFirstThunk stays as stored
    assert image.read(0x1280, 13) == b"KERNEL32.DLL\x00"
    first = struct.unpack_from("<I", image.data, 0x100)[0]
    assert image.read(first + 2, 12) == b"ExitProcess\x00"
    assert struct.unpack_from("<III", image.data, 0x104) == ((1 << 31) | 39, (1 << 31) | 7, 0)
    with pytest.raises(TruncatedError):
        PU._restore_imports(PU._Image(bytearray(0x100), 0x1000), dlls, 0x1200, 0x1280, 4, 1 << 31)


# ---------------------------------------------------------------------------
# End-to-end recovery paths on real files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is64,filter_id", [(False, 0x26), (True, 0x49)])
@pytest.mark.parametrize("fill", [b"\x00", b"\xa5"])
def test_files_without_a_packheader(is64, filter_id, fill):
    packed = bytearray(packed_pe(is64, 8, filter_id).data)
    ph = detect_upx(bytes(packed)).packheader
    packed[ph.offset : ph.offset + 32] = fill * 32
    result = unpack(bytes(packed))
    assert result.data == unpack(packed_pe(is64, 8, filter_id).data).data
    assert any("by probing" in note for note in result.notes)
    assert any("detected filter" in note for note in result.notes)
    assert result.filter_id == filter_id and result.filter_guessed and result.complete
    assert unpack_status(result) == "complete, filter guessed"


def test_a_filter_range_above_the_filter_limit_is_an_issue(monkeypatch):
    monkeypatch.setattr(F, "MAX_FILTER_SIZE", 16)
    result = unpack(packed_pe(False, 8, 0x26).data)
    assert any(issue.startswith("filter 0x26") and "could not be undone" in issue for issue in result.issues)
    assert not result.complete and result.data[:2] == b"MZ"


def test_filter_from_the_packheader_is_not_a_guess():
    result = unpack(packed_pe(False, 8, 0x11).data)
    assert result.filter_id == 0x11 and not result.filter_guessed
    assert unpack_status(result) == "complete"


def test_windows_ce_files_are_detected_but_not_unpacked():
    packed = bytearray(packed_pe(False, 8, 0).data)
    ph = detect_upx(bytes(packed)).packheader
    packed[ph.offset + 5] = 21  # arm/pe
    packed[ph.offset + 31] = sum(packed[ph.offset + 4 : ph.offset + 31]) % 251
    info = detect_upx(bytes(packed))
    assert info.format_name == "arm/pe" and info.is_pe
    assert info.unpack_support() == (False, "Windows CE (arm/pe) files are not supported")
    with pytest.raises(UnsupportedError, match="Windows CE"):
        unpack(bytes(packed))
    # Without a PackHeader, a 32-bit ARM machine also means arm/pe.
    lfanew = struct.unpack_from("<I", packed, 0x3C)[0]
    packed[ph.offset : ph.offset + 32] = bytes(32)
    for machine in (0x01C0, 0x01C2, 0x01C4):
        struct.pack_into("<H", packed, lfanew + 4, machine)
        info = detect_upx(bytes(packed))
        assert info.format_name == "arm/pe" and not info.unpackable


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


def test_payload_trimming_finds_the_real_end_before_trailing_garbage():
    payload = packed_pe(False, 8, 0x26).payload
    garbage = b"\xa5" * 100 + b"PE\x00\x00" + b"\xa5" * 300 + b"PE\x00\x00" + bytes(64)
    assert PU._trim_payload(payload + garbage) == payload
    assert PU._trim_payload(payload) == payload
    # _looks_exact over a prefix (length) equals _looks_exact over a copy of that prefix.
    for end in (len(payload), len(payload) - 3, 40):
        for ext in (0, 8, end - 20):
            assert PU._looks_exact(payload, ext, end) == PU._looks_exact(payload[:end], ext)
    with pytest.raises(CancelledError):
        PU._trim_payload(payload + garbage, should_cancel=lambda: True)
    assert PU._trim_payload(payload + garbage, should_cancel=lambda: False) == payload


def test_generic_layout_is_used_when_the_reference_layout_does_not_fit(monkeypatch):
    packed = packed_pe(False, 8, 0x26).data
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
    packed = packed_pe(False, 8, 0x26).data

    def fail(*args, **kwargs):
        raise TruncatedError("descriptor area outside the image")

    monkeypatch.setattr(PU, "_restore_imports", fail)
    result = unpack(packed)
    assert not result.reference_layout
    assert any("could not be written back in place" in note for note in result.notes)
    names = {e.dll.lower() for e in result.imports}
    assert names == {dll.lower() for dll, _ in IMPORTS}


def test_write_rejects_unusable_layouts():
    packed = packed_pe(False, 8, 0x26).data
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
    packed = packed_pe(False, 8, 0x26).data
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
    _, unpacker, payload, header, image = _unpacker_and_payload()
    end = len(payload) - 4
    header.set_directory(P.DIR_RESOURCE, image.rvamin + 0x100, 0x100)
    unpacker.pe = _replace_dir(unpacker.pe, P.DIR_RESOURCE, (unpacker.pe.sections[-1].virtual_address, 0x40))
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


def _export_pe():
    """A packed file whose only section holds an export directory with one function."""
    exp_rva = 0x1000
    body = bytearray(40)
    funcs, names, ords = exp_rva + 40, exp_rva + 44, exp_rva + 48
    dll_name, fn_name = exp_rva + 52, exp_rva + 60
    struct.pack_into("<IIHHIIIIIII", body, 0, 0, 0, 0, 0, dll_name, 1, 1, 1, funcs, names, ords)
    body += struct.pack("<IIHH", 0x2000, fn_name, 0, 0) + b"lib.dll\x00" + b"entry\x00"
    built = pb.build_pe([(".edata", bytes(body).ljust(0x200, b"\x00"), pb.DATA)], 0,
                        extra_dirs={P.DIR_EXPORT: (exp_rva, len(body))})
    return P.parse_pe(built.data), len(body)


def test_reloc_and_export_failures_become_issues():
    _, unpacker, _, header, image = _unpacker_and_payload()
    broken = struct.pack("<IB", 0x7FFFFFF0, 2) + b"\x00\x00"  # crelocs far outside the image
    unpacker._relocs(image, header, broken + bytes(4), 0, len(broken), 2, False, 0)
    assert any("could not be decoded" in i for i in unpacker.msgs.issues)
    moved = PU._Header(bytes(header.blob))
    moved.set_directory(P.DIR_EXPORT, 0x7FFFF000, 0x100)
    unpacker._exports(image, moved)
    assert any("not found in the packed file" in i for i in unpacker.msgs.issues)
    unpacker.pe, _ = _export_pe()
    unpacker._exports(image, moved)
    assert any("export directory not rebuilt" in i for i in unpacker.msgs.issues)
    assert "exports" not in unpacker.restored


def test_payload_probe_reads_the_file_in_place(monkeypatch):
    # Probing runs for up to ~160 start offsets; copying the rest of a large
    # file for each one dominated the time and doubled the peak memory.
    import types
    import zlib

    buf = bytes(range(256)) * 64
    start = 100
    seen = []
    real_nrv, real_lzma = PU.nrv_decompress_ex, PU.lzma_decompress_upx

    def nrv_spy(src, *args, offset=0, **kwargs):
        seen.append(("nrv", src is buf, offset))
        return real_nrv(src, *args, offset=offset, **kwargs)

    def lzma_spy(src, *args, offset=0, **kwargs):
        seen.append(("lzma", src is buf, offset))
        return real_lzma(src, *args, offset=offset, **kwargs)

    class Inflate:
        def __init__(self, wbits):
            self.inner = zlib.decompressobj(wbits)

        def decompress(self, data, limit):
            seen.append(("deflate", isinstance(data, memoryview) and data.obj is buf, len(buf) - len(data)))
            return self.inner.decompress(data, limit)

    monkeypatch.setattr(PU, "nrv_decompress_ex", nrv_spy)
    monkeypatch.setattr(PU, "lzma_decompress_upx", lzma_spy)
    monkeypatch.setattr(PU, "zlib", types.SimpleNamespace(decompressobj=Inflate, error=zlib.error))
    assert PU._probe_pe_payload(buf, start, 1 << 16, None, Monitor()) is None
    assert {kind for kind, _, _ in seen} == {"nrv", "lzma", "deflate"}
    assert all(same and offset == start for _, same, offset in seen), seen
    seen.clear()
    assert PU._probe_pe_payload(buf, len(buf) + 1, 1 << 16, None, Monitor()) is None and not seen


def _repeated_name_export_pe(count, length):
    """An export directory whose *count* names and functions all point at one *length*-byte string."""
    exp_rva = 0x1000
    funcs = exp_rva + 40
    names = funcs + 4 * count
    ords = names + 4 * count
    text = ords + 2 * count
    body = bytearray(40)
    struct.pack_into("<IIHHIIIIIII", body, 0, 0, 0, 0, 0, text, 1, count, count, funcs, names, ords)
    body += struct.pack(f"<{count}I", *([text] * count)) * 2 + bytes(2 * count) + b"A" * length + b"\x00"
    raw = bytes(body).ljust((len(body) + 0x1FF) & ~0x1FF, b"\x00")
    built = pb.build_pe([(".edata", raw, pb.DATA)], 0, extra_dirs={P.DIR_EXPORT: (exp_rva, len(body))})
    return P.parse_pe(built.data), len(body)


def test_export_rebuild_is_bounded_by_the_room_in_the_image(monkeypatch):
    # Every name and forwarder repeats one 4000-byte string: unbounded, the
    # rebuilt blob is count * 2 * 4001 bytes (about 32 MiB here, over 512 MiB at
    # the 65536-entry cap) although the image has only a few KiB of room.
    pe, size = _repeated_name_export_pe(4096, 4000)
    reads = []
    real = PU._packed_cstring
    monkeypatch.setattr(PU, "_packed_cstring", lambda p, rva, *a: reads.append(rva) or real(p, rva, *a))
    with pytest.raises(LimitError, match="does not fit"):
        PU._rebuild_exports(pe, 0x1000, size, 0x8000, room=0x10000)
    assert len(reads) <= 2  # identical strings are read once, and the loop stops at the first overflow
    with pytest.raises(LimitError, match="does not fit"):
        PU._rebuild_exports(pe, 0x1000, size, 0x8000, room=39)  # not even the fixed tables fit
    small, small_size = _repeated_name_export_pe(3, 10)
    exact = PU._rebuild_exports(small, 0x1000, small_size, 0x8000)
    assert PU._rebuild_exports(small, 0x1000, small_size, 0x8000, room=len(exact)) == exact
    with pytest.raises(LimitError, match="does not fit"):
        PU._rebuild_exports(small, 0x1000, small_size, 0x8000, room=len(exact) - 1)
    # Through the unpacker: the image room is passed down and the failure is an issue.
    _, unpacker, _, header, image = _unpacker_and_payload()
    unpacker.pe = pe
    header.set_directory(P.DIR_EXPORT, image.rvamin + 0x800, size)
    reads.clear()
    unpacker._exports(image, header)
    assert any("does not fit in the unpacked image" in i for i in unpacker.msgs.issues)
    assert "exports" not in unpacker.restored and len(reads) <= 2
    below = PU._Header(bytes(header.blob))
    below.set_directory(P.DIR_EXPORT, image.rvamin - 0x10, size)
    unpacker._exports(image, below)
    assert any("lies outside the unpacked image" in i for i in unpacker.msgs.issues)


def test_moved_export_directory_is_rebuilt_at_its_original_rva():
    _, unpacker, _, header, image = _unpacker_and_payload()
    unpacker.pe, size = _export_pe()
    target = image.rvamin + 0x800
    header.set_directory(P.DIR_EXPORT, target, size)
    unpacker._exports(image, header)
    assert unpacker.restored == ["exports"] and not unpacker.msgs.issues
    assert image.read(target, 40) == PU._rebuild_exports(unpacker.pe, 0x1000, size, target)[:40]
    assert image.read(image.uint(target + 12, 4), 8) == b"lib.dll\x00"  # the name RVA points at the moved name
    name_table = image.uint(target + 32, 4)
    assert image.read(image.uint(name_table, 4), 6) == b"entry\x00"
    assert image.uint(image.uint(target + 28, 4), 4) == 0x2000  # the function RVA is kept
    unchanged = PU._Header(bytes(header.blob))
    unchanged.set_directory(P.DIR_EXPORT, 0x1000, size)  # not moved: nothing to do
    unpacker._exports(image, unchanged)
    assert unpacker.restored == ["exports"]


def _unpacker_and_payload(is64=False):
    """A synthetic packed file, its unpacker, payload, stored header (with a relocation directory) and image."""
    packed = packed_pe(is64, 8, 0x26).data
    info = detect_upx(packed)
    unpacker = PU._PEUnpacker(packed, info, UnpackOptions(), PU.Monitor())
    payload, _ = PU._decompress_payload(packed, unpacker.pe, info.packheader, UnpackOptions(), PU.Monitor(), Messages())
    skip = PU.payload_header_offset(payload)
    size = P.NT_HEADERS_SIZE_PE32_PLUS if payload[skip + 24 : skip + 26] == b"\x0b\x02" else P.NT_HEADERS_SIZE_PE32
    header = PU._Header(payload[skip : skip + size])
    sections = P.parse_section_table(payload, skip + size, header.nsections)
    image = PU._Image(bytearray(payload[:skip]), sections[0].virtual_address)
    header.set_directory(P.DIR_BASERELOC, image.rvamin + 0x2000, 0x100)
    return packed, unpacker, payload, header, image


def test_sixteen_bit_relocation_lists():
    _, unpacker, _, header, image = _unpacker_and_payload()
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


def test_sixteen_bit_relocation_lists_are_counted(monkeypatch):
    _, unpacker, _, header, image = _unpacker_and_payload()
    stream_at = 0x400
    image.data[stream_at] = 0  # an empty main list
    words = struct.pack("<65I", *range(0x100, 0x100 + 4 * 65, 4)) + bytes(4)  # 65 LOW entries
    image.data[stream_at + 1 : stream_at + 1 + len(words)] = words
    extra = struct.pack("<IB", stream_at, 4) + b"\x00\x00"
    monkeypatch.setattr(PU, "_MAX_RELOCS", 64)
    assert unpacker._relocs(image, header, extra + bytes(4), 0, len(extra), 0, False, 0) == 5
    assert "base relocations could not be decoded: too many relocations" in unpacker.msgs.issues
    monkeypatch.setattr(PU, "_MAX_RELOCS", 65)
    unpacker.msgs.issues.clear()
    unpacker._relocs(image, header, extra + bytes(4), 0, len(extra), 0, False, 0)
    assert unpacker.msgs.issues == [] and "base relocations (65)" in unpacker.restored


def test_pe32_plus_relocation_outside_the_image_leaves_every_pointer_unchanged():
    # The last fixup passes decode_relocs (4 bytes fit) but its 8-byte pointer does not:
    # no earlier pointer may be rewritten before that is found.
    _, unpacker, _, header, image = _unpacker_and_payload(is64=True)
    assert header.is64
    last = len(image.data) - 6
    stream_at = 0x400
    assert last > stream_at + 0x100
    stream = b"\x14" + b"\xf0\x00\x00" + struct.pack("<I", last - 0x10) + b"\x00"  # fixups at 0x10 and last
    image.data[stream_at : stream_at + len(stream)] = stream
    image.data[0x10:0x18] = struct.pack(">Q", 0x1234)
    before = bytes(image.data)
    extra = struct.pack("<IB", stream_at, 0) + b"\x00\x00"
    assert unpacker._relocs(image, header, extra + bytes(4), 0, len(extra), 0, False, 0) == 5
    assert unpacker.msgs.issues == [f"base relocations could not be decoded: relocation at 0x{last:x} lies outside the image"]
    assert bytes(image.data) == before and not unpacker.restored


def test_relocations_beyond_4_gib_are_an_issue():
    _, unpacker, _, header, _ = _unpacker_and_payload()
    image = PU._Image(bytearray(0x2000), 0xFFFFF000)
    image.data[0x100:0x105] = b"\xf0\x04\x10\x00\x00"  # one fixup at 0x1000: RVA 0x1_0000_0000
    extra = struct.pack("<IB", 0x100, 0) + b"\x00\x00"
    assert unpacker._relocs(image, header, extra + bytes(4), 0, len(extra), 0, False, 0) == 5
    assert "base relocations could not be decoded: relocations lie beyond 4 GiB" in unpacker.msgs.issues


def test_relocation_table_that_does_not_fit():
    _, unpacker, _, header, image = _unpacker_and_payload()
    image.data[0x400:0x402] = b"\x14\x00"  # one fixup at rvamin + 0x10
    extra = struct.pack("<IB", 0x400, 0) + b"\x00\x00"
    moved = PU._Header(bytes(header.blob))
    moved.set_directory(P.DIR_BASERELOC, image.rvamin + len(image.data) - 4, 0x100)
    unpacker._relocs(image, moved, extra + bytes(4), 0, len(extra), 2, False, 0)
    assert any("does not fit at its original RVA" in i for i in unpacker.msgs.issues)


def _replace_dir(img, index, value):
    from dataclasses import replace

    dirs = list(img.optional.data_directories)
    dirs[index] = value
    return replace(img, optional=replace(img.optional, data_directories=tuple(dirs)))


RES_ORIGINAL = 0x1400  # where the icon group goes back to in the unpacked image


def _icon_resource_section(data_size=6):
    """root -> RT_GROUP_ICON -> name 1 -> language 0x409 -> one data entry; the original RVA precedes the data."""
    base = 0x1000  # build_pe places the only section here
    blob = bytearray()
    blob += struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + struct.pack("<II", PU.RT_GROUP_ICON, 0x80000000 | 24)
    blob += struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + struct.pack("<II", 1, 0x80000000 | 48)
    blob += struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + struct.pack("<II", 0x409, 72)
    blob += struct.pack("<IIII", base + 92, data_size, 0, 0)
    blob += struct.pack("<I", RES_ORIGINAL) + struct.pack("<HHH", 0, 1, 1) + bytes(2)
    return bytes(blob)


def _resource_unpacker(blob, icondir_count=0):
    _, unpacker, _, header, image = _unpacker_and_payload()
    packed = pb.build_pe([(".rsrc", blob, pb.DATA)], 0, extra_dirs={P.DIR_RESOURCE: (0x1000, len(blob))}).data
    unpacker.pe = P.parse_pe(packed)
    unpacker.buf = packed
    header.set_directory(P.DIR_RESOURCE, image.rvamin + 0x100, 0x100)
    image.data[0x100:0x200] = bytes(0x100)  # the original directory was cleared
    extra = struct.pack("<H", icondir_count)
    return unpacker, header, image, extra


def test_resources_icon_count_and_cleared_directory_are_restored():
    unpacker, header, image, extra = _resource_unpacker(_icon_resource_section(), icondir_count=3)
    assert image.rvamin == 0x1000
    assert unpacker._resources(image, header, extra, 0, len(extra)) == 2
    assert unpacker.restored == ["resources"] and not unpacker.msgs.issues
    assert image.read(RES_ORIGINAL, 6) == struct.pack("<HHH", 0, 1, 3)  # the icon count from the payload
    o_rva = header.directory(P.DIR_RESOURCE)[0]
    assert struct.unpack_from("<HH", image.read(o_rva, 16), 12) == (0, 1)
    # Same tree shape, so the only data entry is again at +72, now pointing at the original RVA.
    assert struct.unpack_from("<II", image.read(o_rva + 72, 8)) == (RES_ORIGINAL, 6)


def test_resource_directory_that_survived_is_kept():
    unpacker, header, image, extra = _resource_unpacker(_icon_resource_section())
    o_rva = header.directory(P.DIR_RESOURCE)[0]
    image.write(o_rva, b"\xee" * 16)
    unpacker._resources(image, header, extra, 0, len(extra))
    assert image.read(o_rva, 16) == b"\xee" * 16 and unpacker.restored == ["resources"]


def test_resource_restore_problems_are_issues():
    unpacker, header, image, extra = _resource_unpacker(_icon_resource_section(data_size=0x7FFF))
    unpacker._resources(image, header, extra, 0, len(extra))
    assert unpacker.msgs.issues == ["resources not restored: resource data lies outside the packed resource section"]
    other = P.parse_pe(pb.build_pe([(".t", b"\xc3" * 16, pb.CODE), (".r", b"\x00" * 64, pb.DATA)], 0).data)
    unpacker.pe = _replace_dir(other, P.DIR_RESOURCE, (0x1000, 0x40))
    unpacker._resources(image, PU._Header(bytes(header.blob)), extra, 0, len(extra))
    assert any("not in the last section" in i for i in unpacker.msgs.issues)


def test_failed_resource_restore_rolls_back_copied_leaves():
    # The leaf is copied and the icon count patched before the directory check fails:
    # "resources not restored" must then hold, so the image is rolled back.
    unpacker, header, image, extra = _resource_unpacker(_icon_resource_section(), icondir_count=3)
    header.set_directory(P.DIR_RESOURCE, image.rvamin + len(image.data) + 0x100, 0x100)
    before = bytes(image.data)
    assert image.read(RES_ORIGINAL, 6) != struct.pack("<HHH", 0, 1, 3)
    assert unpacker._resources(image, header, extra, 0, len(extra)) == 2
    assert len(unpacker.msgs.issues) == 1 and unpacker.msgs.issues[0].startswith("resources not restored: ")
    assert bytes(image.data) == before and "resources" not in unpacker.restored


def test_imports_before_a_damaged_entry_are_kept(monkeypatch):
    _, unpacker, _, _, _ = _unpacker_and_payload()
    names = {1: b"KERNEL32.dll", 2: b"USER32.dll"}
    monkeypatch.setattr(PU, "_packed_cstring", lambda pe, rva: names[rva - unpacker.pe.optional.directory(P.DIR_IMPORT)[0]])
    table = struct.pack("<II", 1, 0x10) + b"\x01Sleep\x00" + b"\xff\x05\x00" + b"\x00"
    table += struct.pack("<II", 2, 0x20) + b"\x01MessageBoxA"  # name never terminated
    image = PU._Image(bytearray(table), 0x1000)
    dlls, entries = unpacker._imports(image, 0, 4, 0x80000000)
    assert [e.dll for e in entries] == ["KERNEL32.dll"] and entries[0].names == ["Sleep", "#5"]
    assert entries[0].iat_rva == 0x1010 and len(dlls) == 1
    assert any("damaged after 1 DLL(s)" in i and "only those DLLs were restored" in i for i in unpacker.msgs.issues)

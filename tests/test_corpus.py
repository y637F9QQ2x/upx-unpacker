"""Validation against real UPX output (opt-in: ``UPX_UNPACKER_CORPUS=<dir>``).

Every sample was packed by an official UPX release (3.96, 4.2.4, 5.3.1) and
the expected hash is that of ``upx -d`` from the same release (see
``corpus/manifest.json`` and ``corpus/tools/build.sh``), so these checks do
not depend on the implementation under test.  The packed files are not part
of the current tree (release 1.0.0 included them; they contain UPX's GPL
loader code, see ``corpus/PROVENANCE.md``); without the variable every test
here is skipped and the synthetic fixtures of the other modules carry the
coverage.
"""

from __future__ import annotations

import hashlib
import random
import struct

import pytest

from _corpus import BY_NAME, ENV_VAR, NORMALIZE_FIELDS, SAMPLES, available, load, normalize, normalized_hash
from upx_unpacker.core import pe as P
from upx_unpacker.core import pe_unpack as PU
from upx_unpacker.core.detect import detect_upx, parse_b_info
from upx_unpacker.core.errors import ParseError
from upx_unpacker.core.report import unpack_status
from upx_unpacker.core.unpack import UnpackOptions, unpack

pytestmark = pytest.mark.skipif(not available(), reason=f"opt-in: set {ENV_VAR} to a directory holding the real-UPX corpus")


@pytest.mark.parametrize("entry", SAMPLES, ids=[e["name"] for e in SAMPLES])
def test_matches_upx_d(entry):
    packed = load(entry)
    info = detect_upx(packed)
    assert info is not None and info.format_name == entry["format"]
    assert info.release == entry["upx"]
    assert info.unpack_support() == (True, "yes") and info.confidence >= 90
    result = unpack(packed)
    assert result.complete, result.issues
    assert result.reference_layout
    out = normalize(result.data, entry["normalize"]) if result.container == "pe" else result.data
    assert hashlib.sha256(out).hexdigest() == entry["expected_sha256"]
    if result.container == "pe":
        img = P.parse_pe(result.data)
        assert result.oep == img.optional.address_of_entry_point
        if info.version != 14:  # --exact output keeps the original checksum field byte for byte
            assert P.pe_checksum(result.data, img.optional.checksum_offset) == img.optional.checksum


def _unpack(name):
    return unpack(load(BY_NAME[name]))


def test_corpus_covers_every_filter_family_and_container():
    seen = set()
    for entry in SAMPLES:
        result = unpack(load(entry))
        seen.add((result.container, result.filter_id))
    filters = {fid for _, fid in seen}
    assert {0x11, 0x12, 0x14, 0x25, 0x26, 0x46, 0x49, 0x50, 0x51, 0x52, 0x53, 0x55, 0xD0} <= filters
    assert {c for c, _ in seen} == {"pe", "elf"}
    formats = {e["format"] for e in SAMPLES}
    assert {"win32/pe", "win64/pe", "win64/arm64", "linux/amd64", "linux/elf386", "linux/arm", "linux/armeb",
            "linux/arm64", "linux/ppc32", "linux/ppc64", "linux/ppc64le", "linux/mips", "linux/mipsel",
            "linux/riscv64"} <= formats
    assert {e["upx"] for e in SAMPLES} == {"3.96", "4.2.4", "5.3.1"}


def test_pe_restores_relocations_resources_and_imports():
    result = _unpack("w32_exe.exe__5.3.1__def")
    assert any(item.startswith("base relocations (") for item in result.restored)
    assert "resources" in result.restored and "imports" in result.restored
    kernel32 = next(e for e in result.imports if e.dll.lower() == "kernel32.dll")
    assert "#39" in kernel32.names  # kernel32 ordinal import: UPX's 5-byte 0xFE entry
    ws2 = next(e for e in result.imports if e.dll.lower() == "ws2_32.dll")
    assert set(ws2.names) == {"#3", "#115"}
    img = P.parse_pe(result.data)
    reloc_rva, reloc_size = img.optional.directory(P.DIR_BASERELOC)
    assert reloc_rva and reloc_size and img.read_rva(reloc_rva, 8) != bytes(8)


def test_pe_dll_exports_and_forwarders():
    result = _unpack("w32_fwd.dll__5.3.1__def")
    img = P.parse_pe(result.data)
    rva, size = img.optional.directory(P.DIR_EXPORT)
    blob = img.read_rva(rva, size)
    assert b"forwarded_tick" in blob and b"KERNEL32.GetTickCount" in blob
    assert "exports" in result.restored or rva


def test_pe_exact_mode_reproduces_the_original_file():
    result = _unpack("w32_exe.exe__5.3.1__exact")
    assert result.info.version == 14
    entry = BY_NAME["w32_exe.exe__5.3.1__exact"]
    assert "identical to the original" in entry["reference"]


def test_pe_overlay_is_kept():
    result = _unpack("w32_ovl.exe__5.3.1__def")
    assert result.data.endswith(b"OVERLAY-DATA-" * 8)


def test_elf_shared_library_init_is_restored():
    result = _unpack("amd64_lib.so__5.3.1__def")
    assert any("restored DT_INIT" in note for note in result.notes)
    assert "shared library layout" in result.restored


def test_lzma_with_lc_plus_lp_above_four_uses_the_python_decoder():
    packed = load(BY_NAME["i386_exec__5.3.1__lclp"])
    info = detect_upx(packed)
    block = info.first_block
    found = []
    while 0 < block.sz_cpr <= block.sz_unc <= 1 << 20:  # the PT_LOAD blocks; the loader follows
        if block.method == 14 and block.sz_cpr < block.sz_unc:
            props = packed[block.data_offset + 1]
            found.append((props & 15) + (props >> 4))
        block = parse_b_info(packed, block.next_offset)
    assert max(found) > 4  # lc=6, lp=1: refused by liblzma, decoded by core.lzma_py
    assert unpack(packed).complete


def test_big_endian_packheader_fields():
    packed = load(BY_NAME["ppc64_exec__4.2.4__brute"])
    ph = detect_upx(packed).packheader
    assert ph.big_endian and ph.u_file_size == len(unpack(packed).data)
    assert ph.c_len < ph.u_len  # lengths are read from their big-endian positions


def test_checksum_verification_on_real_files():
    for name in ("amd64_exec__5.3.1__nrv2d", "w64_exe.exe__5.3.1__def"):
        packed = load(BY_NAME[name])
        assert unpack(packed, UnpackOptions(verify_checksums=True)).complete


def test_elf_end_marker_is_little_endian_on_big_endian_targets():
    packed = load(BY_NAME["mips_exec__5.3.1__lzma"])
    assert b"\x00\x00\x00\x00UPX!" in packed
    result = unpack(packed)
    assert not any("end marker" in note for note in result.notes)


def test_corrupted_real_samples_only_raise_parse_errors():
    rng = random.Random(1234)
    names = ["w32_exe.exe__5.3.1__def", "amd64_lib.so__5.3.1__def", "i386_exec__4.2.4__nrv2d", "w64_dll.dll__4.2.4__nrv2d"]
    small = UnpackOptions(max_output=1 << 21, max_blocks=512)
    for name in names:
        packed = load(BY_NAME[name])
        for _ in range(40):
            data = bytearray(packed)
            for _ in range(rng.randint(1, 6)):
                pos = rng.randrange(len(data))
                data[pos] = rng.randrange(256)
            try:
                result = unpack(bytes(data), small)
            except ParseError:
                continue
            assert isinstance(result.data, bytes)


def test_block_headers_of_real_files_parse():
    packed = load(BY_NAME["arm64_exec__5.3.1__f53"])
    info = detect_upx(packed)
    first = parse_b_info(packed, info.first_block.offset)
    assert first.sz_unc > 0 and first.sz_cpr <= first.sz_unc


# ---------------------------------------------------------------------------
# UPX 3.96 PE output: its own upx -d differs from later releases
# ---------------------------------------------------------------------------

UPX396_PE = [e["name"] for e in SAMPLES if e["upx"] == "3.96" and e["container"] == "pe"]


def test_corpus_has_upx_396_pe_samples_with_documented_normalisation():
    assert {"w32_exe.exe__3.96__def", "w64_exe.exe__3.96__lzma", "w32_dll.dll__3.96__def"} <= set(UPX396_PE)
    for entry in SAMPLES:
        assert set(entry["normalize"]) <= set(NORMALIZE_FIELDS), entry["name"]
        if entry["container"] == "elf":
            assert entry["normalize"] == []
    for name in UPX396_PE:
        assert {"checksum", "size-of-headers", "debug-directory"} <= set(BY_NAME[name]["normalize"])
    assert "reloc-data" in BY_NAME["w32_exe.exe__3.96__def"]["normalize"]
    assert "reloc-data" not in BY_NAME["w32_dll.dll__3.96__def"]["normalize"]  # 3.96 restores DLL relocations


#: Older-release PE samples and a 5.3.1 sample of the same original program.
LATER_UPX_D = {
    "w32_exe.exe__3.96__def": "w32_exe.exe__5.3.1__def",
    "w64_exe.exe__3.96__lzma": "w64_exe.exe__5.3.1__def",
    "w32_dll.dll__3.96__def": "w32_dll.dll__5.3.1__def",
    "w32_exe.exe__4.2.4__lzma": "w32_exe.exe__5.3.1__def",
    "w64_dll.dll__4.2.4__nrv2d": "w64_dll.dll__5.3.1__icons2",  # --compress-icons=2 is the default
}


@pytest.mark.parametrize("name", sorted(LATER_UPX_D))
def test_older_release_pe_output_matches_upx_5_upx_d(name):
    """The plugin restores what an older upx -d leaves out, exactly as UPX 5.3.1's upx -d does."""
    entry = BY_NAME[name]
    later = BY_NAME[LATER_UPX_D[name]]
    assert later["normalize"] == ["checksum"] and entry["original"] == later["original"]
    result = unpack(load(entry))
    assert result.complete and result.reference_layout
    assert normalized_hash(result.data, later["normalize"]) == later["expected_sha256"]
    img = P.parse_pe(result.data)
    assert img.optional.size_of_headers == 0x400  # 3.96 writes 0x1000
    reloc_rva, reloc_size = img.optional.directory(P.DIR_BASERELOC)
    debug_rva, debug_size = img.optional.directory(P.DIR_DEBUG)
    assert reloc_rva and reloc_size and img.read_rva(reloc_rva, 8) != bytes(8)
    assert debug_rva and debug_size
    # Every listed field really differs: dropping one from the normalisation breaks the match
    # (the 3.96 reference holds zeros there, the output holds the original values).
    for field in entry["normalize"]:
        if field == "checksum":
            continue
        reduced = [item for item in entry["normalize"] if item != field]
        assert normalized_hash(result.data, reduced) != entry["expected_sha256"], field


def test_normalize_rejects_unknown_fields():
    data = load(BY_NAME["w32_exe.exe__5.3.1__def"])
    with pytest.raises(ValueError):
        normalize(data, ["checksum", "no-such-field"])
    assert normalize(data, []) == data
    cleared = normalize(data, ["reloc-data"])
    assert len(cleared) == len(data)



# ---------------------------------------------------------------------------
# PE restore steps and recovery on real files
# ---------------------------------------------------------------------------


def test_relocation_rebuild_on_real_files():
    for name in ("w32_exe.exe__5.3.1__def", "w64_dll.dll__4.2.4__nrv2d"):
        result = _unpack(name)
        img = P.parse_pe(result.data)
        rva, size = img.optional.directory(P.DIR_BASERELOC)
        table = img.read_rva(rva, size)
        assert size == len(table) and struct.unpack_from("<I", table, 4)[0] <= size
        assert any(r.startswith("base relocations") for r in result.restored)


def test_stripped_relocations_stay_stripped():
    result = _unpack("w32_fixed.exe__4.2.4__def")
    img = P.parse_pe(result.data)
    assert img.optional.directory(P.DIR_BASERELOC) == (0, 0)
    assert img.characteristics & PU.RELOCS_STRIPPED


def test_filter_from_the_packheader_is_not_a_guess():
    result = _unpack("w32_exe.exe__5.3.1__f11")
    assert result.filter_id == 0x11 and not result.filter_guessed
    assert unpack_status(result) == "complete"


#: Filters that the branch-target score alone recovers well enough on the corpus that the
#: output equals upx -d (0x46 and 0x25 are taken for 0x26, which gives the same bytes here).
SCORE_RECOVERS = {0x26, 0x46, 0x25, 0x49, 0x52}


@pytest.mark.parametrize("name", [n for n, e in BY_NAME.items() if e["container"] == "pe"])
@pytest.mark.parametrize("fill", [b"\x00", b"\xa5"])
def test_real_files_without_a_packheader(name, fill):
    data = bytearray(load(BY_NAME[name]))
    ph = detect_upx(bytes(data)).packheader
    data[ph.offset : ph.offset + 32] = fill * 32
    result = unpack(bytes(data))
    entry = BY_NAME[name]
    assert any("by probing" in note for note in result.notes)
    if ph.filter_id in SCORE_RECOVERS:
        assert normalized_hash(result.data, entry["normalize"]) == entry["expected_sha256"]
        assert result.filter_guessed and result.complete
        assert unpack_status(result) == "complete, filter guessed"
    elif ph.filter_id in (0x11, 0x14):
        # CALL-only filters score like their CALL+JMP and marker relatives: the guess is
        # flagged as such, and the output differs from upx -d in the JMP targets.
        assert result.filter_guessed and result.filter_id != ph.filter_id
        assert unpack_status(result) == "complete, filter guessed"
        assert normalized_hash(result.data, entry["normalize"]) != entry["expected_sha256"]
    else:  # 0x12 (JMP only): no candidate clearly improves the score
        assert ph.filter_id == 0x12 and not result.filter_guessed and not result.complete
        assert "filter information unavailable; branch targets may still be filtered" in result.issues

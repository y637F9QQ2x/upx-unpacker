"""Seeded robustness fuzzing (random.Random(42), >= 2000 iterations per parser).

Every parser, decompressor and rebuilder must either return a result or raise
a ParseError subclass for arbitrary input: no IndexError, struct.error,
RecursionError, MemoryError, OverflowError or hangs.
"""

from __future__ import annotations

import os
import random
import struct
import time
import tracemalloc
import zlib

import pytest

import _elf_builder as eb
import _nrv_ref as ref
import _pe_builder as pb
from _samples import code_bytes, pe_sample
from upx_unpacker.core import codecs, detect, elf, elf_rebuild, filters, imports, lzma_py, nrv, pe, pe_rebuild, pe_unpack, unpack
from upx_unpacker.core.errors import ParseError
from upx_unpacker.core.results import Messages, Monitor

ITERATIONS = 2000
INTERESTING = (0, 1, 0x7F, 0x80, 0xFF, 0x7FFF, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x10000, 0x1000000)
SMALL = unpack.UnpackOptions(max_output=1 << 20, max_blocks=256)


def mutate(rng: random.Random, data: bytes, focus: tuple = ()) -> bytes:
    buf = bytearray(data)
    for _ in range(rng.randint(1, 4)):
        if focus and rng.random() < 0.6:
            lo, hi = focus
            pos = rng.randrange(lo, max(lo + 1, min(hi, len(buf)))) if buf else 0
        else:
            pos = rng.randrange(len(buf)) if buf else 0
        op = rng.randrange(7)
        if not buf:
            buf += bytes(rng.randrange(256) for _ in range(rng.randint(1, 16)))
        elif op == 0:
            buf[pos % len(buf)] ^= 1 << rng.randrange(8)
        elif op == 1:
            buf[pos % len(buf)] = rng.randrange(256)
        elif op == 2:
            del buf[rng.randrange(len(buf) + 1):]
        elif op == 3:
            buf[pos:pos] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
        elif op == 4 and len(buf) >= 4:
            at = min(pos & ~3, len(buf) - 4)
            buf[at : at + 4] = struct.pack("<I", rng.choice(INTERESTING + (rng.randrange(1 << 32), len(buf) * 2)))
        elif op == 5:
            del buf[pos : pos + rng.randint(1, 64)]
        else:
            end = min(len(buf), pos + rng.randint(1, 32))
            buf[pos:pos] = buf[pos:end]
    return bytes(buf)


def safe(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except ParseError:
        return None


@pytest.mark.parametrize("variant", nrv.VARIANTS)
def test_fuzz_nrv(variant):
    rng = random.Random(42)
    seeds = []
    for bits in nrv.BIT_WIDTHS:
        for count in (5, 20, 60):
            cmds = ref.random_commands(rng, count, variant)
            seeds.append((bits, ref.encode(cmds, variant, bits), len(ref.expand(cmds))))
    ok = 0
    for _ in range(ITERATIONS):
        bits, stream, size = rng.choice(seeds)
        data = mutate(rng, stream) if rng.random() < 0.9 else bytes(rng.randrange(256) for _ in range(rng.randint(0, 64)))
        dst = size if rng.random() < 0.7 else rng.randint(0, 4 * size + 16)
        exact = rng.random() < 0.8
        out = safe(nrv.nrv_decompress_ex, data, dst, variant, bits=rng.choice((bits, 8, 16, 32)), max_output=1 << 16, exact=exact)
        if out is not None:
            assert len(out[0]) <= dst and 0 <= out[1] <= len(data)
            ok += 1
    assert ok  # some mutations stay decodable


def test_fuzz_lzma_and_deflate():
    rng = random.Random(42)
    sample = b"lzma and deflate fuzz corpus " * 40 + bytes(range(256))
    lz = codecs.lzma_compress_upx(sample)
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    df = co.compress(sample) + co.flush()
    for _ in range(ITERATIONS):
        size = len(sample) if rng.random() < 0.7 else rng.randint(0, 5000)
        out = safe(codecs.decompress, codecs.METHOD_LZMA, mutate(rng, lz), size, max_output=1 << 16)
        assert out is None or len(out) == size
        out = safe(codecs.decompress, codecs.METHOD_DEFLATE, mutate(rng, df), size, max_output=1 << 16)
        assert out is None or len(out) == size


def test_fuzz_filters():
    rng = random.Random(42)
    ids = sorted(filters.SUPPORTED_FILTERS)
    for _ in range(ITERATIONS):
        data = code_bytes(rng.randrange(1 << 30), rng.randint(0, 300), call_ratio=rng.random() * 0.5)
        data = mutate(rng, data) if data and rng.random() < 0.5 else data
        fid = rng.choice(ids)
        start = rng.choice((0, rng.randrange(1 << 32), 0x1000))
        marker = rng.choice((None, rng.randrange(256)))
        out = safe(filters.cto_filter_undo, data, fid, start, marker)
        # Only the MRU filters can reject a corrupt buffer (an out-of-range cache index).
        assert (out is None and filters.filter_kind(fid) == "ctojr") or len(out) == len(data)
        res = safe(filters.cto_filter_apply, data, fid, start)
        if res is not None:
            marker = res.cto8 if filters.uses_marker(fid) else None
            assert filters.cto_filter_undo(res.data, fid, start, marker) == data


def test_fuzz_packheader_and_detect_raw():
    rng = random.Random(42)
    base = pb.packheader(13, 9, 8, 8, 1, 2, 0x1000, 0x800, 0x2000, 0x26, 1)
    for _ in range(ITERATIONS):
        blob = mutate(rng, b"\x00" * rng.randint(0, 40) + base + b"\x00" * rng.randint(0, 40))
        for offset in range(0, min(len(blob), 48), 7):
            safe(detect.parse_packheader, blob, offset, require_magic=rng.random() < 0.5)
        info = detect.detect_upx(blob)
        assert info is None or isinstance(info, detect.UPXInfo)
        safe(detect.parse_b_info, blob, rng.randrange(len(blob) + 1), rng.random() < 0.5)


@pytest.fixture(scope="module")
def small_pe_pair():
    built = pb.build_pe(
        [(".text", code_bytes(5, 700), pb.CODE), (".data", b"fuzz data" * 20, pb.DATA)],
        8,
        imports=[("KERNEL32.dll", ["Sleep", 4]), ("USER32.dll", ["MessageBoxA"])],
    )
    return built, pb.pack_pe(built.data, 2, 0x26)


@pytest.fixture(scope="module")
def small_elf_pair():
    built = eb.build_elf([(code_bytes(6, 600), eb.PF_R | eb.PF_X), (b"elf fuzz" * 30, eb.PF_R | eb.PF_W)], 4, gap=0x40)
    return built, eb.pack_elf(built.data, 2, filter_id=0x49, blocksize=0x200)


def _far_raw_pointers(obuf, ctx):
    """pack_pe payload hook: every stored PointerToRawData moved 32 MiB up (beyond SMALL.max_output)."""
    table = ctx["skip"] + ctx["hdr_size"]
    for index in range(ctx["nsec"]):
        entry = table + 40 * index + 20
        pointer = struct.unpack_from("<I", obuf, entry)[0]
        if pointer:
            struct.pack_into("<I", obuf, entry, pointer + (32 << 20))


def test_fuzz_unpack_pe(small_pe_pair):
    rng = random.Random(42)
    pick = random.Random(7)  # chooses the seed file without disturbing the mutation sequence
    built, packed = small_pe_pair
    far = pb.pack_pe(built.data, 2, 0x26, payload_hook=_far_raw_pointers)
    ph_off = packed.packheader_offset
    assert far.packheader_offset == ph_off
    focus_regions = [(ph_off, ph_off + 32), (ph_off + 32, ph_off + 96), (0, 0x200)]
    successes = 0
    for _ in range(ITERATIONS):
        seed = far if pick.random() < 0.25 else packed
        data = mutate(rng, seed.data, rng.choice(focus_regions))
        info = detect.detect_upx(data)
        if info is None:
            continue
        result = safe(unpack.unpack, data, SMALL, info=info)
        if result is not None:
            successes += 1
            assert isinstance(result.data, bytes) and result.container == "pe"
    assert successes


def _stored_table_mutation(rng):
    """A pack_pe payload hook: up to 1024 stored section headers with damaged addresses and sizes.

    The table repeats the original headers (so most sections overlap), often with every
    SizeOfRawData inflated to the whole image, then VirtualAddress, VirtualSize and
    SizeOfRawData fields get bit flips, extreme and inflated values; half of the tables come
    with a stored FileAlignment of 0, which forces the generic layout.
    """
    count = rng.choice((1, 2, 3, 4, 6, 8, 16, 64)) if rng.random() < 0.9 else rng.choice((255, 1024, rng.randint(65, 1024)))
    whole_image = rng.random() < 0.5
    file_alignment_zero = rng.random() < 0.5
    edits = rng.randint(0, 8)

    def hook(obuf, meta):
        skip, nsec = meta["skip"], meta["nsec"]
        table = skip + meta["hdr_size"]
        old = bytes(obuf[table : table + 40 * nsec])
        entries = bytearray()
        for index in range(count):
            entries += old[40 * (index % nsec) : 40 * (index % nsec) + 40]
            if whole_image:
                struct.pack_into("<I", entries, 40 * index + 16, skip)
        for _ in range(edits):
            at = 40 * rng.randrange(count) + rng.choice((8, 12, 16))  # VirtualSize, VirtualAddress, SizeOfRawData
            value = struct.unpack_from("<I", entries, at)[0]
            op = rng.randrange(5)
            if op == 0:
                value ^= 1 << rng.randrange(32)
            elif op == 1:
                value = rng.choice(INTERESTING)
            elif op == 2:
                value = skip
            elif op == 3:
                value += rng.choice((-0x1000, -0x10, 0x10, 0x1000, 0x10000))
            else:
                value *= rng.choice((2, 16, 4096))
            struct.pack_into("<I", entries, at, value & 0xFFFFFFFF)
        obuf[table : table + len(old)] = entries
        struct.pack_into("<H", obuf, skip + 6, count)
        if file_alignment_zero:
            struct.pack_into("<I", obuf, skip + 24 + 36, 0)

    hook.count = count
    return hook


def test_fuzz_stored_section_table():
    """Stored section tables of up to 1024 sections through unpack().

    Only ParseError subclasses escape, and the memory traced while unpacking stays within a
    fixed multiple of the payload, plus room for the reference layout, which may zero-fill
    raw data up to the output limit.  One copy of the image per overlapping section exceeded
    it (12 MiB here).  Tracing is slow, so it covers every table of more than 64 sections and
    every 8th smaller one.
    """
    rng = random.Random(42)
    original = pe_sample(False).data
    results = traced = 0
    for index in range(ITERATIONS):
        hook = _stored_table_mutation(rng)
        packed = pb.pack_pe(original, 15, 0, payload_hook=hook)
        info = detect.detect_upx(packed.data)
        trace = hook.count > 64 or not index % 8
        if trace:
            tracemalloc.start()
        try:
            result = safe(unpack.unpack, packed.data, SMALL, info=info)
            peak = tracemalloc.get_traced_memory()[1] if trace else 0
        finally:
            if trace:
                tracemalloc.stop()
        traced += trace
        assert peak <= 2 * SMALL.max_output + 16 * len(packed.payload), (index, hook.count, peak)
        if result is not None:
            results += 1
            assert isinstance(result.data, bytes) and result.container == "pe"
    assert results and traced >= ITERATIONS // 8


_RES_RVAMIN = 0x100000


def _resource_blob():
    """A packed resource directory: a named and an ID type, two names (one shared), three leaves.

    Returns the blob, the offsets of its directories and the offsets of its names.  Every
    data entry points at data inside the blob, preceded by the RVA the data goes back to.
    """
    blob = bytearray(struct.pack("<IIHHHH", 0, 0, 0, 0, 1, 1) + bytes(16))
    dirs = [0]
    for named, ids in ((1, 0), (0, 2), (0, 1), (1, 0), (0, 1)):
        dirs.append(len(blob))
        blob += struct.pack("<IIHHHH", 0, 0, 0, 0, named, ids) + bytes(8 * (named + ids))
    leaves = []
    for _ in range(3):
        leaves.append(len(blob))
        blob += bytes(16)
    names = []
    for text in ("ICON", "AB"):
        names.append(len(blob))
        blob += struct.pack("<H", len(text)) + text.encode("utf-16-le")
    for k, leaf in enumerate(leaves):
        blob += struct.pack("<I", _RES_RVAMIN + 0x100 * k)
        struct.pack_into("<IIII", blob, leaf, 0x1000 + len(blob), 6 + k, 0, 0)  # build_pe puts the section at 0x1000
        blob += bytes((0x41 + k,)) * pe.align_up(6 + k, 4)
    root, named_type, id_type, lang0, named_lang, lang2 = dirs
    struct.pack_into("<II", blob, root + 16, names[0] | 0x80000000, named_type | 0x80000000)
    struct.pack_into("<II", blob, root + 24, pe_unpack.RT_GROUP_ICON, id_type | 0x80000000)
    struct.pack_into("<II", blob, named_type + 16, names[0] | 0x80000000, lang0 | 0x80000000)  # shares the type name
    struct.pack_into("<IIII", blob, id_type + 16, 1, named_lang | 0x80000000, 2, lang2 | 0x80000000)
    struct.pack_into("<II", blob, lang0 + 16, 0x409, leaves[0])
    struct.pack_into("<II", blob, named_lang + 16, names[1] | 0x80000000, leaves[1])
    struct.pack_into("<II", blob, lang2 + 16, 0x407, leaves[2])
    return bytes(blob), dirs, names


def _mutate_resources(rng, blob, dirs, names):
    """Generic mutations, or targeted ones: entry counts, name lengths and redirected offsets."""
    if rng.random() < 0.4:
        return mutate(rng, blob)
    buf = bytearray(blob)
    for _ in range(rng.randint(1, 4)):
        kind = rng.randrange(3)
        if kind == 0:  # NumberOfNamedEntries or NumberOfIdEntries
            value = rng.choice((0, 1, 2, 0x100, 0x7FFF, 0xFFFF, rng.randrange(1 << 16)))
            struct.pack_into("<H", buf, rng.choice(dirs) + rng.choice((12, 14)), value)
        elif kind == 1:  # name length
            struct.pack_into("<H", buf, rng.choice(names), rng.choice((0, 1, 0x7FFF, 0xFFFF, rng.randrange(1 << 16))))
        else:  # a name or child offset pointing somewhere else, with or without the high bit
            entry = rng.choice(dirs) + 16 + 8 * rng.randrange(2) + rng.choice((0, 4))
            target = rng.choice((rng.randrange(len(buf) + 64), 0, 16, rng.choice(dirs), rng.choice(names), 0x7FFFFFFF))
            struct.pack_into("<I", buf, entry, target | rng.choice((0, 0x80000000)))
    return bytes(buf)


def test_fuzz_resource_tree(small_pe_pair):
    rng = random.Random(42)
    _, packed = small_pe_pair
    skip = pe_unpack.payload_header_offset(packed.payload)
    header_blob = packed.payload[skip : skip + pe.NT_HEADERS_SIZE_PE32]
    unpacker = pe_unpack._PEUnpacker(packed.data, detect.detect_upx(packed.data), SMALL, Monitor())
    seed, dirs, names = _resource_blob()
    built = restored = 0
    slowest = 0.0
    for index in range(ITERATIONS):
        blob = (_mutate_resources(rng, seed, dirs, names) if index else seed) or b"\x00"
        start = time.process_time()
        img = pe.parse_pe(pb.build_pe([(".rsrc", blob, pb.DATA)], 0, extra_dirs={pe.DIR_RESOURCE: (0x1000, len(blob))}).data)
        limit = rng.choice((len(blob), img.sections[0].raw_size, rng.randrange(len(blob) + 1)))
        tree = safe(pe_unpack._ResourceTree, img, 0x1000, limit)
        if tree is not None:
            assert len(tree.build()) == tree.dirsize
            built += 1
        unpacker.pe, unpacker.msgs, unpacker.restored = img, Messages(), []
        header = pe_unpack._Header(header_blob)
        header.set_directory(pe.DIR_RESOURCE, _RES_RVAMIN + 0x2000, 0x100)
        image = pe_unpack._Image(bytearray(0x4000), _RES_RVAMIN)
        extra = struct.pack("<H", rng.choice((0, 3)))  # icon-directory count
        assert unpacker._resources(image, header, extra, 0, len(extra)) == 2  # ParseError becomes an issue
        restored += unpacker.restored == ["resources"]
        slowest = max(slowest, time.process_time() - start)
    assert built and restored
    if os.environ.get("UPX_UNPACKER_PERF"):
        assert slowest < 5.0  # CPU seconds for one case: the node and size limits keep every walk short


def test_fuzz_unpack_elf(small_elf_pair):
    rng = random.Random(42)
    built, packed = small_elf_pair
    focus_regions = [(packed.l_info_offset, packed.l_info_offset + 80), (len(packed.data) - 60, len(packed.data))]
    successes = 0
    for _ in range(ITERATIONS):
        data = mutate(rng, packed.data, rng.choice(focus_regions))
        info = detect.detect_upx(data)
        if info is None:
            continue
        result = safe(unpack.unpack, data, SMALL, info=info)
        if result is not None:
            successes += 1
            assert isinstance(result.data, bytes)
    assert successes


def test_fuzz_pure_python_lzma():
    rng = random.Random(42)
    sample = b"pure python lzma fuzz " * 30 + bytes(range(64))
    stream = codecs.lzma_compress_upx(sample, lc=3, lp=0, pb=2)[2:]
    for _ in range(ITERATIONS):
        data = mutate(rng, stream)
        lc, lp, pb_bits = rng.randrange(9), rng.randrange(5), rng.randrange(5)
        partial = rng.random() < 0.3
        out = safe(lzma_py.lzma1_decompress, data, len(sample), lc, lp, pb_bits, partial=partial)
        assert out is None or len(out) <= len(sample)


def _export_body(exp_rva: int) -> bytes:
    """A packed export directory: three functions (one forwarder), two names, then the strings."""
    funcs = exp_rva + 40
    nameptrs = funcs + 12
    ords = nameptrs + 8
    strings = ords + 4
    pool = bytearray(b"lib.dll\x00")
    name_rvas = []
    for name in (b"alpha", b"beta"):
        name_rvas.append(strings + len(pool))
        pool += name + b"\x00"
    forwarder = strings + len(pool)
    pool += b"OTHER.func\x00"
    header = struct.pack("<IIHHIIIIIII", 0, 0, 0, 0, strings, 1, 3, 2, funcs, nameptrs, ords)
    return header + struct.pack("<III", 0x2000, forwarder, 0x2010) + struct.pack("<II", *name_rvas) + \
        struct.pack("<HH", 0, 2) + bytes(pool)


def test_fuzz_export_rebuild():
    rng = random.Random(42)
    exp_rva = 0x1000
    body = _export_body(exp_rva)
    targets = INTERESTING + (0xFFFFFFF0, 0xFFFFFF00, 0xFFFF0000, (1 << 32) - len(body), 0x8000)
    rebuilt = 0
    for _ in range(ITERATIONS):
        data = mutate(rng, body, (0, 40)) if rng.random() < 0.8 else body
        img = pe.parse_pe(pb.build_pe([(".edata", data.ljust(0x200, b"\x00"), pb.CODE)], 0).data)
        size = rng.choice((len(body), len(data), rng.randrange(0x400), 0x7FFFFFFF))
        out = safe(pe_unpack._rebuild_exports, img, exp_rva, size, rng.choice(targets))
        if out is not None:
            rebuilt += 1
            assert len(out) >= 40
    assert rebuilt


def test_fuzz_upx_imports():
    rng = random.Random(42)
    entries = [imports.ImportEntry("a.dll", ["f", "#3", "gggg"], 0x10), imports.ImportEntry("b.dll", ["h"], 0x20)]
    blob = imports.build_upx_imports(entries, dll_refs={"a.dll": 0x70, "b.dll": 0x78})
    blob = blob.ljust(0x70, b"\x00") + b"a.dll\x00\x00\x00b.dll\x00"
    inline = imports.build_upx_imports(entries, inline_dll_names=True)
    for _ in range(ITERATIONS):
        out = safe(imports.parse_upx_imports, mutate(rng, blob), max_dlls=16, max_imports=64)
        assert out is None or all(isinstance(e.dll, str) for e in out)
        safe(imports.parse_upx_imports, mutate(rng, inline), inline_dll_names=True)
        safe(imports.parse_upx_imports, mutate(rng, blob), dll_name_resolver=lambda ref: "x.dll")


def _section_rva(rng: random.Random) -> int:
    """Usually a plausible RVA; sometimes one near 4 GiB, where the import section would start above 2**32."""
    if rng.random() < 0.15:
        return rng.choice((0xFFFFF000, 0xFFFFFFFF - rng.randrange(1 << 16), 0x80000000, 0x20000000))
    return rng.choice((0x1000, rng.randrange(1 << 16)))


def test_fuzz_pe_parser_and_rebuild(small_pe_pair):
    rng = random.Random(42)
    built, packed = small_pe_pair
    for _ in range(ITERATIONS):
        data = mutate(rng, built.data if rng.random() < 0.5 else packed.data, (0, 0x200))
        img = safe(pe.parse_pe, data)
        if img is not None:
            img.rva_to_offset(rng.randrange(1 << 20))
            safe(img.read_rva, rng.randrange(1 << 16), rng.randrange(64))
            safe(img.read_cstring_rva, rng.randrange(1 << 16))
            specs = [
                pe_rebuild.SectionSpec(".s", _section_rva(rng), bytes(rng.randrange(64)), rng.randrange(0x3000))
                for _ in range(rng.randint(0, 3))
            ]
            entries = [imports.ImportEntry("k.dll", ["f"], rng.choice((0, 0x1000, rng.randrange(1 << 32))))] if rng.random() < 0.5 else []
            out = safe(pe_rebuild.rebuild_pe, data, specs, rng.randrange(1 << 16), entries)
            if out is not None:
                assert pe.parse_pe(out).number_of_sections == len(specs) + (1 if entries else 0)


def test_fuzz_elf_parser_and_rebuild(small_elf_pair):
    rng = random.Random(42)
    built, packed = small_elf_pair
    for _ in range(ITERATIONS):
        data = mutate(rng, built.data, (0, 0x80))
        header = safe(elf.parse_elf_header, data)
        if header is not None:
            safe(elf.parse_program_headers, data, header)
        out = safe(elf_rebuild.rebuild_elf, packed.data, data, rng.choice((None, rng.randrange(1 << 32))),
                   file_size=rng.choice((None, len(built.data), rng.randrange(1, 1 << 16))), max_size=1 << 20)
        if out is not None:
            elf.parse_elf_header(out)


@pytest.fixture(scope="module")
def embedded_samples():
    small_pe = pb.build_pe([(".text", code_bytes(7, 400), pb.CODE)], 0, is64=True)
    inner_pe = pb.pack_pe(
        pb.build_pe([(".text", code_bytes(8, 500), pb.CODE)], 0, imports=[("KERNEL32.dll", ["Sleep"])]).data, 2, 0x26
    )
    small_elf = eb.build_elf([(code_bytes(9, 300), eb.PF_R | eb.PF_X)], 0, is64=False)
    inner_elf = eb.pack_elf(eb.build_elf([(code_bytes(10, 400), eb.PF_R | eb.PF_X)], 0).data, 2, blocksize=0x200)
    return (small_pe.data + inner_pe.data, len(small_pe.data)), (small_elf.data + inner_elf.data, len(small_elf.data))


def test_fuzz_embedded_detection(embedded_samples):
    rng = random.Random(42)
    for index in range(ITERATIONS):
        blob, boundary = embedded_samples[index % 2]
        data = mutate(rng, blob, focus=(boundary, boundary + 256))
        info = detect.detect_upx(data)
        assert info is None or isinstance(info, detect.UPXInfo)
        if info is not None and info.embedded:
            assert not info.unpackable and info.confidence <= 20
            assert info.embedded_offset is not None
            with pytest.raises(ParseError):
                unpack.unpack(data, SMALL, info=info)

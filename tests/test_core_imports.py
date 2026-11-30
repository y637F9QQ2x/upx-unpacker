from __future__ import annotations

import random
import struct

import pytest

from upx_unpacker.core.errors import LimitError, ParseError, TruncatedError
from upx_unpacker.core.imports import (
    ImportEntry,
    build_upx_imports,
    is_ordinal_name,
    ordinal_name,
    ordinal_of,
    parse_upx_imports,
)


def _fixture() -> bytes:
    """Hand-assembled table: names stored in the same buffer at offsets 0x40 / 0x50."""
    table = bytearray()
    table += struct.pack("<II", 0x40, 0x2000)
    table += b"\x01GetProcAddress\x00" + b"\xff" + struct.pack("<H", 17) + b"\x01Sleep\x00" + b"\x00"
    table += struct.pack("<II", 0x50, 0x2020)
    table += b"\xff" + struct.pack("<H", 115) + b"\x00"
    table += b"\x00\x00\x00\x00"
    blob = bytearray(0x60)
    blob[: len(table)] = table
    blob[0x40:0x4D] = b"KERNEL32.DLL\x00"
    blob[0x50:0x5B] = b"WS2_32.dll\x00"
    return bytes(blob)


def test_parse_fixture_with_names_in_buffer():
    entries = parse_upx_imports(_fixture())
    assert [(e.dll, e.names, e.iat_rva) for e in entries] == [
        ("KERNEL32.DLL", ["GetProcAddress", "#17", "Sleep"], 0x2000),
        ("WS2_32.dll", ["#115"], 0x2020),
    ]
    assert entries[0].ordinals == [17]


def test_parse_with_resolver_and_offset():
    names = {0x10: "a.dll", 0x20: "b.dll"}
    blob = b"PAD!" + struct.pack("<II", 0x10, 4) + b"\x01f\x00\x00" + struct.pack("<II", 0x20, 8) + b"\x00" + bytes(4)
    entries = parse_upx_imports(blob, 4, dll_name_resolver=names.__getitem__)
    assert [(e.dll, e.names, e.iat_rva) for e in entries] == [("a.dll", ["f"], 4), ("b.dll", [], 8)]


def test_resolver_failures_become_parse_errors():
    blob = struct.pack("<II", 1, 0) + b"\x00" + bytes(4)
    with pytest.raises(ParseError, match="resolve"):
        parse_upx_imports(blob, dll_name_resolver={}.__getitem__)
    with pytest.raises(ParseError, match="string"):
        parse_upx_imports(blob, dll_name_resolver=lambda ref: 5)  # type: ignore[arg-type, return-value]

    def raising(ref):
        raise TruncatedError("no such name")

    with pytest.raises(TruncatedError):
        parse_upx_imports(blob, dll_name_resolver=raising)


def test_inline_layout():
    blob = b"user32.dll\x00\x01MessageBoxA\x00\xff\x02\x00\x00gdi32.dll\x00\x00\x00"
    entries = parse_upx_imports(blob, inline_dll_names=True)
    assert [(e.dll, e.names, e.iat_rva) for e in entries] == [
        ("user32.dll", ["MessageBoxA", "#2"], 0),
        ("gdi32.dll", [], 0),
    ]


@pytest.mark.parametrize(
    "blob,match",
    [
        (b"", "exceeds"),  # truncated reference
        (struct.pack("<II", 0x40, 0), "exceeds"),  # missing entry list
        (struct.pack("<II", 0x40, 0) + b"\x01abc", "unterminated"),
        (struct.pack("<II", 0x40, 0) + b"\x07", "unknown import entry type"),
        (struct.pack("<II", 0x40, 0) + b"\x01\x00\x00", "empty import name"),
        (struct.pack("<II", 0x40, 0) + b"\x01a\tb\x00\x00", "control characters"),
        (struct.pack("<II", 0x40, 0) + b"\xff\x01", "exceeds"),  # truncated ordinal
    ],
)
def test_malformed_entries_raise_parse_errors(blob, match):
    with pytest.raises(ParseError, match=match):
        parse_upx_imports(blob, dll_name_resolver=lambda ref: "k.dll")


def test_bad_dll_names_raise_parse_errors():
    with pytest.raises(TruncatedError):
        parse_upx_imports(struct.pack("<II", 0x400, 0) + b"\x00" + bytes(4))
    with pytest.raises(ParseError, match="empty DLL name"):
        parse_upx_imports(struct.pack("<II", 9, 0) + b"\x00\x00" + bytes(4))
    with pytest.raises(ParseError, match="empty DLL name"):
        parse_upx_imports(struct.pack("<II", 1, 0) + b"\x00" + bytes(4), dll_name_resolver=lambda ref: "")


def test_limits():
    entries = [ImportEntry(f"d{i}.dll", ["f"], i) for i in range(5)]
    refs = {e.dll: 0x1000 + i for i, e in enumerate(entries)}
    blob = build_upx_imports(entries, dll_refs=refs)
    names = {v: k for k, v in refs.items()}
    assert len(parse_upx_imports(blob, dll_name_resolver=names.__getitem__)) == 5
    with pytest.raises(LimitError):
        parse_upx_imports(blob, dll_name_resolver=names.__getitem__, max_dlls=4)
    with pytest.raises(LimitError):
        parse_upx_imports(blob, dll_name_resolver=names.__getitem__, max_imports=4)
    long_name = build_upx_imports([ImportEntry("x.dll", ["a" * 40])], dll_refs={"x.dll": 1})
    with pytest.raises(LimitError):
        parse_upx_imports(long_name, dll_name_resolver=lambda ref: "x.dll", max_name=10)


def test_round_trip_both_layouts():
    rng = random.Random(42)
    for _ in range(200):
        entries = []
        for index in range(rng.randint(0, 6)):
            names = []
            for _ in range(rng.randint(0, 8)):
                if rng.random() < 0.3:
                    names.append(ordinal_name(rng.randrange(0x10000)))
                else:
                    names.append("".join(rng.choice("abcdefXYZ_0123456789") for _ in range(rng.randint(1, 30))))
            entries.append(ImportEntry(f"lib{index}_{rng.randrange(99)}.dll", names, rng.randrange(1 << 32)))
        refs = {e.dll: 0x100 + 16 * i for i, e in enumerate(entries)}
        names_by_ref = {v: k for k, v in refs.items()}
        blob = build_upx_imports(entries, dll_refs=refs)
        parsed = parse_upx_imports(blob, dll_name_resolver=names_by_ref.__getitem__)
        assert [(e.dll, e.names, e.iat_rva) for e in parsed] == [(e.dll, e.names, e.iat_rva) for e in entries]
        inline = build_upx_imports(entries, inline_dll_names=True)
        parsed = parse_upx_imports(inline, inline_dll_names=True)
        assert [(e.dll, e.names) for e in parsed] == [(e.dll, e.names) for e in entries]


def test_builder_validation():
    with pytest.raises(ValueError):
        build_upx_imports([ImportEntry("a.dll", ["f"])])
    with pytest.raises(ValueError):
        build_upx_imports([ImportEntry("a.dll", ["f"])], dll_refs={"a.dll": 0})
    with pytest.raises(ValueError):
        build_upx_imports([ImportEntry("", ["f"])], inline_dll_names=True)
    with pytest.raises(ValueError):
        build_upx_imports([ImportEntry("a.dll", [""])], inline_dll_names=True)


def test_ordinal_helpers():
    assert ordinal_name(5) == "#5" and ordinal_of("#5") == 5 and is_ordinal_name("#65535")
    for text in ("#", "#x", "5", "#65536", "name", "#-1"):
        assert ordinal_of(text) is None

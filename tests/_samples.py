"""Cached sample binaries shared by several test modules (all generated, nothing committed)."""

from __future__ import annotations

import functools
import random

import _elf_builder as eb
import _pe_builder as pb

IMPORTS = (
    ("KERNEL32.dll", ("GetProcAddress", "LoadLibraryA", 17, "VirtualProtect")),
    ("USER32.dll", ("MessageBoxA",)),
    ("WS2_32.dll", (3, 115)),
)


def code_bytes(seed: int, size: int, *, call_ratio: float = 0.08, jumps: bool = True) -> bytes:
    """x86-flavoured bytes with CALL/JMP rel32 instructions whose targets lie inside the buffer."""
    rng = random.Random(seed)
    out = bytearray()
    filler = b"\x55\x8b\xec\x83\xc4\x90\x33\xc0\xc3\x89\x45\x08\x6a\x00"
    while len(out) < size:
        if rng.random() < call_ratio:
            opcode = 0xE9 if jumps and rng.random() < 0.3 else 0xE8
            target = rng.randrange(size)
            disp = (target - (len(out) + 5)) & 0xFFFFFFFF
            out += bytes((opcode,)) + disp.to_bytes(4, "little")
        else:
            out.append(rng.choice(filler))
    return bytes(out[:size])


@functools.lru_cache(maxsize=None)
def pe_sample(is64: bool = False) -> pb.BuiltPE:
    text = code_bytes(1 if is64 else 2, 6000)
    data = b"configuration=" + bytes(range(256)) * 6 + b"\x00" * 300
    rdata = b"Hello from the original image\x00" * 20
    return pb.build_pe(
        [(".text", text, pb.CODE), (".rdata", rdata, pb.RDATA), (".data", data, pb.DATA)],
        0x40,
        imports=[(dll, list(names)) for dll, names in IMPORTS],
        is64=is64,
        vsizes=[len(text), len(rdata), len(data) + 0x800],
    )


@functools.lru_cache(maxsize=None)
def packed_pe(is64: bool = False, method: int = 8, filter_id: int = 0x26) -> pb.PackedPE:
    return pb.pack_pe(pe_sample(is64).data, method, filter_id)


@functools.lru_cache(maxsize=None)
def elf_sample(is64: bool = True, big_endian: bool = False) -> eb.BuiltELF:
    text = code_bytes(3 if is64 else 4, 5000)
    data = b"elf data segment " * 200
    return eb.build_elf(
        [(text, eb.PF_R | eb.PF_X), (data, eb.PF_R | eb.PF_W)],
        0x10,
        is64=is64,
        big_endian=big_endian,
        section_headers=True,
        trailing=b"trailing-metadata" * 4,
        gap=0x300,
    )


@functools.lru_cache(maxsize=None)
def packed_elf(is64: bool = True, big_endian: bool = False, method: int = 8, filter_id: int = 0x49) -> eb.PackedELF:
    return eb.pack_elf(elf_sample(is64, big_endian).data, method, filter_id=filter_id)

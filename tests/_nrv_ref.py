"""In-test reference encoder for the NRV2B / NRV2D / NRV2E bit streams.

The encoder is written directly from the stream description in
``upx_unpacker/core/nrv.py`` and is deliberately independent of the decoder:
it emits explicit commands (literal / match with offset / match reusing the
previous offset) and a separate simulator (:func:`expand`) defines the
expected output of a command list.
"""

from __future__ import annotations

import random
from typing import List, Sequence, Tuple, Union

FAR = {"2b": 0xD00, "2d": 0x500, "2e": 0x500}
EOF_PREFIX = 0xFFFFFF + 3

Command = Union[Tuple[str, int], Tuple[str, int, int]]


class BitWriter:
    """Emits bit words lazily, exactly where the decoder will refill them."""

    def __init__(self, bits: int) -> None:
        assert bits in (8, 16, 32)
        self.bits = bits
        self.nbytes = bits // 8
        self.out = bytearray()
        self.slot = -1
        self.word = 0
        self.used = bits

    def bit(self, value: int) -> None:
        if self.used == self.bits:
            self._flush()
            self.slot = len(self.out)
            self.out += bytes(self.nbytes)
            self.word = 0
            self.used = 0
        self.used += 1
        if value:
            self.word |= 1 << (self.bits - self.used)

    def byte(self, value: int) -> None:
        self.out.append(value & 0xFF)

    def _flush(self) -> None:
        if self.slot >= 0:
            self.out[self.slot : self.slot + self.nbytes] = self.word.to_bytes(self.nbytes, "little")

    def getvalue(self) -> bytes:
        self._flush()
        return bytes(self.out)


def put_gamma(w: BitWriter, value: int) -> None:
    """``v = 1; repeat v = 2v + bit until stop bit`` (value >= 2)."""
    assert value >= 2
    for k in range(value.bit_length() - 2, -1, -1):
        w.bit((value >> k) & 1)
        w.bit(1 if k == 0 else 0)


def put_prefix_2d(w: BitWriter, value: int, last: bool = True) -> None:
    """NRV2D/NRV2E offset prefix (value >= 2)."""
    assert value >= 2
    if value < 4:
        w.bit(value & 1)
        w.bit(1 if last else 0)
        return
    low = value & 1
    half = value >> 1
    mid = half & 1
    previous = (half >> 1) + 1
    put_prefix_2d(w, previous, last=False)
    w.bit(mid)
    w.bit(low)
    w.bit(1 if last else 0)


def encode(commands: Sequence[Command], variant: str, bits: int = 32) -> bytes:
    """Encode a command list; ``("lit", b)``, ``("match", off, length)``, ``("rep", length)``."""
    far = FAR[variant]
    w = BitWriter(bits)
    last_off = 1
    produced = 0
    for cmd in commands:
        if cmd[0] == "lit":
            w.bit(1)
            w.byte(cmd[1])
            produced += 1
            continue
        if cmd[0] == "rep":
            off, length, reuse = last_off, cmd[1], True
        else:
            off, length, reuse = cmd[1], cmd[2], False
        assert 1 <= off <= produced, (off, produced)
        base = length - 1 - (1 if off > far else 0)
        assert base >= 1, (off, length)
        w.bit(0)
        if variant == "2b":
            if reuse:
                put_gamma(w, 2)
            else:
                raw = off - 1
                put_gamma(w, (raw >> 8) + 3)
                w.byte(raw & 0xFF)
            if base <= 3:
                w.bit(base >> 1)
                w.bit(base & 1)
            else:
                w.bit(0)
                w.bit(0)
                put_gamma(w, base - 2)
        else:
            if variant == "2d":
                first = base >> 1 if base <= 3 else 0
            else:
                first = 1 if base <= 2 else 0
            if reuse:
                put_prefix_2d(w, 2)
                w.bit(first)
            else:
                raw = ((off - 1) << 1) | (1 - first)
                put_prefix_2d(w, (raw >> 8) + 3)
                w.byte(raw & 0xFF)
            if variant == "2d":
                if base <= 3:
                    w.bit(base & 1)
                else:
                    w.bit(0)
                    put_gamma(w, base - 2)
            else:
                if base <= 2:
                    w.bit(base - 1)
                elif base <= 4:
                    w.bit(1)
                    w.bit(base - 3)
                else:
                    w.bit(0)
                    put_gamma(w, base - 3)
        last_off = off
        produced += length
    w.bit(0)
    if variant == "2b":
        put_gamma(w, EOF_PREFIX)
    else:
        put_prefix_2d(w, EOF_PREFIX)
    w.byte(0xFF)
    return w.getvalue()


def expand(commands: Sequence[Command]) -> bytes:
    """Reference semantics of a command list (byte-by-byte overlapping copies)."""
    out = bytearray()
    last_off = 1
    for cmd in commands:
        if cmd[0] == "lit":
            out.append(cmd[1])
            continue
        if cmd[0] == "rep":
            off, length = last_off, cmd[1]
        else:
            off, length = cmd[1], cmd[2]
        for _ in range(length):
            out.append(out[-off])
        last_off = off
    return bytes(out)


def min_length(variant: str, off: int) -> int:
    return 3 if off > FAR[variant] else 2


def lz77(data: bytes, variant: str, max_chain: int = 24) -> List[Command]:
    """Greedy LZ77 parse producing literals, matches and offset reuses."""
    cmds: List[Command] = []
    table: dict = {}
    n = len(data)
    i = 0
    last_off = 0
    while i < n:
        best_len, best_off, use_rep = 0, 0, False
        if last_off and i >= last_off:
            length = 0
            while i + length < n and data[i + length] == data[i + length - last_off] and length < 4096:
                length += 1
            if length >= min_length(variant, last_off):
                best_len, best_off, use_rep = length, last_off, True
        if i + 3 <= n:
            key = data[i : i + 3]
            for pos in reversed(table.get(key, [])[-max_chain:]):
                off = i - pos
                length = 0
                while i + length < n and data[i + length] == data[pos + length] and length < 4096:
                    length += 1
                if length >= min_length(variant, off) and length > best_len + (1 if use_rep else 0):
                    best_len, best_off, use_rep = length, off, False
        if best_len:
            cmds.append(("rep", best_len) if use_rep else ("match", best_off, best_len))
            last_off = best_off
            step = best_len
        else:
            cmds.append(("lit", data[i]))
            step = 1
        for k in range(i, min(i + step, n - 2)):
            table.setdefault(data[k : k + 3], []).append(k)
        i += step
    return cmds


def compress(data: bytes, variant: str, bits: int = 32) -> bytes:
    return encode(lz77(data, variant), variant, bits)


def random_commands(rng: random.Random, count: int, variant: str) -> List[Command]:
    """Random but valid command lists that exercise every code path."""
    far = FAR[variant]
    cmds: List[Command] = []
    produced = 0
    have_offset = False
    last_off = 1
    for _ in range(count):
        roll = rng.random()
        if produced == 0 or roll < 0.35:
            cmds.append(("lit", rng.randrange(256)))
            produced += 1
            continue
        if roll < 0.5 and have_offset:
            length = rng.choice([min_length(variant, last_off), 3, 4, 5, 6, 9, 17, 40, 300])
            length = max(length, min_length(variant, last_off))
            cmds.append(("rep", length))
            produced += length
            continue
        pick = rng.random()
        if pick < 0.5:
            off = rng.randint(1, min(produced, 16))
        elif pick < 0.8:
            off = rng.randint(1, min(produced, 0x1000))
        else:
            off = rng.choice([far - 1, far, far + 1, 0xFF, 0x100, 0x101, 0x1FF, produced])
            off = max(1, min(off, produced))
        length = rng.choice([2, 3, 4, 5, 6, 7, 8, 12, 33, 129, 1000])
        length = max(length, min_length(variant, off))
        cmds.append(("match", off, length))
        produced += length
        have_offset = True
        last_off = off
    return cmds

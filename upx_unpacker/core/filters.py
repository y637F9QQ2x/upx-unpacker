"""Branch-target ("call trick") filters of the UPX container format.

Before compression UPX rewrites the relative displacement of branch and call
instructions into an absolute value, because absolute targets repeat far more
often and compress better.  Unpacking has to convert them back exactly the
way the reference unpacker does, otherwise every converted branch keeps a
wrong target.

Every filter is identified by the one-byte id stored in the PackHeader (PE)
or in each ``b_info`` block header (ELF).  The unfilter routines below follow
the UPX format semantics bit for bit, including their scan order, the
position after which a converted instruction resumes the scan and the buffer
size limits:

``ct32`` 0x11-0x19
    Every ``E8`` (0x11/0x14/0x17), ``E9`` (0x12/0x15/0x18) or both
    (0x13/0x16/0x19) at position ``i`` with ``i + 5 < len`` is converted and
    the scan resumes at ``i + 5``.  The field at ``a = i + 1`` holds
    ``disp + a + addvalue``; 0x11-0x13 store it little-endian, 0x14-0x16
    big-endian, 0x17-0x19 convert a big-endian original to little-endian.

``cto`` 0x24-0x26, 0x36, 0x46
    Only instructions whose target lies inside the buffer are converted; the
    field becomes the marker byte ``cto8`` followed by the 24-bit big-endian
    value ``disp + i + 1 + addvalue``.  0x24 handles ``E8``, 0x25 ``E9``,
    0x26/0x36/0x46 both.

``ctok`` 0x49
    Like ``cto`` for ``E8``/``E9`` plus the 6-byte ``0F 8x`` conditional
    jumps (the opcode position is the ``8x`` byte; it is only examined when
    it does not directly follow a converted instruction).

``ctojr`` 0x80-0x87
    ``E8``/``E9``/``0F 8x`` with per-kind modes (off, absolute, or a
    move-to-front cache of the 32 most recent targets) and the ``0F``/``8x``
    bytes of converted conditional jumps swapped.

``ct24arm`` 0x50 (LE) / 0x51 (BE), ``ct26arm`` 0x52, ``CTarm64`` 0x53
    Word-aligned ARM ``BL``/``B`` (and for 0x53 also ``B.cond``, ``CBZ`` and
    ``TBZ``) displacements become ``disp + word_index (+ addvalue)``.

``auipc`` 0x55
    RISC-V ``AUIPC`` + following instruction pairs are folded into an
    absolute big-endian address.

``ppcbxx`` 0xd0
    PowerPC ``b``/``bl`` whose target lies inside the buffer carry a 4-bit
    marker and an absolute 22-bit target.

``addvalue`` is the filter base: ``BaseOfCode - rvamin`` for PE payloads and
0 for ELF blocks.  :func:`apply_filter` implements the packer direction (used
to build test fixtures); :func:`unfilter` is its exact inverse.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Tuple

from .errors import FilterError, LimitError
from .reader import BytesLike, as_bytes

__all__ = [
    "FILTER_CALLS",
    "FILTER_CALLS_JUMPS",
    "FILTER_NAMES",
    "FilterResult",
    "MAX_FILTER_SIZE",
    "SUPPORTED_FILTERS",
    "StubHint",
    "apply_filter",
    "cto_filter_apply",
    "cto_filter_undo",
    "filter_kind",
    "filter_name",
    "filter_opcodes",
    "guess_cto8",
    "guess_filter",
    "is_supported_filter",
    "stub_filter_hint",
    "uses_marker",
    "unfilter",
]

#: x86 CALL/JMP + conditional jumps (``ctok``); the default for most x86/x64 targets.
FILTER_CALLS = 0x49
#: x86 CALL + JMP (``ctoj``).
FILTER_CALLS_JUMPS = 0x46

#: Largest buffer the filters accept (256 MiB); larger inputs raise :class:`LimitError`.
MAX_FILTER_SIZE = 256 * 1024 * 1024

_MASK32 = 0xFFFFFFFF
_E8 = 0xE8
_E9 = 0xE9

#: id -> (kind, minimum length, maximum length or 0 for unlimited).  A buffer
#: outside these bounds is left unchanged, exactly like the reference unpacker.
_SPECS: Dict[int, Tuple[str, int, int]] = {}
for _fid in range(0x11, 0x1A):
    _SPECS[_fid] = ("ct32", 6, 0)
for _fid in (0x24, 0x25, 0x26, 0x36, 0x46):
    _SPECS[_fid] = ("cto", 6, 0x00FFFFFF)
_SPECS[0x49] = ("ctok", 6, 0x00FFFFFF)
_SPECS[0x50] = ("ct24arm_le", 8, 0x01FFFFFF)
_SPECS[0x51] = ("ct24arm_be", 8, 0x01FFFFFF)
_SPECS[0x52] = ("ct26arm", 8, 0x03FFFFFF)
_SPECS[0x53] = ("ctarm64", 8, 0x03FFFFFF)
_SPECS[0x55] = ("auipc", 8, 0x40000000)
for _fid in range(0x80, 0x88):
    _SPECS[_fid] = ("ctojr", 8, 0x00FFFFFF)
_SPECS[0xD0] = ("ppcbxx", 8, 0)
del _fid

SUPPORTED_FILTERS: FrozenSet[int] = frozenset(_SPECS)

FILTER_NAMES: Dict[str, str] = {
    "ct32": "x86 CALL/JMP (absolute)",
    "cto": "x86 CALL/JMP (marker)",
    "ctok": "x86 CALL/JMP/Jcc (marker)",
    "ctojr": "x86 CALL/JMP/Jcc (marker, MRU)",
    "ct24arm_le": "ARM BL (little endian)",
    "ct24arm_be": "ARM BL (big endian)",
    "ct26arm": "ARM64 B/BL",
    "ctarm64": "ARM64 B/BL/B.cond/CBZ/TBZ",
    "auipc": "RISC-V AUIPC",
    "ppcbxx": "PowerPC B/BL",
}

#: x86 opcode bytes examined per id (``0x0F`` stands for the ``0F 8x`` conditional jumps).
_X86_OPCODES: Dict[int, FrozenSet[int]] = {
    0x11: frozenset({_E8}), 0x12: frozenset({_E9}), 0x13: frozenset({_E8, _E9}),
    0x14: frozenset({_E8}), 0x15: frozenset({_E9}), 0x16: frozenset({_E8, _E9}),
    0x17: frozenset({_E8}), 0x18: frozenset({_E9}), 0x19: frozenset({_E8, _E9}),
    0x24: frozenset({_E8}), 0x25: frozenset({_E9}), 0x26: frozenset({_E8, _E9}),
    0x36: frozenset({_E8, _E9}), 0x46: frozenset({_E8, _E9}),
    0x49: frozenset({_E8, _E9, 0x0F}),
}
for _fid in range(0x80, 0x88):
    _X86_OPCODES[_fid] = frozenset({_E8, _E9, 0x0F})
del _fid

#: Scanners: plain opcodes, and opcodes plus the ``8x`` byte of ``0F 8x`` (lookbehind).
_RE_CALL = re.compile(rb"\xe8")
_RE_JMP = re.compile(rb"\xe9")
_RE_CALL_JMP = re.compile(rb"[\xe8\xe9]")
_RE_JCC = re.compile(rb"[\xe8\xe9]|(?<=\x0f)[\x80-\x8f]")
_RE_JCC_SWAPPED = re.compile(rb"[\xe8\xe9]|(?<=[\x80-\x8f])\x0f")

#: ctojr modes per kind.
_NOFILT, _FNOMRU, _MRUFLT = 0, 1, 2
_N_MRU = 32


@dataclass(frozen=True)
class FilterResult:
    """Output of :func:`apply_filter`."""

    data: bytes
    cto8: int
    calls: int


def is_supported_filter(filter_id: int) -> bool:
    return filter_id in _SPECS


def filter_kind(filter_id: int) -> str:
    """Return the filter family (``"ct32"``, ``"cto"``, ``"ctok"``, ``"ctojr"``, ``"ppcbxx"``, ...)."""
    spec = _SPECS.get(filter_id)
    if spec is None:
        raise FilterError(f"unsupported filter id 0x{filter_id:02x}")
    return spec[0]


def filter_name(filter_id: int) -> str:
    """Human-readable description of a filter id (also for unsupported ids)."""
    spec = _SPECS.get(filter_id)
    if spec is None:
        return f"filter 0x{filter_id:02x}"
    return f"0x{filter_id:02x} ({FILTER_NAMES[spec[0]]})"


def uses_marker(filter_id: int) -> bool:
    """True for filters whose converted instructions carry a ``cto8`` marker."""
    return filter_kind(filter_id) in ("cto", "ctok", "ctojr", "ppcbxx")


def filter_opcodes(filter_id: int) -> FrozenSet[int]:
    """x86 opcode bytes a filter examines (``0x0F`` means the ``0F 8x`` conditional jumps)."""
    ops = _X86_OPCODES.get(filter_id)
    if ops is None:
        raise FilterError(f"filter 0x{filter_id:02x} is not an x86 filter")
    return ops


def _validate(size: int, addvalue: int, cto8: Optional[int]) -> None:
    if size > MAX_FILTER_SIZE:
        raise LimitError(f"filter buffer of {size} bytes exceeds the limit")
    if not isinstance(addvalue, int) or isinstance(addvalue, bool) or not 0 <= addvalue <= _MASK32:
        raise FilterError(f"filter start address {addvalue!r} is out of range")
    if cto8 is not None and (not isinstance(cto8, int) or isinstance(cto8, bool) or not 0 <= cto8 <= 0xFF):
        raise FilterError(f"cto8 marker {cto8!r} is not a byte value")


def _in_bounds(filter_id: int, size: int) -> bool:
    _, low, high = _SPECS[filter_id]
    return size >= low and not (high and size > high)


def _scanner(opcodes: FrozenSet[int]) -> "re.Pattern[bytes]":
    if opcodes == {_E8}:
        return _RE_CALL
    if opcodes == {_E9}:
        return _RE_JMP
    return _RE_CALL_JMP


def _le32(buf: bytearray, pos: int) -> int:
    return buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16) | (buf[pos + 3] << 24)


def _be32(buf: bytearray, pos: int) -> int:
    return (buf[pos] << 24) | (buf[pos + 1] << 16) | (buf[pos + 2] << 8) | buf[pos + 3]


def _put_le32(buf: bytearray, pos: int, value: int) -> None:
    buf[pos : pos + 4] = (value & _MASK32).to_bytes(4, "little")


def _put_be32(buf: bytearray, pos: int, value: int) -> None:
    buf[pos : pos + 4] = (value & _MASK32).to_bytes(4, "big")


# ---------------------------------------------------------------------------
# x86 families
# ---------------------------------------------------------------------------


def _ct32(buf: bytearray, filter_id: int, addvalue: int, forward: bool) -> int:
    ops = _X86_OPCODES[filter_id]
    stored_be = 0x14 <= filter_id <= 0x16
    orig_be = 0x17 <= filter_id <= 0x19
    limit = len(buf) - 5
    scan = _scanner(ops)
    calls = 0
    match = scan.search(buf, 0)
    while match is not None and match.start() < limit:
        i = match.start()
        a = i + 1
        if forward:
            value = _be32(buf, a) if orig_be else _le32(buf, a)
            (_put_be32 if stored_be else _put_le32)(buf, a, value + a + addvalue)
        else:
            value = _be32(buf, a) if stored_be else _le32(buf, a)
            (_put_be32 if orig_be else _put_le32)(buf, a, value - a - addvalue)
        calls += 1
        match = scan.search(buf, i + 5)
    return calls


def _cto_scan(filter_id: int, swapped: bool = False) -> "re.Pattern[bytes]":
    if filter_id == 0x49 or 0x80 <= filter_id <= 0x87:
        return _RE_JCC_SWAPPED if swapped else _RE_JCC
    return _scanner(_X86_OPCODES[filter_id])


def _unfilter_cto(buf: bytearray, filter_id: int, addvalue: int, cto8: int) -> int:
    jcc = filter_id == 0x49
    size5 = len(buf) - 5
    cto = cto8 << 24
    scan = _cto_scan(filter_id)
    calls = 0
    lastcall = 0
    pos = 0
    while True:
        match = scan.search(buf, pos)
        if match is None or match.start() >= size5:
            return calls
        i = match.start()
        if jcc and i == lastcall and buf[i] < 0xE8:
            pos = i + 1  # a conditional jump never starts right after a converted instruction
            continue
        if buf[i + 1] == cto8:
            _put_le32(buf, i + 1, _be32(buf, i + 1) - i - 1 - addvalue - cto)
            calls += 1
            lastcall = pos = i + 5
        else:
            pos = i + 1


def _filter_cto(buf: bytearray, filter_id: int, addvalue: int, cto8: Optional[int]) -> Tuple[int, int]:
    """Packer direction of ``cto``/``ctoj``/``ctok`` (mirrors the reference algorithm)."""
    jcc = filter_id == 0x49
    ops = _X86_OPCODES[filter_id]
    size = len(buf)

    def cond(x: int, lastcall: int) -> bool:
        if x < 0:
            return False
        value = buf[x]
        if value == _E8 or value == _E9:
            return value in ops
        return jcc and lastcall != x and x >= 1 and buf[x - 1] == 0x0F and 0x80 <= value <= 0x8F

    forbidden = [0] * 256
    for ic in range(size - 5):
        if not cond(ic, 0):
            continue
        jc = (_le32(buf, ic + 1) + ic + 1) & _MASK32
        if jc < size:
            if jc + addvalue >= 1 << 24:
                raise FilterError("a call target does not fit into 24 bits")
        else:
            forbidden[buf[ic + 1]] = 1
    if cto8 is None:
        free = [value for value in range(256) if not forbidden[value]]
        if not free:
            raise FilterError("no free cto8 marker byte is available for this buffer")
        cto8 = free[0]
    elif forbidden[cto8]:
        raise FilterError(f"cto8 marker 0x{cto8:02x} collides with an unconverted instruction")
    cto = cto8 << 24
    calls = 0
    lastcall = 0
    lastnoncall = -1
    ic = 0
    while ic < size - 5:
        if not cond(ic, lastcall):
            ic += 1
            continue
        jc = (_le32(buf, ic + 1) + ic + 1) & _MASK32
        if jc < size:
            _put_be32(buf, ic + 1, jc + addvalue + cto)
            if lastnoncall >= 0 and ic - lastnoncall < 5:
                if any(cond(ic - kc, lastcall) and buf[ic - kc + 1] == cto8 for kc in range(4, 0, -1)):
                    _put_le32(buf, ic + 1, jc - ic - 1)
                    if buf[ic + 1] == cto8:  # pragma: no cover - excluded by the marker choice
                        raise FilterError("ambiguous call-trick marker")
                    lastnoncall = ic
                    ic += 1
                    continue
            calls += 1
            ic += 5
            lastcall = ic
        else:
            lastnoncall = ic
            ic += 1
    return cto8, calls


def _ctojr_modes(filter_id: int) -> Tuple[int, int, int]:
    low = 1 + (filter_id & 0x0F)
    call = low % 3
    jmp = (low // 3) % 3
    return call, jmp, jmp


def _mru_update(jc: int, kh: int, mru: List[int], state: List[int]) -> None:
    hand, tail = state
    hand = hand - 1 if hand > 0 else _N_MRU - 1
    previous = mru[hand]
    if previous != 0:
        mru[kh] = previous
    else:  # cold cache: keep the active region contiguous
        tail = tail - 1 if tail > 0 else _N_MRU - 1
        mru[kh] = mru[tail]
        mru[tail] = 0
    mru[hand] = jc
    state[0], state[1] = hand, tail


def _unfilter_ctojr(buf: bytearray, filter_id: int, cto8: int) -> int:
    modes = _ctojr_modes(filter_id)
    size5 = len(buf) - 5
    cto = cto8 << 24
    mru = [0] * _N_MRU
    state = [0, 0]  # hand, tail
    scan = _RE_JCC_SWAPPED
    calls = 0
    lastcall = 0
    pos = 0
    while True:
        match = scan.search(buf, pos)
        if match is None or match.start() >= size5:
            return calls
        i = match.start()
        opcode = buf[i]
        which = 0 if opcode == _E8 else 1 if opcode == _E9 else 2
        if which == 2 and i == lastcall:
            pos = i + 1
            continue
        if buf[i + 1] != cto8:
            pos = i + 1
            continue
        mode = modes[which]
        jc = (_be32(buf, i + 1) - cto) & _MASK32
        converted = False
        if mode == _MRUFLT:
            converted = True
            if jc & 1:  # first time at this destination
                jc >>= 1
                state[0] = state[0] - 1 if state[0] > 0 else _N_MRU - 1
                mru[state[0]] = jc
            else:
                jc >>= 1
                if jc >= _N_MRU:
                    raise FilterError(f"MRU index {jc} is out of range at offset 0x{i:x}")
                kh = jc + state[0]
                if kh >= _N_MRU:
                    kh -= _N_MRU
                jc = mru[kh]
                _mru_update(jc, kh, mru, state)
            _put_le32(buf, i + 1, jc - i - 1)
        elif mode != _NOFILT:
            converted = True
            _put_le32(buf, i + 1, jc - i - 1)
        if which == 2 and modes[2] != _NOFILT:
            buf[i - 1], buf[i] = buf[i], buf[i - 1]
        if converted:
            calls += 1
            lastcall = pos = i + 5
        else:
            pos = i + 1


def _filter_ctojr(buf: bytearray, filter_id: int, cto8: Optional[int]) -> Tuple[int, int]:
    """Packer direction of ``ctojr`` (mirrors the reference algorithm)."""
    modes = _ctojr_modes(filter_id)
    size = len(buf)

    def cond(x: int, lastcall: int) -> Optional[int]:
        if x < 0:
            return None
        value = buf[x]
        if value == _E8:
            return 0
        if value == _E9:
            return 1
        if lastcall != x and x >= 1 and buf[x - 1] == 0x0F and 0x80 <= value <= 0x8F:
            return 2
        return None

    forbidden = [0] * 256
    for ic in range(size - 5):
        if cond(ic, 0) is not None and (_le32(buf, ic + 1) + ic + 1) & _MASK32 >= size:
            forbidden[buf[ic + 1]] = 1
    if cto8 is None:
        free = [value for value in range(256) if not forbidden[value]]
        if not free:
            raise FilterError("no free cto8 marker byte is available for this buffer")
        cto8 = free[0]
    elif forbidden[cto8]:
        raise FilterError(f"cto8 marker 0x{cto8:02x} collides with an unconverted instruction")
    cto = cto8 << 24
    mru = [0] * _N_MRU
    state = [0, 0]
    calls = 0
    lastcall = 0
    lastnoncall = -1
    ic = 0
    while ic < size - 5:
        which = cond(ic, lastcall)
        if which is None:
            ic += 1
            continue
        jc = (_le32(buf, ic + 1) + ic + 1) & _MASK32
        if jc >= size:
            lastnoncall = ic
            ic += 1
            continue
        mode = modes[which]
        if mode == _NOFILT:
            ic += 1
            continue
        if lastnoncall >= 0 and ic - lastnoncall < 5:
            if any(cond(ic - kc, lastcall) is not None and buf[ic - kc + 1] == cto8 for kc in range(4, 0, -1)):
                # Converting here would make an earlier, unconverted instruction ambiguous.
                if buf[ic + 1] == cto8:  # pragma: no cover - excluded by the marker choice
                    raise FilterError("ambiguous call-trick marker")
                lastnoncall = ic
                ic += 1
                continue
        if which == 2:
            buf[ic - 1], buf[ic] = buf[ic], buf[ic - 1]
        if mode == _MRUFLT:
            if jc >= 1 << 23:
                raise FilterError("an MRU call target does not fit into 23 bits")
            for k in range(_N_MRU):
                kh = state[0] + k
                if kh >= _N_MRU:
                    kh -= _N_MRU
                if mru[kh] == jc:
                    _put_be32(buf, ic + 1, (k << 1) + cto)
                    _mru_update(jc, kh, mru, state)
                    break
            else:
                _put_be32(buf, ic + 1, ((jc << 1) | 1) + cto)
                state[0] = state[0] - 1 if state[0] > 0 else _N_MRU - 1
                mru[state[0]] = jc
        else:
            _put_be32(buf, ic + 1, jc + cto)
        calls += 1
        ic += 5
        lastcall = ic
    return cto8, calls


# ---------------------------------------------------------------------------
# Word-oriented families
# ---------------------------------------------------------------------------


def _arm24(buf: bytearray, big: bool, addvalue: int, direction: int) -> int:
    calls = 0
    end = len(buf) - 4
    pos = 0
    while True:
        if pos + 4 <= len(buf):
            cond_byte = buf[pos] if big else buf[pos + 3]
            if cond_byte & 0x0F == 0x0B:
                if big:
                    field = (buf[pos + 1] << 16) | (buf[pos + 2] << 8) | buf[pos + 3]
                else:
                    field = buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16)
                field = (field + direction * ((pos >> 2) + addvalue)) & 0xFFFFFF
                if big:
                    buf[pos + 1 : pos + 4] = field.to_bytes(3, "big")
                else:
                    buf[pos : pos + 3] = field.to_bytes(3, "little")
                calls += 1
        pos += 4
        if pos >= end:
            return calls


def _arm26(buf: bytearray, addvalue: int, direction: int) -> int:
    calls = 0
    end = len(buf) - 4
    pos = 0
    while True:
        if pos + 4 <= len(buf) and buf[pos + 3] & 0x7C == 0x14:
            word = _le32(buf, pos)
            field = (word + direction * ((pos >> 2) + addvalue)) & 0x03FFFFFF
            _put_le32(buf, pos, (word & 0xFC000000) | field)
            calls += 1
        pos += 4
        if pos >= end:
            return calls


def _arm64(buf: bytearray, addvalue: int, direction: int) -> int:
    calls = 0
    for pos in range(0, len(buf) - 3, 4):
        word = _le32(buf, pos)
        delta = direction * (pos >> 2)
        if (word >> 26) & 0x1F == 0x05:  # B, BL
            field = (word + delta + direction * addvalue) & 0x03FFFFFF
            _put_le32(buf, pos, (word & 0xFC000000) | field)
            calls += 1
        elif word >> 24 == 0x54 or (word >> 25) & 0x3F == 0x1A:  # B.cond, CBZ/CBNZ
            field = ((word >> 5) + delta) & 0x7FFFF
            _put_le32(buf, pos, (word & 0xFF00001F) | (field << 5))
            calls += 1
        elif (word >> 25) & 0x3F == 0x1B:  # TBZ/TBNZ
            field = ((word >> 5) + delta) & 0x3FFF
            _put_le32(buf, pos, (word & 0xFFF8001F) | (field << 5))
            calls += 1
    return calls


_PPC_W_CTO = 4
_PPC_LIMIT = 1 << 22


def _unfilter_ppc(buf: bytearray, addvalue: int, cto8: int) -> int:
    calls = 0
    last = min(len(buf) - 4, _PPC_LIMIT)
    for pos in range(0, last + 1, 4):
        word = _be32(buf, pos)
        if word >> 26 != 18:
            continue
        if (word >> 22) & 0x0F == cto8:
            jc = word & 0x003FFFFC
            _put_be32(buf, pos, (word & 0xFC000003) | ((jc - pos - addvalue) & 0x03FFFFFC))
            calls += 1
    return calls


def _filter_ppc(buf: bytearray, addvalue: int, cto8: Optional[int]) -> Tuple[int, int]:
    size = min(len(buf), _PPC_LIMIT)
    forbidden = [0] * 16
    for pos in range(0, size - 3, 4):
        word = _be32(buf, pos)
        if word >> 26 != 18:
            continue
        off = word & 0x03FFFFFF
        if off & 0x02000000:
            off -= 1 << 26
        if (off & ~3) + pos >= size or (off & ~3) + pos < 0:
            forbidden[0x0F & ((off & _MASK32) >> 22)] = 1
    if cto8 is None:
        free = [value for value in range(16) if not forbidden[value]]
        if not free:
            raise FilterError("no free PowerPC marker value is available for this buffer")
        cto8 = free[0]
    elif cto8 > 15 or forbidden[cto8]:
        raise FilterError(f"PowerPC marker 0x{cto8:x} collides with an unconverted branch")
    if addvalue & 3:
        raise FilterError("the PowerPC filter base must be a multiple of 4")
    calls = 0
    for pos in range(0, size - 3, 4):
        word = _be32(buf, pos)
        if word >> 26 != 18:
            continue
        off = word & 0x03FFFFFF
        if off & 0x02000000:
            off -= 1 << 26
        jc = (off & ~3) + pos
        if 0 <= jc < size:
            if jc + addvalue >= 1 << 22:
                raise FilterError("a branch target does not fit into 22 bits")
            _put_be32(buf, pos, (word & 0xFC000003) | (jc + addvalue + (cto8 << 22)))
            calls += 1
    return cto8, calls


def _rv_ilen(word: int) -> int:
    ilen = 2
    if word & 3 == 3:
        ilen += 2
        if (word >> 2) & 7 == 7:
            ilen += 2
            if (word >> 5) & 3 == 3:
                ilen += 2
    return ilen


def _s32(value: int) -> int:
    value &= _MASK32
    return value - (1 << 32) if value & 0x80000000 else value


def _unfilter_auipc(buf: bytearray) -> int:
    calls = 0
    size = len(buf) - 8
    pos = 0
    while pos <= size:
        word1 = _le32(buf, pos)
        if word1 & 0x7F != 0x17:
            pos += _rv_ilen(word1)
            continue
        word2 = _le32(buf, pos + 4)
        r_aui = (word2 >> 7) & 0x1F
        addr = _be32(buf, pos + 1)
        addr = (addr & ~0xFF) | ((addr & 0x7F) << 1) | ((word1 >> 7) & 1)
        addr = (addr - pos) & _MASK32
        addr = (addr + ((addr & 0x800) << 1)) & _MASK32
        _put_le32(buf, pos, (addr & ~0xFFF) | (r_aui << 7) | 0x17)
        _put_le32(buf, pos + 4, (addr << 20) | (word2 >> 12))
        calls += 1
        pos += 4
    return calls


def _filter_auipc(buf: bytearray) -> int:
    calls = 0
    size = len(buf) - 8
    ic = 0
    while ic <= size:
        if buf[ic] & 0x7F != 0x17:
            ic += _rv_ilen(buf[ic])
            continue
        gang = [ic]
        jc = ic
        while jc <= size:
            kc = jc + 4
            b2 = buf[kc] if kc < len(buf) else 0
            found = b2 & 0x7F == 0x17
            if not found and b2 & 3 != 3:
                kc = jc + 6
                b2 = buf[kc] if kc < len(buf) else 0
                found = b2 & 0x7F == 0x17
            if found:
                if size < kc:
                    ilen = kc - ic
                    break
                gang.append(kc)
                jc = kc
            else:
                ilen = _rv_ilen(b2) + kc - ic
                break
        else:  # pragma: no cover - the loop always ends through a break
            ilen = 4
        for member in reversed(gang):
            word1 = _le32(buf, member)
            r_aui = (word1 >> 7) & 0x1F
            word2 = _le32(buf, member + 4)
            addr = ((word1 & ~0xFFF) + (_s32(word2) >> 20) + member) & _MASK32
            buf[member] = ((addr & 1) << 7) | 0x17
            _put_be32(buf, member + 1, addr)
            _put_le32(buf, member + 4, (word2 << 12) | (r_aui << 7) | ((addr >> 1) & 0x7F))
            calls += 1
        ic += ilen
    return calls


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def unfilter(data: BytesLike, filter_id: int, addvalue: int = 0, cto8: int = 0) -> bytes:
    """Undo filter *filter_id* (the reference unpacker's ``Filter::unfilter``).

    *addvalue* is the filter base and *cto8* the marker byte recorded by the
    packer.  Buffers outside the filter's size bounds are returned unchanged.
    """
    return _unfilter_counted(data, filter_id, addvalue, cto8)[0]


def _unfilter_counted(data: BytesLike, filter_id: int, addvalue: int, cto8: int) -> Tuple[bytes, int]:
    buf = bytearray(as_bytes(data))
    _validate(len(buf), addvalue, cto8)
    kind = filter_kind(filter_id)
    if not _in_bounds(filter_id, len(buf)):
        return bytes(buf), 0
    if kind == "ct32":
        calls = _ct32(buf, filter_id, addvalue, False)
    elif kind in ("cto", "ctok"):
        calls = _unfilter_cto(buf, filter_id, addvalue, cto8)
    elif kind == "ctojr":
        calls = _unfilter_ctojr(buf, filter_id, cto8)
    elif kind in ("ct24arm_le", "ct24arm_be"):
        calls = _arm24(buf, kind == "ct24arm_be", addvalue, -1)
    elif kind == "ct26arm":
        calls = _arm26(buf, addvalue, -1)
    elif kind == "ctarm64":
        calls = _arm64(buf, addvalue, -1)
    elif kind == "auipc":
        calls = _unfilter_auipc(buf)
    else:
        calls = _unfilter_ppc(buf, addvalue, cto8)
    return bytes(buf), calls


def apply_filter(data: BytesLike, filter_id: int, addvalue: int = 0, cto8: Optional[int] = None) -> FilterResult:
    """Apply filter *filter_id* (the packer direction; the inverse of :func:`unfilter`).

    For marker filters a free marker is chosen unless *cto8* is given.
    Raises :class:`FilterError` where the packer would refuse the filter.
    """
    buf = bytearray(as_bytes(data))
    _validate(len(buf), addvalue, cto8)
    kind = filter_kind(filter_id)
    if not _in_bounds(filter_id, len(buf)):
        return FilterResult(bytes(buf), cto8 or 0, 0)
    marker = 0 if cto8 is None else cto8
    if kind == "ct32":
        calls = _ct32(buf, filter_id, addvalue, True)
    elif kind in ("cto", "ctok"):
        marker, calls = _filter_cto(buf, filter_id, addvalue, cto8)
    elif kind == "ctojr":
        marker, calls = _filter_ctojr(buf, filter_id, cto8)
    elif kind in ("ct24arm_le", "ct24arm_be"):
        calls = _arm24(buf, kind == "ct24arm_be", addvalue, 1)
    elif kind == "ct26arm":
        calls = _arm26(buf, addvalue, 1)
    elif kind == "ctarm64":
        calls = _arm64(buf, addvalue, 1)
    elif kind == "auipc":
        calls = _filter_auipc(buf)
    else:
        marker, calls = _filter_ppc(buf, addvalue, cto8)
    return FilterResult(bytes(buf), marker, calls)


def cto_filter_undo(
    data: BytesLike,
    filter_id: int,
    start_addr: int = 0,
    cto8: Optional[int] = None,
) -> bytes:
    """Reverse a filter; *start_addr* is the filter base (``addvalue``).

    For marker filters the marker byte is normally known from the container
    header; when *cto8* is ``None`` it is estimated with :func:`guess_cto8`
    (and the data is returned unchanged if no candidate exists).
    """
    kind = filter_kind(filter_id)
    _validate(len(as_bytes(data)), start_addr, cto8)
    if cto8 is None:
        if kind in ("cto", "ctok", "ctojr"):
            guessed = guess_cto8(data, filter_id)
            if guessed is None:
                return as_bytes(data)
            cto8 = guessed
        else:
            cto8 = 0
    return unfilter(data, filter_id, start_addr, cto8)


def cto_filter_apply(
    data: BytesLike,
    filter_id: int,
    start_addr: int = 0,
    cto8: Optional[int] = None,
) -> FilterResult:
    """Apply a filter (the packer direction); see :func:`apply_filter`."""
    return apply_filter(data, filter_id, start_addr, cto8)


#: Candidate filters per PE/COFF machine, in the packer's order of preference.
_GUESS_CANDIDATES: Dict[int, Tuple[int, ...]] = {
    0x014C: (0x26, 0x24, 0x49, 0x46, 0x16, 0x13, 0x14, 0x11, 0x25, 0x15, 0x12),
    0x8664: (0x49,),
    0x01C0: (0x50,), 0x01C2: (0x50,), 0x01C4: (0x50,),
    0xAA64: (0x52, 0x53),
}
_MIN_BRANCHES = 16
#: Fewer branches suffice to choose between the candidates of a recognised loader loop.
_MIN_CONFIRMED_BRANCHES = 4
#: Candidates scoring within this share of branches of the best one count as ties.
_GUESS_MARGIN = 0.02
#: Least improvement over the unfiltered input for a guess to be accepted.
_GUESS_MIN_GAIN = 0.05


def _branch_score(code: bytes, machine: int, scan: "re.Pattern[bytes]" = _RE_CALL_JMP) -> Tuple[float, int]:
    """Fraction of call/branch instructions whose target lies inside *code*.

    *scan* selects the x86 opcodes that are examined (CALL and JMP by default).
    """
    size = len(code)
    inside = total = 0
    if machine in (0x014C, 0x8664):
        for match in scan.finditer(code, 0, max(0, size - 5)):
            pos = match.start()
            total += 1
            target = pos + 5 + int.from_bytes(code[pos + 1 : pos + 5], "little", signed=True)
            inside += 0 <= target < size
    elif machine in (0x01C0, 0x01C2, 0x01C4):
        for pos in range(0, size - 3, 4):
            if code[pos + 3] == 0xEB:
                disp = int.from_bytes(code[pos : pos + 3], "little")
                disp -= (disp & 0x800000) << 1
                total += 1
                inside += 0 <= pos + 8 + 4 * disp < size
    elif machine == 0xAA64:
        for pos in range(0, size - 3, 4):
            word = int.from_bytes(code[pos : pos + 4], "little")
            if word & 0xFC000000 == 0x94000000:  # BL
                disp = word & 0x03FFFFFF
                disp -= (disp & 0x02000000) << 1
            elif word >> 24 == 0x54 or (word >> 25) & 0x3F == 0x1A:  # B.cond, CBZ/CBNZ
                disp = (word >> 5) & 0x7FFFF
                disp -= (disp & 0x40000) << 1
            else:
                continue
            total += 1
            inside += 0 <= pos + 4 * disp < size
    return (inside / total if total else 0.0), total


#: Byte patterns of the i386 PE loader's unfilter loops (``cjt32`` / ``ctok32`` in the UPX stub sources).
_STUB_CTO = re.compile(rb"\x80\x3f(.)\x75", re.S)  # cmp byte [edi], cto8 ; jnz
_STUB_CTOK = re.compile(rb"\x8b\x07\x2c(.)\x75", re.S)  # mov eax, [edi] ; sub al, cto8 ; jnz
_STUB_JCC = b"\x80\x7f\xfe\x0f"  # cmp byte [edi-2], 0x0F
#: ``CALLTR00`` (the ids with ``id & 0xf`` divisible by 3: CALL and JMP):
#: ``sub al, 0xE8 ; cmp al, 1 ; ja``.
_STUB_E8E9 = b"\x2c\xe8\x3c\x01\x77"
#: ``CALLTR10`` + ``CALLTRE8`` / ``CALLTRE9`` (one opcode only): ``mov al, 0xE8 / 0xE9 ; repnz scasb ; jnz``.
_STUB_E8 = b"\xb0\xe8\xf2\xae\x75"
_STUB_E9 = b"\xb0\xe9\xf2\xae\x75"
_CT32_FIRST = (0x16, 0x13, 0x14, 0x11, 0x15, 0x12)
#: Candidates per opcode set found in the loader: (marker filters, plain ct32 filters).
#: "single" means no CALL+JMP loop was found, which rules out 0x13/0x16; as no
#: complete loop was recognised either, the marker filters stay as a fallback
#: (a modified loader, or loader code that is not where it is expected).
_STUB_FAMILIES: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {
    "e8e9": ((0x26,), (0x16, 0x13)),
    "e8": ((0x24,), (0x14, 0x11)),
    "e9": ((0x25,), (0x15, 0x12)),
    "single": ((0x24, 0x25, 0x26), (0x14, 0x11, 0x15, 0x12, 0x26, 0x24, 0x49, 0x46, 0x25)),
}


def _stub_opcodes(code: bytes) -> str:
    """Which branch opcodes the i386 unfilter loop examines (see :data:`_STUB_FAMILIES`)."""
    if _STUB_E8E9 in code:
        return "e8e9"
    has_e8 = _STUB_E8 in code
    has_e9 = _STUB_E9 in code
    if has_e8 != has_e9:
        return "e8" if has_e8 else "e9"
    # No CALL+JMP loop: the stub was built for a single-opcode filter
    # (or for none at all, which the score threshold of guess_filter rejects).
    return "single"


class StubHint(NamedTuple):
    """What the i386 loader code reveals about the filter (see :func:`stub_filter_hint`)."""

    #: The filters this loader can undo, in the packer's order of preference.
    candidates: Tuple[int, ...]
    #: The marker byte compared by the loop (``None`` for the plain ``ct32`` filters).
    cto8: Optional[int] = None
    #: True when a complete unfilter loop was recognised: the code is known to
    #: be filtered, and with a single candidate the filter is known exactly.
    confirmed: bool = False


def stub_filter_hint(stub: BytesLike, machine: int) -> Optional[StubHint]:
    """Candidate filters (and the marker byte) read from the loader code of an i386 PE file.

    The UPX loader assembles its unfilter loop from per-filter pieces, and only
    includes one when the code was filtered: a ``cmp byte [edi], cto8`` marker
    test for the 0x24-0x26 filters, the ``ctok32`` loop for 0x46/0x49,
    ``sub al, 0xE8 ; cmp al, 1 ; ja`` when both CALL and JMP are converted
    (0x13/0x16/0x26) and ``mov al, 0xE8/0xE9 ; repnz scasb`` when only one of
    them is (0x11/0x14/0x24 and 0x12/0x15/0x25).  Without a CALL+JMP loop the
    CALL+JMP ``ct32`` filters 0x13/0x16 are ruled out, so a 0x11 file is not
    mistaken for 0x13 (both score alike).  Returns ``None`` for other machines
    and when no loader code is available.
    """
    if machine != 0x014C:
        return None
    code = as_bytes(stub)
    if not code:
        return None
    family = _stub_opcodes(code)
    markers, plain = _STUB_FAMILIES[family]
    match = _STUB_CTO.search(code)
    if match:
        return StubHint(markers, match.group(1)[0], family != "single")
    match = _STUB_CTOK.search(code)
    if match:
        return StubHint((0x49,) if _STUB_JCC in code else (0x46,), match.group(1)[0], True)
    return StubHint(plain, None, family != "single")


def _score_scan(candidates: Tuple[int, ...]) -> "re.Pattern[bytes]":
    """The x86 opcodes to score: only CALL (or only JMP) when every candidate converts just that one.

    Scoring the other opcode as well would dilute the signal with branches no
    candidate touches (a file with few JMPs filtered by 0x12 barely moves the
    combined score).
    """
    sets = {_X86_OPCODES.get(fid) for fid in candidates}
    if sets == {frozenset({_E8})}:
        return _RE_CALL
    if sets == {frozenset({_E9})}:
        return _RE_JMP
    return _RE_CALL_JMP


def guess_filter(
    code: BytesLike,
    addvalue: int,
    machine: int,
    hint: Optional[StubHint] = None,
) -> Optional[Tuple[int, int, bytes]]:
    """Find the filter of a PE code section whose PackHeader is gone.

    Every candidate filter for *machine* is undone (with :func:`guess_cto8`
    for marker filters) and scored by the share of calls and jumps whose
    target lies inside the code.  Candidates within a small margin of the best
    score count as equal and the earlier one (the packer's preference) wins.
    A loader-code *hint* from :func:`stub_filter_hint` limits the candidates
    to the filters that loader can undo (and supplies their marker byte): the
    branch score alone cannot tell 0x11 (CALL only) from 0x13 (CALL and JMP),
    for example, because a plain JMP displacement read as an absolute target
    also lands inside the code.  A confirmed hint with a single candidate
    names the filter outright and is applied without scoring.  Returns
    ``(filter_id, cto8, unfiltered)`` when the winner clearly beats the
    unfiltered input, else ``None``.
    """
    buf = as_bytes(code)
    candidates = _GUESS_CANDIDATES.get(machine)
    if not candidates or len(buf) > MAX_FILTER_SIZE:
        return None
    marker: Optional[int] = None
    confirmed = False
    if hint is not None:
        preferred, marker, confirmed = hint
        candidates = tuple(fid for fid in preferred if fid in candidates)
        if not candidates:
            return None
        if confirmed and len(candidates) == 1 and (marker is not None or filter_kind(candidates[0]) == "ct32"):
            # The loader undoes exactly this filter: do what it does.
            fid = candidates[0]
            cto8 = 0 if marker is None else marker
            try:
                return fid, cto8, unfilter(buf, fid, addvalue, cto8)
            except (FilterError, LimitError):  # pragma: no cover - inputs are validated above
                return None
    scan = _score_scan(candidates)
    baseline, total = _branch_score(buf, machine, scan)
    if total < (_MIN_CONFIRMED_BRANCHES if confirmed else _MIN_BRANCHES):
        return None
    scored = []
    for fid in candidates:
        cto8 = 0
        if filter_kind(fid) in ("cto", "ctok", "ctojr"):
            guessed = marker if marker is not None else guess_cto8(buf, fid)
            if guessed is None:
                continue
            cto8 = guessed
        try:
            out = unfilter(buf, fid, addvalue, cto8)
        except (FilterError, LimitError):  # pragma: no cover - inputs are validated above
            continue
        scored.append((_branch_score(out, machine, scan)[0], fid, cto8, out))
    if not scored:  # pragma: no cover - some candidate always examines the scanned opcodes
        return None
    top = max(item[0] for item in scored)
    score, fid, cto8, out = next(item for item in scored if item[0] >= top - _GUESS_MARGIN)
    # A recognised unfilter loop proves the code is filtered, so any clear
    # improvement will do; otherwise the winner must also close a good part
    # of the gap to a perfect score (unfiltered code already scores high).
    needed = _GUESS_MIN_GAIN if confirmed else max(_GUESS_MIN_GAIN, (1.0 - baseline) * 0.3)
    if score - baseline < needed:
        return None
    return fid, cto8, out


def guess_cto8(data: BytesLike, filter_id: int) -> Optional[int]:
    """Estimate the marker byte of an x86 marker-filtered buffer.

    Returns the byte that most often follows an examined opcode (ties resolve
    to the smaller value), or ``None`` if the buffer has no such opcode.  This
    is a heuristic for containers whose header no longer records it.
    """
    if filter_id not in _SPECS or filter_kind(filter_id) not in ("cto", "ctok", "ctojr"):
        raise FilterError(f"filter id 0x{filter_id:02x} does not use an x86 marker byte")
    buf = data if isinstance(data, (bytes, bytearray)) else as_bytes(data)
    limit = len(buf) - 5
    counts = [0] * 256
    seen = False
    scan = _cto_scan(filter_id, swapped=filter_kind(filter_id) == "ctojr")
    for match in scan.finditer(buf):
        pos = match.start()
        if pos >= limit:
            break
        counts[buf[pos + 1]] += 1
        seen = True
    if not seen:
        return None
    return max(range(256), key=lambda value: (counts[value], -value))

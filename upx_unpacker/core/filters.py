"""Branch-target ("call trick") filters of the UPX container format.

Before compression UPX rewrites the relative displacement of branch and call
instructions into an absolute value, because absolute targets repeat far more
often and compress better.  Unpacking has to convert them back exactly the
way ``upx -d`` does, otherwise every converted branch keeps a wrong target.

Every filter is identified by the one-byte id stored in the PackHeader (PE)
or in each ``b_info`` block header (ELF).  The routines below are adapted from
the filter implementations in the UPX source code (GPL-2.0-or-later) and aim
to reproduce them exactly, including their scan order, the position after
which a converted instruction resumes the scan and the buffer size limits:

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
from types import MappingProxyType
from typing import Callable, Dict, FrozenSet, Iterator, List, Mapping, Optional, Tuple

from .errors import CancelledError, FilterError, LimitError
from .reader import BytesLike, as_bytes

__all__ = [
    "FILTER_CALLS",
    "FILTER_CALLS_JUMPS",
    "FILTER_NAMES",
    "FilterResult",
    "MAX_FILTER_SIZE",
    "SUPPORTED_FILTERS",
    "apply_filter",
    "cto_filter_apply",
    "cto_filter_undo",
    "filter_kind",
    "filter_name",
    "filter_opcodes",
    "guess_cto8",
    "guess_filter",
    "is_supported_filter",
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

_CancelCallback = Optional[Callable[[], bool]]


def _build_specs() -> Dict[int, Tuple[str, int, int]]:
    specs: Dict[int, Tuple[str, int, int]] = {}
    for fid in range(0x11, 0x1A):
        specs[fid] = ("ct32", 6, 0)
    for fid in (0x24, 0x25, 0x26, 0x36, 0x46):
        specs[fid] = ("cto", 6, 0x00FFFFFF)
    specs[0x49] = ("ctok", 6, 0x00FFFFFF)
    specs[0x50] = ("ct24arm_le", 8, 0x01FFFFFF)
    specs[0x51] = ("ct24arm_be", 8, 0x01FFFFFF)
    specs[0x52] = ("ct26arm", 8, 0x03FFFFFF)
    specs[0x53] = ("ctarm64", 8, 0x03FFFFFF)
    specs[0x55] = ("auipc", 8, 0x40000000)
    for fid in range(0x80, 0x88):
        specs[fid] = ("ctojr", 8, 0x00FFFFFF)
    specs[0xD0] = ("ppcbxx", 8, 0)
    return specs


#: id -> (kind, minimum length, maximum length or 0 for unlimited).  A buffer
#: outside these bounds is left unchanged, as ``upx -d`` leaves it.
_SPECS: Mapping[int, Tuple[str, int, int]] = MappingProxyType(_build_specs())

SUPPORTED_FILTERS: FrozenSet[int] = frozenset(_SPECS)

FILTER_NAMES: Mapping[str, str] = MappingProxyType({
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
})


def _build_x86_opcodes() -> Dict[int, FrozenSet[int]]:
    opcodes: Dict[int, FrozenSet[int]] = {
        0x11: frozenset({_E8}), 0x12: frozenset({_E9}), 0x13: frozenset({_E8, _E9}),
        0x14: frozenset({_E8}), 0x15: frozenset({_E9}), 0x16: frozenset({_E8, _E9}),
        0x17: frozenset({_E8}), 0x18: frozenset({_E9}), 0x19: frozenset({_E8, _E9}),
        0x24: frozenset({_E8}), 0x25: frozenset({_E9}), 0x26: frozenset({_E8, _E9}),
        0x36: frozenset({_E8, _E9}), 0x46: frozenset({_E8, _E9}),
        0x49: frozenset({_E8, _E9, 0x0F}),
    }
    for fid in range(0x80, 0x88):
        opcodes[fid] = frozenset({_E8, _E9, 0x0F})
    return opcodes


#: x86 opcode bytes examined per id (``0x0F`` stands for the ``0F 8x`` conditional jumps).
_X86_OPCODES: Mapping[int, FrozenSet[int]] = MappingProxyType(_build_x86_opcodes())

#: Scanners: plain opcodes, and opcodes plus the ``8x`` byte of ``0F 8x`` (lookbehind).
#: Every match is exactly one byte long (a lookbehind may read the byte before
#: the search start), so windowed scans need no overlap.
_RE_CALL = re.compile(rb"\xe8")
_RE_JMP = re.compile(rb"\xe9")
_RE_CALL_JMP = re.compile(rb"[\xe8\xe9]")
_RE_JCC = re.compile(rb"[\xe8\xe9]|(?<=\x0f)[\x80-\x8f]")
_RE_JCC_SWAPPED = re.compile(rb"[\xe8\xe9]|(?<=[\x80-\x8f])\x0f")

#: Start positions examined by one C-level regex call: a scan over a large buffer
#: is split into windows so it never holds the GIL for long and can be cancelled.
_SCAN_WINDOW = 1 << 20
#: Loop iterations between two polls of the cancellation callback.
_POLL_MASK = 0xFFFF


def _cancel(should_cancel: _CancelCallback) -> None:
    if should_cancel is not None and should_cancel():
        raise CancelledError("unpacking cancelled")


def _search(
    scan: "re.Pattern[bytes]", buf: BytesLike, pos: int, end: int, should_cancel: _CancelCallback = None
) -> "Optional[re.Match[bytes]]":
    """The first match of *scan* that starts in ``[pos, end)``, searched window by window.

    The result is the same as one unbounded search whose match is discarded
    when it starts at or after *end*, because every scanner matches one byte.
    """
    while pos < end:
        stop = min(end, pos + _SCAN_WINDOW)
        match = scan.search(buf, pos, stop)
        if match is not None:
            return match
        _cancel(should_cancel)
        pos = stop
    return None


def _finditer(
    scan: "re.Pattern[bytes]", buf: BytesLike, start: int, end: int, should_cancel: _CancelCallback = None
) -> "Iterator[re.Match[bytes]]":
    """Every match of *scan* that starts in ``[start, end)``, in order, searched window by window."""
    for lo in range(start, end, _SCAN_WINDOW):
        _cancel(should_cancel)
        yield from scan.finditer(buf, lo, min(end, lo + _SCAN_WINDOW))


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


def _ct32(buf: bytearray, filter_id: int, addvalue: int, forward: bool, should_cancel: _CancelCallback = None) -> int:
    ops = _X86_OPCODES[filter_id]
    stored_be = 0x14 <= filter_id <= 0x16
    orig_be = 0x17 <= filter_id <= 0x19
    limit = len(buf) - 5
    scan = _scanner(ops)
    calls = 0
    match = _search(scan, buf, 0, limit, should_cancel)
    while match is not None:
        if should_cancel is not None and not calls & _POLL_MASK:
            _cancel(should_cancel)
        i = match.start()
        a = i + 1
        if forward:
            value = _be32(buf, a) if orig_be else _le32(buf, a)
            (_put_be32 if stored_be else _put_le32)(buf, a, value + a + addvalue)
        else:
            value = _be32(buf, a) if stored_be else _le32(buf, a)
            (_put_be32 if orig_be else _put_le32)(buf, a, value - a - addvalue)
        calls += 1
        match = _search(scan, buf, i + 5, limit, should_cancel)
    return calls


def _cto_scan(filter_id: int, swapped: bool = False) -> "re.Pattern[bytes]":
    if filter_id == 0x49 or 0x80 <= filter_id <= 0x87:
        return _RE_JCC_SWAPPED if swapped else _RE_JCC
    return _scanner(_X86_OPCODES[filter_id])


def _unfilter_cto(
    buf: bytearray, filter_id: int, addvalue: int, cto8: int, should_cancel: _CancelCallback = None
) -> int:
    jcc = filter_id == 0x49
    size5 = len(buf) - 5
    cto = cto8 << 24
    scan = _cto_scan(filter_id)
    calls = 0
    lastcall = 0
    pos = 0
    steps = 0
    while True:
        match = _search(scan, buf, pos, size5, should_cancel)
        if match is None:
            return calls
        if should_cancel is not None and not steps & _POLL_MASK:
            _cancel(should_cancel)
        steps += 1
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
    """Packer direction of ``cto``/``ctoj``/``ctok``: the exact inverse of :func:`_unfilter_cto`."""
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


def _unfilter_ctojr(buf: bytearray, filter_id: int, cto8: int, should_cancel: _CancelCallback = None) -> int:
    modes = _ctojr_modes(filter_id)
    size5 = len(buf) - 5
    cto = cto8 << 24
    mru = [0] * _N_MRU
    state = [0, 0]  # hand, tail
    scan = _RE_JCC_SWAPPED
    calls = 0
    lastcall = 0
    pos = 0
    steps = 0
    while True:
        match = _search(scan, buf, pos, size5, should_cancel)
        if match is None:
            return calls
        if should_cancel is not None and not steps & _POLL_MASK:
            _cancel(should_cancel)
        steps += 1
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
    """Packer direction of ``ctojr``: the exact inverse of :func:`_unfilter_ctojr`."""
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


def _arm24(buf: bytearray, big: bool, addvalue: int, direction: int, should_cancel: _CancelCallback = None) -> int:
    calls = 0
    end = len(buf) - 4
    pos = 0
    while True:
        if should_cancel is not None and not pos & (_POLL_MASK << 2):
            _cancel(should_cancel)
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


def _arm26(buf: bytearray, addvalue: int, direction: int, should_cancel: _CancelCallback = None) -> int:
    calls = 0
    end = len(buf) - 4
    pos = 0
    while True:
        if should_cancel is not None and not pos & (_POLL_MASK << 2):
            _cancel(should_cancel)
        if pos + 4 <= len(buf) and buf[pos + 3] & 0x7C == 0x14:
            word = _le32(buf, pos)
            field = (word + direction * ((pos >> 2) + addvalue)) & 0x03FFFFFF
            _put_le32(buf, pos, (word & 0xFC000000) | field)
            calls += 1
        pos += 4
        if pos >= end:
            return calls


def _arm64(buf: bytearray, addvalue: int, direction: int, should_cancel: _CancelCallback = None) -> int:
    calls = 0
    for pos in range(0, len(buf) - 3, 4):
        if should_cancel is not None and not pos & (_POLL_MASK << 2):
            _cancel(should_cancel)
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


def _unfilter_ppc(buf: bytearray, addvalue: int, cto8: int, should_cancel: _CancelCallback = None) -> int:
    calls = 0
    size = min(len(buf), _PPC_LIMIT)  # the same bound as _filter_ppc
    for pos in range(0, size - 3, 4):
        if should_cancel is not None and not pos & (_POLL_MASK << 2):
            _cancel(should_cancel)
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


def _unfilter_auipc(buf: bytearray, should_cancel: _CancelCallback = None) -> int:
    calls = 0
    size = len(buf) - 8
    pos = 0
    steps = 0
    while pos <= size:
        if should_cancel is not None and not steps & _POLL_MASK:
            _cancel(should_cancel)
        steps += 1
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


def unfilter(
    data: BytesLike, filter_id: int, addvalue: int = 0, cto8: int = 0, *, should_cancel: _CancelCallback = None
) -> bytes:
    """Undo filter *filter_id*.

    *addvalue* is the filter base and *cto8* the marker byte recorded by the
    packer.  Buffers outside the filter's size bounds are returned unchanged.
    *should_cancel* is polled regularly; returning True raises
    :class:`~.errors.CancelledError`.
    """
    return _unfilter_counted(data, filter_id, addvalue, cto8, should_cancel=should_cancel)[0]


def _unfilter_counted(
    data: BytesLike, filter_id: int, addvalue: int, cto8: int, *, should_cancel: _CancelCallback = None
) -> Tuple[bytes, int]:
    buf = bytearray(as_bytes(data))
    _validate(len(buf), addvalue, cto8)
    kind = filter_kind(filter_id)
    if not _in_bounds(filter_id, len(buf)):
        return bytes(buf), 0
    if kind == "ct32":
        calls = _ct32(buf, filter_id, addvalue, False, should_cancel)
    elif kind in ("cto", "ctok"):
        calls = _unfilter_cto(buf, filter_id, addvalue, cto8, should_cancel)
    elif kind == "ctojr":
        calls = _unfilter_ctojr(buf, filter_id, cto8, should_cancel)
    elif kind in ("ct24arm_le", "ct24arm_be"):
        calls = _arm24(buf, kind == "ct24arm_be", addvalue, -1, should_cancel)
    elif kind == "ct26arm":
        calls = _arm26(buf, addvalue, -1, should_cancel)
    elif kind == "ctarm64":
        calls = _arm64(buf, addvalue, -1, should_cancel)
    elif kind == "auipc":
        calls = _unfilter_auipc(buf, should_cancel)
    else:
        calls = _unfilter_ppc(buf, addvalue, cto8, should_cancel)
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


#: Candidate filters per PE/COFF machine; when two score alike, the earlier one is chosen.
_GUESS_CANDIDATES: Mapping[int, Tuple[int, ...]] = MappingProxyType({
    0x014C: (0x26, 0x24, 0x49, 0x46, 0x16, 0x13, 0x14, 0x11, 0x25, 0x15, 0x12),
    0x8664: (0x49,),
    0xAA64: (0x52, 0x53),
})
_MIN_BRANCHES = 16
#: Candidates scoring within this share of branches of the best one count as ties.
_GUESS_MARGIN = 0.02
#: Least improvement over the unfiltered input for a guess to be accepted.
_GUESS_MIN_GAIN = 0.05


def _branch_score(
    code: bytes,
    machine: int,
    scan: "Optional[re.Pattern[bytes]]" = None,
    *,
    should_cancel: _CancelCallback = None,
) -> Tuple[float, int]:
    """Fraction of call/branch instructions whose target lies inside *code*.

    *scan* selects the x86 opcodes that are examined (CALL and JMP by default).
    """
    if scan is None:
        scan = _RE_CALL_JMP
    size = len(code)
    inside = total = 0
    if machine in (0x014C, 0x8664):
        for match in _finditer(scan, code, 0, max(0, size - 5), should_cancel):
            if should_cancel is not None and not total & _POLL_MASK:
                _cancel(should_cancel)
            pos = match.start()
            total += 1
            target = pos + 5 + int.from_bytes(code[pos + 1 : pos + 5], "little", signed=True)
            inside += 0 <= target < size
    elif machine == 0xAA64:
        for pos in range(0, size - 3, 4):
            if should_cancel is not None and not pos & (_POLL_MASK << 2):
                _cancel(should_cancel)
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


def guess_filter(
    code: BytesLike,
    addvalue: int,
    machine: int,
    *,
    should_cancel: _CancelCallback = None,
) -> Optional[Tuple[int, int, bytes]]:
    """Find the filter of a PE code section whose PackHeader is gone.

    Every candidate filter for *machine* is undone (with :func:`guess_cto8`
    for marker filters) and scored by the share of calls and jumps whose
    target lies inside the code.  Candidates within a small margin of the best
    score count as equal and the earlier one wins.  The score alone cannot
    always tell related filters apart (0x11 converts CALL only, 0x13 CALL and
    JMP, and a plain JMP displacement read as an absolute target can also
    land inside the code), so the result is a guess.  Returns
    ``(filter_id, cto8, unfiltered)`` when the winner clearly beats the
    unfiltered input, else ``None``.
    """
    buf = as_bytes(code)
    candidates = _GUESS_CANDIDATES.get(machine)
    if not candidates or len(buf) > MAX_FILTER_SIZE:
        return None
    baseline, total = _branch_score(buf, machine, _RE_CALL_JMP, should_cancel=should_cancel)
    if total < _MIN_BRANCHES:
        return None
    # Only the scores are kept: holding every candidate's output until the
    # winner is known would cost one full copy of the code per candidate.
    scored = []
    for fid in candidates:
        _cancel(should_cancel)
        cto8 = 0
        if filter_kind(fid) in ("cto", "ctok", "ctojr"):
            guessed = guess_cto8(buf, fid, should_cancel=should_cancel)
            if guessed is None:
                continue
            cto8 = guessed
        try:
            out = unfilter(buf, fid, addvalue, cto8, should_cancel=should_cancel)
        except (FilterError, LimitError):  # pragma: no cover - inputs are validated above
            continue
        scored.append((_branch_score(out, machine, _RE_CALL_JMP, should_cancel=should_cancel)[0], fid, cto8))
        del out
    if not scored:  # pragma: no cover - some candidate always examines the scanned opcodes
        return None
    top = max(item[0] for item in scored)
    score, fid, cto8 = next(item for item in scored if item[0] >= top - _GUESS_MARGIN)
    # The winner must also close a good part of the gap to a perfect score
    # (unfiltered code already scores high).
    if score - baseline < max(_GUESS_MIN_GAIN, (1.0 - baseline) * 0.3):
        return None
    _cancel(should_cancel)
    return fid, cto8, unfilter(buf, fid, addvalue, cto8, should_cancel=should_cancel)


def guess_cto8(data: BytesLike, filter_id: int, *, should_cancel: _CancelCallback = None) -> Optional[int]:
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
    seen = 0
    scan = _cto_scan(filter_id, swapped=filter_kind(filter_id) == "ctojr")
    for match in _finditer(scan, buf, 0, max(0, limit), should_cancel):
        if should_cancel is not None and not seen & _POLL_MASK:
            _cancel(should_cancel)
        pos = match.start()
        counts[buf[pos + 1]] += 1
        seen += 1
    if not seen:
        return None
    return max(range(256), key=lambda value: (counts[value], -value))

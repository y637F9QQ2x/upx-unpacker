"""Branch-filter tests.

Known-answer vectors are derived by hand from the filter semantics described
in ``upx_unpacker/core/filters.py`` (scan order, resume position, field
layout); the real-world behaviour is checked end to end against real UPX
output by the opt-in ``test_corpus.py``.
"""

from __future__ import annotations

import random
import struct
from types import MappingProxyType

import pytest

from _samples import code_bytes
from upx_unpacker.core import filters as F
from upx_unpacker.core.errors import CancelledError, FilterError, LimitError

NOP = b"\x90"


def le_words(*words):
    return b"".join(struct.pack("<I", w) for w in words)


def be_words(*words):
    return b"".join(struct.pack(">I", w) for w in words)


# ---------------------------------------------------------------------------
# x86
# ---------------------------------------------------------------------------


def test_cto_calls_known_vector():
    # CALL +0x0B at offset 0 of a 16-byte buffer: target 0x0B + 0 + 1 = 0x0C lies inside the
    # buffer, so it is stored as marker + 24-bit big-endian (0x0C + start 0x1000).
    data = b"\xe8\x0b\x00\x00\x00" + NOP * 11
    res = F.cto_filter_apply(data, F.FILTER_CALLS, 0x1000)
    assert res.cto8 == 0 and res.calls == 1
    assert res.data == b"\xe8\x00\x00\x10\x0c" + NOP * 11
    assert F.cto_filter_undo(res.data, F.FILTER_CALLS, 0x1000, 0) == data


def test_cto_jumps_known_vector():
    data = b"\x90\xe9\x03\x00\x00\x00" + NOP * 6
    jumps = F.cto_filter_apply(data, F.FILTER_CALLS_JUMPS, 0, 0x7F)
    assert jumps.data == b"\x90\xe9\x7f\x00\x00\x05" + NOP * 6
    assert F.cto_filter_undo(jumps.data, F.FILTER_CALLS_JUMPS, 0, 0x7F) == data
    calls_only = F.cto_filter_apply(data, 0x24, 0)  # 0x24 handles CALL only
    assert calls_only.data == data and calls_only.calls == 0
    with_jcc = F.cto_filter_apply(data, 0x49, 0, 0x7F)  # 0x49 handles CALL, JMP and Jcc
    assert with_jcc.data == jumps.data


def test_ctok_conditional_jump_known_vector():
    # JNZ rel32 (0F 85 06 00 00 00) at offset 1: the opcode position is the 85 byte (2),
    # the target 6 + 2 + 1 = 9 lies inside the buffer -> 00 00 01 09 with base 0x100.
    data = b"\x90\x0f\x85\x06\x00\x00\x00" + NOP * 10
    res = F.apply_filter(data, 0x49, 0x100)
    assert res.calls == 1 and res.cto8 == 0
    assert res.data == b"\x90\x0f\x85\x00\x00\x01\x09" + NOP * 10
    assert F.unfilter(res.data, 0x49, 0x100, 0) == data
    # 0x46 (CALL/JMP) leaves the conditional jump alone.
    assert F.apply_filter(data, 0x46, 0x100).data == data
    # Undoing 0x46 instead of 0x49 ignores the Jcc and leaves the absolute value in place.
    assert F.unfilter(res.data, 0x46, 0x100, 0) == res.data


def test_ctok_jcc_never_starts_right_after_a_converted_instruction():
    # CALL +0x0A converted with base 4 stores 00 00 00 0F; the 85 that follows sits at the
    # position right after the converted field and must not be read as "0F 85".
    data = b"\xe8\x0a\x00\x00\x00\x85\x01\x00\x00\x00" + NOP * 8
    res = F.apply_filter(data, 0x49, 4)
    assert res.data[:5] == b"\xe8\x00\x00\x00\x0f" and res.data[5:10] == data[5:10]
    assert res.calls == 1
    assert F.unfilter(res.data, 0x49, 4, res.cto8) == data


def test_ctojr_mru_known_vector():
    # 0x81: CALL uses the MRU cache, JMP is not filtered.  Two calls to target 0x14:
    # the first stores ((0x14 << 1) | 1), the second the cache index 0 (<< 1).
    data = b"\xe8\x13\x00\x00\x00" + b"\xe8\x0e\x00\x00\x00" + b"\xe9\x01\x00\x00\x00" + NOP * 17
    res = F.apply_filter(data, 0x81, 0)
    assert res.cto8 == 0 and res.calls == 2
    assert res.data[:15] == b"\xe8\x00\x00\x00\x29" + b"\xe8\x00\x00\x00\x00" + data[10:15]
    assert F.unfilter(res.data, 0x81, 0, 0) == data
    with pytest.raises(FilterError, match="MRU index"):
        F.unfilter(b"\xe8\x00\x00\x00\x50" + NOP * 8, 0x81, 0, 0)


@pytest.mark.parametrize("fid", range(0x80, 0x88))
def test_ctojr_modes_round_trip(fid):
    rng = random.Random(fid)
    for _ in range(25):
        data = bytearray(code_bytes(rng.randrange(1 << 30), rng.randint(8, 900), call_ratio=0.2))
        for pos in range(1, len(data) - 6, rng.randint(40, 90)):
            data[pos - 1], data[pos] = 0x0F, 0x80 + rng.randrange(16)
        res = F.apply_filter(bytes(data), fid)
        assert F.unfilter(res.data, fid, 0, res.cto8) == bytes(data)


def test_ct32_known_vectors():
    data = b"\xe8\x10\x00\x00\x00" + NOP * 5
    le = F.cto_filter_apply(data, 0x11, 0x400000)
    assert le.data == b"\xe8\x11\x00\x40\x00" + NOP * 5 and le.calls == 1
    be = F.cto_filter_apply(data, 0x14, 0x400000)
    assert be.data == b"\xe8\x00\x40\x00\x11" + NOP * 5
    assert F.cto_filter_undo(le.data, 0x11, 0x400000) == data
    assert F.cto_filter_undo(be.data, 0x14, 0x400000) == data
    # 0x17-0x19 convert a big-endian original into a little-endian stored value.
    big = b"\xe8\x00\x00\x00\x10" + NOP * 5
    assert F.apply_filter(big, 0x17, 0x400000).data == b"\xe8\x11\x00\x40\x00" + NOP * 5
    assert F.unfilter(b"\xe8\x11\x00\x40\x00" + NOP * 5, 0x17, 0x400000) == big
    # Jump-only filters ignore CALL opcodes.
    assert F.cto_filter_apply(data, 0x12, 0).data == data


def test_scan_rules_end_of_buffer_and_skip():
    tail = NOP * 3 + b"\xe8\x01\x00\x00\x00"  # opcode at len-5 is never converted
    assert F.cto_filter_apply(tail, 0x11, 0).calls == 0
    assert F.cto_filter_undo(tail, 0x11, 0) == tail
    nested = b"\xe8\xe8\x00\x00\x00" + NOP * 4
    res = F.cto_filter_apply(nested, 0x13, 0)
    assert res.calls == 1  # the E8 inside the displacement is skipped
    assert F.cto_filter_undo(res.data, 0x13, 0) == nested


def test_cto_marker_collision_and_exhaustion():
    # An unconverted call (target far outside) whose first displacement byte is 0x42.
    data = b"\xe8\x42\x00\x00\x7f" + NOP * 8
    with pytest.raises(FilterError, match="collides"):
        F.cto_filter_apply(data, 0x24, 0, 0x42)
    assert F.cto_filter_apply(data, 0x24, 0).cto8 == 0
    exhausted = b"".join(bytes((0xE8, value, 0xFF, 0xFF, 0x7F)) for value in range(256)) + NOP * 8
    with pytest.raises(FilterError, match="no free"):
        F.cto_filter_apply(exhausted, 0x24, 0)
    with pytest.raises(FilterError, match="no free"):
        F.apply_filter(exhausted, 0x83, 0)
    with pytest.raises(FilterError, match="collides"):
        F.apply_filter(data, 0x83, 0, 0x42)


def test_cto_refuses_targets_beyond_24_bits():
    data = bytearray(NOP * 64)
    data[0:5] = b"\xe8" + (20).to_bytes(4, "little")  # inside
    data[10:15] = b"\xe8" + (1000).to_bytes(4, "little")  # outside the 64-byte buffer
    res = F.cto_filter_apply(bytes(data), 0x24, 0)
    assert res.calls == 1
    assert F.cto_filter_undo(res.data, 0x24, 0, res.cto8) == bytes(data)
    with pytest.raises(FilterError, match="24 bits"):  # the packer refuses such a buffer
        F.cto_filter_apply(bytes(data), 0x24, (1 << 24) - 10)


def test_size_bounds_leave_the_buffer_unchanged(monkeypatch):
    short = b"\xe8\x00\x00\x00\x00"  # below the 6-byte minimum
    assert F.unfilter(short, 0x11, 0x10) == short and F.apply_filter(short, 0x11, 0x10).calls == 0
    # The table is read-only (no module-level mutable state): patch it as a whole.
    monkeypatch.setattr(F, "_SPECS", MappingProxyType({**F._SPECS, 0x26: ("cto", 6, 16)}))
    long = b"\xe8\x00\x00\x00\x00" + NOP * 12  # above the (patched) maximum
    assert F.unfilter(long, 0x26, 0, 0) == long


def test_guess_cto8():
    data = code_bytes(9, 4000)
    res = F.cto_filter_apply(data, 0x26, 0)
    assert F.guess_cto8(res.data, 0x26) == res.cto8
    assert F.cto_filter_undo(res.data, 0x26, 0) == data  # marker guessed
    assert F.guess_cto8(NOP * 32, 0x26) is None
    assert F.cto_filter_undo(NOP * 32, 0x26, 0) == NOP * 32
    swapped = F.apply_filter(data, 0x83)
    assert F.guess_cto8(swapped.data, 0x83) == swapped.cto8
    with pytest.raises(FilterError):
        F.guess_cto8(data, 0x11)
    with pytest.raises(FilterError):
        F.guess_cto8(data, 0x77)


def test_guess_filter_recovers_x86_filters():
    code = code_bytes(5, 6000, call_ratio=0.1)
    for fid in (0x26, 0x49, 0x16):
        filtered = F.apply_filter(code, fid, 0x1000)
        guessed = F.guess_filter(filtered.data, 0x1000, 0x014C)
        assert guessed is not None
        assert guessed[2] == code
    assert F.guess_filter(code, 0x1000, 0x014C) is None  # already unfiltered
    assert F.guess_filter(code, 0x1000, 0x1234) is None  # unknown machine
    assert F.guess_filter(NOP * 100, 0, 0x014C) is None  # too few calls


def test_guess_filter_keeps_at_most_one_candidate_output_alive(monkeypatch):
    # Every candidate output is a full copy of the code: holding all of them
    # until the winner is chosen costs about 11x the code size for i386.
    code = code_bytes(5, 6000, call_ratio=0.1)
    filtered = F.apply_filter(code, 0x26, 0x1000)
    live = [0, 0]

    class Tracked(bytes):
        def __del__(self):
            live[0] -= 1

    real = F.unfilter

    def counting(*args, **kwargs):
        out = Tracked(real(*args, **kwargs))
        live[0] += 1
        live[1] = max(live[1], live[0])
        return out

    monkeypatch.setattr(F, "unfilter", counting)
    guessed = F.guess_filter(filtered.data, 0x1000, 0x014C)
    assert guessed is not None and guessed[2] == code
    assert live[1] == 1  # one candidate output at a time, plus the re-decoded winner after them


def test_guess_filter_arm64_and_no_32_bit_arm():
    words = []
    for index in range(400):
        words.append(0xEB000000 | ((50 - index % 40) & 0xFFFFFF) if index % 3 == 0 else 0xE1A00000)
    arm = le_words(*words)
    filtered = F.apply_filter(arm, 0x50).data
    for machine in (0x01C0, 0x01C2, 0x01C4):  # Windows CE (arm/pe) files are not unpacked
        assert F.guess_filter(filtered, 0, machine) is None
    a64 = le_words(*[(0x94000000 | ((40 - index % 30) & 0x03FFFFFF)) if index % 3 == 0 else 0xD503201F for index in range(400)])
    assert F.guess_filter(F.apply_filter(a64, 0x52).data, 0, 0xAA64)[2] == a64


# ---------------------------------------------------------------------------
# Word filters
# ---------------------------------------------------------------------------


def test_arm24_le_known_vector():
    data = le_words(0xEB000010, 0x0B000020, 0xEA000030, 0xEB000040)
    # Word index is added (any condition code, low nibble 0xB); B (0xEA) is ignored and the
    # last word is never examined ("while b < end - 4").
    expected = le_words(0xEB000015, 0x0B000026, 0xEA000030, 0xEB000040)
    assert F.apply_filter(data, 0x50, 5).data == expected
    assert F.unfilter(expected, 0x50, 5) == data


def test_arm24_be_known_vector():
    data = be_words(0xEB000010, 0x0BFFFFFF, 0xEB000040)
    expected = be_words(0xEB000010, 0x0B000000, 0xEB000040)  # 0xFFFFFF + 1 wraps
    assert F.apply_filter(data, 0x51).data == expected
    assert F.unfilter(expected, 0x51) == data


def test_arm64_b_bl_known_vector():
    data = le_words(0xD503201F, 0x94000010, 0x14000020, 0x94000030)
    expected = le_words(0xD503201F, 0x94000011, 0x14000022, 0x94000030)
    assert F.apply_filter(data, 0x52).data == expected
    assert F.unfilter(expected, 0x52) == data


@pytest.mark.parametrize("addvalue,bl,b", [(0, 0x94000000, 0x14000015), (0x1000, 0x94001000, 0x14001015),
                                           (0xFFFFFFF0, 0x97FFFFF0, 0x14000005)])
def test_arm64_enhanced_known_vector(addvalue, bl, b):
    # B/BL: imm26 += word index + addvalue; B.cond, CBZ/CBNZ: imm19 += word index;
    # TBZ/TBNZ: imm14 += word index.  Worked out by hand for each word:
    data = le_words(
        0xD503201F,  # 0: NOP, untouched
        0x97FFFFFF,  # 1: BL -1        -> imm26 = -1 + 1 + addvalue
        0x540000A3,  # 2: B.cc +5      -> imm19 = 5 + 2 = 7  -> 0x540000E3
        0xB4000101,  # 3: CBZ x1, +8   -> imm19 = 8 + 3 = 11 -> 0xB4000161
        0x37080042,  # 4: TBNZ w2, +2  -> imm14 = 2 + 4 = 6  -> 0x370800C2
        0x14000010,  # 5: B +16        -> imm26 = 16 + 5 + addvalue
        0xD503201F,  # 6: NOP, untouched
    )
    res = F.apply_filter(data, 0x53, addvalue)
    assert struct.unpack("<7I", res.data) == (0xD503201F, bl, 0x540000E3, 0xB4000161, 0x370800C2, b, 0xD503201F)
    assert res.calls == 5
    assert F.unfilter(res.data, 0x53, addvalue) == data


@pytest.mark.parametrize("length", [8, 9, 10, 11])
def test_arm64_enhanced_final_instruction(length):
    data = (le_words(0xD503201F, 0x14000000) + b"\xa5" * 3)[:length]
    res = F.apply_filter(data, 0x53)
    assert struct.unpack_from("<I", res.data, 4)[0] == 0x14000001 and res.calls == 1
    assert res.data[8:] == data[8:]
    assert F.unfilter(res.data, 0x53) == data


def test_ppcbxx_known_vector():
    data = be_words(0x60000000, 0x60000000, 0x48000011) + b"\x60\x00\x00\x00" * 13
    res = F.apply_filter(data, 0xD0, 0, 3)
    assert struct.unpack_from(">I", res.data, 8)[0] == 0x48C00019
    assert F.unfilter(res.data, 0xD0, 0, 3) == data
    assert F.unfilter(res.data, 0xD0, 0, 2) == res.data  # wrong marker: untouched
    outside = be_words(0x48001001) + b"\x60\x00\x00\x00" * 3  # target beyond the buffer
    assert F.apply_filter(outside, 0xD0).data == outside
    with pytest.raises(FilterError, match="collides"):
        F.apply_filter(outside, 0xD0, 0, 0)
    with pytest.raises(FilterError):
        F.apply_filter(data, 0xD0, 0, 16)


def test_ppcbxx_leaves_the_word_at_the_4_mib_limit_alone():
    # The packer converts words below 1 << 22 only; a marker-matching b/bl at exactly
    # 0x400000 was never filtered, so unfilter must not rewrite it either.
    limit = 1 << 22
    data = bytearray(limit + 8)
    struct.pack_into(">I", data, 8, 0x48000011)  # bl +0x10, converted by the packer
    struct.pack_into(">I", data, limit, 0x48C00019)  # opcode 18 with marker 3 in bits 22-25
    data = bytes(data)
    res = F.apply_filter(data, 0xD0, 0, 3)
    assert res.calls == 1 and res.data[limit:] == data[limit:]
    assert F.unfilter(res.data, 0xD0, 0, 3) == data


def test_auipc_known_vector():
    # auipc a0, 0x12345 ; addi a0, a0, 0x678  ->  address 0x12345678 folded in big endian.
    data = le_words(0x12345517, 0x67850513)
    res = F.apply_filter(data, 0x55)
    assert res.data == bytes.fromhex("17123456") + le_words(0x5051353C)
    assert F.unfilter(res.data, 0x55) == data


def test_auipc_gangs_and_compressed_instructions_round_trip():
    rng = random.Random(55)
    for _ in range(60):
        words = []
        for _ in range(rng.randint(2, 60)):
            kind = rng.random()
            if kind < 0.3:
                words.append(le_words((rng.randrange(1 << 20) << 12) | (rng.randrange(32) << 7) | 0x17))
            elif kind < 0.5:
                words.append(struct.pack("<H", rng.randrange(1 << 16) & ~3 | rng.randrange(3)))
            else:
                words.append(le_words(rng.randrange(1 << 32)))
        data = b"".join(words)
        res = F.apply_filter(data, 0x55)
        assert F.unfilter(res.data, 0x55) == data


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


def test_invalid_arguments():
    for fid in (0x00, 0x10, 0x1A, 0x54, 0xD1):
        assert not F.is_supported_filter(fid)
        with pytest.raises(FilterError):
            F.cto_filter_undo(b"", fid)
        with pytest.raises(FilterError):
            F.cto_filter_apply(b"", fid)
        with pytest.raises(FilterError):
            F.filter_kind(fid)
        with pytest.raises(FilterError):
            F.filter_opcodes(fid)
        assert F.filter_name(fid) == f"filter 0x{fid:02x}"
    for start in (-1, 1 << 32, True, 1.5):
        with pytest.raises(FilterError):
            F.cto_filter_undo(b"", 0x26, start)  # type: ignore[arg-type]
    for marker in (-1, 256, True):
        with pytest.raises(FilterError):
            F.cto_filter_undo(b"", 0x26, 0, marker)  # type: ignore[arg-type]
    with pytest.raises(FilterError):
        F.filter_opcodes(0x50)  # not an x86 filter


def test_kinds_names_and_opcodes():
    assert F.filter_kind(0x11) == "ct32" and F.filter_kind(0x26) == "cto" and F.filter_kind(0x49) == "ctok"
    assert F.filter_kind(0x83) == "ctojr" and F.filter_kind(0x50) == "ct24arm_le" and F.filter_kind(0xD0) == "ppcbxx"
    assert F.filter_opcodes(0x49) == {0xE8, 0xE9, 0x0F}
    assert F.filter_opcodes(0x46) == {0xE8, 0xE9}
    assert F.filter_opcodes(0x24) == {0xE8}
    assert F.filter_opcodes(0x15) == {0xE9}
    assert F.uses_marker(0x26) and F.uses_marker(0xD0) and not F.uses_marker(0x11) and not F.uses_marker(0x52)
    assert F.filter_name(0x49) == "0x49 (x86 CALL/JMP/Jcc (marker))"
    assert F.SUPPORTED_FILTERS == set(range(0x11, 0x1A)) | {0x24, 0x25, 0x26, 0x36, 0x46, 0x49, 0x50, 0x51, 0x52, 0x53,
                                                           0x55, 0xD0} | set(range(0x80, 0x88))


@pytest.mark.parametrize("fid", sorted(F.SUPPORTED_FILTERS))
def test_apply_then_undo_is_identity(fid):
    rng = random.Random(42 + fid)
    for _ in range(80):
        size = rng.randint(0, 600)
        data = code_bytes(rng.randrange(1 << 30), size, call_ratio=rng.choice([0.0, 0.05, 0.3]))
        start = rng.choice([0, 0x1000, rng.randrange(1 << 20)])
        try:
            res = F.cto_filter_apply(data, fid, start)
        except FilterError:
            continue
        marker = res.cto8 if F.uses_marker(fid) else None
        assert F.cto_filter_undo(res.data, fid, start, marker) == data


def test_size_limit(monkeypatch):
    monkeypatch.setattr(F, "MAX_FILTER_SIZE", 8)
    with pytest.raises(LimitError):
        F.cto_filter_undo(bytes(9), 0x26)
    with pytest.raises(LimitError):
        F.cto_filter_apply(bytes(9), 0x26)
    assert F.guess_filter(bytes(9), 0, 0x014C) is None


# ---------------------------------------------------------------------------
# Windowed scans (the GIL is never held over a whole large buffer)
# ---------------------------------------------------------------------------


def _scan_samples():
    """Code with CALL/JMP and many 0F|8x pairs, so opcodes and pairs straddle every window edge."""
    rng = random.Random(77)
    samples = []
    for _ in range(40):
        data = bytearray(code_bytes(rng.randrange(1 << 30), rng.randint(0, 600), call_ratio=rng.choice((0.05, 0.2, 0.4))))
        for pos in range(1, len(data) - 1, rng.randint(3, 11)):
            data[pos - 1], data[pos] = 0x0F, 0x80 + rng.randrange(16)
        samples.append(bytes(data))
    return samples


def _scan_results(samples):
    results = []
    for data in samples:
        for fid in sorted(F.SUPPORTED_FILTERS):
            try:
                results.append(F.apply_filter(data, fid, 0x1000))
            except FilterError as exc:
                results.append(str(exc))
            for marker in (0, 0x11):
                try:
                    results.append(F.unfilter(data, fid, 0x1000, marker))
                except FilterError as exc:
                    results.append(str(exc))
            if F.filter_kind(fid) in ("cto", "ctok", "ctojr"):
                results.append(F.guess_cto8(data, fid))
        for machine in (0x014C, 0x8664, 0xAA64):
            for scan in (None, F._RE_CALL, F._RE_JMP, F._RE_JCC):
                results.append(F._branch_score(data, machine, scan))
            results.append(F.guess_filter(data, 0x400, machine))
    return results


@pytest.mark.parametrize("window", [1, 2, 7])
def test_windowed_scans_equal_the_unwindowed_scan(monkeypatch, window):
    samples = _scan_samples()
    expected = _scan_results(samples)  # every sample is shorter than the default window
    monkeypatch.setattr(F, "_SCAN_WINDOW", window)
    assert _scan_results(samples) == expected


class _RecordingPattern:
    """Stands in for a compiled scanner and records how many start positions each call spans."""

    def __init__(self, pattern, spans):
        self.pattern = pattern
        self.spans = spans

    def search(self, buf, pos, endpos):
        self.spans.append(endpos - pos)
        return self.pattern.search(buf, pos, endpos)

    def finditer(self, buf, pos, endpos):
        self.spans.append(endpos - pos)
        return self.pattern.finditer(buf, pos, endpos)


def test_no_scan_spans_more_than_one_window(monkeypatch):
    spans = []
    for name in ("_RE_CALL", "_RE_JMP", "_RE_CALL_JMP", "_RE_JCC", "_RE_JCC_SWAPPED"):
        monkeypatch.setattr(F, name, _RecordingPattern(getattr(F, name), spans))
    monkeypatch.setattr(F, "_SCAN_WINDOW", 7)
    for data in _scan_samples()[:10]:
        for fid in (0x11, 0x16, 0x26, 0x49, 0x81, 0x83):
            F.unfilter(data, fid, 0, 0)
        F.apply_filter(data, 0x16, 0)
        F.guess_cto8(data, 0x26)
        F.guess_cto8(data, 0x83)
        F.guess_filter(data, 0, 0x014C)
        F._branch_score(data, 0x014C)
    assert spans and max(spans) <= 7


@pytest.mark.parametrize("fid", [0x11, 0x26, 0x49, 0x83])
def test_scans_poll_cancellation_between_windows(monkeypatch, fid):
    monkeypatch.setattr(F, "_SCAN_WINDOW", 7)
    no_opcode = NOP * 21  # three windows without a match
    assert F.unfilter(no_opcode, fid, 0, 0, should_cancel=lambda: False) == no_opcode
    with pytest.raises(CancelledError):
        F.unfilter(no_opcode, fid, 0, 0, should_cancel=lambda: True)


def test_long_filter_loops_poll_cancellation():
    words = struct.pack("<I", 0x94000000) * 0x20000  # 128K ARM64 BL instructions
    for fid in (0x50, 0x52, 0x53, 0x55, 0xD0):
        with pytest.raises(CancelledError):
            F.unfilter(words, fid, 0, 0, should_cancel=lambda: True)
    calls = b"\xe8\x00\x00\x00\x00" * 0x14000  # 80K CALLs
    with pytest.raises(CancelledError):
        F.guess_filter(calls, 0, 0x014C, should_cancel=lambda: True)
    with pytest.raises(CancelledError):
        F.guess_cto8(calls, 0x26, should_cancel=lambda: True)
    assert F.guess_cto8(calls, 0x26, should_cancel=lambda: False) == 0


def test_guess_filter_skips_marker_candidates_without_their_opcode():
    # Only JMPs: the CALL-only marker filter has no marker to estimate and is skipped.
    code = bytearray(NOP * 4000)
    for index in range(40):
        at = 50 + index * 90
        code[at : at + 5] = b"\xe9" + ((3000 - (at + 5)) & 0xFFFFFFFF).to_bytes(4, "little")
    code = bytes(code)
    filtered = F.apply_filter(code, 0x12, 0).data
    assert F.guess_cto8(filtered, 0x24) is None
    guessed = F.guess_filter(filtered, 0, 0x014C)
    assert guessed is not None and guessed[0] in (0x12, 0x15, 0x16, 0x13) and guessed[2] == code


def test_guess_filter_cannot_tell_call_only_from_call_and_jump():
    """0x11 (CALL only) and 0x13 (CALL and JMP) score alike; the result is a guess either way."""
    code = code_bytes(11, 20000, call_ratio=0.1)
    filtered = F.apply_filter(code, 0x11, 0x1000).data
    guessed = F.guess_filter(filtered, 0x1000, 0x014C)
    assert guessed is not None and guessed[0] in (0x11, 0x13, 0x14, 0x16)
    both = F.apply_filter(code, 0x13, 0x1000).data
    assert F.guess_filter(both, 0x1000, 0x014C)[2] == code

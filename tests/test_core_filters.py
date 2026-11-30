"""Branch-filter tests.

Known-answer vectors are derived by hand from the UPX filter definitions
(scan order, resume position, field layout) and, for 0x53, taken from the
reference implementation's own unit test; the real-world behaviour is checked
end to end by ``test_corpus.py``.
"""

from __future__ import annotations

import random
import struct

import pytest

from _samples import code_bytes
from upx_unpacker.core import filters as F
from upx_unpacker.core.errors import FilterError, LimitError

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
    # A real unpacker that ignores Jcc leaves the absolute value in place: the old bug.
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
    monkeypatch.setitem(F._SPECS, 0x26, ("cto", 6, 16))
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


def test_guess_filter_arm_and_arm64():
    words = []
    for index in range(400):
        words.append(0xEB000000 | ((50 - index % 40) & 0xFFFFFF) if index % 3 == 0 else 0xE1A00000)
    arm = le_words(*words)
    filtered = F.apply_filter(arm, 0x50).data
    assert F.guess_filter(filtered, 0, 0x01C0)[2] == arm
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


@pytest.mark.parametrize("addvalue", [0, 0x1000, 0xFFFFFFF0])
def test_arm64_enhanced_reference_vectors(addvalue):
    # The reference implementation's "ARM64 enhanced filter conditional offsets" test.
    data = le_words(0xD503201F, 0x94000002, 0x54000021, 0x34000044, 0x36000065, 0xD503201F)
    res = F.apply_filter(data, 0x53, addvalue)
    words = struct.unpack("<6I", res.data)
    assert words[1] == 0x94000000 | ((addvalue + 3) & 0x03FFFFFF)
    assert words[2:5] == (0x54000061, 0x340000A4, 0x360000E5)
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
# Loader-code hints (i386 PE files without a PackHeader)
# ---------------------------------------------------------------------------

# Pieces of the UPX i386 unfilter loop (stub/src/arch/i386/macros.S: cjt32 / ctok32).
CALLTR00 = b"\xb9\x00\x10\x00\x00\x8a\x07\x47\x2c\xe8\x3c\x01\x77\xf7"  # mov ecx,n ; mov al,[edi] ; inc edi ; sub al,0xE8 ; cmp al,1 ; ja
CALLTRE8 = b"\xb9\x00\x10\x00\x00\xb0\xe8\xf2\xae\x75\x10"  # mov ecx,n ; mov al,0xE8 ; repnz scasb ; jnz
CALLTRE9 = b"\xb9\x00\x10\x00\x00\xb0\xe9\xf2\xae\x75\x10"  # mov ecx,n ; mov al,0xE9 ; repnz scasb ; jnz


def cleve(cto8):
    return bytes((0x80, 0x3F, cto8, 0x75, 0xF0))  # cmp byte [edi], cto8 ; jnz


def stub(*pieces):
    return b"\x60\xbe\x00\x10\x40\x00" + b"\x90" * 7 + b"".join(pieces) + b"\x61\xe9\x00\x00\x00\x00"


def test_stub_hint_reads_the_opcode_set_of_the_loop():
    assert F.stub_filter_hint(stub(CALLTR00), 0x014C) == F.StubHint((0x16, 0x13), None, True)
    assert F.stub_filter_hint(stub(CALLTRE8), 0x014C) == F.StubHint((0x14, 0x11), None, True)
    assert F.stub_filter_hint(stub(CALLTRE9), 0x014C) == F.StubHint((0x15, 0x12), None, True)
    assert F.stub_filter_hint(stub(CALLTR00, cleve(0x3A)), 0x014C) == F.StubHint((0x26,), 0x3A, True)
    assert F.stub_filter_hint(stub(CALLTRE8, cleve(0x07)), 0x014C) == F.StubHint((0x24,), 0x07, True)
    assert F.stub_filter_hint(stub(CALLTRE9, cleve(0x00)), 0x014C) == F.StubHint((0x25,), 0x00, True)
    ctok = b"\x8b\x07\x2c\x11\x75\x08"  # mov eax,[edi] ; sub al,cto8 ; jnz
    assert F.stub_filter_hint(stub(ctok), 0x014C) == F.StubHint((0x46,), 0x11, True)
    assert F.stub_filter_hint(stub(ctok, b"\x80\x7f\xfe\x0f"), 0x014C) == F.StubHint((0x49,), 0x11, True)


def test_stub_hint_without_a_recognised_loop():
    # No CALL+JMP loop: 0x13/0x16 are ruled out, nothing is confirmed.
    hint = F.stub_filter_hint(stub(), 0x014C)
    assert hint.cto8 is None and not hint.confirmed
    assert 0x13 not in hint.candidates and 0x16 not in hint.candidates
    assert hint.candidates[:4] == (0x14, 0x11, 0x15, 0x12) and 0x26 in hint.candidates
    both = F.stub_filter_hint(stub(CALLTRE8, CALLTRE9), 0x014C)  # ambiguous: treated as unrecognised
    assert both == hint
    marker_only = F.stub_filter_hint(stub(cleve(0x42)), 0x014C)
    assert marker_only == F.StubHint((0x24, 0x25, 0x26), 0x42, False)
    assert F.stub_filter_hint(b"", 0x014C) is None  # no loader code
    assert F.stub_filter_hint(stub(CALLTR00), 0x8664) is None  # not an i386 file
    assert F.stub_filter_hint(memoryview(stub(CALLTRE8)), 0x014C).candidates == (0x14, 0x11)


def test_guess_filter_tells_call_only_from_call_and_jump():
    """The 0x11 / 0x13 confusion: both score alike, only the loader code tells them apart."""
    code = code_bytes(11, 20000, call_ratio=0.1)
    filtered = F.apply_filter(code, 0x11, 0x1000).data
    hinted = F.guess_filter(filtered, 0x1000, 0x014C, F.stub_filter_hint(stub(CALLTRE8), 0x014C))
    assert hinted == (0x11, 0, code)
    unrecognised = F.guess_filter(filtered, 0x1000, 0x014C, F.stub_filter_hint(stub(), 0x014C))
    assert unrecognised is not None and unrecognised[0] in (0x11, 0x14) and unrecognised[2] == code
    both = F.apply_filter(code, 0x13, 0x1000).data
    assert F.guess_filter(both, 0x1000, 0x014C, F.stub_filter_hint(stub(CALLTR00), 0x014C)) == (0x13, 0, code)


def test_guess_filter_scores_only_the_opcode_the_candidates_convert():
    # Few JMPs among many CALLs: 0x12 barely moves the combined score.
    code = bytearray(code_bytes(12, 12000, call_ratio=0.08, jumps=False))
    for index in range(10):  # ten JMPs to targets inside the code
        at = 600 + index * 1100
        code[at : at + 5] = b"\xe9" + ((2000 - (at + 5)) & 0xFFFFFFFF).to_bytes(4, "little")
    code = bytes(code)
    filtered = F.apply_filter(code, 0x12, 0x400).data
    assert F._score_scan((0x12, 0x15)) is F._RE_JMP
    assert F._score_scan((0x11, 0x14, 0x24)) is F._RE_CALL
    assert F._score_scan((0x11, 0x12)) is F._RE_CALL_JMP
    assert F._score_scan(()) is F._RE_CALL_JMP
    confirmed = F.StubHint((0x15, 0x12), None, True)
    assert F.guess_filter(filtered, 0x400, 0x014C, confirmed) == (0x12, 0, code)
    # Without a recognised loop ten jumps are too few to trust.
    assert F.guess_filter(filtered, 0x400, 0x014C, confirmed._replace(confirmed=False)) is None
    # A confirmed pair still needs enough branches and a real improvement.
    assert F.guess_filter(NOP * 64 + filtered[:40], 0, 0x014C, confirmed) is None
    assert F.guess_filter(code, 0x400, 0x014C, confirmed) is None  # already unfiltered


def test_guess_filter_applies_a_single_confirmed_candidate_directly():
    code = code_bytes(13, 4000, call_ratio=0.1)
    res = F.apply_filter(code, 0x25, 0x200)
    assert F.guess_filter(res.data, 0x200, 0x014C, F.StubHint((0x25,), res.cto8, True)) == (0x25, res.cto8, code)
    # No branches at all: the loader's loop runs anyway, so the result is the same.
    assert F.guess_filter(NOP * 40, 0, 0x014C, F.StubHint((0x24,), 0x10, True)) == (0x24, 0x10, NOP * 40)
    ct32 = F.apply_filter(code, 0x11, 0x200).data
    assert F.guess_filter(ct32, 0x200, 0x014C, F.StubHint((0x11,), None, True)) == (0x11, 0, code)
    # A marker filter without a known marker is scored (and its marker estimated) instead.
    guessed = F.guess_filter(res.data, 0x200, 0x014C, F.StubHint((0x25,), None, True))
    assert guessed is not None and guessed[2] == code
    # Candidates that do not exist for the machine leave nothing to try.
    assert F.guess_filter(res.data, 0x200, 0x014C, F.StubHint((0x52,), None, True)) is None
    assert F.guess_filter(res.data, 0x200, 0x014C, F.StubHint((), None, False)) is None


def test_guess_filter_skips_marker_candidates_without_their_opcode():
    # Only JMPs: the CALL-only marker filter has no marker to estimate and is skipped.
    code = bytearray(NOP * 4000)
    for index in range(40):
        at = 50 + index * 90
        code[at : at + 5] = b"\xe9" + ((3000 - (at + 5)) & 0xFFFFFFFF).to_bytes(4, "little")
    code = bytes(code)
    filtered = F.apply_filter(code, 0x12, 0).data
    assert F.guess_cto8(filtered, 0x24) is None
    assert F.guess_filter(filtered, 0, 0x014C, F.StubHint((0x24, 0x12), None, False)) == (0x12, 0, code)

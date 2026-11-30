"""NRV2B / NRV2D / NRV2E decompressor tests.

Known-answer vectors were derived by hand from the bit-stream definition in
``core/nrv.py`` (bit order, refill points, prefix codes and the end marker
``raw == 0xFFFFFFFF``); the derivations are summarised next to each vector.
The in-test reference encoder (``_nrv_ref``) must reproduce them too.
"""

from __future__ import annotations

import random

import pytest

import _nrv_ref as ref
from upx_unpacker.core import nrv
from upx_unpacker.core.errors import CancelledError, DecompressionError, LimitError, ParseError, TruncatedError

ABC_CMDS = [("lit", 0x61), ("lit", 0x62), ("lit", 0x63), ("match", 3, 6)]

# (variant, bits, commands, stream)
KNOWN_ANSWERS = [
    # literal flag 1, 'A', match flag 0, gamma(0x1000002) = 22x(0,0) (1,0) (0,1), 0xFF.
    # 8-bit words: 80 | 'A' | 00 00 00 00 02 40 | FF
    ("2b", 8, [("lit", 0x41)], "8041000000000240ff"),
    # Same 50 bits in LE32 words: 0x80000000 | 'A' | 0x00024000 | FF
    ("2b", 32, [("lit", 0x41)], "000000804100400200ff"),
    # NRV2D/2E end prefix 0x1000002 = (0,0) + 11x(0,1,0) + (1,0,1); bits 1,0 precede it.
    ("2d", 8, [("lit", 0x41)], "844192492495ff"),
    ("2e", 8, [("lit", 0x41)], "844192492495ff"),
    # "abc" + match(offset 3, length 6): gamma(3)=11, byte 02, length 00 + gamma(3)=11.
    ("2b", 32, ABC_CMDS, "0000c0ec6162630220010000ff"),
    # NRV2E: raw = (2<<1)|1 = 5 -> prefix 3 = (1,1), byte 05; length bits 0 + gamma(2) = (0,1).
    ("2e", 8, ABC_CMDS, "ec616263058492492495ff"),
]


@pytest.mark.parametrize("variant,bits,cmds,stream", KNOWN_ANSWERS)
def test_known_answer_vectors(variant, bits, cmds, stream):
    raw = bytes.fromhex(stream)
    expected = ref.expand(cmds)
    assert ref.encode(cmds, variant, bits) == raw
    out, used = nrv.nrv_decompress_ex(raw, len(expected), variant, bits=bits)
    assert out == expected
    assert used == len(raw)


def test_wrappers_select_the_variant():
    data = b"wrapper test " * 40
    assert nrv.nrv2b_decompress(ref.compress(data, "2b"), len(data)) == data
    assert nrv.nrv2d_decompress(ref.compress(data, "2d", 8), len(data), bits=8) == data
    assert nrv.nrv2e_decompress(ref.compress(data, "2e", 16), len(data), bits=16) == data
    assert nrv.nrv_decompress(ref.compress(data, "2e"), len(data), "2e") == data


@pytest.mark.parametrize("variant", nrv.VARIANTS)
@pytest.mark.parametrize("bits", nrv.BIT_WIDTHS)
def test_random_command_round_trip(variant, bits):
    rng = random.Random(42)
    for _ in range(150):
        cmds = ref.random_commands(rng, rng.randint(0, 50), variant)
        expected = ref.expand(cmds)
        stream = ref.encode(cmds, variant, bits)
        out, used = nrv.nrv_decompress_ex(stream, len(expected), variant, bits=bits)
        assert out == expected
        assert used == len(stream)


CORPORA = {
    "empty": b"",
    "one": b"x",
    "zeros": bytes(20000),
    "text": b"The quick brown fox jumps over the lazy dog. " * 300,
    "ramp": bytes(range(256)) * 40,
    "random": random.Random(7).randbytes(5000),
}


@pytest.mark.parametrize("variant", nrv.VARIANTS)
@pytest.mark.parametrize("name", sorted(CORPORA))
def test_lz77_round_trip(variant, name):
    data = CORPORA[name]
    for bits in nrv.BIT_WIDTHS:
        stream = ref.compress(data, variant, bits)
        assert nrv.nrv_decompress(stream, len(data), variant, bits=bits) == data


@pytest.mark.parametrize("variant", nrv.VARIANTS)
def test_far_offset_boundary(variant):
    far = nrv.FAR_THRESHOLD[variant]
    rng = random.Random(1)
    prefix = bytes(rng.randrange(256) for _ in range(far + 8))
    for off in (far - 1, far, far + 1, far + 2):
        for length in (ref.min_length(variant, off), 4, 7, 300):
            cmds = [("lit", b) for b in prefix] + [("match", off, length), ("rep", length)]
            expected = ref.expand(cmds)
            stream = ref.encode(cmds, variant, 32)
            assert nrv.nrv_decompress(stream, len(expected), variant) == expected


@pytest.mark.parametrize("variant", nrv.VARIANTS)
def test_overlapping_copies(variant):
    cmds = [("lit", 0x41), ("match", 1, 5000), ("lit", 1), ("lit", 2), ("lit", 3), ("match", 3, 1001)]
    expected = ref.expand(cmds)
    assert expected[:5001] == b"A" * 5001
    assert nrv.nrv_decompress(ref.encode(cmds, variant), len(expected), variant) == expected


@pytest.mark.parametrize("variant", nrv.VARIANTS)
@pytest.mark.parametrize("bits", nrv.BIT_WIDTHS)
def test_every_truncation_fails_cleanly(variant, bits):
    cmds = ref.random_commands(random.Random(3), 30, variant)
    expected = ref.expand(cmds)
    stream = ref.encode(cmds, variant, bits)
    for cut in range(len(stream)):
        with pytest.raises(ParseError):
            nrv.nrv_decompress(stream[:cut], len(expected), variant, bits=bits)


@pytest.mark.parametrize("variant", nrv.VARIANTS)
def test_declared_size_must_match(variant):
    data = b"size check" * 10
    stream = ref.compress(data, variant)
    with pytest.raises(DecompressionError):
        nrv.nrv_decompress(stream, len(data) + 1, variant)
    with pytest.raises(DecompressionError):
        nrv.nrv_decompress(stream, len(data) - 1, variant)
    out, used = nrv.nrv_decompress_ex(stream, len(data) + 100, variant, exact=False)
    assert out == data and used == len(stream)
    with pytest.raises(DecompressionError):
        nrv.nrv_decompress(stream + b"\xff" * 4, 0, variant)


@pytest.mark.parametrize("variant", nrv.VARIANTS)
def test_empty_output_stream(variant):
    stream = ref.encode([], variant)
    assert nrv.nrv_decompress(stream, 0, variant) == b""


@pytest.mark.parametrize("variant", nrv.VARIANTS)
def test_lookbehind_and_overrun_are_rejected(variant):
    # A match with an offset beyond the output produced so far.
    w = ref.BitWriter(32)
    w.bit(1)
    w.byte(0x41)
    w.bit(0)
    if variant == "2b":
        ref.put_gamma(w, 3)
        w.byte(4)  # offset 5 > 1 byte of output
        w.bit(0)
        w.bit(1)
    else:
        ref.put_prefix_2d(w, 3)
        w.byte(9)  # raw 9 -> offset 5
        w.bit(1)
    with pytest.raises(DecompressionError, match="before the start"):
        nrv.nrv_decompress(w.getvalue() + bytes(8), 10, variant)
    # Reusing the initial offset (1) before any output exists.
    w = ref.BitWriter(32)
    w.bit(0)
    if variant == "2b":
        ref.put_gamma(w, 2)
    else:
        ref.put_prefix_2d(w, 2)
        w.bit(0)
    w.bit(0)
    w.bit(1)
    with pytest.raises(DecompressionError):
        nrv.nrv_decompress(w.getvalue() + bytes(8), 10, variant)
    # A literal beyond the declared size, and a match beyond it.
    stream = ref.encode([("lit", 1), ("lit", 2)], variant)
    with pytest.raises(DecompressionError, match="literal"):
        nrv.nrv_decompress(stream, 1, variant)
    stream = ref.encode([("lit", 1), ("match", 1, 10)], variant)
    with pytest.raises(DecompressionError, match="match overruns"):
        nrv.nrv_decompress(stream, 5, variant)


@pytest.mark.parametrize("variant", nrv.VARIANTS)
def test_oversized_prefix_codes_are_rejected(variant):
    # Offset prefix longer than 0x1000002 allows.
    w = ref.BitWriter(32)
    w.bit(0)
    for _ in range(40):
        w.bit(1)
        w.bit(0)
        if variant != "2b":
            w.bit(1)
    with pytest.raises(DecompressionError, match="prefix"):
        nrv.nrv_decompress(w.getvalue(), 100, variant)
    # Length gamma larger than the output.
    w = ref.BitWriter(32)
    w.bit(1)
    w.byte(0)
    w.bit(0)
    if variant == "2b":
        ref.put_gamma(w, 3)
        w.byte(0)
        w.bit(0)
        w.bit(0)
    else:
        ref.put_prefix_2d(w, 3)
        w.byte(1)  # raw 1 -> offset 1, first length bit 0
        w.bit(0)  # 2D: second length bit; 2E: "3 + bit" selector -> gamma follows
    for _ in range(30):
        w.bit(1)
        w.bit(0)
    with pytest.raises(DecompressionError, match="prefix-coded"):
        nrv.nrv_decompress(w.getvalue() + bytes(16), 100, variant)


def test_argument_validation():
    with pytest.raises(ValueError):
        nrv.nrv_decompress(b"", 0, "2x")
    with pytest.raises(ValueError):
        nrv.nrv_decompress(b"", 0, "2b", bits=24)
    with pytest.raises(TypeError):
        nrv.nrv_decompress(b"", True, "2b")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        nrv.nrv_decompress(b"", 1.5, "2b")  # type: ignore[arg-type]
    with pytest.raises(LimitError):
        nrv.nrv_decompress(b"", -1, "2b")
    with pytest.raises(LimitError):
        nrv.nrv_decompress(b"", 101, "2b", max_output=100)
    with pytest.raises(LimitError):
        nrv.nrv_decompress(b"", nrv.MAX_OUTPUT + 1, "2b")


def test_accepts_bytes_like_input():
    data = b"bytes-like input" * 8
    stream = ref.compress(data, "2b")
    assert nrv.nrv2b_decompress(bytearray(stream), len(data)) == data
    assert nrv.nrv2b_decompress(memoryview(stream), len(data)) == data


def test_cancellation_is_polled():
    cmds = [("lit", 1)] + [("match", 1, 2)] * 40000
    expected_len = len(ref.expand(cmds))
    stream = ref.encode(cmds, "2b")
    calls = []

    def cancel():
        calls.append(1)
        return True

    with pytest.raises(CancelledError):
        nrv.nrv2b_decompress(stream, expected_len, should_cancel=cancel)
    assert calls
    assert nrv.nrv2b_decompress(stream, expected_len, should_cancel=lambda: False) == ref.expand(cmds)


def test_truncated_error_types():
    with pytest.raises(TruncatedError):
        nrv.nrv2b_decompress(b"", 1)
    with pytest.raises(TruncatedError):
        nrv.nrv2b_decompress(b"\xff\xff\xff\xff", 1)  # literal flag but no literal byte

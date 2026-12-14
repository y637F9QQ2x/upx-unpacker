"""The pure-Python LZMA1 decoder, cross-checked against liblzma."""

from __future__ import annotations

import lzma
import random

import pytest

from upx_unpacker.core import codecs, lzma_py
from upx_unpacker.core.errors import CancelledError, DecompressionError, LimitError, ParseError, TruncatedError

def noise(seed, size):
    rng = random.Random(seed)
    return bytes(rng.randrange(256) for _ in range(size))


SAMPLES = {
    "text": b"The quick brown fox jumps over the lazy dog. " * 120,
    "binary": noise(3, 3000) * 2,
    "zeros": bytes(5000),
    "ramp": bytes(range(256)) * 20,
}


def raw_stream(data, lc=3, lp=0, pb=2, end_marker=False):
    filters = [{"id": lzma.FILTER_LZMA1, "lc": lc, "lp": lp, "pb": pb, "dict_size": 1 << 16}]
    if end_marker:
        encoder = lzma.LZMACompressor(format=lzma.FORMAT_ALONE, filters=filters)
        alone = encoder.compress(data) + encoder.flush()
        return alone[13:]  # strip the 13-byte .lzma header (it always writes the end marker)
    return lzma.compress(data, format=lzma.FORMAT_RAW, filters=filters)


def test_literal_tables_are_allocated_per_used_context():
    # lc=8 lp=4 has 0x300 << 12 literal probabilities (3 million list slots,
    # about 25 MB): a tiny block must not pay for all of them on every call.
    import tracemalloc

    stream = raw_stream(b"tiny block", 3, 0, 2)
    tracemalloc.start()
    try:
        lzma_py.lzma1_decompress(stream, 32, 8, 4, 0, partial=True)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20
    data = SAMPLES["binary"]
    assert lzma_py.lzma1_decompress(raw_stream(data, 4, 0, 2), len(data), 4, 0, 2) == data


@pytest.mark.parametrize("name", sorted(SAMPLES))
@pytest.mark.parametrize("props", [(3, 0, 2), (0, 2, 0), (4, 0, 4), (1, 3, 1)])
def test_matches_liblzma(name, props):
    data = SAMPLES[name]
    stream = raw_stream(data, *props)
    assert lzma_py.lzma1_decompress(stream, len(data), *props) == data


def test_end_marker_and_offset():
    data = SAMPLES["text"]
    stream = raw_stream(data, end_marker=True)
    assert lzma_py.lzma1_decompress(b"xx" + stream, len(data) + 100, 3, 0, 2, offset=2) == data


def test_upx_header_with_lc_plus_lp_above_four_uses_this_decoder(monkeypatch):
    data = SAMPLES["ramp"]
    stream = raw_stream(data, 3, 1, 2)
    calls = []
    real = lzma_py.lzma1_decompress

    def spy(*args, **kwargs):
        calls.append(args[2:5])
        return real(*args, **kwargs)

    monkeypatch.setattr(codecs, "lzma1_decompress", spy)
    # Claim lc=4, lp=1 (sum 5): liblzma would refuse it, so the Python decoder must run.
    header = bytes((((4 + 1) << 3) | 2, (1 << 4) | 4))
    with pytest.raises(ParseError):
        codecs.lzma_decompress_upx(header + stream, len(data))
    assert calls == [(4, 1, 2)]
    out = codecs.lzma_decompress_upx(header + stream, len(data), exact=False)
    assert len(out) <= len(data)


def test_errors_and_limits():
    data = SAMPLES["text"]
    stream = raw_stream(data)
    with pytest.raises(DecompressionError):
        lzma_py.lzma1_decompress(stream, 10, 9, 0, 0)
    with pytest.raises(LimitError):
        lzma_py.lzma1_decompress(stream, -1, 3, 0, 2)
    with pytest.raises(TruncatedError):
        lzma_py.lzma1_decompress(stream[:3], 10, 3, 0, 2)
    with pytest.raises(DecompressionError, match="zero byte"):
        lzma_py.lzma1_decompress(b"\x01" + stream[1:], 10, 3, 0, 2)
    with pytest.raises(DecompressionError, match="header"):
        lzma_py.lzma1_decompress(b"\x00\xff\xff\xff\xff" + stream[5:], 10, 3, 0, 2)
    with pytest.raises(TruncatedError):
        lzma_py.lzma1_decompress(stream[: len(stream) // 2], len(data), 3, 0, 2)
    partial = lzma_py.lzma1_decompress(stream[: len(stream) // 2], len(data), 3, 0, 2, partial=True)
    assert 0 < len(partial) < len(data) and data.startswith(partial)


def test_corrupt_streams_never_escape_as_other_exceptions():
    rng = random.Random(7)
    stream = raw_stream(SAMPLES["binary"])
    for _ in range(200):
        data = bytearray(stream)
        for _ in range(rng.randint(1, 5)):
            data[rng.randrange(5, len(data))] = rng.randrange(256)
        try:
            out = lzma_py.lzma1_decompress(bytes(data), len(SAMPLES["binary"]), 3, 0, 2)
        except ParseError:
            continue
        assert len(out) <= len(SAMPLES["binary"])


def test_cancellation():
    data = noise(11, 40000)  # literals: one decoder step per byte
    stream = raw_stream(data)
    with pytest.raises(CancelledError):
        lzma_py.lzma1_decompress(stream, len(data), 3, 0, 2, should_cancel=lambda: True)


def test_liblzma_prefix_decoding_keeps_good_output():
    data = SAMPLES["binary"]
    stream = raw_stream(data)
    header = bytes((((3 + 0) << 3) | 2, 3))
    garbage = noise(9, 9000)
    out = codecs.lzma_decompress_upx(header + stream + garbage, len(data) + len(garbage), exact=False)
    assert out[: len(data)] == data
    small = codecs.lzma_decompress_upx(header + stream, 100, exact=False)
    assert small == data[:100]
    with pytest.raises(DecompressionError):
        codecs.lzma_decompress_upx(header + b"\x00" + b"\xff" * 64, 100)

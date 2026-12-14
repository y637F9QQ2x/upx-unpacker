from __future__ import annotations

import lzma
import zlib

import pytest

import _nrv_ref as ref
from upx_unpacker.core import codecs, nrv
from upx_unpacker.core.errors import DecompressionError, LimitError, ParseError, UnsupportedError

SAMPLE = b"UPX method dispatch sample " * 200 + bytes(range(256))


def test_method_tables():
    assert codecs.method_name(2) == "NRV2B_LE32"
    assert codecs.method_name(14) == "LZMA"
    assert codecs.method_name(99) == "method 99"
    assert codecs.nrv_method(8) == ("2e", 32)
    assert codecs.nrv_method(14) is None
    assert codecs.is_supported_method(15) and not codecs.is_supported_method(11)
    assert codecs.is_known_method(11) and not codecs.is_known_method(200)
    assert set(codecs.NRV_METHODS) == set(range(2, 11))


@pytest.mark.parametrize("method", sorted(codecs.NRV_METHODS))
def test_dispatch_nrv(method):
    variant, bits = codecs.NRV_METHODS[method]
    stream = ref.compress(SAMPLE, variant, bits)
    assert codecs.decompress(method, stream, len(SAMPLE)) == SAMPLE


@pytest.mark.parametrize("lc,lp,pb", [(3, 0, 2), (0, 0, 0), (4, 0, 4), (0, 4, 0), (1, 2, 3)])
def test_lzma_round_trip(lc, lp, pb):
    block = codecs.lzma_compress_upx(SAMPLE, lc=lc, lp=lp, pb=pb)
    assert block[0] == ((lc + lp) << 3) | pb and block[1] == (lp << 4) | lc
    assert codecs.decompress(codecs.METHOD_LZMA, block, len(SAMPLE)) == SAMPLE


def test_lzma_block_from_liblzma_known_answer():
    # Raw LZMA1 produced directly by liblzma (the reference implementation), wrapped
    # in the two-byte UPX property header for lc=3, lp=0, pb=2: 0x1a 0x03.
    filters = [{"id": lzma.FILTER_LZMA1, "lc": 3, "lp": 0, "pb": 2, "dict_size": 1 << 16}]
    body = lzma.compress(b"hello hello hello", format=lzma.FORMAT_RAW, filters=filters)
    assert codecs.lzma_decompress_upx(b"\x1a\x03" + body, 17) == b"hello hello hello"


def test_lzma_errors():
    good = codecs.lzma_compress_upx(SAMPLE)
    with pytest.raises(DecompressionError):
        codecs.lzma_decompress_upx(good[:2], 10)
    with pytest.raises(DecompressionError):
        codecs.lzma_decompress_upx(b"\x07\x03" + good[2:], len(SAMPLE))  # pb 7
    with pytest.raises(DecompressionError):
        codecs.lzma_decompress_upx(b"\x1b\x03" + good[2:], len(SAMPLE))  # (lc+lp) mismatch
    # lc 5 is legal (the pure-Python decoder handles it) but this stream was encoded with lc 3.
    with pytest.raises(ParseError):
        codecs.lzma_decompress_upx(bytes(((5 + 0) << 3 | 2, 0x05)) + good[2:], len(SAMPLE))
    with pytest.raises(DecompressionError):
        codecs.lzma_decompress_upx(good[: len(good) // 2], len(SAMPLE))
    with pytest.raises(DecompressionError):
        codecs.lzma_decompress_upx(good[:2] + b"\xff" * 64, len(SAMPLE))
    with pytest.raises(LimitError):
        codecs.lzma_decompress_upx(good, 100, max_output=10)
    with pytest.raises(ValueError):
        codecs.lzma_compress_upx(b"", lc=4, lp=1)
    assert codecs.lzma_decompress_upx(codecs.lzma_compress_upx(b""), 0) == b""


def test_deflate_round_trip_and_errors():
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    raw = co.compress(SAMPLE) + co.flush()
    assert codecs.decompress(codecs.METHOD_DEFLATE, raw, len(SAMPLE)) == SAMPLE
    with pytest.raises(DecompressionError):
        codecs.deflate_decompress(raw, len(SAMPLE) + 1)
    with pytest.raises(DecompressionError):
        codecs.deflate_decompress(raw[: len(raw) // 3], len(SAMPLE))
    with pytest.raises(DecompressionError):
        codecs.deflate_decompress(b"\xff\xff\xff", 10)
    with pytest.raises(DecompressionError):
        codecs.deflate_decompress(raw, 0)
    empty = zlib.compressobj(9, zlib.DEFLATED, -15)
    assert codecs.deflate_decompress(empty.compress(b"") + empty.flush(), 0) == b""


def test_deflate_stream_longer_than_declared_is_rejected():
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    raw = co.compress(b"a" * 2000) + co.flush()
    with pytest.raises(DecompressionError, match="holds more than 1000 bytes"):
        codecs.deflate_decompress(raw, 1000)
    assert codecs.deflate_decompress(raw, 2000) == b"a" * 2000
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    sample = co.compress(SAMPLE) + co.flush()
    for size in (1, 100, len(SAMPLE) - 1):
        with pytest.raises(DecompressionError):
            codecs.deflate_decompress(sample, size)
    assert codecs.deflate_decompress(sample + b"trailing bytes", len(SAMPLE)) == SAMPLE


def test_lzma_without_the_lzma_module(monkeypatch):
    block = codecs.lzma_compress_upx(SAMPLE)
    monkeypatch.setattr(codecs, "lzma", None)  # a Python build without the _lzma extension
    assert codecs.decompress(codecs.METHOD_LZMA, block, len(SAMPLE)) == SAMPLE
    assert codecs.lzma_decompress_upx(block, len(SAMPLE) + 100, exact=False) == SAMPLE
    prefix = codecs.lzma_decompress_upx(block, 1000, exact=False)
    assert prefix and SAMPLE.startswith(prefix)
    with pytest.raises(UnsupportedError, match="lzma module"):
        codecs.lzma_compress_upx(SAMPLE)


@pytest.mark.parametrize("with_liblzma", [True, False])
def test_streams_are_decoded_in_place_at_an_offset(monkeypatch, with_liblzma):
    # Probing a PE payload tries many start offsets; the decoders read the
    # stream at an offset instead of being handed a copy of the rest of the file.
    lead = b"\xa5" * 37
    block = codecs.lzma_compress_upx(SAMPLE)
    if not with_liblzma:
        monkeypatch.setattr(codecs, "lzma", None)
    for exact in (True, False):
        assert codecs.lzma_decompress_upx(lead + block, len(SAMPLE), exact=exact, offset=len(lead)) == SAMPLE
    with pytest.raises(ParseError):
        codecs.lzma_decompress_upx(lead + block, len(SAMPLE), offset=len(lead) + len(block) + 1)
    with pytest.raises(DecompressionError, match="shorter than its header"):
        codecs.lzma_decompress_upx(lead + block, len(SAMPLE), offset=len(lead) + len(block) - 1)
    stream = ref.compress(SAMPLE, "2e")
    out, used = nrv.nrv_decompress_ex(lead + stream + b"tail", len(SAMPLE), "2e", offset=len(lead))
    assert (out, used) == nrv.nrv_decompress_ex(stream + b"tail", len(SAMPLE), "2e") and out == SAMPLE
    for bad in (-1, len(lead + stream) + 1, True):
        with pytest.raises(ParseError):
            nrv.nrv_decompress_ex(lead + stream, len(SAMPLE), "2e", offset=bad)


def test_dispatch_rejects_unsupported_and_bad_sizes():
    for method in (0, 1, 11, 12, 13, 16, 17, 255):
        with pytest.raises(UnsupportedError):
            codecs.decompress(method, b"\x00" * 8, 4)
    with pytest.raises(LimitError):
        codecs.deflate_decompress(b"", -1)
    with pytest.raises(TypeError):
        codecs.deflate_decompress(b"", None)  # type: ignore[arg-type]

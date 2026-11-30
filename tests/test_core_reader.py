from __future__ import annotations

import pytest

from upx_unpacker.core.errors import LimitError, ParseError, TruncatedError
from upx_unpacker.core.reader import (
    ByteReader,
    as_bytes,
    check_range,
    cstring_at,
    u8_at,
    u16_at,
    u32_at,
    u64_at,
)

DATA = bytes(range(16)) + b"name\x00tail"


def test_as_bytes_accepts_bytes_like_objects():
    assert as_bytes(b"ab") == b"ab"
    assert as_bytes(bytearray(b"ab")) == b"ab"
    assert as_bytes(memoryview(b"ab")) == b"ab"
    with pytest.raises(TypeError):
        as_bytes("text")  # type: ignore[arg-type]


def test_random_access_integers_both_byte_orders():
    assert u8_at(DATA, 1) == 1
    assert u16_at(DATA, 0) == 0x0100
    assert u16_at(DATA, 0, True) == 0x0001
    assert u32_at(DATA, 4) == 0x07060504
    assert u32_at(DATA, 4, True) == 0x04050607
    assert u64_at(DATA, 8) == 0x0F0E0D0C0B0A0908
    assert u64_at(DATA, 8, True) == 0x08090A0B0C0D0E0F


@pytest.mark.parametrize("offset", [-1, -4, len(DATA) - 3, len(DATA), 1 << 40])
def test_random_access_rejects_out_of_range(offset):
    with pytest.raises(TruncatedError):
        u32_at(DATA, offset)


def test_check_range():
    check_range(10, 0, 10)
    check_range(10, 10, 0)
    for args in ((10, 0, 11), (10, -1, 1), (10, 5, -1)):
        with pytest.raises(TruncatedError):
            check_range(*args)


def test_cstring_at():
    assert cstring_at(DATA, 16) == b"name"
    with pytest.raises(TruncatedError):
        cstring_at(DATA, 21)  # "tail" has no terminator
    with pytest.raises(LimitError):
        cstring_at(DATA, 16, max_len=2)
    with pytest.raises(TruncatedError):
        cstring_at(DATA, len(DATA))
    with pytest.raises(TruncatedError):
        cstring_at(DATA, -1)


def test_sequential_reader_walks_and_tracks_position():
    r = ByteReader(DATA)
    assert (r.start, r.end, r.pos, r.remaining) == (0, len(DATA), 0, len(DATA))
    assert r.u8() == 0
    assert r.u16() == 0x0201
    assert r.u32le() == 0x06050403
    r.seek(0)
    assert r.u16be() == 0x0001
    assert r.u32be() == 0x02030405
    r.seek(8)
    assert r.u64le() == 0x0F0E0D0C0B0A0908
    r.seek(8)
    assert r.u64be() == 0x08090A0B0C0D0E0F
    r.seek(0)
    assert r.u16le() == 0x0100
    assert r.peek(2) == b"\x02\x03"
    assert r.read(2) == b"\x02\x03"
    r.skip(12)
    assert r.cstring() == b"name"
    assert r.pos == 21
    assert not r.at_end()
    assert r.read(4) == b"tail"
    assert r.at_end()


def test_big_endian_default_and_u64():
    r = ByteReader(DATA, big_endian=True)
    assert r.u16() == 0x0001
    assert r.u32() == 0x02030405
    r.seek(8)
    assert r.u64() == 0x08090A0B0C0D0E0F


def test_reader_window_bounds_and_errors():
    r = ByteReader(DATA, 4, 4)
    assert r.read(4) == bytes((4, 5, 6, 7))
    with pytest.raises(TruncatedError):
        r.u8()
    with pytest.raises(TruncatedError):
        r.seek(9)
    with pytest.raises(TruncatedError):
        r.seek(3)
    with pytest.raises(TruncatedError):
        r.skip(1)
    with pytest.raises(TruncatedError):
        r.read(-1)
    with pytest.raises(TruncatedError):
        ByteReader(DATA, 20, 100)
    with pytest.raises(TruncatedError):
        ByteReader(DATA, -1)


def test_reader_cstring_limits():
    r = ByteReader(b"abcdef")
    with pytest.raises(TruncatedError):
        r.cstring()
    with pytest.raises(LimitError):
        ByteReader(b"abcdef\x00").cstring(max_len=3)
    r = ByteReader(b"ab")
    r.skip(2)
    with pytest.raises(TruncatedError):
        r.cstring()
    assert ByteReader(b"\x00").cstring() == b""


def test_align_and_sub_reader():
    r = ByteReader(DATA)
    r.skip(3)
    r.align(4)
    assert r.pos == 4
    r.align(4)
    assert r.pos == 4
    with pytest.raises(LimitError):
        r.align(0)
    child = r.sub(4)
    assert child.start == 4 and child.end == 8 and r.pos == 8
    assert child.u32le() == 0x07060504
    with pytest.raises(TruncatedError):
        child.u8()


def test_errors_are_parse_errors():
    assert issubclass(TruncatedError, ParseError)
    assert issubclass(LimitError, ParseError)

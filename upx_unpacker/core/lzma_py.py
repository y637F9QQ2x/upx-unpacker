"""Pure-Python LZMA1 decoder (fallback for properties liblzma refuses).

The standard-library :mod:`lzma` module rejects ``lc + lp > 4``, which the
LZMA format itself allows (``lc <= 8``, ``lp <= 4``) and which UPX's brute
modes can select.  This module implements the LZMA1 range decoder and the
LZ state machine as specified in the LZMA SDK documentation.  It decodes a
raw stream (no header) until *dst_size* bytes were produced or an end marker
is found, never writes more than *dst_size* bytes, polls a cancellation
callback and raises :class:`~.errors.DecompressionError` /
:class:`~.errors.TruncatedError` on corrupt or truncated input.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

from .errors import CancelledError, DecompressionError, LimitError, TruncatedError
from .reader import BytesLike, as_bytes

__all__ = ["lzma1_decompress"]

_MASK = 0xFFFFFFFF
_TOP = 1 << 24
_BITS_MODEL = 11
_PROB_INIT = 1 << (_BITS_MODEL - 1)
_MOVE_BITS = 5
_NUM_STATES = 12
_POS_BITS_MAX = 4
_LEN_LOW_BITS = 3
_LEN_MID_BITS = 3
_LEN_HIGH_BITS = 8
_MATCH_MIN = 2
_END_POS_MODEL = 14
_FULL_DISTANCES = 1 << (_END_POS_MODEL >> 1)
_ALIGN_BITS = 4
_DIST_STATES = 4
_CANCEL_MASK = 0x3FFF


class _Range:
    __slots__ = ("data", "pos", "end", "range", "code")

    def __init__(self, data: bytes, pos: int) -> None:
        self.data = data
        self.pos = pos
        self.end = len(data)
        if self.end - pos < 5:
            raise TruncatedError("LZMA stream is shorter than its range-coder header")
        if data[pos] != 0:
            raise DecompressionError("LZMA range coder does not start with a zero byte")
        self.code = int.from_bytes(data[pos + 1 : pos + 5], "big")
        self.range = _MASK
        self.pos = pos + 5
        if self.code == self.range:
            raise DecompressionError("corrupt LZMA range-coder header")

    def _next(self) -> int:
        if self.pos >= self.end:
            raise TruncatedError("LZMA stream ends unexpectedly")
        value = self.data[self.pos]
        self.pos += 1
        return value

    def bit(self, probs: List[int], index: int) -> int:
        prob = probs[index]
        bound = (self.range >> _BITS_MODEL) * prob
        if self.code < bound:
            self.range = bound
            probs[index] = prob + ((2048 - prob) >> _MOVE_BITS)
            result = 0
        else:
            self.range -= bound
            self.code -= bound
            probs[index] = prob - (prob >> _MOVE_BITS)
            result = 1
        if self.range < _TOP:
            self.range = (self.range << 8) & _MASK
            self.code = ((self.code << 8) | self._next()) & _MASK
        return result

    def direct(self, count: int) -> int:
        result = 0
        for _ in range(count):
            self.range >>= 1
            self.code = (self.code - self.range) & _MASK
            negative = self.code >> 31
            if negative:
                self.code = (self.code + self.range) & _MASK
            if self.code == self.range:
                raise DecompressionError("corrupt LZMA direct bits")
            if self.range < _TOP:
                self.range = (self.range << 8) & _MASK
                self.code = ((self.code << 8) | self._next()) & _MASK
            result = (result << 1) | (negative ^ 1)
        return result

    def tree(self, probs: List[int], base: int, bits: int) -> int:
        m = 1
        for _ in range(bits):
            m = (m << 1) | self.bit(probs, base + m)
        return m - (1 << bits)

    def reverse_tree(self, probs: List[int], base: int, bits: int) -> int:
        m = 1
        symbol = 0
        for i in range(bits):
            b = self.bit(probs, base + m)
            m = (m << 1) | b
            symbol |= b << i
        return symbol


class _LenDecoder:
    __slots__ = ("choice", "low", "mid", "high")

    def __init__(self) -> None:
        self.choice = [_PROB_INIT, _PROB_INIT]
        self.low = [[_PROB_INIT] * (1 << _LEN_LOW_BITS) for _ in range(1 << _POS_BITS_MAX)]
        self.mid = [[_PROB_INIT] * (1 << _LEN_MID_BITS) for _ in range(1 << _POS_BITS_MAX)]
        self.high = [_PROB_INIT] * (1 << _LEN_HIGH_BITS)

    def decode(self, rc: _Range, pos_state: int) -> int:
        if not rc.bit(self.choice, 0):
            return rc.tree(self.low[pos_state], 0, _LEN_LOW_BITS)
        if not rc.bit(self.choice, 1):
            return 8 + rc.tree(self.mid[pos_state], 0, _LEN_MID_BITS)
        return 16 + rc.tree(self.high, 0, _LEN_HIGH_BITS)


def lzma1_decompress(
    src: BytesLike,
    dst_size: int,
    lc: int,
    lp: int,
    pb: int,
    *,
    offset: int = 0,
    should_cancel: Optional[Callable[[], bool]] = None,
    partial: bool = False,
) -> bytes:
    """Decode a raw LZMA1 stream that starts at *offset* of *src*.

    With *partial* a corrupt or truncated stream returns the bytes decoded so far
    instead of raising (used when the real end of the stream is unknown).
    """
    if not (0 <= lc <= 8 and 0 <= lp <= 4 and 0 <= pb <= 4):
        raise DecompressionError("invalid LZMA properties")
    if dst_size < 0:
        raise LimitError("negative output size")
    data = as_bytes(src)
    rc = _Range(data, offset)
    # One 0x300-entry table per literal context, created on first use: the full
    # set (0x300 << (lc + lp) entries, 3 million for lc=8 lp=4) would otherwise
    # be initialised on every call, however few bytes the block holds.
    literal_tables: Dict[int, List[int]] = {}
    is_match = [_PROB_INIT] * (_NUM_STATES << _POS_BITS_MAX)
    is_rep = [_PROB_INIT] * _NUM_STATES
    is_rep_g0 = [_PROB_INIT] * _NUM_STATES
    is_rep_g1 = [_PROB_INIT] * _NUM_STATES
    is_rep_g2 = [_PROB_INIT] * _NUM_STATES
    is_rep0_long = [_PROB_INIT] * (_NUM_STATES << _POS_BITS_MAX)
    pos_slot = [[_PROB_INIT] * (1 << 6) for _ in range(_DIST_STATES)]
    pos_special = [_PROB_INIT] * (1 + _FULL_DISTANCES - _END_POS_MODEL)
    align = [_PROB_INIT] * (1 << _ALIGN_BITS)
    len_dec = _LenDecoder()
    rep_len_dec = _LenDecoder()
    out = bytearray()
    pb_mask = (1 << pb) - 1
    lp_mask = (1 << lp) - 1
    state = 0
    rep0 = rep1 = rep2 = rep3 = 0
    steps = 0
    try:
        while len(out) < dst_size:
            steps += 1
            if should_cancel is not None and (steps & _CANCEL_MASK) == 0 and should_cancel():
                raise CancelledError("decompression cancelled")
            pos_state = len(out) & pb_mask
            if not rc.bit(is_match, (state << _POS_BITS_MAX) + pos_state):
                prev = out[-1] if out else 0
                context = ((len(out) & lp_mask) << lc) + (prev >> (8 - lc))
                literal_probs = literal_tables.get(context)
                if literal_probs is None:
                    literal_probs = literal_tables[context] = [_PROB_INIT] * 0x300
                symbol = 1
                if state >= 7:
                    if rep0 >= len(out):
                        raise DecompressionError("LZMA match distance points before the output")
                    match_byte = out[-rep0 - 1]
                    while symbol < 0x100:
                        match_bit = (match_byte >> 7) & 1
                        match_byte <<= 1
                        bit = rc.bit(literal_probs, ((1 + match_bit) << 8) + symbol)
                        symbol = (symbol << 1) | bit
                        if match_bit != bit:
                            break
                while symbol < 0x100:
                    symbol = (symbol << 1) | rc.bit(literal_probs, symbol)
                out.append(symbol & 0xFF)
                state = 0 if state < 4 else state - 3 if state < 10 else state - 6
                continue
            if rc.bit(is_rep, state):
                if not out:
                    raise DecompressionError("LZMA repeated match before any output")
                if not rc.bit(is_rep_g0, state):
                    if not rc.bit(is_rep0_long, (state << _POS_BITS_MAX) + pos_state):
                        state = 9 if state < 7 else 11
                        out.append(out[-rep0 - 1])
                        continue
                else:
                    if not rc.bit(is_rep_g1, state):
                        dist = rep1
                    else:
                        if not rc.bit(is_rep_g2, state):
                            dist = rep2
                        else:
                            dist = rep3
                            rep3 = rep2
                        rep2 = rep1
                    rep1 = rep0
                    rep0 = dist
                length = rep_len_dec.decode(rc, pos_state)
                state = 8 if state < 7 else 11
            else:
                rep3, rep2, rep1 = rep2, rep1, rep0
                length = len_dec.decode(rc, pos_state)
                state = 7 if state < 7 else 10
                slot = rc.tree(pos_slot[min(length, _DIST_STATES - 1)], 0, 6)
                if slot < 4:
                    dist = slot
                else:
                    direct = (slot >> 1) - 1
                    dist = (2 | (slot & 1)) << direct
                    if slot < _END_POS_MODEL:
                        dist += rc.reverse_tree(pos_special, dist - slot, direct)
                    else:
                        dist += rc.direct(direct - _ALIGN_BITS) << _ALIGN_BITS
                        dist += rc.reverse_tree(align, 0, _ALIGN_BITS)
                    if dist == _MASK:
                        break  # end marker
                rep0 = dist
            length += _MATCH_MIN
            if rep0 >= len(out):
                raise DecompressionError("LZMA match distance points before the output")
            if len(out) + length > dst_size:
                raise DecompressionError("LZMA match overruns the declared output size")
            start = len(out) - rep0 - 1
            if rep0 + 1 >= length:
                out += out[start : start + length]
            else:
                pattern = bytes(out[start:])
                reps, rem = divmod(length, len(pattern))
                out += pattern * reps + pattern[:rem]
    except (DecompressionError, TruncatedError):
        if not partial:
            raise
    return bytes(out)

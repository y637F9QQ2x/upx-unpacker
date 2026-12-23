"""Detection of UPX-packed PE and ELF files.

Structures (all multi-byte fields little-endian unless the format is a
big-endian one, i.e. ``format >= 128``):

PackHeader (32 bytes, header version >= 10)::

    +0  "UPX!"          +4  version   +5  format   +6  method   +7  level
    +8  u_adler         +12 c_adler   +16 u_len    +20 c_len    +24 u_file_size
    +28 filter          +29 filter_cto            +30 n_mru    +31 checksum

Big-endian formats store ``u_len, c_len, u_adler, c_adler`` (in that order)
at +8..+23 instead.

``checksum`` is the sum of bytes 4..30 modulo 251, so it still validates a
header whose ``"UPX!"`` magic was overwritten.  PE files carry it at the end of
the header area, directly in front of the compressed data; ELF/Unix files
carry it at the end of the file, followed by a 32-bit offset of ``p_info``.

``l_info`` (12): ``l_checksum, l_magic "UPX!", l_lsize:16, l_version:8, l_format:8``
``p_info`` (12): ``p_progid, p_filesize, p_blocksize``
``b_info`` (12): ``sz_unc, sz_cpr, b_method:8, b_ftid:8, b_cto8:8, b_unused:8``

On ELF files ``l_info`` is followed by ``p_info`` and then a chain of
``b_info`` headers, each followed by ``sz_cpr`` bytes of data; a ``b_info``
with ``sz_unc == 0`` terminates the chain.

When the magic bytes have been wiped, detection falls back to checksum- and
consistency-validated structure scans; the confidence score and the evidence
list in :class:`UPXInfo` say which route succeeded.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .codecs import METHOD_NAMES, SUPPORTED_METHODS, decompress, is_supported_method, method_name
from .elf import ELF_MAGIC, ElfHeader, parse_elf_header
from .errors import CancelledError, ParseError, UnsupportedError
from .pe import PEImage, is_pe, parse_pe
from .reader import BytesLike, as_bytes, check_range, u16_at, u32_at

__all__ = [
    "BInfo",
    "EVIDENCE_EMBEDDED",
    "EVIDENCE_MAGIC_CAPPED",
    "EVIDENCE_PROBES_CAPPED",
    "FORMAT_ARM_PE",
    "FORMAT_NAMES",
    "LInfo",
    "PACKHEADER_SIZE",
    "PE_FORMATS",
    "PInfo",
    "PackHeader",
    "UNIX_FORMATS",
    "UPXInfo",
    "UPX_MAGIC",
    "detect_upx",
    "find_packheaders",
    "find_release",
    "find_trailer_packheader",
    "packheader_checksum",
    "parse_b_info",
    "parse_l_info",
    "parse_p_info",
    "parse_packheader",
    "release_name",
]

UPX_MAGIC = b"UPX!"
UPX_MAGIC_LE32 = 0x21585055
PACKHEADER_SIZE = 32
L_INFO_SIZE = 12
P_INFO_SIZE = 12
B_INFO_SIZE = 12

FORMAT_NAMES: Mapping[int, str] = MappingProxyType({
    1: "dos/com", 2: "dos/sys", 3: "dos/exe", 4: "djgpp2/coff", 5: "watcom/le",
    7: "dos/exeh", 8: "tmt/adam", 9: "win32/pe", 10: "linux/i386", 12: "linux/elf386",
    14: "linux/sh386", 15: "vmlinuz/i386", 16: "bvmlinuz/i386", 18: "ps1/exe",
    19: "vmlinux/i386", 20: "linux/elfi386", 21: "arm/pe", 22: "linux/amd64",
    23: "linux/arm", 24: "bsd/i386", 25: "bsd/elf386", 26: "bsd/sh386",
    27: "vmlinux/amd64", 28: "vmlinux/arm", 29: "macho/i386", 30: "linux/mipsel",
    31: "vmlinuz/arm", 32: "macho/arm", 33: "dylib/i386", 34: "macho/amd64",
    35: "dylib/amd64", 36: "win64/pe", 37: "macho/arm64", 38: "macho/ppc64le",
    39: "linux/ppc64le", 40: "vmlinux/ppc64le", 41: "dylib/ppc64le", 42: "linux/arm64",
    43: "win64/arm64", 44: "win64/arm64ec", 45: "linux/riscv64", 46: "cpm86/cmd",
    129: "atari/tos", 130: "solaris/sparc", 131: "macho/ppc32", 132: "linux/ppc32",
    133: "linux/armeb", 134: "macho/fat", 135: "vmlinux/armeb", 136: "vmlinux/ppc32",
    137: "linux/mips", 138: "dylib/ppc32", 139: "macho/ppc64", 140: "linux/ppc64",
    141: "vmlinux/ppc64", 142: "dylib/ppc64",
})

PE_FORMATS = frozenset({9, 21, 36, 43, 44})
#: Windows CE files (``arm/pe``): detected and reported, but not unpacked.
FORMAT_ARM_PE = 21
#: PE/COFF machines of 32-bit ARM code (ARM, Thumb, ARMv7 Thumb-2), which UPX packs as ``arm/pe``.
_ARM32_MACHINES = frozenset({0x01C0, 0x01C2, 0x01C4})
UNIX_FORMATS = frozenset({10, 12, 14, 20, 22, 23, 24, 25, 26, 30, 39, 42, 45, 132, 133, 137, 140})
_DOS_FORMATS = frozenset({1, 2, 3, 7})

_MAX_MAGIC_HITS = 1024
#: Evidence token: the UPX structures belong to a UPX-packed file embedded in this one.
EVIDENCE_EMBEDDED = "embedded-file"
#: Evidence token: the ``UPX!`` scan stopped at ``_MAX_MAGIC_HITS`` markers or PackHeader candidates.
EVIDENCE_MAGIC_CAPPED = "magic-scan-capped"
#: Evidence token: more ELF block chains than ``_MAX_PROBES`` were found; later ones were not probed.
EVIDENCE_PROBES_CAPPED = "probe-limit-reached"
#: Confidence reported for UPX structures that belong to an embedded file.
_EMBEDDED_CONFIDENCE = 20
#: Formats whose code is 64-bit (``win64/pe``, ``win64/arm64``, ``win64/arm64ec``).
_PE64_FORMATS = frozenset({36, 43, 44})
_MAX_PLAUSIBLE_LEN = 1 << 30
_ELF_SCAN_LIMIT = 256 * 1024
_PE_SCAN_LIMIT = 8192
_TRAILER_WINDOW = 8192 + 64
_PROBE_HEADER_LIMIT = 64 * 1024
#: Decompressing first-block probes per detection; later ELF candidates count as unprobed.
_MAX_PROBES = 64
#: Bytes examined per C-level call while trailing zero padding is skipped.
_STRIP_WINDOW = 1 << 20

_CancelCallback = Optional[Callable[[], bool]]


@dataclass(frozen=True)
class PackHeader:
    offset: int
    version: int
    format: int
    method: int
    level: int
    u_adler: int
    c_adler: int
    u_len: int
    c_len: int
    u_file_size: int
    filter_id: int
    filter_cto: int
    n_mru: int
    checksum: int
    checksum_ok: bool
    magic_ok: bool
    size: int = PACKHEADER_SIZE

    @property
    def big_endian(self) -> bool:
        return self.format >= 128

    @property
    def data_offset(self) -> int:
        return self.offset + self.size

    @property
    def method_name(self) -> str:
        return method_name(self.method)

    @property
    def format_name(self) -> str:
        return FORMAT_NAMES.get(self.format, f"format {self.format}")


@dataclass(frozen=True)
class LInfo:
    offset: int
    checksum: int
    magic_ok: bool
    lsize: int
    version: int
    format: int


@dataclass(frozen=True)
class PInfo:
    offset: int
    progid: int
    filesize: int
    blocksize: int


@dataclass(frozen=True)
class BInfo:
    offset: int
    sz_unc: int
    sz_cpr: int
    method: int
    ftid: int
    cto8: int
    unused: int

    @property
    def data_offset(self) -> int:
        return self.offset + B_INFO_SIZE

    @property
    def next_offset(self) -> int:
        return self.offset + B_INFO_SIZE + self.sz_cpr

    @property
    def is_eof(self) -> bool:
        return self.sz_unc == 0

    @property
    def is_stored(self) -> bool:
        return self.sz_unc != 0 and self.sz_cpr == self.sz_unc


@dataclass(frozen=True)
class UPXInfo:
    """Result of :func:`detect_upx`."""

    version: int
    method: int
    is_pe: bool
    is_elf: bool
    l_info_offset: Optional[int]
    format: int = 0
    packheader: Optional[PackHeader] = None
    l_info: Optional[LInfo] = None
    p_info: Optional[PInfo] = None
    first_block: Optional[BInfo] = None
    magic_intact: bool = True
    big_endian: bool = False
    confidence: int = 0
    evidence: Tuple[str, ...] = field(default_factory=tuple)
    #: UPX release that packed the file (e.g. ``"4.2.4"``), when its identification string survived.
    release: str = ""

    @property
    def method_name(self) -> str:
        return method_name(self.method) if self.method else "unknown"

    @property
    def format_name(self) -> str:
        if not self.format:
            return "unknown"
        return FORMAT_NAMES.get(self.format, f"format {self.format}")

    @property
    def container(self) -> str:
        return "pe" if self.is_pe else "elf" if self.is_elf else "unknown"

    @property
    def unpackable(self) -> bool:
        """True when enough structure was found to attempt decompression."""
        return self.unpack_support()[0]

    @property
    def embedded(self) -> bool:
        """True when the UPX structures belong to a UPX-packed file embedded in this one."""
        return EVIDENCE_EMBEDDED in self.evidence

    @property
    def embedded_offset(self) -> Optional[int]:
        """File offset of the embedded file's UPX structure (PackHeader or ``l_info``), if :attr:`embedded`."""
        if not self.embedded:
            return None
        if self.l_info_offset is not None:
            return self.l_info_offset
        return self.packheader.offset if self.packheader is not None else None

    def unpack_support(self) -> Tuple[bool, str]:
        """Return ``(can_unpack, reason)``; *reason* explains a ``False``."""
        if self.embedded:
            where = self.embedded_offset
            at = f" at 0x{where:x}" if where is not None else ""
            return False, f"the UPX data{at} belongs to a UPX-packed file embedded in this file, not to this file"
        if not (self.is_pe or self.is_elf):
            return False, f"format {self.format_name} is not supported (PE and ELF only)"
        if self.format == FORMAT_ARM_PE:
            return False, "Windows CE (arm/pe) files are not supported"
        if self.method and not is_supported_method(self.method):
            return False, f"compression method {self.method_name} is not supported"
        if self.is_pe and self.packheader is None and "section-layout" not in self.evidence:
            return False, "no PackHeader and no UPX section layout were found"
        if self.is_elf and (self.p_info is None or self.first_block is None):
            return False, "no compressed block chain was found"
        return True, "yes"

    def to_dict(self) -> Dict[str, Any]:
        ph = self.packheader
        return {
            "version": self.version,
            "method": self.method,
            "method_name": self.method_name,
            "format": self.format,
            "format_name": self.format_name,
            "container": self.container,
            "l_info_offset": self.l_info_offset,
            "packheader_offset": ph.offset if ph else None,
            "packheader_checksum_ok": ph.checksum_ok if ph else None,
            "filter": ph.filter_id if ph else None,
            "u_len": ph.u_len if ph else None,
            "c_len": ph.c_len if ph else None,
            "p_info_offset": self.p_info.offset if self.p_info else None,
            "original_size": self.p_info.filesize if self.p_info else (ph.u_file_size if ph else None),
            "magic_intact": self.magic_intact,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
            "release": self.release,
        }


# ---------------------------------------------------------------------------
# Structure parsers
# ---------------------------------------------------------------------------


def packheader_checksum(block: bytes) -> int:
    """Checksum of a 32-byte PackHeader: sum of bytes 4..30 modulo 251."""
    return sum(block[4 : PACKHEADER_SIZE - 1]) % 251


def parse_packheader(data: BytesLike, offset: int, *, require_magic: bool = True) -> PackHeader:
    buf = as_bytes(data)
    check_range(len(buf), offset, 8)
    magic_ok = buf[offset : offset + 4] == UPX_MAGIC
    if require_magic and not magic_ok:
        raise ParseError(f"no UPX! magic at 0x{offset:x}")
    version, fmt, method, level = buf[offset + 4], buf[offset + 5], buf[offset + 6], buf[offset + 7]
    if version < 10:
        raise UnsupportedError(f"pack header version {version} (< 10) is not supported")
    if fmt in _DOS_FORMATS:
        raise UnsupportedError(f"pack header format {fmt} uses a DOS header layout")
    check_range(len(buf), offset, PACKHEADER_SIZE)
    be = fmt >= 128
    block = buf[offset : offset + PACKHEADER_SIZE]
    if be:  # big-endian formats store the lengths first
        u_len, c_len, u_adler, c_adler = (u32_at(block, pos, True) for pos in (8, 12, 16, 20))
    else:
        u_adler, c_adler, u_len, c_len = (u32_at(block, pos, False) for pos in (8, 12, 16, 20))
    return PackHeader(
        offset=offset,
        version=version,
        format=fmt,
        method=method,
        level=level & 0x0F,
        u_adler=u_adler,
        c_adler=c_adler,
        u_len=u_len,
        c_len=c_len,
        u_file_size=u32_at(block, 24, be),
        filter_id=block[28],
        filter_cto=block[29],
        n_mru=block[30],
        checksum=block[31],
        checksum_ok=packheader_checksum(block) == block[31],
        magic_ok=magic_ok,
    )


def _plausible_packheader(ph: PackHeader, strict: bool) -> bool:
    if ph.format not in FORMAT_NAMES or ph.method not in METHOD_NAMES:
        return False
    if not (0 < ph.c_len <= _MAX_PLAUSIBLE_LEN and 0 < ph.u_len <= _MAX_PLAUSIBLE_LEN):
        return False
    if strict:
        return ph.checksum_ok and 10 <= ph.version <= 20 and 1 <= ph.level <= 10 and ph.c_len <= ph.u_len
    return True


def parse_l_info(data: BytesLike, offset: int, big_endian: bool = False) -> LInfo:
    buf = as_bytes(data)
    check_range(len(buf), offset, L_INFO_SIZE)
    return LInfo(
        offset=offset,
        checksum=u32_at(buf, offset, big_endian),
        magic_ok=buf[offset + 4 : offset + 8] == UPX_MAGIC,
        lsize=u16_at(buf, offset + 8, big_endian),
        version=buf[offset + 10],
        format=buf[offset + 11],
    )


def parse_p_info(data: BytesLike, offset: int, big_endian: bool = False) -> PInfo:
    buf = as_bytes(data)
    check_range(len(buf), offset, P_INFO_SIZE)
    return PInfo(
        offset=offset,
        progid=u32_at(buf, offset, big_endian),
        filesize=u32_at(buf, offset + 4, big_endian),
        blocksize=u32_at(buf, offset + 8, big_endian),
    )


def parse_b_info(data: BytesLike, offset: int, big_endian: bool = False) -> BInfo:
    buf = as_bytes(data)
    check_range(len(buf), offset, B_INFO_SIZE)
    return BInfo(
        offset=offset,
        sz_unc=u32_at(buf, offset, big_endian),
        sz_cpr=u32_at(buf, offset + 4, big_endian),
        method=buf[offset + 8],
        ftid=buf[offset + 9],
        cto8=buf[offset + 10],
        unused=buf[offset + 11],
    )


def _find_all(buf: bytes, needle: bytes, start: int = 0, end: Optional[int] = None) -> Tuple[List[int], bool]:
    """Offsets of *needle* (at most ``_MAX_MAGIC_HITS``) and whether more were left unexamined."""
    hits: List[int] = []
    stop = len(buf) if end is None else min(end, len(buf))
    pos = buf.find(needle, start, stop)
    while pos >= 0:
        if len(hits) >= _MAX_MAGIC_HITS:
            return hits, True
        hits.append(pos)
        pos = buf.find(needle, pos + 1, stop)
    return hits, False


def find_packheaders(
    data: BytesLike, start: int = 0, end: Optional[int] = None, *, require_magic: bool = True
) -> List[PackHeader]:
    """Return plausible PackHeaders in ``[start, end)``.

    With ``require_magic=False`` every position is tried and only headers
    passing the strict checks (valid checksum, sane version/level/sizes) are
    returned.  At most ``_MAX_MAGIC_HITS`` markers and headers are examined.
    """
    return _scan_packheaders(data, start, end, require_magic=require_magic)[0]


def _scan_packheaders(
    data: BytesLike, start: int = 0, end: Optional[int] = None, *, require_magic: bool = True
) -> Tuple[List[PackHeader], bool]:
    """:func:`find_packheaders` plus a flag that is True when a cap stopped the scan early."""
    buf = as_bytes(data)
    stop = len(buf) if end is None else min(end, len(buf))
    found: List[PackHeader] = []
    capped = False
    if require_magic:
        positions, capped = _find_all(buf, UPX_MAGIC, max(0, start), stop)
    else:
        positions = range(max(0, start), stop)
    for pos in positions:
        if not require_magic:
            if pos + PACKHEADER_SIZE > len(buf) or not 10 <= buf[pos + 4] <= 20:
                continue
            if buf[pos + 5] not in FORMAT_NAMES or buf[pos + 6] not in METHOD_NAMES:
                continue
        try:
            ph = parse_packheader(buf, pos, require_magic=require_magic)
        except ParseError:
            continue
        if _plausible_packheader(ph, strict=not require_magic):
            # Capped only when a header beyond the limit exists, not when exactly the limit was found.
            if len(found) >= _MAX_MAGIC_HITS:
                capped = True
                break
            found.append(ph)
    return found, capped


def find_trailer_packheader(data: BytesLike, big_endian: bool = False) -> Optional[Tuple[PackHeader, int]]:
    """Locate the PackHeader at the end of a Unix/ELF file.

    Returns ``(header, p_info_offset)``; the 32-bit value after the header is
    the file offset of ``p_info``.  Trailing zero padding is ignored.
    """
    buf = as_bytes(data)
    # Index of the last non-zero byte (-1 if none), found window by window at C speed.
    end = len(buf)
    while end > 0:
        lo = max(0, end - _STRIP_WINDOW)
        kept = len(buf[lo:end].rstrip(b"\x00"))
        if kept:
            end = lo + kept
            break
        end = lo
    last = end - 1
    if last < PACKHEADER_SIZE + 3:
        return None
    lo = max(0, last - _TRAILER_WINDOW)
    candidates = list(reversed(find_packheaders(buf, lo, last + 1)))
    for pos in range(last - 32, last - 36, -1):
        if pos >= 0 and all(ph.offset != pos for ph in candidates):
            candidates.extend(find_packheaders(buf, pos, pos + 1, require_magic=False))
    for ph in candidates:
        tail = ph.offset + PACKHEADER_SIZE
        if tail + 4 > len(buf):
            continue
        p_off = u32_at(buf, tail, ph.big_endian or big_endian)
        if 0 < p_off < ph.offset and p_off + P_INFO_SIZE + B_INFO_SIZE <= len(buf):
            return ph, p_off
    return None


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def _pe_format(pe: Optional[PEImage]) -> int:
    """The UPX format of a PE file whose PackHeader is gone, from its header."""
    if pe is not None and pe.machine in _ARM32_MACHINES:
        return FORMAT_ARM_PE
    return 36 if pe is not None and pe.is64 else 9


def _pe_detect(buf: bytes, missed: Optional[List[str]] = None) -> Optional[UPXInfo]:
    """Detect a packed PE; when nothing is found, scan caps are appended to *missed*."""
    try:
        pe: Optional[PEImage] = parse_pe(buf)
    except ParseError:
        pe = None
    evidence: List[str] = []
    upx_names = []
    layout = False
    anchor = 0
    if pe is not None:
        upx_names = [s.name for s in pe.sections if s.name.upper().lstrip(".").startswith("UPX")]
        if upx_names:
            evidence.append("section-names:" + ",".join(upx_names))
        secs = pe.sections
        if len(secs) >= 2 and secs[0].raw_size == 0 and secs[0].virtual_size > 0 and secs[1].raw_size > 0:
            entry = pe.optional.address_of_entry_point
            if secs[1].contains_rva(entry):
                layout = True
                evidence.append("section-layout")
        raw_ptrs = [s.raw_pointer for s in secs if s.raw_size]
        anchor = secs[1].raw_pointer if len(secs) >= 2 and secs[1].raw_size else (min(raw_ptrs) if raw_ptrs else 0)

    def embedded(header: PackHeader) -> bool:
        # A PackHeader of another file: this image has no UPX names or layout, and
        # the header lies in the overlay or was written for the other bitness.
        if pe is None or upx_names or layout:
            return False
        return header.offset >= pe.overlay_offset or (header.format in _PE64_FORMATS) != pe.is64

    scanned, capped = _scan_packheaders(buf, 0, None)
    headers = [ph for ph in scanned if ph.format in PE_FORMATS]
    if headers:
        # Prefer this file's own headers, then valid checksums, then the header
        # closest to (and before) the anchor.
        headers.sort(key=lambda ph: (embedded(ph), not ph.checksum_ok, abs(anchor - ph.data_offset)))
        ph = headers[0]
        evidence.append("packheader-magic")
        evidence.append("packheader-checksum-ok" if ph.checksum_ok else "packheader-checksum-mismatch")
        confidence = 100 if ph.checksum_ok else 80
        if embedded(ph):
            evidence.append(EVIDENCE_EMBEDDED)
            confidence = _EMBEDDED_CONFIDENCE
    else:
        ph = None
        lo = max(0, anchor - 512) if anchor else 0
        hi = anchor if anchor else min(len(buf), _PE_SCAN_LIMIT)
        wiped = [h for h in find_packheaders(buf, lo, hi, require_magic=False) if h.format in PE_FORMATS]
        if not wiped and anchor:
            wiped = [
                h
                for h in find_packheaders(buf, 0, min(len(buf), _PE_SCAN_LIMIT), require_magic=False)
                if h.format in PE_FORMATS
            ]
        if wiped:
            wiped.sort(key=lambda h: abs(anchor - h.data_offset))
            ph = wiped[0]
            evidence.append("packheader-checksum-ok")
            evidence.append("packheader-magic-wiped")
            confidence = 70
        elif layout and upx_names:
            confidence = 40
        elif layout or len(upx_names) >= 2:
            confidence = 25
        else:
            if capped and missed is not None:
                missed.append(EVIDENCE_MAGIC_CAPPED)
            return None
    if ph is not None and (upx_names or layout):
        confidence = min(100, confidence + 5)
    if capped:
        evidence.append(EVIDENCE_MAGIC_CAPPED)
    return UPXInfo(
        version=ph.version if ph else 0,
        method=ph.method if ph else 0,
        is_pe=True,
        is_elf=False,
        l_info_offset=None,
        format=ph.format if ph else _pe_format(pe),
        packheader=ph,
        magic_intact=ph.magic_ok if ph else False,
        big_endian=False,
        confidence=confidence,
        evidence=tuple(evidence),
    )


def plausible_p_info(p: PInfo) -> bool:
    """False for the zeroed or inflated ``p_info`` values used to break other unpackers."""
    return 0 < p.blocksize <= _MAX_PLAUSIBLE_LEN and 0 < p.filesize <= _MAX_PLAUSIBLE_LEN


def _plausible_first_block(b: BInfo, file_size: int, limit: int) -> bool:
    if not (0 < b.sz_unc <= limit and 0 < b.sz_cpr <= b.sz_unc):
        return False
    return b.data_offset + b.sz_cpr <= file_size


#: Results of :func:`_probe_first_block`.
_PROBE_FAILED = 0
_PROBE_ELF = 1
#: The block is an ELF header of another class or byte order and its machine field (raw bytes)
#: differs from this file's: the chain belongs to an embedded file.
_PROBE_FOREIGN_ELF = 2
#: The block is an ELF header of another class or byte order but of this file's machine: the
#: chain is this file's own and this file's class or byte order byte was altered.
_PROBE_CLASS_MISMATCH = 3
#: Offset of ``e_machine`` in an ELF header (the same for both classes).
_E_MACHINE = 18


def _probe_first_block(
    buf: bytes, b: BInfo, method: int, header: Optional[ElfHeader], should_cancel: _CancelCallback = None
) -> int:
    """Decompress a small first block and check that it is an ELF header of this file's class."""
    if b.sz_unc > _PROBE_HEADER_LIMIT:
        return _PROBE_FAILED
    raw = buf[b.data_offset : b.data_offset + b.sz_cpr]
    try:
        out = raw if b.is_stored else decompress(
            method, raw, b.sz_unc, max_output=_PROBE_HEADER_LIMIT, should_cancel=should_cancel
        )
    except ParseError:
        return _PROBE_FAILED
    if out[:4] != ELF_MAGIC or len(out) < 16:
        return _PROBE_FAILED
    if header is not None and (out[4] != (2 if header.is64 else 1) or out[5] != (2 if header.big_endian else 1)):
        if out[4] not in (1, 2) or out[5] not in (1, 2):
            return _PROBE_FAILED
        # UPX keeps the original machine in the packed file, and e_machine sits at the same
        # offset in both classes: compared as raw bytes it also tells a swapped byte order apart.
        same_machine = out[_E_MACHINE : _E_MACHINE + 2] == buf[_E_MACHINE : _E_MACHINE + 2]
        return _PROBE_CLASS_MISMATCH if same_machine else _PROBE_FOREIGN_ELF
    return _PROBE_ELF


def _cancel(should_cancel: _CancelCallback) -> None:
    if should_cancel is not None and should_cancel():
        raise CancelledError("detection cancelled")


def _elf_detect(
    buf: bytes, should_cancel: _CancelCallback = None, missed: Optional[List[str]] = None
) -> Optional[UPXInfo]:
    """Detect a packed ELF; when nothing is found, scan caps are appended to *missed*."""
    try:
        header: Optional[ElfHeader] = parse_elf_header(buf)
    except ParseError:
        header = None
    be = header.big_endian if header is not None else False
    evidence: List[str] = []
    trailer = find_trailer_packheader(buf, be)
    ph = trailer[0] if trailer else None
    chains: List[Tuple[int, LInfo, PInfo, BInfo, List[str]]] = []
    probes = 0
    unprobed = 0

    def parse_chain(l_off: int, order: bool) -> Optional[Tuple[LInfo, PInfo, BInfo, bool]]:
        try:
            linfo = parse_l_info(buf, l_off, order)
            pinfo = parse_p_info(buf, l_off + L_INFO_SIZE, order)
            binfo = parse_b_info(buf, l_off + L_INFO_SIZE + P_INFO_SIZE, order)
        except ParseError:
            return None
        p_ok = plausible_p_info(pinfo) and binfo.sz_unc <= pinfo.filesize
        limit = max(_PROBE_HEADER_LIMIT, pinfo.blocksize if p_ok else 0)
        if not _plausible_first_block(binfo, len(buf), limit):
            return None
        return linfo, pinfo, binfo, p_ok

    def consider(l_off: int, origin: str) -> None:
        nonlocal probes, unprobed
        _cancel(should_cancel)
        other_order = False
        chain = parse_chain(l_off, be)
        if chain is None and header is not None:
            # A chain that parses only in the other byte order can belong to an embedded file
            # of that byte order; it is kept only if its first block proves that below.
            chain = parse_chain(l_off, not be)
            if chain is None or not (chain[0].magic_ok and chain[3]):
                return
            other_order = True
        if chain is None:
            return
        linfo, pinfo, binfo, p_ok = chain
        method = binfo.method if binfo.method in SUPPORTED_METHODS else (ph.method if ph else 0)
        notes = [origin]
        score = 40
        if not p_ok:
            score -= 10
            notes.append("p_info-implausible")
        if linfo.magic_ok:
            score += 20
            notes.append("l_info-magic")
        if 0 < linfo.lsize <= l_off and zlib.adler32(buf[l_off - linfo.lsize : l_off]) == linfo.checksum:
            score += 5
            notes.append("l_info-checksum-ok")
        # Real files have one or two candidates (the trailer-offset chain comes
        # first); after _MAX_PROBES decompressions the rest count as unprobed.
        probe = _PROBE_FAILED
        if probes < _MAX_PROBES:
            probes += 1
            probe = _probe_first_block(buf, binfo, method, header, should_cancel)
        else:
            unprobed += 1
        if other_order and probe != _PROBE_FOREIGN_ELF:
            return
        if probe == _PROBE_ELF:
            score += 35
            notes.append("first-block-is-elf-header")
        elif not linfo.magic_ok or not p_ok:
            return
        elif probe == _PROBE_FOREIGN_ELF:
            notes.extend(("first-block-is-foreign-elf-header", EVIDENCE_EMBEDDED))
            score = min(score, _EMBEDDED_CONFIDENCE)
        elif probe == _PROBE_CLASS_MISMATCH:
            notes.append("first-block-class-mismatch")
        chains.append((score, linfo, pinfo, binfo, notes))

    if trailer:
        evidence.append("trailer-packheader" + ("" if trailer[0].magic_ok else "-magic-wiped"))
        consider(trailer[1] - L_INFO_SIZE, "trailer-offset")
    magic_hits, magic_capped = _find_all(buf, UPX_MAGIC)
    for pos in magic_hits:
        if pos >= 4 and (ph is None or pos != ph.offset):
            consider(pos - 4, "l_info-magic-scan")
    if not chains:
        limit = min(len(buf) - L_INFO_SIZE - P_INFO_SIZE - B_INFO_SIZE, _ELF_SCAN_LIMIT)
        for l_off in range(0, max(0, limit), 4):
            if not l_off & 0x3FFF:  # every 4096 offsets
                _cancel(should_cancel)
            # Cheap pre-filter on the b_info method byte before full parsing.
            if buf[l_off + 32] in SUPPORTED_METHODS or (ph is not None and buf[l_off + 32] == 0):
                consider(l_off, "structure-scan")
                if chains:
                    break
    caps = ([EVIDENCE_MAGIC_CAPPED] if magic_capped else []) + ([EVIDENCE_PROBES_CAPPED] if unprobed else [])
    if not chains:
        if ph is None:
            if missed is not None:
                missed.extend(caps)
            return None
        return UPXInfo(
            version=ph.version,
            method=ph.method,
            is_pe=False,
            is_elf=True,
            l_info_offset=None,
            format=ph.format,
            packheader=ph,
            magic_intact=ph.magic_ok,
            big_endian=be,
            confidence=50 if ph.checksum_ok else 30,
            evidence=tuple(evidence + ["no-block-chain"] + caps),
        )
    chains.sort(key=lambda item: (-item[0], item[1].offset))
    score, linfo, pinfo, binfo, notes = chains[0]
    evidence.extend(notes)
    evidence.extend(caps)
    if ph is not None:
        score += 10 if ph.checksum_ok else 0
    if EVIDENCE_EMBEDDED in notes:
        score = min(score, _EMBEDDED_CONFIDENCE)
    method = binfo.method if binfo.method else (ph.method if ph else 0)
    version = ph.version if ph else linfo.version
    fmt = ph.format if ph else linfo.format
    magic_intact = linfo.magic_ok and (ph.magic_ok if ph else True)
    return UPXInfo(
        version=version,
        method=method,
        is_pe=False,
        is_elf=True,
        l_info_offset=linfo.offset,
        format=fmt,
        packheader=ph,
        l_info=linfo,
        p_info=pinfo,
        first_block=binfo,
        magic_intact=magic_intact,
        big_endian=be,
        confidence=min(100, score),
        evidence=tuple(evidence),
    )


_RE_ID = re.compile(rb"\$Id: UPX (\d{1,2}\.\d{2})")
#: Longest possible _RE_ID match (``$Id: UPX 99.99``) and the search window size.
_ID_MAX_LEN = 14
_ID_WINDOW = 1 << 20
_RE_PE_VERSION = re.compile(rb"(\d{1,2}\.\d{2})\x00$")


def release_name(ident: str) -> str:
    """Turn UPX's version identifier (``"4.24"``) into a release name (``"4.2.4"``)."""
    major, _, minor = ident.partition(".")
    if major.isdigit() and int(major) >= 4 and len(minor) == 2 and minor.isdigit():
        return f"{major}.{minor[0]}.{minor[1]}"
    return ident


def find_release(
    data: BytesLike, packheader: Optional[PackHeader] = None, *, should_cancel: _CancelCallback = None
) -> str:
    """Return the UPX release that packed *data* (``""`` if no identification survived).

    PE files carry the version right in front of the PackHeader (``4.24`` and a NUL);
    Unix files keep the ``$Id: UPX x.yz`` string of the loader.  That string is
    searched for in windows (one regex call over a large buffer would hold the
    GIL), polling *should_cancel* between them.
    """
    buf = as_bytes(data)
    if packheader is not None and packheader.offset >= 4:
        match = _RE_PE_VERSION.search(buf[max(0, packheader.offset - 8) : packheader.offset])
        if match:
            return release_name(match.group(1).decode("ascii"))
    size = len(buf)
    for lo in range(0, max(size, 1), _ID_WINDOW):
        _cancel(should_cancel)
        # Windows overlap by the longest match less one byte, so a match that
        # crosses a boundary is found whole in the next window.
        match = _RE_ID.search(buf, max(0, lo - (_ID_MAX_LEN - 1)), min(size, lo + _ID_WINDOW))
        if match:
            return release_name(match.group(1).decode("ascii"))
    return ""


def _with_release(info: Optional[UPXInfo], buf: bytes, should_cancel: _CancelCallback = None) -> Optional[UPXInfo]:
    if info is None:
        return None
    release = find_release(buf, info.packheader, should_cancel=should_cancel)
    return replace(info, release=release) if release else info


def detect_upx(
    data: BytesLike, *, should_cancel: _CancelCallback = None, on_cap: Optional[Callable[[str], None]] = None
) -> Optional[UPXInfo]:
    """Detect UPX packing in a PE or ELF image.

    Returns ``None`` when nothing UPX-like is found.  Never raises for
    malformed input.  *should_cancel* is polled while ELF block chains are
    searched and probed and while the release string is searched for;
    returning True raises :class:`~.errors.CancelledError`.

    A result lists the scan caps that were hit in its evidence.  When nothing
    is found, *on_cap* (if given) is called once per cap token instead
    (:data:`EVIDENCE_MAGIC_CAPPED`, :data:`EVIDENCE_PROBES_CAPPED`), so a
    "not packed" answer can say that the scan stopped early.
    """
    buf = as_bytes(data)
    missed: List[str] = []
    info = _detect(buf, should_cancel, missed)
    if info is None and on_cap is not None:
        for token in missed:
            on_cap(token)
    return info


def _detect(buf: bytes, should_cancel: _CancelCallback, missed: List[str]) -> Optional[UPXInfo]:
    try:
        if is_pe(buf):
            return _with_release(_pe_detect(buf, missed), buf, should_cancel)
        if buf[:4] == ELF_MAGIC:
            return _with_release(_elf_detect(buf, should_cancel, missed), buf, should_cancel)
    except ParseError:  # pragma: no cover - defensive, parsers are guarded above
        return None
    headers, capped = _scan_packheaders(buf)
    headers.sort(key=lambda ph: (not ph.checksum_ok, ph.offset))
    if not headers:
        if capped:
            missed.append(EVIDENCE_MAGIC_CAPPED)
        return None
    ph = headers[0]
    evidence = ("packheader-magic", EVIDENCE_MAGIC_CAPPED) if capped else ("packheader-magic",)
    return _with_release(
        UPXInfo(
            version=ph.version,
            method=ph.method,
            is_pe=False,
            is_elf=False,
            l_info_offset=None,
            format=ph.format,
            packheader=ph,
            magic_intact=True,
            big_endian=ph.big_endian,
            confidence=60 if ph.checksum_ok else 40,
            evidence=evidence,
        ),
        buf,
    )

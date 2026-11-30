"""UPX compressed import table.

UPX replaces the import directory of a PE file with a compact table that its
loader walks at run time.  Two layouts are supported:

``"upx"`` (default; the layout found in packed PE images)::

    repeat:
        dll_ref : u32le     0 terminates the table
        iat     : u32le     IAT location (relative to the image start)
        entries...
        0x00                end of this DLL
    entry := 0x01 name 0x00         import by name
           | 0xFF ordinal:u16le     import by ordinal

    The DLL name for ``dll_ref`` is supplied by a resolver callback (UPX keeps
    the names in the import section of the packed file); without a resolver
    ``dll_ref`` is an offset of a NUL-terminated name inside *data*.

``"inline"``::

    repeat:
        dll name 0x00       an empty name terminates the table
        entries...          same entry encoding as above
        0x00

Ordinal imports are represented as ``"#<number>"`` in :attr:`ImportEntry.names`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from .errors import LimitError, ParseError
from .reader import BytesLike, ByteReader, as_bytes, cstring_at

__all__ = [
    "ImportEntry",
    "build_upx_imports",
    "is_ordinal_name",
    "ordinal_name",
    "ordinal_of",
    "parse_upx_imports",
]

ENTRY_END = 0x00
ENTRY_NAME = 0x01
ENTRY_ORDINAL = 0xFF

MAX_DLLS = 4096
MAX_IMPORTS = 1 << 16
MAX_NAME = 512

NameResolver = Callable[[int], str]


@dataclass
class ImportEntry:
    dll: str
    names: List[str] = field(default_factory=list)
    iat_rva: int = 0

    @property
    def ordinals(self) -> List[int]:
        return [value for value in (ordinal_of(name) for name in self.names) if value is not None]


def ordinal_name(ordinal: int) -> str:
    return f"#{ordinal}"


def is_ordinal_name(name: str) -> bool:
    return ordinal_of(name) is not None


def ordinal_of(name: str) -> Optional[int]:
    if len(name) > 1 and name[0] == "#" and name[1:].isdigit():
        value = int(name[1:])
        if 0 <= value <= 0xFFFF:
            return value
    return None


def _decode_name(raw: bytes, what: str) -> str:
    if not raw:
        raise ParseError(f"empty {what}")
    if any(byte < 0x20 for byte in raw):
        raise ParseError(f"{what} contains control characters")
    return raw.decode("latin-1")


def parse_upx_imports(
    data: BytesLike,
    offset: int = 0,
    *,
    dll_name_resolver: Optional[NameResolver] = None,
    inline_dll_names: bool = False,
    max_dlls: int = MAX_DLLS,
    max_imports: int = MAX_IMPORTS,
    max_name: int = MAX_NAME,
) -> List[ImportEntry]:
    """Parse a UPX compressed import table starting at *offset*."""
    buf = as_bytes(data)
    reader = ByteReader(buf)
    reader.seek(offset)
    result: List[ImportEntry] = []
    total = 0
    while True:
        if inline_dll_names:
            raw_dll = reader.cstring(max_name)
            if not raw_dll:
                break
            dll = _decode_name(raw_dll, "DLL name")
            iat = 0
        else:
            ref = reader.u32le()
            if ref == 0:
                break
            iat = reader.u32le()
            if dll_name_resolver is not None:
                try:
                    dll = dll_name_resolver(ref)
                except ParseError:
                    raise
                except Exception as exc:  # resolver bugs must not leak as other exception types
                    raise ParseError(f"cannot resolve DLL name reference 0x{ref:x}: {exc}") from None
                if not isinstance(dll, str):
                    raise ParseError("DLL name resolver did not return a string")
                dll = _decode_name(dll.encode("latin-1", "replace"), "DLL name")
            else:
                dll = _decode_name(cstring_at(buf, ref, max_name), "DLL name")
        if len(result) >= max_dlls:
            raise LimitError(f"more than {max_dlls} DLLs in the import table")
        entry = ImportEntry(dll=dll, iat_rva=iat)
        while True:
            kind = reader.u8()
            if kind == ENTRY_END:
                break
            if kind == ENTRY_NAME:
                entry.names.append(_decode_name(reader.cstring(max_name), "import name"))
            elif kind == ENTRY_ORDINAL:
                entry.names.append(ordinal_name(reader.u16le()))
            else:
                raise ParseError(f"unknown import entry type 0x{kind:02x} at 0x{reader.pos - 1:x}")
            total += 1
            if total > max_imports:
                raise LimitError(f"more than {max_imports} imports in the import table")
        result.append(entry)
    return result


def build_upx_imports(
    entries: Sequence[ImportEntry],
    *,
    inline_dll_names: bool = False,
    dll_refs: Optional[Dict[str, int]] = None,
) -> bytes:
    """Serialise *entries* (the inverse of :func:`parse_upx_imports`).

    For the ``"upx"`` layout *dll_refs* maps each DLL name to the reference
    value written into the table.
    """
    out = bytearray()
    for entry in entries:
        if inline_dll_names:
            name = entry.dll.encode("latin-1")
            if not name or b"\x00" in name:
                raise ValueError("DLL names must be non-empty and NUL free")
            out += name + b"\x00"
        else:
            if dll_refs is None or entry.dll not in dll_refs:
                raise ValueError(f"no reference value for DLL {entry.dll!r}")
            ref = dll_refs[entry.dll]
            if not 0 < ref <= 0xFFFFFFFF:
                raise ValueError("DLL references must be non-zero 32-bit values")
            out += ref.to_bytes(4, "little") + (entry.iat_rva & 0xFFFFFFFF).to_bytes(4, "little")
        for name in entry.names:
            ordinal = ordinal_of(name)
            if ordinal is not None:
                out.append(ENTRY_ORDINAL)
                out += ordinal.to_bytes(2, "little")
            else:
                raw = name.encode("latin-1")
                if not raw or b"\x00" in raw:
                    raise ValueError("import names must be non-empty and NUL free")
                out.append(ENTRY_NAME)
                out += raw + b"\x00"
        out.append(ENTRY_END)
    out += b"\x00" if inline_dll_names else b"\x00\x00\x00\x00"
    return bytes(out)

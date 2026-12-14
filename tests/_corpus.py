"""Access to the opt-in real-UPX corpus described by ``tests/corpus/manifest.json``.

The packed samples are not part of the current tree (release 1.0.0 included
them; they were removed in 1.0.1): they contain UPX's own loader code
(GPL-2.0-or-later with the UPX exception) and C runtime startup code.  Set ``UPX_UNPACKER_CORPUS`` to a directory that holds them (one
xz-compressed ``<name>.xz`` file per manifest entry) to run the checks in
``test_corpus.py``; see ``corpus/PROVENANCE.md``.

The normalisation is written against the PE format directly, without the code
under test, so a sample's expected hash does not depend on the unpacker.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import os
import struct
from typing import Dict, Iterable, List

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(HERE, "corpus")
ENV_VAR = "UPX_UNPACKER_CORPUS"
SAMPLES_DIR = os.environ.get(ENV_VAR, "")
with open(os.path.join(CORPUS_DIR, "manifest.json"), encoding="utf-8") as _handle:
    MANIFEST = json.load(_handle)
SAMPLES: List[dict] = MANIFEST["samples"]
BY_NAME: Dict[str, dict] = {entry["name"]: entry for entry in SAMPLES}

#: Fields a manifest entry may list under "normalize" (zeroed in both the
#: reference and the output before hashing), with why a release differs there.
NORMALIZE_FIELDS = {
    "checksum": "PE checksum: recomputed by this plugin, left at 0 by upx -d",
    "debug-directory": "debug data-directory entry: cleared by upx -d of UPX 3.96 and 4.2.4",
    "size-of-headers": "SizeOfHeaders: set to 0x1000 by upx -d of UPX 3.96",
    "reloc-directory": "base-relocation directory entry: left empty by upx -d of UPX 3.96 (EXE files)",
    "reloc-data": "contents of the .reloc section: left zeroed by upx -d of UPX 3.96 (EXE files)",
}


def available() -> bool:
    """True when ``UPX_UNPACKER_CORPUS`` names a directory."""
    return bool(SAMPLES_DIR) and os.path.isdir(SAMPLES_DIR)


def sample_path(entry: dict) -> str:
    return os.path.join(SAMPLES_DIR, entry["file"])


def load(entry: dict) -> bytes:
    with open(sample_path(entry), "rb") as handle:
        data = lzma.decompress(handle.read())
    assert hashlib.sha256(data).hexdigest() == entry["packed_sha256"], f"{entry['file']} is not the recorded sample"
    return data


def normalize(data: bytes, fields: Iterable[str]) -> bytes:
    """Zero the listed PE fields (see :data:`NORMALIZE_FIELDS`)."""
    fields = set(fields)
    unknown = fields - set(NORMALIZE_FIELDS)
    if unknown:
        raise ValueError(f"unknown normalisation fields {sorted(unknown)}")
    out = bytearray(data)
    lfanew = struct.unpack_from("<I", out, 0x3C)[0]
    opt = lfanew + 24
    is64 = struct.unpack_from("<H", out, opt)[0] == 0x20B
    dirs = opt + (112 if is64 else 96)
    if "checksum" in fields:
        out[opt + 64 : opt + 68] = bytes(4)
    if "size-of-headers" in fields:
        out[opt + 60 : opt + 64] = bytes(4)
    if "reloc-directory" in fields:
        out[dirs + 40 : dirs + 48] = bytes(8)
    if "debug-directory" in fields:
        out[dirs + 48 : dirs + 56] = bytes(8)
    if "reloc-data" in fields:
        nsections = struct.unpack_from("<H", out, lfanew + 6)[0]
        table = opt + struct.unpack_from("<H", out, lfanew + 20)[0]
        for index in range(nsections):
            header = table + 40 * index
            if bytes(out[header : header + 8]).rstrip(b"\0") == b".reloc":
                size, pointer = struct.unpack_from("<II", out, header + 16)
                out[pointer : pointer + size] = bytes(len(out[pointer : pointer + size]))
    return bytes(out)


def normalized_hash(data: bytes, fields: Iterable[str]) -> str:
    return hashlib.sha256(normalize(data, fields)).hexdigest()

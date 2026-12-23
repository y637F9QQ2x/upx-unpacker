"""Human-readable reports for detection and unpacking results."""

from __future__ import annotations

from types import MappingProxyType
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

from .detect import UPXInfo
from .filters import filter_name
from .results import UnpackResult

__all__ = [
    "CONFIDENCE_LEGEND",
    "GUESSED_FILTER",
    "describe_evidence",
    "detection_markdown",
    "detection_summary",
    "unpack_markdown",
    "unpack_status",
    "unpack_summary",
]

CONFIDENCE_LEGEND = (
    "Confidence: 100% = intact PackHeader with a valid checksum, or an ELF block chain whose first "
    "block decompresses to an ELF header; 70-95% = UPX structures found, but magic values are wiped "
    "or damaged, or the first ELF block could not be confirmed as an ELF header; 50% or less = only "
    "part of the UPX structures, or only the section layout or names, look like UPX, or the UPX data "
    "belongs to a UPX-packed file embedded in this one."
)

_EVIDENCE: Mapping[str, str] = MappingProxyType({
    "packheader-magic": "PackHeader found (UPX! magic present)",
    "packheader-checksum-ok": "PackHeader checksum is valid",
    "packheader-checksum-mismatch": "PackHeader checksum does NOT match",
    "packheader-magic-wiped": "PackHeader magic was wiped (found through its checksum)",
    "section-layout": "section layout matches UPX (empty first section, entry point in the second)",
    "trailer-packheader": "PackHeader found at the end of the file",
    "trailer-packheader-magic-wiped": "PackHeader at the end of the file has a wiped magic",
    "trailer-offset": "block chain located through the PackHeader's offset",
    "l_info-magic-scan": "block chain located through its UPX! magic",
    "structure-scan": "block chain located by a structure scan (magic wiped)",
    "p_info-implausible": "original size / block size in p_info look tampered",
    "l_info-magic": "loader info carries the UPX! magic",
    "l_info-checksum-ok": "loader checksum is valid",
    "first-block-is-elf-header": "first compressed block decompresses to an ELF header",
    "first-block-is-foreign-elf-header": (
        "first compressed block decompresses to an ELF header of another class or byte order than this file"
    ),
    "first-block-class-mismatch": (
        "first compressed block decompresses to an ELF header of this file's machine but of another class or "
        "byte order: this file's ELF class or byte order field was probably altered"
    ),
    "no-block-chain": "no compressed block chain was found",
    "embedded-file": (
        "the UPX data belongs to a UPX-packed file embedded in this one (for example appended as an overlay), "
        "not to this file"
    ),
    "magic-scan-capped": (
        "at least 1024 UPX! markers or PackHeader candidates; the scan stopped after the first 1024, "
        "so a later UPX structure may have been missed"
    ),
    "probe-limit-reached": (
        "more than 64 candidate block chains; the later ones were not confirmed by decompressing their first "
        "block, and those without the UPX! magic or a plausible p_info were skipped"
    ),
})

#: Characters that Markdown would interpret, backslash-escaped in names taken from the file.
_MD_SPECIAL = "\\`*_[]<>|#"


def _md(text: str, limit: int = 200) -> str:
    """Render a name taken from the unpacked file as inert Markdown text.

    Control characters become ``\\xNN``, Markdown punctuation is escaped and
    the text is cut to *limit* characters (marked with ``...``).
    """
    parts = []
    for char in text[:limit]:
        code = ord(char)
        if code < 0x20 or code == 0x7F:
            parts.append(f"\\x{code:02x}")
        elif char in _MD_SPECIAL:
            parts.append("\\" + char)
        else:
            parts.append(char)
    return "".join(parts) + ("..." if len(text) > limit else "")


def _hex(value: Optional[int]) -> str:
    return "-" if value is None else f"0x{value:x}"


def describe_evidence(token: str) -> str:
    """Plain-language description of an evidence token from :class:`UPXInfo`."""
    if token.startswith("section-names:"):
        return "UPX section names: " + ", ".join(token.split(":", 1)[1].split(","))
    return _EVIDENCE.get(token, token)


def _release(info: UPXInfo) -> str:
    if info.release:
        return f"UPX {info.release}"
    return "unknown"


def _caps_note(caps: Sequence[str]) -> str:
    """Why a "not packed" answer may be incomplete: the scan caps that were hit."""
    return "; ".join(describe_evidence(token) for token in caps)


def detection_summary(info: Optional[UPXInfo], caps: Sequence[str] = ()) -> str:
    """One-line summary; *caps* are the scan caps hit when *info* is ``None``."""
    if info is None:
        if caps:
            return f"No UPX packing detected, but the scan stopped early: {_caps_note(caps)}."
        return "No UPX packing detected."
    ok, reason = info.unpack_support()
    packer = f"UPX {info.release}" if info.release else "UPX"
    verdict = "can be unpacked" if ok else f"cannot be unpacked: {reason}"
    return (
        f"{packer}-packed {info.container.upper()} ({info.format_name}), method {info.method_name}, "
        f"confidence {info.confidence}%; {verdict}"
    )


def _table(rows: Sequence[Tuple[str, str]]) -> str:
    return "| Field | Value |\n|---|---|\n" + "".join(f"| {key} | {value} |\n" for key, value in rows)


def detection_markdown(info: Optional[UPXInfo], name: str = "", caps: Sequence[str] = ()) -> str:
    """Markdown report; *caps* are the scan caps hit when *info* is ``None``."""
    title = f"# UPX detection{_title_name(name)}\n\n"
    if info is None:
        text = title + "No UPX structures were found in this file.\n"
        if caps:
            text += f"\nThe scan stopped early: {_caps_note(caps)}.\n"
        return text
    ph = info.packheader
    ok, reason = info.unpack_support()
    filter_text = "-"
    if ph is not None:
        filter_text = filter_name(ph.filter_id) if ph.filter_id else "none"
    rows: List[Tuple[str, str]] = [
        ("Can be unpacked", "yes" if ok else f"no: {reason}"),
        ("Container", info.container.upper()),
        ("Format", info.format_name),
        ("Packed by", _release(info)),
        ("PackHeader version", str(info.version) if info.version else "unknown"),
        ("Method", info.method_name),
        ("Filter", filter_text),
        ("Confidence", f"{info.confidence}%"),
        ("Magic intact", "yes" if info.magic_intact else "no (wiped or modified)"),
        ("PackHeader offset", _hex(ph.offset) if ph else "-"),
        ("PackHeader checksum", ("valid" if ph.checksum_ok else "MISMATCH") if ph else "-"),
        ("Compressed / uncompressed", f"{ph.c_len} / {ph.u_len} bytes" if ph else "-"),
        ("l_info offset", _hex(info.l_info_offset)),
        ("p_info offset", _hex(info.p_info.offset) if info.p_info else "-"),
        ("Original file size", f"{info.p_info.filesize} bytes" if info.p_info else (f"{ph.u_file_size} bytes" if ph else "-")),
    ]
    evidence = "".join(f"- {describe_evidence(item)}\n" for item in info.evidence) or "- none\n"
    return title + _table(rows) + f"\n{CONFIDENCE_LEGEND}\n\n## Evidence\n\n" + evidence


#: Appended to the status when the filter had to be inferred from the code.
GUESSED_FILTER = "filter guessed"


def unpack_status(result: UnpackResult) -> str:
    """``"complete"`` or ``"INCOMPLETE (n issues)"``, plus ``", filter guessed"`` when it was inferred."""
    if result.complete:
        status = "complete"
    else:
        count = len(result.issues)
        status = f"INCOMPLETE ({count} issue{'s' if count != 1 else ''})"
    return f"{status}, {GUESSED_FILTER}" if result.filter_guessed else status


def _filter_text(result: UnpackResult) -> str:
    text = filter_name(result.filter_id) if result.filter_id else "none"
    if result.filter_guessed:
        text += " - guessed from the code, the PackHeader that records it is missing"
    return text


def unpack_summary(result: UnpackResult, path: Optional[str] = None) -> str:
    where = f" -> {path}" if path else ""
    if not result.complete:
        status = " - INCOMPLETE, see the report"
    elif result.filter_guessed:
        status = f" - {GUESSED_FILTER} from the code, see the report"
    else:
        status = ""
    return (
        f"Unpacked {result.container.upper()} ({len(result.data)} bytes, method {result.method_name}), "
        f"original entry point 0x{result.oep_address:x}{where}{status}"
    )


#: Issues and notes quote names from the file; they are escaped but not shortened.
_MESSAGE_LIMIT = 4096


def _bullets(items: Iterable[str], *, escape: bool = False) -> List[str]:
    lines = [f"- {_md(item, _MESSAGE_LIMIT) if escape else item}" for item in items]
    return lines or ["- none"]


def _title_name(name: str) -> str:
    return ": " + _md(name) if name else ""


def _code_cell(text: str) -> str:
    """A table cell that shows *text* as code, or escaped when a code span cannot hold it."""
    if any(char in text for char in "`|\r\n"):
        return _md(text, _MESSAGE_LIMIT)
    return f"`{text}`"


def unpack_markdown(
    result: UnpackResult,
    path: Optional[str] = None,
    *,
    name: str = "",
    annotations: Optional[Sequence[str]] = None,
) -> str:
    title = f"# UPX unpack result{_title_name(name)}\n"
    lines = [
        title,
        "| Field | Value |",
        "|---|---|",
        f"| Status | {unpack_status(result)} |",
        f"| Container | {result.container.upper()} ({result.info.format_name}) |",
        f"| Packed by | {_release(result.info)} |",
        f"| Output size | {len(result.data)} bytes |",
        f"| Decompressed payload | {result.decompressed_size} bytes |",
        f"| Method | {result.method_name} |",
        f"| Filter | {_filter_text(result)} |",
        f"| Original entry point (VA) | 0x{result.oep_address:x} |",
    ]
    if result.container == "pe":
        lines.append(f"| Original entry point (RVA) | 0x{result.oep:x} |")
        lines.append(f"| Image base | 0x{result.image_base:x} |")
    layout = "same as `upx -d`" if result.reference_layout else "rebuilt section layout (new import section)"
    if result.filter_guessed:
        layout += "; code contents depend on the guessed filter"
    lines.append(f"| File layout | {layout} |")
    if result.restored:
        lines.append(f"| Restored | {', '.join(result.restored)} |")
    if path:
        lines.append(f"| Written to | {_code_cell(path)} |")
    if result.sections:
        lines.append(f"| Sections | {', '.join(_md(name) for name in result.sections)} |")
    if annotations is not None:
        lines.append("\n## Changes to this view\n")
        lines.extend(_bullets(annotations))
    if result.imports:
        lines.append("\n## Imports\n")
        for entry in result.imports:
            lines.append(
                f"- **{_md(entry.dll)}** ({len(entry.names)}): {', '.join(_md(name) for name in entry.names[:20])}"
                + (" ..." if len(entry.names) > 20 else "")
            )
    lines.append("\n## Problems that affect the output\n")
    lines.extend(_bullets(result.issues, escape=True))
    lines.append("\n## Notes\n")
    lines.extend(_bullets(result.notes, escape=True))
    return "\n".join(lines) + "\n"

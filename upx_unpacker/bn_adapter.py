"""Binary Ninja glue: reads views, converts settings, applies results back.

All algorithms live in :mod:`.core`; this module only moves data between
Binary Ninja objects and the core models.  Every Binary Ninja call that is
not essential (tags, navigation, opening files) is guarded, so a missing or
changed API degrades to a log message instead of an exception.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional

import binaryninja

from .core.detect import EVIDENCE_MAGIC_CAPPED, EVIDENCE_PROBES_CAPPED, UPX_MAGIC, UPXInfo, detect_upx
from .core.elf import PAGE_MASK as ELF_PAGE_MASK
from .core.elf import link_base as elf_link_base
from .core.elf import parse_elf_header
from .core.errors import CancelledError, DecompressionError, LimitError, NotPackedError, ParseError, TruncatedError
from .core.filters import filter_name
from .core.report import describe_evidence
from .core.unpack import UnpackOptions, UnpackResult, unpack

PLUGIN_KEY = "upx_unpacker"
DISPLAY_NAME = "UPX Unpacker"
STATE_KEY = "upx_unpacker.state"
STATE_VERSION = 1
OEP_SYMBOL = "upx_original_entry"
COMMENT_PREFIX = "[UPX]"
TAG_TYPE = "UPX"
TAG_ICON = "U"
ENTRY_TAG_TEXT = "UPX loader entry"
OEP_TAG_TEXT = "original entry point (after decompression)"
#: The data texts of the tags this plugin adds; Clear Annotations removes only these.
PLUGIN_TAG_TEXTS = (ENTRY_TAG_TEXT, OEP_TAG_TEXT)

SETTING_MAX_OUTPUT = "upx_unpacker.maxOutputMiB"
SETTING_VERIFY = "upx_unpacker.verifyChecksums"
SETTING_SUFFIX = "upx_unpacker.outputSuffix"
SETTING_ANNOTATE = "upx_unpacker.annotateView"
SETTING_TRANSFORM = "upx_unpacker.registerTransform"

DEFAULT_MAX_OUTPUT_MIB = 256
#: The suite-wide cap on decompressed output (256 MiB); larger saved values are clamped.
MAX_OUTPUT_MIB = 256
DEFAULT_SUFFIX = ".unpacked"
LIMIT_HINT = (
    "raise Settings > UPX Unpacker > Maximum Input / Output Size (MiB) "
    f"({SETTING_MAX_OUTPUT}) to allow it"
)

OEP_COMMENT = (
    "original entry point after UPX decompression - this view is still packed, "
    "so the code is not here yet; open the unpacked file (Unpack to File) to analyse it"
)

#: Seconds the UPX Transform may run on the UI thread: Binary Ninja calls it
#: synchronously there and offers no way to cancel it, so hostile input must not
#: freeze the UI for minutes.  Other threads (headless scripts) are not limited.
TRANSFORM_TIME_LIMIT = 30.0

#: Bytes read from each end of the file by :func:`looks_packed`.
_PROBE_WINDOW = 64 * 1024
_PROBE_CACHE: Dict[int, bool] = {}
_PROBE_CACHE_MAX = 64


# ---------------------------------------------------------------------------
# Logging and settings
# ---------------------------------------------------------------------------


def log_info(message: str) -> None:
    binaryninja.log_info(f"{DISPLAY_NAME}: {message}")


def log_warn(message: str) -> None:
    binaryninja.log_warn(f"{DISPLAY_NAME}: {message}")


def log_error(message: str) -> None:
    binaryninja.log_error(f"{DISPLAY_NAME}: {message}")


def _settings() -> Any:
    return binaryninja.Settings()


def setting_bool(key: str, default: bool) -> bool:
    try:
        return bool(_settings().get_bool(key))
    except Exception:
        return default


def setting_int(key: str, default: int, low: int, high: int) -> int:
    try:
        value = int(_settings().get_integer(key))
    except Exception:
        return default
    return min(max(value, low), high)


def setting_str(key: str, default: str) -> str:
    try:
        value = _settings().get_string(key)
    except Exception:
        return default
    return value if isinstance(value, str) and value else default


def get_options() -> UnpackOptions:
    mib = setting_int(SETTING_MAX_OUTPUT, DEFAULT_MAX_OUTPUT_MIB, 1, MAX_OUTPUT_MIB)
    return UnpackOptions(max_output=mib * 1024 * 1024, verify_checksums=setting_bool(SETTING_VERIFY, False))


def explain_error(exc: BaseException) -> str:
    """User-facing text for an exception, with a settings hint for size limits."""
    text = str(exc) or type(exc).__name__
    if isinstance(exc, LimitError) and "limit" in text:
        text = f"{text}; {LIMIT_HINT}"
    elif isinstance(exc, (TruncatedError, DecompressionError)):
        text = f"the packed data is damaged or was tampered with ({text})"
    return text


# ---------------------------------------------------------------------------
# Reading views
# ---------------------------------------------------------------------------


def raw_view(bv: Any) -> Any:
    """Return the view holding the on-disk bytes of *bv* (the "Raw" view if available)."""
    file = getattr(bv, "file", None)
    raw = getattr(file, "raw", None) if file is not None else None
    if raw is None:
        raw = getattr(bv, "parent_view", None)
    return raw if raw is not None else bv


def _raw_extent(bv: Any) -> tuple:
    raw = raw_view(bv)
    return raw, int(getattr(raw, "start", 0) or 0), int(getattr(raw, "length", 0) or 0)


def read_file_bytes(bv: Any, limit: Optional[int] = None) -> bytes:
    raw, start, length = _raw_extent(bv)
    if limit is not None and length > limit:
        raise LimitError(f"file of {length} bytes exceeds the configured limit of {limit} bytes")
    data = raw.read(start, length) if length else b""
    return bytes(data or b"")


def looks_packed(bv: Any) -> bool:
    """Cheap, cached check used to decide whether the unpack commands are offered.

    True when the file contains ``UPX!`` near its start or end, when a PE
    section name starts with ``UPX`` or when an earlier detection stored its
    result in the view.
    """
    try:
        raw, start, length = _raw_extent(bv)
    except Exception:
        return False
    if length <= 0:
        return False
    key = _probe_key(bv, raw, length)
    cached = _PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        head = bytes(raw.read(start, min(length, _PROBE_WINDOW)) or b"")
        tail = bytes(raw.read(start + max(0, length - _PROBE_WINDOW), min(length, _PROBE_WINDOW)) or b"")
        result = UPX_MAGIC in head or UPX_MAGIC in tail or b"UPX0" in head[:4096] or b"UPX1" in head[:4096]
    except Exception:
        result = False
    if not result:
        result = load_state(bv) is not None
    if len(_PROBE_CACHE) >= _PROBE_CACHE_MAX:
        _PROBE_CACHE.clear()
    _PROBE_CACHE[key] = result
    return result


def _probe_key(bv: Any, raw: Any, length: int) -> Any:
    """A key that stays the same for one open file (Binary Ninja creates new view wrappers per call)."""
    file = getattr(bv, "file", None)
    session = getattr(file, "session_id", None)
    name = getattr(file, "original_filename", None) or getattr(file, "filename", None)
    if session is None and not name:
        return ("object", id(raw))
    return (session, name, length)


def _key_for(bv: Any) -> Any:
    raw, _, length = _raw_extent(bv)
    return _probe_key(bv, raw, length)


def remember_detection(bv: Any) -> None:
    """Offer the unpack commands for *bv* from now on (Detect UPX found UPX structures)."""
    try:
        _PROBE_CACHE[_key_for(bv)] = True
    except Exception:
        pass


def forget_probe(bv: Any) -> None:
    try:
        _PROBE_CACHE.pop(_key_for(bv), None)
    except Exception:
        pass


def _split_name(path: str) -> str:
    """The file name of *path*, also for a path written on another OS (``C:\\x\\a.exe`` on Linux)."""
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def source_path(bv: Any) -> Optional[str]:
    file = getattr(bv, "file", None)
    for attr in ("original_filename", "filename"):
        value = getattr(file, attr, None) if file is not None else None
        if isinstance(value, str) and value:
            if value.lower().endswith(".bndb") and attr == "filename":
                value = value[: -len(".bndb")]
            return value
    return None


def default_output_path(bv: Any, suffix: Optional[str] = None) -> Optional[str]:
    """``<stem><suffix><extension>`` next to the input, e.g. ``app.unpacked.exe``."""
    base = source_path(bv)
    if not base:
        return None
    suffix = suffix if suffix is not None else setting_str(SETTING_SUFFIX, DEFAULT_SUFFIX)
    name = _split_name(base)
    stem, ext = os.path.splitext(name)
    if not stem:  # dot files such as ".hidden"
        stem, ext = name, ""
    directory = base[: len(base) - len(name)]
    if directory and not os.path.isdir(directory):
        # The input path was recorded on another machine (a database from another OS):
        # write next to the database on this one instead.
        file = getattr(bv, "file", None)
        database = getattr(file, "filename", None) if file is not None else None
        local = os.path.dirname(database) if isinstance(database, str) and database else ""
        if local and os.path.isdir(local):
            directory = local + os.sep
    return directory + stem + suffix + ext


def same_file(path: str, other: Optional[str]) -> bool:
    if not other:
        return False
    try:
        if os.path.exists(path) and os.path.exists(other):
            return os.path.samefile(path, other)
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(other))


def detect_view(
    bv: Any,
    options: Optional[UnpackOptions] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    on_cap: Optional[Callable[[str], None]] = None,
) -> Optional[UPXInfo]:
    """Detect UPX in *bv*; *on_cap* receives the scan caps hit when nothing was found."""
    opts = options or get_options()
    data = read_file_bytes(bv, opts.max_output)
    return _warn_caps(detect_upx(data, should_cancel=should_cancel, on_cap=_cap_logger(on_cap)))


def _cap_logger(forward: Optional[Callable[[str], None]] = None) -> Callable[[str], None]:
    """An ``on_cap`` hook that logs each cap of a scan that found nothing, then passes it on."""

    def note(token: str) -> None:
        log_warn(f"detection found nothing, but {describe_evidence(token)}")
        if forward is not None:
            forward(token)

    return note


def _warn_caps(info: Optional[UPXInfo]) -> Optional[UPXInfo]:
    """Log a warning for each detection cap that stopped a scan early (also listed in the report)."""
    if info is not None:
        for token in (EVIDENCE_MAGIC_CAPPED, EVIDENCE_PROBES_CAPPED):
            if token in info.evidence:
                log_warn(f"detection: {describe_evidence(token)}")
    return info


def unpack_view(
    bv: Any,
    options: Optional[UnpackOptions] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> UnpackResult:
    opts = options or get_options()
    data = read_file_bytes(bv, opts.max_output)
    caps: List[str] = []
    info = _warn_caps(detect_upx(data, should_cancel=should_cancel, on_cap=_cap_logger(caps.append)))
    if info is None:
        note = f" (the scan stopped early: {'; '.join(describe_evidence(t) for t in caps)})" if caps else ""
        raise NotPackedError("no UPX structures were found in this file" + note)
    return unpack(data, opts, info=info, should_cancel=should_cancel, progress=progress)


# ---------------------------------------------------------------------------
# Applying results
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def undo_group(bv: Any) -> Iterator[None]:
    """Group all changes made inside the block into one undo step."""
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        with transaction():
            yield
        return
    begin = getattr(bv, "begin_undo_actions", None)
    commit = getattr(bv, "commit_undo_actions", None)
    token = begin() if callable(begin) else None
    try:
        yield
    finally:
        if callable(commit):
            if token is None:
                commit()
            else:
                commit(token)


def _elf_link_base(bv: Any) -> Optional[int]:
    """Page-aligned lowest ``PT_LOAD`` address recorded in the file behind *bv*."""
    raw, start, length = _raw_extent(bv)
    try:
        header = parse_elf_header(bytes(raw.read(start, min(length, 64)) or b""))
        table = bytes(raw.read(start, min(length, header.phdr_table_end)) or b"")
    except Exception:  # not an ELF file, or the view went away
        return None
    return elf_link_base(table)


def original_entry_address(bv: Any, result: UnpackResult) -> Optional[int]:
    """Address of the original entry point inside the *packed* view, if mapped.

    Only a view that loads the container (a "PE" or "ELF" view) maps the
    entry point: in a Raw view the same number is a file offset, not an
    address.  The view's load address is honoured, so a rebased view is
    marked at the rebased address (PE: ``start + RVA``; ELF: the OEP moved by
    the distance between the view's start and the file's lowest ``PT_LOAD``).
    """
    view_type = getattr(bv, "view_type", "")
    start = getattr(bv, "start", None)
    if not isinstance(start, int):
        return None
    if result.container == "pe":
        if view_type != "PE":
            return None
        address = start + result.oep
    else:
        if view_type != "ELF":
            return None
        base = _elf_link_base(bv)
        if base is None:
            return None
        address = result.oep + (start & ELF_PAGE_MASK) - base
    try:
        return address if address >= 0 and bv.is_valid_offset(address) else None
    except Exception:
        return None


def _set_comment(bv: Any, address: int, text: str) -> bool:
    try:
        existing = bv.get_comment_at(address)
    except Exception:
        existing = None
    if existing and not str(existing).startswith(COMMENT_PREFIX):
        return False  # never overwrite a user comment
    bv.set_comment_at(address, f"{COMMENT_PREFIX} {text}")
    return True


def _has_function(bv: Any, address: int) -> bool:
    try:
        return bool(bv.get_functions_at(address))
    except Exception:
        return False


def _define_oep_symbol(bv: Any, address: int) -> bool:
    try:
        existing = bv.get_symbol_at(address)
    except Exception:
        existing = None
    if existing is not None and not getattr(existing, "auto", False):
        return False  # keep user names (including our own symbol from an earlier run)
    # A bookmark on (still empty) packed memory is a data label, not a function.
    kind = binaryninja.SymbolType.FunctionSymbol if _has_function(bv, address) else binaryninja.SymbolType.DataSymbol
    bv.define_user_symbol(binaryninja.Symbol(kind, address, OEP_SYMBOL))
    return True


def _tag_type(bv: Any) -> Any:
    getter = getattr(bv, "get_tag_type", None)
    if callable(getter):
        try:
            existing = getter(TAG_TYPE)
        except Exception:
            existing = None
        if existing is not None:
            return existing
    creator = getattr(bv, "create_tag_type", None)
    return creator(TAG_TYPE, TAG_ICON) if callable(creator) else None


def _add_tag(bv: Any, address: int, text: str) -> bool:
    """Add a ``UPX`` tag (shown in the Tags sidebar); False if the API is unavailable."""
    try:
        tag_type = _tag_type(bv)
        if tag_type is None:
            return False
        lookup = getattr(bv, "get_tags_at", None)
        if callable(lookup):
            for tag in lookup(address) or []:
                if getattr(getattr(tag, "type", None), "name", None) == TAG_TYPE and getattr(tag, "data", None) == text:
                    return True  # already tagged by an earlier run
        adder = getattr(bv, "add_tag", None)
        if callable(adder):
            adder(address, TAG_TYPE, text, True)
            return True
        legacy = getattr(bv, "create_user_data_tag", None)
        if callable(legacy):
            legacy(address, tag_type, text)
            return True
    except Exception:
        log_warn("could not add a tag:\n" + traceback.format_exc(limit=2))
    return False


def save_state(bv: Any, payload: Dict[str, Any]) -> None:
    document = dict(payload)
    document["version"] = STATE_VERSION
    bv.store_metadata(STATE_KEY, json.dumps(document, sort_keys=True))


#: Stored state is a few KiB; anything far larger is not ours and is not parsed.
_MAX_STATE_SIZE = 4 << 20


def load_state(bv: Any) -> Optional[Dict[str, Any]]:
    try:
        raw = bv.query_metadata(STATE_KEY)
    except Exception:  # KeyError when absent; anything else means unusable metadata
        return None
    if isinstance(raw, (str, bytes, bytearray)) and len(raw) > _MAX_STATE_SIZE:
        return None
    try:
        document = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
    except (ValueError, RecursionError):  # RecursionError: deeply nested crafted JSON
        return None
    if not isinstance(document, dict) or document.get("version") != STATE_VERSION:
        return None
    return document


def has_state(bv: Any) -> bool:
    """True when this plugin stored metadata in *bv*, whether or not it is still readable."""
    try:
        bv.query_metadata(STATE_KEY)
    except Exception:
        return False
    return True


@dataclass
class Annotation:
    """What :func:`annotate_view` did, for the report and the message boxes."""

    actions: List[str] = field(default_factory=list)
    #: Human-readable lines for the "Changes to this view" report section.
    lines: List[str] = field(default_factory=list)
    oep_address: Optional[int] = None
    #: Why the original entry point was not marked (empty when it was).
    oep_problem: str = ""

    @property
    def oep_marked(self) -> bool:
        return "oep-comment" in self.actions or "oep-symbol" in self.actions


def annotate(bv: Any, info: UPXInfo, result: Optional[UnpackResult] = None) -> Annotation:
    """Record detection/unpack results in *bv* (one undo step) and describe what changed."""
    note = Annotation()
    payload: Dict[str, Any] = {"detection": info.to_dict()}
    if result is not None:
        payload["unpack"] = {
            "container": result.container,
            "oep": result.oep,
            "oep_address": result.oep_address,
            "method": result.method,
            "filter": result.filter_id,
            "filter_guessed": result.filter_guessed,
            "size": len(result.data),
            "complete": result.complete,
            "warnings": list(result.warnings),
        }
    with undo_group(bv):
        save_state(bv, payload)
        note.actions.append("metadata")
        note.lines.append(f"stored the results as view metadata (`{STATE_KEY}`)")
        entry = getattr(bv, "entry_point", None)
        if isinstance(entry, int) and entry and bv.is_valid_offset(entry):
            if _set_comment(bv, entry, f"UPX loader entry ({info.format_name}, {info.method_name})"):
                note.actions.append("entry-comment")
                note.lines.append(f"commented the UPX loader entry at 0x{entry:x}")
                if _add_tag(bv, entry, ENTRY_TAG_TEXT):
                    note.actions.append("entry-tag")
        if result is not None:
            address = original_entry_address(bv, result)
            note.oep_address = address
            if address is None:
                expected = "PE" if result.container == "pe" else "ELF"
                view_type = str(getattr(bv, "view_type", "") or "untyped")
                where = "this view" if view_type == expected else (
                    f"this {view_type} view (only the {expected} view has load addresses)"
                )
                note.oep_problem = (
                    f"the original entry point 0x{result.oep_address:x} is not mapped in {where}; "
                    "open the unpacked file instead"
                )
                note.lines.append(note.oep_problem)
            else:
                kept = []
                if _set_comment(bv, address, OEP_COMMENT):
                    note.actions.append("oep-comment")
                else:
                    kept.append("comment")
                if _define_oep_symbol(bv, address):
                    note.actions.append("oep-symbol")
                else:
                    kept.append("symbol")
                if _add_tag(bv, address, OEP_TAG_TEXT):
                    note.actions.append("oep-tag")
                if note.oep_marked:
                    parts = [p for p, a in (("comment", "oep-comment"), (f"symbol `{OEP_SYMBOL}`", "oep-symbol"))
                             if a in note.actions]
                    note.lines.append(f"marked the original entry point at 0x{address:x}: {' + '.join(parts)}")
                if kept:
                    text = f"kept your existing {' and '.join(kept)} at 0x{address:x}"
                    note.lines.append(text)
                    if not note.oep_marked:
                        note.oep_problem = text
    forget_probe(bv)
    return note


def annotate_view(bv: Any, info: UPXInfo, result: Optional[UnpackResult] = None) -> List[str]:
    """Record detection/unpack results in *bv*; returns the list of performed actions."""
    return [a for a in annotate(bv, info, result).actions if not a.endswith("-tag")]


def clear_annotations(bv: Any) -> List[str]:
    """Remove everything this plugin added to *bv* (one undo step); returns what was removed."""
    removed: List[str] = []
    with undo_group(bv):
        try:
            bv.query_metadata(STATE_KEY)
            has_state = True
        except Exception:
            has_state = False
        if has_state:
            try:
                bv.remove_metadata(STATE_KEY)
                removed.append("metadata")
            except Exception:
                log_warn("could not remove the stored metadata")
        comments = _plugin_comments(bv)
        for address in comments:
            try:
                bv.set_comment_at(address, "")
                removed.append(f"comment@0x{address:x}")
            except Exception:
                pass
        for symbol in _plugin_symbols(bv):
            try:
                bv.undefine_user_symbol(symbol)
                removed.append(f"symbol@0x{symbol.address:x}")
            except Exception:
                pass
        removed.extend(_remove_tags(bv))
    forget_probe(bv)
    return removed


def _plugin_comments(bv: Any) -> List[int]:
    found: Dict[int, str] = {}
    for attr in ("address_comments", "comments"):
        try:
            table = getattr(bv, attr, None)
        except Exception:
            table = None
        if isinstance(table, dict):
            found.update(table)
            break
    return sorted(addr for addr, text in found.items() if str(text).startswith(COMMENT_PREFIX))


def _plugin_symbols(bv: Any) -> List[Any]:
    getter = getattr(bv, "get_symbols_by_name", None)
    symbols: List[Any] = []
    if callable(getter):
        try:
            symbols = list(getter(OEP_SYMBOL))
        except Exception:
            symbols = []
    else:
        table = getattr(bv, "symbols", None)
        if isinstance(table, dict):
            for value in table.values():
                items = value if isinstance(value, list) else [value]
                symbols.extend(s for s in items if getattr(s, "name", None) == OEP_SYMBOL)
    return [s for s in symbols if not getattr(s, "auto", False)]


def _user_tags(bv: Any) -> List[Any]:
    getter = getattr(bv, "get_tags", None)
    if callable(getter):
        try:
            return list(getter(auto=False))  # user tags only: auto tags are not removable as user tags
        except TypeError:
            pass  # an API without the ``auto`` filter
    tags = getattr(bv, "tags", None)
    if not isinstance(tags, list):
        tags = list(getter()) if callable(getter) else []
    return tags


def _remove_tags(bv: Any) -> List[str]:
    """Remove the plugin's own tags (type ``UPX`` and one of its texts), each one individually."""
    removed: List[str] = []
    try:
        tags = _user_tags(bv)
    except Exception:
        tags = []
    remover = getattr(bv, "remove_user_data_tag", None)
    if not callable(remover):
        return removed
    for item in tags:
        try:
            address, tag = item
            if getattr(getattr(tag, "type", None), "name", None) != TAG_TYPE:
                continue
            if getattr(tag, "data", None) not in PLUGIN_TAG_TEXTS:
                continue  # a tag the user made under a "UPX" tag type of their own
            remover(address, tag)
            entry = f"tag@0x{address:x}"
            if entry not in removed:
                removed.append(entry)
        except Exception:
            continue
    return removed


def navigate_to(bv: Any, address: int) -> bool:
    """Move the UI to *address* (best effort; False when no navigation API is available)."""
    for owner in (bv, getattr(bv, "file", None)):
        navigate = getattr(owner, "navigate", None)
        view_name = getattr(owner, "view", None)
        if callable(navigate) and isinstance(view_name, str) and view_name:
            try:
                if navigate(view_name, address) is not False:
                    return True
            except Exception:
                continue
    return False


def open_in_ui(path: str) -> bool:
    """Open *path* in a new Binary Ninja tab (UI only; False when that is not possible)."""
    try:
        import binaryninjaui  # type: ignore[import-not-found]
    except Exception:
        return False
    try:
        context = binaryninjaui.UIContext.activeContext()
        if context is None:
            return False
        context.openFilename(path)
        return True
    except Exception:
        log_warn("could not open the unpacked file:\n" + traceback.format_exc(limit=2))
        return False


def _discard_temporary(path: str) -> None:
    """Remove the unfinished temporary file that write_output itself just created.

    This is the plugin's only file deletion (the engineering-rule tests allow
    os.unlink here and nowhere else).  It is called only with the name that
    tempfile.mkstemp returned in the same write_output call, never with a
    path that came from the user or from a view; a file that is already gone
    is ignored.
    """
    with contextlib.suppress(OSError):
        os.unlink(path)


def _output_mode(target: str, source: Optional[str]) -> Optional[int]:
    """Permission bits for the output: the replaced file's, else the input's (POSIX only).

    The temporary file is created with mode 0600, so without this an unpacked
    executable would lose its execute and group/other bits (``upx -d`` keeps
    them).  setuid/setgid/sticky bits are never copied.  ``None`` keeps 0600.
    """
    if os.name == "nt":  # chmod only toggles the read-only flag there
        return None
    for candidate in (target, source):
        if candidate:
            try:
                return os.stat(candidate).st_mode & 0o777
            except (OSError, ValueError):
                continue
    return None


def write_output(path: str, data: bytes, *, source: Optional[str] = None) -> str:
    """Atomically write *data* to *path*; refuses to overwrite *source*."""
    target = os.path.abspath(path)
    if source and same_file(target, source):
        raise ValueError("refusing to overwrite the input file")
    directory = os.path.dirname(target) or "."
    mode = _output_mode(target, source)
    fd, temp = tempfile.mkstemp(prefix=".upx-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if mode is not None:
            with contextlib.suppress(OSError):
                os.chmod(temp, mode)
        os.replace(temp, target)
    except BaseException:
        _discard_temporary(temp)
        raise
    return target


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------


def _on_ui_thread() -> bool:
    """True when running on Binary Ninja's UI thread (e.g. from the Transform menu)."""
    try:
        if not binaryninja.core_ui_enabled():
            return False
    except Exception:
        return False
    probe = getattr(binaryninja, "is_main_thread", None)
    if probe is None:  # cannot tell: protect the UI
        return True
    try:
        return bool(probe())
    except Exception:
        return True


def make_transform_class(options_factory: Callable[[], UnpackOptions] = get_options) -> Optional[type]:
    """Create a decode transform named "UPX", or ``None`` if the API is unavailable."""
    base = getattr(binaryninja, "Transform", None)
    kinds = getattr(binaryninja, "TransformType", None)
    decode = getattr(kinds, "DecodeTransform", None) if kinds is not None else None
    if base is None or decode is None:
        return None

    class UPXTransform(base):  # type: ignore[misc, valid-type]
        transform_type = decode
        name = "UPX"
        long_name = "UPX Unpack"
        group = "Unpack"

        def perform_decode(self, data: Any, params: Any) -> Optional[bytes]:
            # Runs synchronously on the calling thread (the UI thread from the Transform
            # menu): refuse input above the configured limit before copying it.  On
            # the UI thread, which nothing can cancel, also stop after
            # TRANSFORM_TIME_LIMIT seconds; other threads keep running to the end.
            limited = _on_ui_thread()
            deadline = time.monotonic() + TRANSFORM_TIME_LIMIT
            should_cancel = (lambda: time.monotonic() > deadline) if limited else None
            try:
                opts = options_factory()
                if len(data) > opts.max_output:
                    log_warn(f"transform skipped: {len(data)} bytes exceed the configured limit; {LIMIT_HINT}")
                    return None
                result = unpack(bytes(data), opts, should_cancel=should_cancel)
            except CancelledError:
                if limited and time.monotonic() > deadline:
                    log_warn(
                        f"transform cancelled: it ran longer than {TRANSFORM_TIME_LIMIT:g} s and cannot be "
                        "cancelled from the Transform menu; use Plugins > UPX Unpacker > Unpack to File..., "
                        "which runs in the background and can be cancelled"
                    )
                else:
                    log_info("transform cancelled")
                return None
            except ParseError as exc:
                log_warn(f"transform failed: {explain_error(exc)}")
                return None
            except Exception:
                log_error("transform crashed:\n" + traceback.format_exc())
                return None
            if not result.complete:
                log_warn("transform output is INCOMPLETE: " + "; ".join(result.issues))
            elif result.filter_guessed:
                log_warn(f"transform output uses a filter guessed from the code ({filter_name(result.filter_id)})")
            return result.data

    return UPXTransform

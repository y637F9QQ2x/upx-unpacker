"""Minimal, recording fake of the Binary Ninja Python API used by the tests.

Only the surface used by the plugin is modelled.  Every class records what
the plugin did so tests can assert on it; ``_reset()`` clears all state.
"""

from __future__ import annotations

import contextlib
import enum
import json
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

__all__ = [
    "BackgroundTaskThread",
    "BinaryView",
    "FakeBinaryView",
    "FileMetadata",
    "HighlightStandardColor",
    "Logger",
    "MessageBoxButtonResult",
    "MessageBoxButtonSet",
    "MessageBoxIcon",
    "PluginCommand",
    "Settings",
    "Symbol",
    "SymbolType",
    "Transform",
    "TransformType",
    "core_ui_enabled",
    "execute_on_main_thread",
    "is_main_thread",
    "log_debug",
    "log_error",
    "log_info",
    "log_warn",
]

core_version = "6.0.0-fake"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logs: List[Tuple[str, str]] = []


def log_debug(text: Any, logger: str = "") -> None:
    logs.append(("debug", str(text)))


def log_info(text: Any, logger: str = "") -> None:
    logs.append(("info", str(text)))


def log_warn(text: Any, logger: str = "") -> None:
    logs.append(("warn", str(text)))


def log_error(text: Any, logger: str = "") -> None:
    logs.append(("error", str(text)))


def log_alert(text: Any, logger: str = "") -> None:
    logs.append(("alert", str(text)))


class Logger:
    def __init__(self, session_id: int = 0, logger_name: str = "") -> None:
        self.session_id = session_id
        self.name = logger_name

    def log_debug(self, message: Any) -> None:
        log_debug(f"{self.name}: {message}")

    def log_info(self, message: Any) -> None:
        log_info(f"{self.name}: {message}")

    def log_warn(self, message: Any) -> None:
        log_warn(f"{self.name}: {message}")

    def log_error(self, message: Any) -> None:
        log_error(f"{self.name}: {message}")


# ---------------------------------------------------------------------------
# UI / threading
# ---------------------------------------------------------------------------

_ui_enabled = False


def core_ui_enabled() -> bool:
    return _ui_enabled


def _set_ui_enabled(flag: bool) -> None:
    global _ui_enabled
    _ui_enabled = bool(flag)


def execute_on_main_thread(func: Callable[[], Any]) -> None:
    func()


_main_thread = False


def is_main_thread() -> bool:
    """Real API (binaryninja.mainthread): True on the UI thread; tests choose it."""
    return _main_thread


def _set_main_thread(flag: bool) -> None:
    global _main_thread
    _main_thread = bool(flag)


def execute_on_main_thread_and_wait(func: Callable[[], Any]) -> None:
    func()


# ---------------------------------------------------------------------------
# Enumerations (values copied from the real API)
# ---------------------------------------------------------------------------


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class HighlightStandardColor(enum.IntEnum):
    NoHighlightColor = 0
    BlueHighlightColor = 1
    GreenHighlightColor = 2
    CyanHighlightColor = 3
    RedHighlightColor = 4
    MagentaHighlightColor = 5
    YellowHighlightColor = 6
    OrangeHighlightColor = 7
    WhiteHighlightColor = 8
    BlackHighlightColor = 9


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class TransformType(enum.IntEnum):
    BinaryCodecTransform = 0
    TextCodecTransform = 1
    UnicodeCodecTransform = 2
    DecodeTransform = 3
    BinaryEncodeTransform = 4
    TextEncodeTransform = 5
    EncryptTransform = 6
    InvertingTransform = 7
    HashTransform = 8


# ---------------------------------------------------------------------------
# Plugin commands
# ---------------------------------------------------------------------------


class _Command:
    def __init__(self, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]):
        self.kind = kind
        self.name = name
        self.description = description
        self.action = action
        self._is_valid = is_valid

    def is_valid(self, *args: Any) -> bool:
        if self._is_valid is None:
            return True
        return self._is_valid(*args)


class PluginCommand:
    registered: List[_Command] = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("invalid plugin command registration")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append(_Command(kind, name, description, action, is_valid))

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("function", name, description, action, is_valid)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

_SETTING_TYPES = {"boolean": bool, "number": (int, float), "string": str, "array": list}


class Settings:
    groups: Dict[str, str] = {}
    schema: Dict[str, Dict[str, Any]] = {}
    values: Dict[str, Any] = {}
    rejected: List[str] = []

    def __init__(self, instance_id: str = "default") -> None:
        self.instance_id = instance_id

    def register_group(self, group: str, title: str) -> bool:
        Settings.groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        try:
            schema = json.loads(properties)
            group = key.split(".", 1)[0]
            expected = _SETTING_TYPES[schema["type"]]
            ok = (
                "." in key
                and group in Settings.groups
                and isinstance(schema.get("title"), str)
                and isinstance(schema.get("description"), str)
                and isinstance(schema.get("default"), expected)
                and not (schema["type"] == "number" and isinstance(schema.get("default"), bool))
            )
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            Settings.rejected.append(key)
            return False
        Settings.schema[key] = schema
        return True

    def contains(self, key: str) -> bool:
        return key in Settings.schema

    def _get(self, key: str) -> Any:
        if key not in Settings.schema:
            raise KeyError(key)
        return Settings.values.get(key, Settings.schema[key]["default"])

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key))

    def get_double(self, key: str, resource: Any = None) -> float:
        return float(self._get(key))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key))

    def _set(self, key: str, value: Any) -> bool:
        if key not in Settings.schema:
            return False
        Settings.values[key] = value
        return True

    def set_bool(self, key: str, value: bool, resource: Any = None, scope: Any = None) -> bool:
        return self._set(key, bool(value))

    def set_integer(self, key: str, value: int, resource: Any = None, scope: Any = None) -> bool:
        return self._set(key, int(value))

    def set_string(self, key: str, value: str, resource: Any = None, scope: Any = None) -> bool:
        return self._set(key, str(value))


# ---------------------------------------------------------------------------
# Symbols, tasks and transforms
# ---------------------------------------------------------------------------


class Symbol:
    def __init__(self, sym_type: Any, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, *args: Any, **kwargs: Any) -> None:
        self.type = SymbolType(int(sym_type))
        self.address = addr
        self.short_name = short_name
        self.name = short_name
        self.full_name = full_name or short_name
        self.raw_name = raw_name or short_name
        self.auto = False

    def __repr__(self) -> str:
        return f"<Symbol {self.type.name} {self.name}@{self.address:#x}>"


class BackgroundTaskThread:
    started: List["BackgroundTaskThread"] = []

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False

    def run(self) -> None:  # pragma: no cover - overridden
        pass

    def start(self) -> None:
        BackgroundTaskThread.started.append(self)
        self.run()

    def finish(self) -> None:
        self.finished = True

    def cancel(self) -> None:
        self.cancelled = True

    def join(self) -> None:
        pass


class Transform:
    _registered: List[type] = []
    transform_type: Any = None
    name: Optional[str] = None
    long_name: Optional[str] = None
    group: Optional[str] = None
    parameters: List[Any] = []

    @classmethod
    def register(cls) -> None:
        if cls.name is None or cls.transform_type is None:
            raise ValueError("transform name and type are required")
        Transform._registered.append(cls)

    @classmethod
    def get(cls, name: str) -> Optional["Transform"]:
        for item in Transform._registered:
            if item.name == name:
                return item()
        return None

    def decode(self, input_buf: Any, params: Optional[Dict[str, Any]] = None) -> Any:
        return self.perform_decode(input_buf, params or {})

    def perform_decode(self, data: Any, params: Dict[str, Any]) -> Any:  # pragma: no cover
        return None


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------


class FileMetadata:
    _sessions = 0

    def __init__(self, filename: str = "", raw: Any = None) -> None:
        self.filename = filename
        self.original_filename = filename
        self.raw = raw
        FileMetadata._sessions += 1
        self.session_id = FileMetadata._sessions
        self.view = "Linear:Raw"
        self.navigations: List[Tuple[str, int]] = []

    def navigate(self, view: str, offset: int) -> bool:
        self.navigations.append((view, offset))
        return True


class TagType:
    def __init__(self, name: str, icon: str) -> None:
        self.name = name
        self.icon = icon


class Tag:
    def __init__(self, tag_type: TagType, data: str) -> None:
        self.type = tag_type
        self.data = data


class Segment:
    def __init__(self, start: int, length: int) -> None:
        self.start = start
        self.length = length
        self.end = start + length


class Section:
    def __init__(self, name: str, start: int, length: int) -> None:
        self.name = name
        self.start = start
        self.length = length
        self.end = start + length


class _Function:
    def __init__(self, view: "FakeBinaryView", start: int, name: str) -> None:
        self.view = view
        self.start = start
        self.name = name


class FakeBinaryView:
    """A flat, bytearray-backed view mapped at ``start``.

    ``mapped_size`` may exceed ``len(data)``; the extra range reads as zeros
    (like an uninitialised segment).
    """

    def __init__(
        self,
        data: bytes = b"",
        start: int = 0,
        *,
        view_type: str = "Raw",
        entry_point: int = 0,
        filename: str = "",
        raw: Optional["FakeBinaryView"] = None,
        mapped_size: Optional[int] = None,
    ) -> None:
        self._data = bytearray(data)
        self.start = start
        self.view_type = view_type
        self.entry_point = entry_point
        self.mapped_size = max(len(self._data), mapped_size or 0)
        self.file = FileMetadata(filename, raw)
        self.parent_view = raw
        self.comments: Dict[int, str] = {}
        self.symbols: Dict[int, Symbol] = {}
        self.metadata: Dict[str, Any] = {}
        self.functions: List[_Function] = []
        self.sections: Dict[str, Section] = {}
        self.segments = [Segment(start, self.mapped_size)]
        self.undo_log: List[str] = []
        self._undo_depth = 0
        self.tag_types: Dict[str, TagType] = {}
        self._tags: List[Tuple[int, Tag]] = []
        self._auto_tags: List[Tag] = []
        self.view = f"Linear:{view_type}"
        self.navigations: List[Tuple[str, int]] = []

    # -- data ---------------------------------------------------------------
    @property
    def length(self) -> int:
        return self.mapped_size

    @property
    def end(self) -> int:
        return self.start + self.mapped_size

    def __len__(self) -> int:
        return self.mapped_size

    def is_valid_offset(self, addr: int) -> bool:
        return self.start <= addr < self.end

    def read(self, addr: int, length: int) -> bytes:
        if length < 0 or not self.is_valid_offset(addr):
            return b""
        stop = min(addr + length, self.end)
        out = bytearray(stop - addr)
        lo = addr - self.start
        chunk = self._data[lo : lo + len(out)]
        out[: len(chunk)] = chunk
        return bytes(out)

    def write(self, addr: int, data: bytes) -> int:
        if not self.is_valid_offset(addr):
            return 0
        lo = addr - self.start
        count = min(len(data), self.mapped_size - lo)
        if lo + count > len(self._data):
            self._data.extend(bytes(lo + count - len(self._data)))
        self._data[lo : lo + count] = data[:count]
        return count

    # -- annotations ----------------------------------------------------------
    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self.comments[addr] = comment

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[Symbol]:
        return self.symbols.get(addr)

    def define_user_symbol(self, sym: Symbol) -> None:
        self.symbols[sym.address] = sym

    def define_auto_symbol(self, sym: Symbol) -> None:
        sym.auto = True
        self.symbols[sym.address] = sym

    def undefine_user_symbol(self, sym: Symbol) -> None:
        self.symbols.pop(sym.address, None)

    def store_metadata(self, key: str, md: Any, flags: Any = None, isAuto: Optional[bool] = None) -> None:
        self.metadata[key] = md

    def query_metadata(self, key: str) -> Any:
        return self.metadata[key]

    def remove_metadata(self, key: str) -> None:
        self.metadata.pop(key, None)

    def add_function(self, addr: int, name: Optional[str] = None) -> _Function:
        func = _Function(self, addr, name or f"sub_{addr:x}")
        self.functions.append(func)
        return func

    def get_functions_at(self, addr: int) -> List[_Function]:
        return [f for f in self.functions if f.start == addr]

    # -- tags and navigation --------------------------------------------------
    def create_tag_type(self, name: str, icon: str) -> TagType:
        tag_type = TagType(name, icon)
        self.tag_types[name] = tag_type
        return tag_type

    def get_tag_type(self, name: str) -> Optional[TagType]:
        return self.tag_types.get(name)

    def add_tag(self, addr: int, tag_type_name: str, data: str, user: bool = True) -> None:
        if tag_type_name not in self.tag_types:
            raise ValueError(f"unknown tag type {tag_type_name}")
        tag = Tag(self.tag_types[tag_type_name], data)
        self._tags.append((addr, tag))
        if not user:
            self._auto_tags.append(tag)

    @property
    def tags(self) -> List[Tuple[int, Tag]]:
        return list(self._tags)

    def get_tags(self, auto: Optional[bool] = None) -> List[Tuple[int, Tag]]:
        if auto is None:
            return list(self._tags)
        return [(a, t) for a, t in self._tags if any(t is x for x in self._auto_tags) == auto]

    def get_tags_at(self, addr: int, auto: Optional[bool] = None) -> List[Tag]:
        return [t for a, t in self._tags if a == addr]

    def remove_user_data_tag(self, addr: int, tag: Tag) -> None:
        if not any(tag is x for x in self._auto_tags):
            self._tags = [(a, t) for a, t in self._tags if not (a == addr and t is tag)]

    def remove_user_data_tags_of_type(self, addr: int, tag_type: str) -> None:
        self._tags = [(a, t) for a, t in self._tags if not (a == addr and t.type.name == tag_type)]

    def navigate(self, view_name: str, offset: int) -> bool:
        self.navigations.append((view_name, offset))
        return True

    # -- undo -----------------------------------------------------------------
    @contextlib.contextmanager
    def undoable_transaction(self) -> Iterator[None]:
        self.undo_log.append("begin")
        self._undo_depth += 1
        try:
            yield
        finally:
            self._undo_depth -= 1
            self.undo_log.append("commit")

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        self.undo_log.append("begin")
        return "undo-1"

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self.undo_log.append("commit")


BinaryView = FakeBinaryView


def make_view(data: bytes, *, view_type: str = "PE", start: int = 0, entry_point: int = 0,
              filename: str = "", mapped_size: Optional[int] = None) -> FakeBinaryView:
    """A typed view over a raw file view, like Binary Ninja opens executables."""
    raw = FakeBinaryView(data, 0, view_type="Raw", filename=filename)
    return FakeBinaryView(data, start, view_type=view_type, entry_point=entry_point, filename=filename,
                          raw=raw, mapped_size=mapped_size)


from . import interaction  # noqa: E402  (needs the enums above)

get_save_filename_input = interaction.get_save_filename_input
show_message_box = interaction.show_message_box
show_markdown_report = interaction.show_markdown_report


def _reset() -> None:
    logs.clear()
    PluginCommand.registered = []
    Settings.groups = {}
    Settings.schema = {}
    Settings.values = {}
    Settings.rejected = []
    Transform._registered = []
    BackgroundTaskThread.started = []
    interaction._reset()
    _set_ui_enabled(False)
    _set_main_thread(False)

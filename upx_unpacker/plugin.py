"""Plugin registration: commands, settings, background tasks and the transform."""

from __future__ import annotations

import json
import os
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

import binaryninja

from . import bn_adapter as adapter
from .core.errors import CancelledError, ParseError
from .core.report import detection_markdown, detection_summary, unpack_markdown, unpack_summary

_REGISTERED = False
_TRANSFORM: Optional[type] = None

GROUP = adapter.PLUGIN_KEY
TITLE = adapter.DISPLAY_NAME
_SCOPES = ["SettingsProjectScope", "SettingsResourceScope"]

MODE_DETECT = "detect"
MODE_UNPACK = "unpack"
MODE_OPEN = "open"
MODE_MARK = "mark"

#: Menu labels, also used for task titles and messages.
LABELS: Dict[str, str] = {
    MODE_DETECT: "Detect UPX",
    MODE_UNPACK: "Unpack to File",
    MODE_OPEN: "Unpack and Open",
    MODE_MARK: "Mark Original Entry Point",
}

SETTINGS: List[Tuple[str, Dict[str, Any]]] = [
    (
        adapter.SETTING_MAX_OUTPUT,
        {
            "title": "Maximum Input / Output Size (MiB)",
            "type": "number",
            "default": adapter.DEFAULT_MAX_OUTPUT_MIB,
            "minValue": 1,
            "maxValue": adapter.MAX_OUTPUT_MIB,
            "description": "Largest input file and largest decompressed payload that is accepted. Larger files are "
            "refused with an error that names this setting.",
            "ignore": _SCOPES,
        },
    ),
    (
        adapter.SETTING_VERIFY,
        {
            "title": "Verify Checksums",
            "type": "boolean",
            "default": False,
            "description": "Refuse to unpack when a stored Adler-32 checksum does not match. Otherwise a mismatch "
            "is listed in the report.",
            "ignore": _SCOPES,
        },
    ),
    (
        adapter.SETTING_SUFFIX,
        {
            "title": "Output Name Suffix",
            "type": "string",
            "default": adapter.DEFAULT_SUFFIX,
            "description": "Inserted before the file extension to form the default output name "
            "(app.exe becomes app.unpacked.exe).",
            "ignore": _SCOPES,
        },
    ),
    (
        adapter.SETTING_ANNOTATE,
        {
            "title": "Annotate View After Unpacking",
            "type": "boolean",
            "default": True,
            "description": "Unpack to File / Unpack and Open: also store the results as view metadata and add [UPX] "
            "comments, a symbol and tags at the loader and original entry points of the packed view. "
            "Detect UPX never changes the view; Mark Original Entry Point always annotates.",
            "ignore": _SCOPES,
        },
    ),
    (
        adapter.SETTING_TRANSFORM,
        {
            "title": "Register UPX Transform",
            "type": "boolean",
            "default": True,
            "description": "Register a 'UPX' decode transform (Transform menu of the hex view and "
            "binaryninja.Transform['UPX']). Takes effect after a restart.",
            "ignore": _SCOPES,
        },
    ),
]


def is_valid(bv: Any) -> bool:
    """Any non-empty view (used by Detect UPX)."""
    try:
        return bv is not None and int(getattr(bv, "length", 0) or 0) > 0
    except Exception:
        return False


def is_valid_packed(bv: Any) -> bool:
    """Views that look UPX packed (cheap, cached probe) or were detected before."""
    return is_valid(bv) and adapter.looks_packed(bv)


def is_valid_clear(bv: Any) -> bool:
    """Views in which this plugin stored metadata (also unreadable metadata, so it can be removed)."""
    return is_valid(bv) and adapter.has_state(bv)


def _ui() -> bool:
    try:
        return bool(binaryninja.core_ui_enabled())
    except Exception:
        return False


def _report(title: str, markdown: str, text: str) -> None:
    adapter.log_info(text)
    if _ui():
        try:
            binaryninja.interaction.show_markdown_report(title, markdown, text)
        except Exception:
            adapter.log_warn("could not show the report window")


def _alert(text: str) -> None:
    adapter.log_error(text)
    _message(text, icon="ErrorIcon")


def _message(text: str, icon: str = "InformationIcon") -> None:
    if not _ui():
        return
    try:
        kind = getattr(binaryninja, "MessageBoxIcon", None)
        buttons = getattr(binaryninja, "MessageBoxButtonSet", None)
        binaryninja.interaction.show_message_box(
            TITLE, text, getattr(buttons, "OKButtonSet", 0), getattr(kind, icon, 0)
        )
    except Exception:
        pass


def _on_main_thread(func: Callable[[], Any]) -> None:
    runner = getattr(binaryninja, "execute_on_main_thread", None)
    try:
        if callable(runner):
            runner(func)
        else:
            func()
    except Exception:
        adapter.log_warn("UI action failed:\n" + traceback.format_exc(limit=2))


def _view_name(bv: Any) -> str:
    path = adapter.source_path(bv)
    return adapter._split_name(path) if path else ""


class UnpackTask(binaryninja.BackgroundTaskThread):
    """Runs detection or unpacking off the UI thread."""

    def __init__(self, bv: Any, mode: str, output_path: Optional[str] = None) -> None:
        self.label = LABELS.get(mode, mode)
        super().__init__(f"{TITLE}: {self.label}", True)
        self.bv = bv
        self.mode = mode
        self.output_path = output_path
        self.info = None
        self.result = None
        self.annotation: Optional[adapter.Annotation] = None
        self.written: Optional[str] = None
        self.error: Optional[str] = None
        self.opened = False
        self._last_mib = -1

    def _should_cancel(self) -> bool:
        return bool(getattr(self, "cancelled", False))

    def _progress(self, done: int, total: int) -> None:
        mib = done >> 20
        if mib == self._last_mib:
            return
        self._last_mib = mib
        if total:
            self.progress = f"{TITLE}: {self.label} - decompressing {done / 1048576:.1f} / {total / 1048576:.1f} MiB"
        else:
            self.progress = f"{TITLE}: {self.label} - decompressing {done / 1048576:.1f} MiB"

    def run(self) -> None:
        try:
            self._work()
        except CancelledError:
            adapter.log_info(f"{self.label} cancelled")
            self.error = "cancelled"
        except (ParseError, ValueError, OSError) as exc:
            self.error = adapter.explain_error(exc)
            _alert(f"{self.label} failed: {self.error}")
        except Exception as exc:
            self.error = traceback.format_exc()
            adapter.log_error(f"{self.label} crashed:\n{self.error}")
            _alert(f"{self.label} failed unexpectedly: {type(exc).__name__}: {exc} (see the log for details)")
        finally:
            self.finish()

    def _work(self) -> None:
        name = _view_name(self.bv)
        if self.mode == MODE_DETECT:
            self.progress = f"{TITLE}: {self.label} - scanning for UPX structures"
            caps: List[str] = []
            self.info = adapter.detect_view(self.bv, should_cancel=self._should_cancel, on_cap=caps.append)
            if self.info is not None:
                adapter.remember_detection(self.bv)  # even heavily tampered files get the unpack commands
            title = f"UPX detection - {name}" if name else "UPX detection"
            _report(title, detection_markdown(self.info, name, caps), detection_summary(self.info, caps))
            return
        self.progress = f"{TITLE}: {self.label} - decompressing"
        result = adapter.unpack_view(self.bv, should_cancel=self._should_cancel, progress=self._progress)
        self.result = result
        self.info = result.info
        for message in result.issues:
            adapter.log_warn(message)
        for message in result.notes:
            adapter.log_info(message)
        if self.mode in (MODE_UNPACK, MODE_OPEN):
            if not self.output_path:
                raise ValueError("no output path was given")
            self.progress = f"{TITLE}: {self.label} - writing the output"
            if not _ui() and os.path.exists(self.output_path):
                adapter.log_info(f"overwriting existing {self.output_path}")
            self.written = adapter.write_output(self.output_path, result.data, source=adapter.source_path(self.bv))
        annotate = self.mode == MODE_MARK or adapter.setting_bool(adapter.SETTING_ANNOTATE, True)
        if annotate:
            self.annotation = adapter.annotate(self.bv, result.info, result)
        summary = unpack_summary(result, self.written)
        if not result.complete or result.filter_guessed:
            adapter.log_warn(summary)
        title = f"UPX unpack - {name}" if name else "UPX unpack"
        if not result.complete:
            title += " (INCOMPLETE)"
        elif result.filter_guessed:
            title += " (filter guessed)"
        lines = self.annotation.lines if self.annotation is not None else []
        _report(title, unpack_markdown(result, self.written, name=name, annotations=lines), summary)
        self._follow_up()

    def _follow_up(self) -> None:
        if self.mode == MODE_MARK:
            note = self.annotation
            if note is not None and note.oep_marked and note.oep_address is not None:
                address = note.oep_address
                if _ui():
                    _on_main_thread(lambda: adapter.navigate_to(self.bv, address))
            elif note is not None:
                _message(f"The original entry point was not marked: {note.oep_problem}.", "WarningIcon")
            return
        if self.written and self.mode == MODE_OPEN:
            self._open()

    def _open(self) -> None:
        path = self.written
        if not path:
            return
        if not _ui():
            adapter.log_info(f"unpacked file written to {path}; open it with binaryninja.load({path!r})")
            return

        def action() -> None:
            self.opened = adapter.open_in_ui(path)
            if not self.opened:
                adapter.log_warn(f"could not open {path} automatically; use File > Open")

        _on_main_thread(action)


def _start(task: UnpackTask) -> UnpackTask:
    task.start()
    return task


def ask_output_path(bv: Any) -> Optional[str]:
    """Ask for the output path (UI) or use the default next to the input (headless)."""
    default = adapter.default_output_path(bv)
    if not _ui():
        return default
    try:
        answer = binaryninja.interaction.get_save_filename_input("Save unpacked file as", "", default or "")
    except Exception:
        return default
    if isinstance(answer, bytes):
        answer = answer.decode("utf-8", "replace")
    return answer or None


def _unpack_command(bv: Any, mode: str) -> Optional[UnpackTask]:
    label = LABELS[mode]
    path = ask_output_path(bv)
    if not path:
        if _ui():
            adapter.log_info(f"{label} cancelled: no output path was chosen")
        else:
            adapter.log_warn(f"{label} skipped: cannot derive a default output path (the view has no file name)")
        return None
    if adapter.same_file(path, adapter.source_path(bv)):
        _alert(f"{label}: refusing to overwrite the input file; choose another name")
        return None
    return _start(UnpackTask(bv, mode, path))


def cmd_detect(bv: Any) -> Optional[UnpackTask]:
    return _start(UnpackTask(bv, MODE_DETECT))


def cmd_unpack(bv: Any) -> Optional[UnpackTask]:
    return _unpack_command(bv, MODE_UNPACK)


def cmd_unpack_open(bv: Any) -> Optional[UnpackTask]:
    return _unpack_command(bv, MODE_OPEN)


def cmd_mark(bv: Any) -> Optional[UnpackTask]:
    return _start(UnpackTask(bv, MODE_MARK))


def cmd_clear(bv: Any) -> List[str]:
    removed = adapter.clear_annotations(bv)
    if removed:
        adapter.log_info(f"removed {len(removed)} UPX Unpacker annotation(s): {', '.join(removed)}")
    else:
        adapter.log_info("no UPX Unpacker annotations were found in this view")
        _message("No UPX Unpacker annotations were found in this view.")
    return removed


COMMANDS: List[Tuple[str, str, Callable[[Any], Any], Callable[[Any], bool]]] = [
    (
        f"{TITLE}\\Detect UPX",
        "Report whether this file is UPX packed, the UPX release, method and filter, and whether it can be "
        "unpacked (read-only)",
        cmd_detect,
        is_valid,
    ),
    (
        f"{TITLE}\\Unpack to File...",
        "Decompress the UPX payload and save the rebuilt PE/ELF file",
        cmd_unpack,
        is_valid_packed,
    ),
    (
        f"{TITLE}\\Unpack and Open...",
        "Decompress the UPX payload, save the rebuilt PE/ELF file and open it in a new tab",
        cmd_unpack_open,
        is_valid_packed,
    ),
    (
        f"{TITLE}\\Mark Original Entry Point",
        "Bookmark where the original entry point will be after decompression (comment, symbol and tag in this "
        "still-packed view) and go there",
        cmd_mark,
        is_valid_packed,
    ),
    (
        f"{TITLE}\\Clear Annotations",
        "Remove the comments, symbol, tags and metadata added by UPX Unpacker (one undo step)",
        cmd_clear,
        is_valid_clear,
    ),
]


def _register_settings() -> None:
    settings = binaryninja.Settings()
    settings.register_group(GROUP, TITLE)
    for key, schema in SETTINGS:
        settings.register_setting(key, json.dumps(schema))


def _register_transform() -> Optional[type]:
    try:
        cls = adapter.make_transform_class()
        if cls is not None:
            cls.register()
        return cls
    except Exception:
        adapter.log_warn("transform registration failed:\n" + traceback.format_exc())
        return None


def register() -> bool:
    """Register commands, settings and the transform once; returns False on repeat calls."""
    global _REGISTERED, _TRANSFORM
    if _REGISTERED:
        return False
    _REGISTERED = True
    _register_settings()
    for name, description, action, validity in COMMANDS:
        binaryninja.PluginCommand.register(name, description, action, validity)
    if adapter.setting_bool(adapter.SETTING_TRANSFORM, True):
        _TRANSFORM = _register_transform()
    return True

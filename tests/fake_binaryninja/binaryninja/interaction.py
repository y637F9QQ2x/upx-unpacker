"""Fake ``binaryninja.interaction`` with scripted answers and call recording."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from . import MessageBoxButtonResult

calls: List[Tuple[Any, ...]] = []
_answers: Dict[str, List[Any]] = {}


def queue_answer(kind: str, value: Any) -> None:
    """Queue the next answer for ``kind`` (e.g. "save_filename", "message_box")."""
    _answers.setdefault(kind, []).append(value)


def _next(kind: str, default: Any) -> Any:
    pending = _answers.get(kind)
    if pending:
        return pending.pop(0)
    return default


def get_save_filename_input(prompt: str, ext: str = "", default_name: str = "") -> Any:
    calls.append(("get_save_filename_input", prompt, ext, default_name))
    return _next("save_filename", None)


def get_open_filename_input(prompt: str, ext: str = "") -> Any:
    calls.append(("get_open_filename_input", prompt, ext))
    return _next("open_filename", None)


def get_text_line_input(prompt: str, title: str) -> Any:
    calls.append(("get_text_line_input", prompt, title))
    return _next("text", None)


def get_choice_input(prompt: str, title: str, choices: List[str]) -> Any:
    calls.append(("get_choice_input", prompt, title, list(choices)))
    return _next("choice", None)


def show_message_box(title: str, text: str, buttons: int = 0, icon: int = 0) -> Any:
    calls.append(("show_message_box", title, text, buttons, icon))
    return _next("message_box", MessageBoxButtonResult.OKButton)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    calls.append(("show_markdown_report", title, contents, plaintext))


def show_plain_text_report(title: str, contents: str) -> None:
    calls.append(("show_plain_text_report", title, contents))


def _reset() -> None:
    calls.clear()
    _answers.clear()

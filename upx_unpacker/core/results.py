"""Options and result types shared by the PE and ELF unpackers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .codecs import method_name
from .detect import UPXInfo
from .errors import CancelledError
from .imports import ImportEntry
from .nrv import MAX_OUTPUT

__all__ = [
    "CancelCallback",
    "ProgressCallback",
    "Monitor",
    "UnpackOptions",
    "UnpackResult",
]

CancelCallback = Optional[Callable[[], bool]]
#: Called with ``(done, total)`` byte counts while decompressing.
ProgressCallback = Optional[Callable[[int, int], None]]


@dataclass(frozen=True)
class UnpackOptions:
    max_output: int = MAX_OUTPUT
    #: Refuse payloads whose stored Adler-32 checksums do not match.
    verify_checksums: bool = False
    max_blocks: int = 1 << 16
    rebuild_imports: bool = True


class Monitor:
    """Cancellation and progress reporting for one unpack run."""

    __slots__ = ("should_cancel", "progress", "total", "done")

    def __init__(self, should_cancel: CancelCallback = None, progress: ProgressCallback = None, total: int = 0):
        self.should_cancel = should_cancel
        self.progress = progress
        self.total = total
        self.done = 0

    def check(self) -> None:
        if self.should_cancel is not None and self.should_cancel():
            raise CancelledError("unpacking cancelled")

    def report(self, done: int) -> None:
        self.done = done
        if self.progress is not None:
            try:
                self.progress(done, max(self.total, done))
            except Exception:  # a progress sink must never break unpacking
                self.progress = None

    def advance(self, count: int) -> None:
        self.report(self.done + count)


@dataclass
class UnpackResult:
    data: bytes
    container: str
    info: UPXInfo
    #: Original entry point: an RVA for PE files, a virtual address for ELF files.
    oep: int
    image_base: int = 0
    method: int = 0
    filter_id: int = 0
    imports: List[ImportEntry] = field(default_factory=list)
    sections: List[str] = field(default_factory=list)
    #: Every message produced while unpacking (issues and notes).
    warnings: List[str] = field(default_factory=list)
    decompressed_size: int = 0
    #: Messages that mean the output differs from the original program.
    issues: List[str] = field(default_factory=list)
    #: Informational messages that do not affect the fidelity of the output.
    notes: List[str] = field(default_factory=list)
    #: Parts of the original that were rebuilt (for the report), e.g. "base relocations".
    restored: List[str] = field(default_factory=list)
    #: True when the output has the same file layout as the output of ``upx -d``.
    reference_layout: bool = False
    #: True when :attr:`filter_id` was inferred from the code because no
    #: PackHeader recorded it; the branch targets are then only as right as the guess.
    filter_guessed: bool = False

    @property
    def oep_address(self) -> int:
        return self.image_base + self.oep if self.container == "pe" else self.oep

    @property
    def oep_rva(self) -> Optional[int]:
        return self.oep if self.container == "pe" else None

    @property
    def method_name(self) -> str:
        return method_name(self.method) if self.method else "stored"

    @property
    def complete(self) -> bool:
        """False when a fidelity-affecting problem was recorded (see :attr:`issues`)."""
        return not self.issues

    def add_issue(self, message: str) -> None:
        self.issues.append(message)
        self.warnings.append(message)

    def add_note(self, message: str) -> None:
        self.notes.append(message)
        self.warnings.append(message)


class Messages:
    """Collects issues and notes before an :class:`UnpackResult` exists."""

    __slots__ = ("issues", "notes", "ordered")

    def __init__(self) -> None:
        self.issues: List[str] = []
        self.notes: List[str] = []
        self.ordered: List[str] = []

    def issue(self, message: str) -> None:
        self.issues.append(message)
        self.ordered.append(message)

    def note(self, message: str) -> None:
        self.notes.append(message)
        self.ordered.append(message)

    def apply(self, result: UnpackResult) -> UnpackResult:
        result.issues = list(self.issues)
        result.notes = list(self.notes)
        result.warnings = list(self.ordered)
        return result

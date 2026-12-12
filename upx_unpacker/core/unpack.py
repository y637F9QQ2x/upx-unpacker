"""High-level unpacking of UPX-packed PE and ELF files.

:func:`unpack` detects the container (unless a :class:`~.detect.UPXInfo` is
given) and dispatches to :mod:`.pe_unpack` or :mod:`.elf_unpack`, which
reproduce the output of ``upx -d``; see those modules for the payload
layouts.  Every fidelity-affecting problem is recorded in
:attr:`UnpackResult.issues` (and therefore :attr:`UnpackResult.complete` is
False); informational messages go to :attr:`UnpackResult.notes`.  Both are
also listed, in order, in :attr:`UnpackResult.warnings`.
"""

from __future__ import annotations

from typing import Optional

from .detect import UPXInfo, detect_upx
from .elf_unpack import unpack_elf as _unpack_elf
from .errors import NotPackedError, UnsupportedError
from .pe_unpack import unpack_pe as _unpack_pe
from .reader import BytesLike, as_bytes
from .results import CancelCallback, Monitor, ProgressCallback, UnpackOptions, UnpackResult

__all__ = ["Monitor", "UnpackOptions", "UnpackResult", "unpack", "unpack_elf", "unpack_pe"]


def unpack(
    data: BytesLike,
    options: Optional[UnpackOptions] = None,
    *,
    info: Optional[UPXInfo] = None,
    should_cancel: CancelCallback = None,
    progress: ProgressCallback = None,
) -> UnpackResult:
    """Detect (unless *info* is given) and unpack a UPX-packed PE or ELF file.

    *should_cancel* is polled regularly; returning True raises
    :class:`~.errors.CancelledError`.  *progress* receives ``(done, total)``
    byte counts of decompressed data.
    """
    buf = as_bytes(data)
    opts = options or UnpackOptions()
    if info is None:
        info = detect_upx(buf, should_cancel=should_cancel)
    if info is None:
        raise NotPackedError("no UPX structures were found")
    monitor = Monitor(should_cancel, progress)
    if info.is_pe:
        return _unpack_pe(buf, info, opts, monitor)
    if info.is_elf:
        return _unpack_elf(buf, info, opts, monitor)
    raise UnsupportedError(f"UPX format {info.format_name} is not supported (PE and ELF only)")


def unpack_pe(
    buf: bytes, info: UPXInfo, opts: Optional[UnpackOptions] = None, should_cancel: CancelCallback = None
) -> UnpackResult:
    """Unpack a PE file described by *info* (see :mod:`.pe_unpack`)."""
    return _unpack_pe(as_bytes(buf), info, opts or UnpackOptions(), Monitor(should_cancel))


def unpack_elf(
    buf: bytes, info: UPXInfo, opts: Optional[UnpackOptions] = None, should_cancel: CancelCallback = None
) -> UnpackResult:
    """Unpack an ELF file described by *info* (see :mod:`.elf_unpack`)."""
    return _unpack_elf(as_bytes(buf), info, opts or UnpackOptions(), Monitor(should_cancel))

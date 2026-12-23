from __future__ import annotations

import dataclasses
import functools
import json
import os

import pytest

import _elf_builder as eb
import _pe_builder as pb
import binaryninja as bn
from _samples import code_bytes, elf_sample, packed_elf, packed_pe, pe_sample
from upx_unpacker import bn_adapter as A
from upx_unpacker.core.elf import parse_elf_header
from upx_unpacker.core.errors import CancelledError, LimitError, NotPackedError
from upx_unpacker.core.unpack import unpack


def pe_view(data=None, filename="C:/samples/packed.exe", start=None):
    data = packed_pe(False, 8, 0x26).data if data is None else data
    base = pe_sample(False).image_base if start is None else start
    return bn.make_view(data, view_type="PE", start=base, entry_point=base + 0x9000, filename=filename,
                        mapped_size=0x40000)


def test_read_file_bytes_prefers_the_raw_view():
    view = pe_view()
    view.write(view.start, b"XXXX")  # the typed view differs from the file
    assert A.read_file_bytes(view)[:2] == b"MZ"
    parent_only = bn.FakeBinaryView(b"typed", view_type="PE", raw=bn.FakeBinaryView(b"raw bytes"))
    parent_only.file.raw = None
    assert A.read_file_bytes(parent_only) == b"raw bytes"
    plain = bn.FakeBinaryView(b"plain")
    assert A.read_file_bytes(plain) == b"plain"
    assert A.read_file_bytes(bn.FakeBinaryView(b"")) == b""
    with pytest.raises(LimitError):
        A.read_file_bytes(plain, limit=2)


def test_paths(plugin):
    view = pe_view(filename="C:/samples/packed.exe")
    assert A.source_path(view) == "C:/samples/packed.exe"
    assert A.default_output_path(view) == "C:/samples/packed.unpacked.exe"  # the extension is kept
    assert A.default_output_path(view, ".out") == "C:/samples/packed.out.exe"
    bn.Settings().set_string(A.SETTING_SUFFIX, ".clean")
    assert A.default_output_path(view) == "C:/samples/packed.clean.exe"
    assert A.default_output_path(pe_view(filename="/bin/tool")) == "/bin/tool.clean"
    assert A.default_output_path(pe_view(filename="/x/.hidden")) == "/x/.hidden.clean"
    assert A.default_output_path(pe_view(filename="lib.so")) == "lib.clean.so"
    db = pe_view(filename="C:/samples/packed.exe.bndb")
    db.file.original_filename = ""
    assert A.source_path(db) == "C:/samples/packed.exe"
    db.file.original_filename = "D:/orig/packed.exe"
    assert A.source_path(db) == "D:/orig/packed.exe"
    assert A.default_output_path(pe_view(filename="")) is None


def test_paths_recorded_on_another_os(plugin, tmp_path):
    # A database created on Windows and opened elsewhere (or the other way round): the recorded
    # input directory does not exist here, so the output goes next to the database.
    view = pe_view(filename=str(tmp_path / "sample.exe.bndb"))
    view.file.original_filename = "C:\\nonexistent-upx-dir\\sample.exe"
    assert A.default_output_path(view) == os.path.join(str(tmp_path), "sample.unpacked.exe")
    assert plugin._view_name(view) == "sample.exe"
    posix = pe_view(filename=str(tmp_path / "tool.bndb"))
    posix.file.original_filename = "/nonexistent-upx-dir/tool"
    assert A.default_output_path(posix) == os.path.join(str(tmp_path), "tool.unpacked")
    assert plugin._view_name(posix) == "tool"
    # Neither directory exists: the recorded path is kept as it is.
    gone = pe_view(filename="C:\\nonexistent-upx-dir\\db\\x.bndb")
    gone.file.original_filename = "C:\\nonexistent-upx-dir\\x.dll"
    assert A.default_output_path(gone) == "C:\\nonexistent-upx-dir\\x.unpacked.dll"


def test_options_from_settings(plugin):
    opts = A.get_options()
    assert opts.max_output == 256 * 1024 * 1024 and opts.verify_checksums is False
    bn.Settings().set_integer(A.SETTING_MAX_OUTPUT, 5000)
    bn.Settings().set_bool(A.SETTING_VERIFY, True)
    opts = A.get_options()
    assert opts.max_output == A.MAX_OUTPUT_MIB * 1024 * 1024 and opts.verify_checksums is True


def test_output_limit_stays_within_the_suite_cap(plugin):
    assert A.MAX_OUTPUT_MIB == 256
    assert bn.Settings.schema[A.SETTING_MAX_OUTPUT]["maxValue"] == 256
    bn.Settings().set_integer(A.SETTING_MAX_OUTPUT, 2048)
    assert A.get_options().max_output == 256 * 1024 * 1024


def test_options_without_registered_settings_use_defaults():
    assert A.get_options().max_output == A.DEFAULT_MAX_OUTPUT_MIB * 1024 * 1024
    assert A.setting_str(A.SETTING_SUFFIX, ".x") == ".x"
    assert A.setting_bool(A.SETTING_ANNOTATE, True) is True


def test_detect_and_unpack_views():
    info = A.detect_view(pe_view())
    assert info is not None and info.is_pe and info.method == 8
    assert A.detect_view(pe_view(pe_sample(False).data)) is None
    result = A.unpack_view(pe_view())
    assert result.oep == pe_sample(False).entry and result.data[:2] == b"MZ"
    with pytest.raises(NotPackedError):
        A.unpack_view(pe_view(pe_sample(False).data))


def test_annotate_pe_view_and_state():
    view = pe_view()
    result = A.unpack_view(view)
    actions = A.annotate_view(view, result.info, result)
    assert actions == ["metadata", "entry-comment", "oep-comment", "oep-symbol"]
    oep = view.start + result.oep
    assert view.get_comment_at(oep).startswith(A.COMMENT_PREFIX)
    assert view.get_comment_at(view.entry_point).startswith("[UPX] UPX loader entry (win32/pe, NRV2E_LE32)")
    symbol = view.get_symbol_at(oep)
    # The packed view holds no code at the OEP yet: a data label, not a function symbol.
    assert symbol.name == A.OEP_SYMBOL and symbol.type == bn.SymbolType.DataSymbol
    assert "still packed" in view.get_comment_at(oep)
    assert [t.type.name for _, t in view.tags] == [A.TAG_TYPE, A.TAG_TYPE]
    assert view.undo_log == ["begin", "commit"]
    state = A.load_state(view)
    assert state["version"] == A.STATE_VERSION
    assert state["unpack"]["oep_address"] == result.oep_address and state["detection"]["method"] == 8
    json.loads(view.query_metadata(A.STATE_KEY))
    # A second run refreshes its own comments; the (now user-defined) symbol is left alone.
    assert A.annotate_view(view, result.info, result) == ["metadata", "entry-comment", "oep-comment"]
    assert view.get_symbol_at(oep).name == A.OEP_SYMBOL


def test_annotate_never_overwrites_user_names_or_comments():
    view = pe_view()
    result = A.unpack_view(view)
    oep = view.start + result.oep
    view.set_comment_at(oep, "my analysis note")
    view.set_comment_at(view.entry_point, "stub notes")
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, oep, "real_main"))
    assert A.annotate_view(view, result.info, result) == ["metadata"]
    assert view.get_comment_at(oep) == "my analysis note"
    assert view.get_symbol_at(oep).name == "real_main"
    auto = pe_view()
    auto.define_auto_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, oep, "sub_auto"))
    auto.add_function(oep)
    assert "oep-symbol" in A.annotate_view(auto, result.info, result)
    assert auto.get_symbol_at(oep).name == A.OEP_SYMBOL
    assert auto.get_symbol_at(oep).type == bn.SymbolType.FunctionSymbol  # a function exists there


def test_annotate_detection_only_and_unmapped_oep():
    view = pe_view()
    info = A.detect_view(view)
    assert A.annotate_view(view, info) == ["metadata", "entry-comment"]
    result = unpack(packed_elf(True, False, 8, 0x49).data)
    elf_view = bn.make_view(packed_elf(True, False, 8, 0x49).data, view_type="ELF", start=0x800000,
                            entry_point=0x800078, filename="/tmp/a.elf")
    # The synthetic packed file loads at 0x800000 and its OEP (0x4000c0) lies below that mapping.
    assert A.original_entry_address(elf_view, result) is None
    assert A.annotate_view(elf_view, result.info, result) == ["metadata", "entry-comment"]
    assert elf_sample(True, False).entry == result.oep < elf_view.start


@functools.lru_cache(maxsize=None)
def packed_elf_at(base):
    """``(original entry, packed file)``: an ELF linked at *base* (0: a PIE), packed at the same base like real UPX output."""
    built = eb.build_elf(
        [(code_bytes(31, 3000), eb.PF_R | eb.PF_X), (b"elf data " * 50, eb.PF_R | eb.PF_W)],
        0x40,
        base=base,
        e_type=3 if base == 0 else 2,
    )
    return built.entry, eb.pack_elf(built.data, 8, filter_id=0x49, packed_base=base).data


def elf_view(data, start, view_type="ELF"):
    """A typed view mapping 1 MiB from *start* (enough to cover the original entry points)."""
    return bn.make_view(data, view_type=view_type, start=start, mapped_size=0x100000)


def test_original_entry_address_for_rebased_and_raw_views():
    result = A.unpack_view(pe_view())
    rebased = pe_view(start=0x10000000)
    assert A.original_entry_address(rebased, result) == 0x10000000 + result.oep
    # A Raw view has file offsets, not load addresses: image_base + RVA there is unrelated data.
    raw = bn.FakeBinaryView(packed_pe(False, 8, 0x26).data, 0x400000, view_type="Raw", mapped_size=0x40000)
    assert raw.is_valid_offset(result.image_base + result.oep)
    assert A.original_entry_address(raw, result) is None
    assert A.original_entry_address(pe_view(start=None), result) == result.oep_address


def test_original_entry_address_of_elf_views_follows_the_load_base():
    exe_entry, exe = packed_elf_at(0x400000)
    exe_result = unpack(exe)
    assert exe_result.oep == exe_entry and 0x400000 < exe_entry < 0x401000
    assert A.original_entry_address(elf_view(exe, 0x400000), exe_result) == exe_entry
    # Rebased by +0x10000000: the OEP moves with the image.
    assert A.original_entry_address(elf_view(exe, 0x10400000), exe_result) == 0x10000000 + exe_entry
    pie_entry, pie = packed_elf_at(0)
    pie_result = unpack(pie)
    assert pie_result.oep == pie_entry and 0 < pie_entry < 0x1000
    assert A.original_entry_address(elf_view(pie, 0), pie_result) == pie_entry
    # Binary Ninja 6 loads a PIE at 0x400000 (its ELF view starts there).
    assert A.original_entry_address(elf_view(pie, 0x400000), pie_result) == 0x400000 + pie_entry
    assert A.original_entry_address(elf_view(pie, 0x555555554000), pie_result) == 0x555555554000 + pie_entry
    # In the Raw view the OEP is a valid *file offset*, but nothing is loaded there.
    raw = elf_view(pie, 0, view_type="Raw")
    assert raw.is_valid_offset(pie_entry)
    assert A.original_entry_address(raw, pie_result) is None
    assert A.original_entry_address(elf_view(pie, 0, view_type="PE"), pie_result) is None
    # Rebased down to 0, and an OEP below the link base that would land at a negative address.
    assert A.original_entry_address(elf_view(exe, 0), exe_result) == exe_entry - 0x400000
    assert A.original_entry_address(elf_view(exe, 0), dataclasses.replace(exe_result, oep=0x100)) is None


def test_original_entry_address_needs_a_readable_elf_header():
    _, exe = packed_elf_at(0x400000)
    result = unpack(exe)
    broken = elf_view(b"ELF" + bytes(60), 0x400000)  # no class/encoding: unparsable header
    assert A.original_entry_address(broken, result) is None
    no_load = bytearray(exe)
    header = parse_elf_header(exe)
    for index in range(header.e_phnum):  # turn every PT_LOAD into PT_NULL
        at = header.e_phoff + index * header.e_phentsize
        if no_load[at] == 1:
            no_load[at] = 0
    assert A.original_entry_address(elf_view(bytes(no_load), 0x400000), result) is None

    class Closed(bn.FakeBinaryView):
        def read(self, addr, length):
            raise RuntimeError("view closed")

    closed = elf_view(exe, 0x400000)
    closed.file.raw = Closed(exe)
    assert A.original_entry_address(closed, result) is None
    startless = elf_view(exe, 0x400000)
    startless.start = None
    assert A.original_entry_address(startless, result) is None


def test_mark_oep_in_a_raw_elf_view_reports_not_mapped():
    entry, pie = packed_elf_at(0)
    result = unpack(pie)
    raw = elf_view(pie, 0, view_type="Raw")
    note = A.annotate(raw, result.info, result)
    assert not note.oep_marked and note.oep_address is None
    assert "not mapped in this Raw view (only the ELF view has load addresses)" in note.oep_problem
    assert not raw.get_comment_at(entry) and raw.get_symbol_at(entry) is None
    typed = elf_view(pie, 0x555555554000)
    note = A.annotate(typed, result.info, result)
    assert note.oep_marked and note.oep_address == 0x555555554000 + entry
    assert typed.get_symbol_at(0x555555554000 + entry).name == A.OEP_SYMBOL

    class Broken(bn.FakeBinaryView):
        def is_valid_offset(self, addr):
            raise RuntimeError("view closed")

    assert A.original_entry_address(Broken(b"x"), result) is None


def test_annotation_survives_failing_lookups():
    class Flaky(bn.FakeBinaryView):
        def get_comment_at(self, addr):
            raise RuntimeError("no comment API")

        def get_symbol_at(self, addr, namespace=None):
            raise RuntimeError("no symbol API")

    result = A.unpack_view(pe_view())
    base = pe_sample(False).image_base
    view = Flaky(packed_pe(False, 8, 0x26).data, base, view_type="PE", entry_point=base + 0x9000, mapped_size=0x40000)
    assert A.annotate_view(view, result.info, result) == ["metadata", "entry-comment", "oep-comment", "oep-symbol"]


def test_undo_fallback_without_transactions():
    class Legacy(bn.FakeBinaryView):
        undoable_transaction = None

    view = Legacy(b"\x00" * 16)
    with A.undo_group(view):
        view.set_comment_at(0, "x")
    assert view.undo_log == ["begin", "commit"]

    class TokenLess(Legacy):
        def begin_undo_actions(self):
            self.undo_log.append("begin")
            return None

        def commit_undo_actions(self):
            self.undo_log.append("commit-no-token")

    view = TokenLess(b"\x00")
    with A.undo_group(view):
        pass
    assert view.undo_log == ["begin", "commit-no-token"]


def test_load_state_tolerates_bad_metadata():
    view = bn.FakeBinaryView(b"x")
    assert A.load_state(view) is None
    view.store_metadata(A.STATE_KEY, "{not json")
    assert A.load_state(view) is None
    view.store_metadata(A.STATE_KEY, json.dumps({"version": 99}))
    assert A.load_state(view) is None
    view.store_metadata(A.STATE_KEY, json.dumps([1, 2]))
    assert A.load_state(view) is None
    view.store_metadata(A.STATE_KEY, {"version": A.STATE_VERSION, "detection": {}})
    assert A.load_state(view) == {"version": A.STATE_VERSION, "detection": {}}
    view.store_metadata(A.STATE_KEY, "[" * 100000 + "]" * 100000)  # RecursionError in json.loads
    assert A.load_state(view) is None
    view.store_metadata(A.STATE_KEY, '{"version": 1, "pad": "' + "x" * (5 << 20) + '"}')  # far too large
    assert A.load_state(view) is None
    assert A.has_state(view) and not A.has_state(bn.FakeBinaryView(b"x"))

    class Exploding(bn.FakeBinaryView):
        def query_metadata(self, key):
            raise RuntimeError("corrupt database")

    assert A.load_state(Exploding(b"x")) is None
    assert A.has_state(Exploding(b"x")) is False


def test_write_output(tmp_path):
    target = tmp_path / "out.bin"
    assert A.write_output(str(target), b"payload") == str(target)
    assert target.read_bytes() == b"payload"
    A.write_output(str(target), b"again")
    assert target.read_bytes() == b"again"
    with pytest.raises(ValueError):
        A.write_output(str(target), b"x", source=str(target))
    with pytest.raises(OSError):
        A.write_output(str(tmp_path / "missing" / "out.bin"), b"x")
    assert sorted(os.listdir(tmp_path)) == ["out.bin"]  # no temporary files left behind


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_write_output_keeps_the_permission_bits(tmp_path):
    # The temporary file is created 0600; an unpacked executable must stay
    # executable (as with upx -d) instead of failing with "Permission denied".
    source = tmp_path / "app"
    source.write_bytes(b"packed")
    os.chmod(source, 0o4755)  # setuid is never copied
    target = tmp_path / "app.unpacked"
    A.write_output(str(target), b"unpacked", source=str(source))
    assert os.stat(target).st_mode & 0o7777 == 0o755
    os.chmod(target, 0o750)
    A.write_output(str(target), b"again", source=str(source))  # an overwritten file keeps its own mode
    assert os.stat(target).st_mode & 0o7777 == 0o750
    alone = tmp_path / "alone.bin"
    A.write_output(str(alone), b"x", source=str(tmp_path / "gone"))  # nothing to copy: stays private
    assert os.stat(alone).st_mode & 0o777 == 0o600


def test_output_mode_is_left_alone_on_windows(tmp_path, monkeypatch):
    source = tmp_path / "app.exe"
    source.write_bytes(b"x")
    monkeypatch.setattr(A.os, "name", "nt")
    assert A._output_mode(str(tmp_path / "out.exe"), str(source)) is None
    monkeypatch.undo()
    expected = None if os.name == "nt" else os.stat(source).st_mode & 0o777
    assert A._output_mode(str(tmp_path / "out.exe"), str(source)) == expected
    assert A._output_mode(str(tmp_path / "out.exe"), None) is None


def test_write_output_cleans_up_on_failure(tmp_path, monkeypatch):
    def failing_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(A.os, "replace", failing_replace)
    with pytest.raises(OSError):
        A.write_output(str(tmp_path / "out.bin"), b"x")
    assert os.listdir(tmp_path) == []


def test_transform_class():
    cls = A.make_transform_class()
    assert cls is not None and issubclass(cls, bn.Transform)
    assert cls.name == "UPX" and cls.transform_type == bn.TransformType.DecodeTransform
    transform = cls()
    assert transform.decode(packed_pe(False, 8, 0x26).data) == unpack(packed_pe(False, 8, 0x26).data).data
    assert transform.decode(b"not packed") is None
    assert any("transform failed" in message for _, message in bn.logs)

    def boom():
        raise RuntimeError("bad options")

    crashing = A.make_transform_class(boom)()
    assert crashing.decode(packed_pe(False, 8, 0x26).data) is None
    assert any("transform crashed" in message for level, message in bn.logs if level == "error")


def test_transform_warns_about_a_guessed_filter():
    packed = pb.pack_pe(pe_sample(False).data, 8, 0x26, strip_packheader=True).data
    out = A.make_transform_class()().decode(packed)
    assert out == unpack(packed).data == unpack(packed_pe(False, 8, 0x26).data).data
    assert any("filter guessed from the code (0x26" in message for level, message in bn.logs if level == "warn")


def test_transform_refuses_input_above_the_limit(plugin):
    bn.Settings().set_integer(A.SETTING_MAX_OUTPUT, 1)
    transform = A.make_transform_class()()
    assert transform.decode(bytes(2 << 20)) is None
    assert any("transform skipped" in message and A.SETTING_MAX_OUTPUT in message
               for level, message in bn.logs if level == "warn")
    packed = packed_pe(False, 8, 0x26).data
    assert len(packed) < 1 << 20
    assert transform.decode(packed) == unpack(packed).data


def test_transform_cancellation_is_logged(monkeypatch):
    def cancelled(*args, **kwargs):
        raise CancelledError("stop")

    monkeypatch.setattr(A, "unpack", cancelled)
    assert A.make_transform_class()().decode(packed_pe(False, 8, 0x26).data) is None
    assert any("transform cancelled" in message for _, message in bn.logs)
    assert not any("crashed" in message for _, message in bn.logs)


def test_transform_stops_at_its_time_limit(monkeypatch):
    # Binary Ninja runs a Transform synchronously and cannot cancel it, so on
    # the UI thread the transform passes unpack() a deadline instead of no
    # cancel hook at all.
    bn._set_ui_enabled(True)
    bn._set_main_thread(True)
    hooks = []

    def slow(data, opts=None, *, should_cancel=None, **kwargs):
        hooks.append(should_cancel)
        assert should_cancel is not None and not should_cancel()  # within the limit
        monkeypatch.setattr(A, "TRANSFORM_TIME_LIMIT", -1.0)
        clock = A.time.monotonic
        monkeypatch.setattr(A.time, "monotonic", lambda: clock() + 3600.0)  # an hour later
        if should_cancel():
            raise CancelledError("unpacking cancelled")
        return unpack(data, opts)  # pragma: no cover - the deadline has passed

    monkeypatch.setattr(A, "unpack", slow)
    assert A.make_transform_class()().decode(packed_pe(False, 8, 0x26).data) is None
    assert len(hooks) == 1
    assert any("transform cancelled" in message and "Unpack to File" in message
               for level, message in bn.logs if level == "warn")
    monkeypatch.undo()
    assert 0 < A.TRANSFORM_TIME_LIMIT <= 60
    seen = []
    real = A.unpack
    monkeypatch.setattr(A, "unpack", lambda data, opts=None, **kw: seen.append(kw.get("should_cancel")) or real(data, opts, **kw))
    packed = packed_pe(False, 8, 0x26).data
    assert A.make_transform_class()().decode(packed) == unpack(packed).data and callable(seen[0])


@pytest.mark.parametrize("ui,main", [(False, False), (False, True), (True, False)])
def test_transform_off_the_ui_thread_has_no_time_limit(monkeypatch, ui, main):
    # Headless scripts and background threads can run a long, valid unpack
    # (e.g. an 80 MiB image) to the end, as before; only the UI thread is limited.
    bn._set_ui_enabled(ui)
    bn._set_main_thread(main)
    monkeypatch.setattr(A, "TRANSFORM_TIME_LIMIT", -1.0)  # any deadline would already have passed
    seen = []
    real = A.unpack
    monkeypatch.setattr(A, "unpack", lambda data, opts=None, **kw: seen.append(kw.get("should_cancel")) or real(data, opts, **kw))
    packed = packed_pe(False, 8, 0x26).data
    assert A.make_transform_class()().decode(packed) == unpack(packed).data
    assert seen == [None]
    assert not any("transform cancelled" in message for _, message in bn.logs)


def test_on_ui_thread_detection(monkeypatch):
    assert A._on_ui_thread() is False  # headless
    bn._set_ui_enabled(True)
    assert A._on_ui_thread() is False  # UI, but a background thread
    bn._set_main_thread(True)
    assert A._on_ui_thread() is True

    def broken():
        raise RuntimeError("no core")

    monkeypatch.setattr(bn, "is_main_thread", broken)
    assert A._on_ui_thread() is True  # cannot tell: protect the UI
    monkeypatch.delattr(bn, "is_main_thread")
    assert A._on_ui_thread() is True
    monkeypatch.setattr(bn, "core_ui_enabled", broken)
    assert A._on_ui_thread() is False


def test_transform_unavailable(monkeypatch):
    monkeypatch.delattr(bn, "Transform")
    assert A.make_transform_class() is None


def test_detection_caps_are_logged_as_warnings():
    noise = b"UPX!" * 1100
    info = A.detect_view(pe_view(packed_pe(False, 8, 0x26).data + noise))
    assert info is not None and "magic-scan-capped" in info.evidence
    warnings = [message for level, message in bn.logs if level == "warn"]
    assert any("detection: at least 1024 UPX! markers" in message for message in warnings)
    bn.logs.clear()
    A.unpack_view(pe_view(packed_pe(False, 8, 0x26).data + noise))
    assert any("at least 1024 UPX! markers" in message for level, message in bn.logs if level == "warn")
    bn.logs.clear()
    assert A.detect_view(pe_view()) is not None
    assert not any("detection:" in message for level, message in bn.logs if level == "warn")


def test_embedded_packed_file_is_not_unpacked_by_the_view_commands():
    from upx_unpacker.core.errors import UnsupportedError

    data = pe_sample(True).data + packed_pe(False, 8, 0x26).data
    info = A.detect_view(pe_view(data))
    assert info is not None and info.embedded and not info.unpackable
    with pytest.raises(UnsupportedError, match="embedded"):
        A.unpack_view(pe_view(data))


def test_detection_caps_of_a_scan_that_found_nothing_are_logged_and_reported():
    noise = b"UPX!" * 1100
    caps = []
    assert A.detect_view(pe_view(pe_sample(False).data + noise), on_cap=caps.append) is None
    assert caps == ["magic-scan-capped"]
    warnings = [message for level, message in bn.logs if level == "warn"]
    assert any("detection found nothing, but at least 1024 UPX! markers" in message for message in warnings)
    bn.logs.clear()
    assert A.detect_view(pe_view(pe_sample(False).data + noise)) is None  # logged without a hook too
    assert any("found nothing" in message for level, message in bn.logs if level == "warn")
    with pytest.raises(NotPackedError, match="scan stopped early: at least 1024 UPX! markers"):
        A.unpack_view(pe_view(pe_sample(False).data + noise))
    with pytest.raises(NotPackedError) as excinfo:
        A.unpack_view(pe_view(pe_sample(False).data))
    assert "stopped early" not in str(excinfo.value)

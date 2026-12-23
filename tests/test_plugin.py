from __future__ import annotations

import sys
import types

import pytest

import _pe_builder as pb
import binaryninja as bn
from _samples import packed_pe, pe_sample
from upx_unpacker import bn_adapter as A
from upx_unpacker.core.errors import CancelledError, LimitError
from upx_unpacker.core.unpack import unpack
from upx_unpacker.plugin import SETTINGS


def packed_view(tmp_path, data=None, name="packed.exe"):
    data = packed_pe(False, 8, 0x26).data if data is None else data
    path = tmp_path / name
    path.write_bytes(data)
    base = pe_sample(False).image_base
    return bn.make_view(data, view_type="PE", start=base, entry_point=base + 0x9000, filename=str(path),
                        mapped_size=0x40000)


def reports():
    return [c for c in bn.interaction.calls if c[0] == "show_markdown_report"]


def boxes():
    return [c for c in bn.interaction.calls if c[0] == "show_message_box"]


@pytest.fixture
def fake_ui(monkeypatch):
    """A stand-in ``binaryninjaui`` that records opened files."""
    opened = []

    class Context:
        def openFilename(self, path):
            opened.append(path)
            return True

    module = types.SimpleNamespace(UIContext=types.SimpleNamespace(activeContext=lambda: Context()))
    monkeypatch.setitem(sys.modules, "binaryninjaui", module)
    return opened


def test_is_valid(plugin, tmp_path):
    assert plugin.is_valid(None) is False
    assert plugin.is_valid(bn.FakeBinaryView(b"")) is False
    assert plugin.is_valid(bn.FakeBinaryView(b"x")) is True

    class Broken:
        @property
        def length(self):
            raise RuntimeError("closed")

    assert plugin.is_valid(Broken()) is False
    assert plugin.is_valid_packed(packed_view(tmp_path)) is True
    assert plugin.is_valid_packed(packed_view(tmp_path, pe_sample(False).data, "clean.exe")) is False
    assert plugin.is_valid_clear(packed_view(tmp_path)) is False


def test_detect_headless_is_read_only(plugin, tmp_path):
    view = packed_view(tmp_path)
    task = plugin.cmd_detect(view)
    assert task.finished and task.error is None and task.info.is_pe
    assert A.load_state(view) is None and view.comments == {}  # Detect never changes the view
    assert any("UPX 4.2.4-packed PE" in message and "can be unpacked" in message for _, message in bn.logs)
    assert not reports()
    assert task.label == "Detect UPX" and task.progress.startswith("UPX Unpacker: Detect UPX")


def test_detect_ui_report_and_clean_file(plugin, tmp_path):
    bn._set_ui_enabled(True)
    view = packed_view(tmp_path)
    plugin.cmd_detect(view)
    title, markdown = reports()[0][1], reports()[0][2]
    assert title == "UPX detection - packed.exe" and "| Method | NRV2E_LE32 |" in markdown
    assert "| Can be unpacked | yes |" in markdown and "| Packed by | UPX 4.2.4 |" in markdown
    assert "PackHeader checksum is valid" in markdown  # evidence in plain words
    clean = packed_view(tmp_path, pe_sample(False).data, "clean.exe")
    task = plugin.cmd_detect(clean)
    assert task.info is None and A.load_state(clean) is None
    assert any(message.endswith("No UPX packing detected.") for _, message in bn.logs)


def test_detect_unlocks_the_unpack_commands_for_disguised_files(plugin, tmp_path):
    data = pb.pack_pe(pe_sample(False).data, 8, 0x26, wipe_magic=True).data
    data = data.replace(b"UPX0", b".bss").replace(b"UPX1", b".txt").replace(b"UPX2", b".dat")
    view = packed_view(tmp_path, data, "disguised.exe")
    assert plugin.is_valid_packed(view) is False  # no marker left for the cheap probe
    task = plugin.cmd_detect(view)
    assert task.info is not None and plugin.is_valid_packed(view) is True
    assert plugin.cmd_mark(view).result.complete


def test_detect_ignores_the_annotation_setting(plugin, tmp_path):
    bn.Settings().set_bool(A.SETTING_ANNOTATE, True)
    view = packed_view(tmp_path)
    plugin.cmd_detect(view)
    assert A.load_state(view) is None


def test_unpack_headless_writes_default_path(plugin, tmp_path):
    view = packed_view(tmp_path)
    task = plugin.cmd_unpack(view)
    target = tmp_path / "packed.unpacked.exe"
    assert task.error is None and task.written == str(target)
    assert target.read_bytes() == unpack(packed_pe(False, 8, 0x26).data).data
    assert A.load_state(view)["unpack"]["oep"] == pe_sample(False).entry
    assert view.get_symbol_at(view.start + pe_sample(False).entry).name == A.OEP_SYMBOL
    again = plugin.cmd_unpack(view)
    assert again.written == str(target)
    assert any("overwriting existing" in m for level, m in bn.logs if level == "info")
    assert any("binaryninja.load" in m for _, m in bn.logs) is False  # only Unpack and Open suggests it


def test_unpack_respects_the_annotation_setting(plugin, tmp_path):
    bn.Settings().set_bool(A.SETTING_ANNOTATE, False)
    view = packed_view(tmp_path)
    task = plugin.cmd_unpack(view)
    assert task.written and A.load_state(view) is None and task.annotation is None


def test_unpack_ui_prompts_for_a_path(plugin, tmp_path, fake_ui):
    bn._set_ui_enabled(True)
    view = packed_view(tmp_path)
    chosen = tmp_path / "chosen.exe"
    bn.interaction.queue_answer("save_filename", str(chosen).encode())
    task = plugin.cmd_unpack(view)
    prompt = [c for c in bn.interaction.calls if c[0] == "get_save_filename_input"][0]
    assert prompt[3] == str(tmp_path / "packed.unpacked.exe")
    assert task.written == str(chosen) and chosen.read_bytes()[:2] == b"MZ"
    title, markdown = reports()[-1][1], reports()[-1][2]
    assert title == "UPX unpack - packed.exe" and "## Changes to this view" in markdown
    assert f"| Written to | `{chosen}` |" in markdown
    assert boxes() == [] and fake_ui == [] and task.opened is False  # no extra dialog: Unpack and Open opens
    assert plugin.cmd_unpack(view) is None  # dialog cancelled (no queued answer)
    assert any("cancelled: no output path was chosen" in message for level, message in bn.logs if level == "info")


def test_unpack_and_open(plugin, tmp_path, fake_ui):
    bn._set_ui_enabled(True)
    view = packed_view(tmp_path)
    bn.interaction.queue_answer("save_filename", str(tmp_path / "opened.exe"))
    task = plugin.cmd_unpack_open(view)
    assert task.label == "Unpack and Open" and fake_ui == [str(tmp_path / "opened.exe")] and task.opened
    assert not [b for b in boxes() if "Open it" in b[2]]  # no question: the command opens directly


def test_unpack_and_open_without_ui_support(plugin, tmp_path, monkeypatch):
    view = packed_view(tmp_path)
    task = plugin.cmd_unpack_open(view)  # headless: writes and explains how to open it
    assert task.written and any("binaryninja.load(" in m for _, m in bn.logs)
    bn._set_ui_enabled(True)
    monkeypatch.setitem(sys.modules, "binaryninjaui", None)
    bn.interaction.queue_answer("save_filename", str(tmp_path / "x.exe"))
    task = plugin.cmd_unpack_open(view)
    assert task.opened is False and any("could not open" in m for level, m in bn.logs if level == "warn")


def test_unpack_failures_are_reported(plugin, tmp_path):
    bn._set_ui_enabled(True)
    clean = packed_view(tmp_path, pe_sample(False).data, "clean.exe")
    bn.interaction.queue_answer("save_filename", str(tmp_path / "x.out"))
    task = plugin.cmd_unpack(clean)
    assert task.finished and "no UPX structures" in task.error
    assert boxes() and "Unpack to File failed: no UPX structures" in boxes()[-1][2]
    view = packed_view(tmp_path)
    bn.interaction.queue_answer("save_filename", view.file.filename)
    assert plugin.cmd_unpack(view) is None  # refused before any work is done
    assert "refusing to overwrite the input file" in boxes()[-1][2]
    no_path = plugin.UnpackTask(view, "unpack", None)
    no_path.start()
    assert "no output path" in no_path.error


def test_limit_errors_name_the_setting(plugin, tmp_path, monkeypatch):
    def too_big(*args, **kwargs):
        raise LimitError("file of 9 bytes exceeds the configured limit of 2 bytes")

    monkeypatch.setattr(A, "unpack_view", too_big)
    task = plugin.cmd_mark(packed_view(tmp_path))
    assert "upx_unpacker.maxOutputMiB" in task.error


def test_headless_without_filename(plugin):
    view = bn.make_view(packed_pe(False, 8, 0x26).data, filename="")
    assert plugin.cmd_unpack(view) is None
    assert any("cannot derive a default output path" in m for level, m in bn.logs if level == "warn")


def test_unpack_messages_are_logged_by_severity(plugin, tmp_path):
    stripped = pb.pack_pe(pe_sample(False).data, 5, 0, strip_packheader=True).data
    task = plugin.cmd_mark(packed_view(tmp_path, stripped, "stripped.exe"))
    assert task.error is None and task.result.warnings
    assert any("PackHeader not found" in message for level, message in bn.logs if level == "info")
    assert any("filter information unavailable" in message for level, message in bn.logs if level == "warn")
    assert any("INCOMPLETE" in message for level, message in bn.logs if level == "warn")


def test_incomplete_results_are_flagged_in_the_report(plugin, tmp_path):
    bn._set_ui_enabled(True)
    packed = bytearray(packed_pe(False, 8, 0).data)
    ph = A.detect_upx(bytes(packed)).packheader
    packed[ph.offset + 28] = 0x1A
    packed[ph.offset + 31] = sum(packed[ph.offset + 4 : ph.offset + 31]) % 251
    plugin.cmd_mark(packed_view(tmp_path, bytes(packed), "odd.exe"))
    title, markdown, text = reports()[-1][1:]
    assert title.endswith("(INCOMPLETE)") and "| Status | INCOMPLETE (1 issue) |" in markdown
    assert "INCOMPLETE" in text


def test_guessed_filters_are_flagged_in_the_report_and_log(plugin, tmp_path):
    bn._set_ui_enabled(True)
    packed = pb.pack_pe(pe_sample(False).data, 8, 0x26, strip_packheader=True).data
    task = plugin.cmd_mark(packed_view(tmp_path, packed, "wiped.exe"))
    assert task.error is None and task.result.complete and task.result.filter_guessed
    assert task.result.filter_id == 0x26
    title, markdown, text = reports()[-1][1:]
    assert title.endswith("(filter guessed)") and "INCOMPLETE" not in title
    assert "| Status | complete, filter guessed |" in markdown
    assert "filter guessed from the code" in text
    assert any("filter guessed" in message for level, message in bn.logs if level == "warn")
    assert A.load_state(task.bv)["unpack"]["filter_guessed"] is True


def test_reported_filter_is_not_flagged_when_read_from_the_packheader(plugin, tmp_path):
    bn._set_ui_enabled(True)
    task = plugin.cmd_mark(packed_view(tmp_path, packed_pe(False, 8, 0x11).data, "intact.exe"))
    title, markdown, _ = reports()[-1][1:]
    assert not task.result.filter_guessed and "guessed" not in title and "| Status | complete |" in markdown
    assert A.load_state(task.bv)["unpack"]["filter_guessed"] is False


def test_mark_annotates_navigates_and_ignores_the_setting(plugin, tmp_path):
    bn.Settings().set_bool(A.SETTING_ANNOTATE, False)
    bn._set_ui_enabled(True)
    view = packed_view(tmp_path)
    task = plugin.cmd_mark(view)
    oep = view.start + pe_sample(False).entry
    assert task.error is None and task.written is None
    assert view.get_symbol_at(oep).name == A.OEP_SYMBOL
    assert view.navigations == [("Linear:PE", oep)]
    assert "marked the original entry point" in reports()[-1][2]


def test_mark_explains_why_nothing_was_marked(plugin, tmp_path):
    bn._set_ui_enabled(True)
    view = packed_view(tmp_path)
    oep = view.start + pe_sample(False).entry
    view.set_comment_at(oep, "mine")
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, oep, "main"))
    plugin.cmd_mark(view)
    message = boxes()[-1]
    assert "was not marked: kept your existing comment and symbol" in message[2]
    assert message[4] == bn.MessageBoxIcon.WarningIcon and view.navigations == []


def test_clear_command(plugin, tmp_path):
    bn._set_ui_enabled(True)
    view = packed_view(tmp_path)
    plugin.cmd_mark(view)
    assert plugin.is_valid_clear(view)
    removed = plugin.cmd_clear(view)
    assert "metadata" in removed and A.load_state(view) is None
    assert plugin.cmd_clear(view) == []
    assert "No UPX Unpacker annotations" in boxes()[-1][2]


def test_corrupt_metadata_can_still_be_cleared(plugin, tmp_path):
    view = packed_view(tmp_path, pe_sample(False).data, "clean.exe")  # nothing marks it as packed
    view.store_metadata(A.STATE_KEY, "[" * 100000 + "]" * 100000)  # json.loads raises RecursionError
    assert plugin.is_valid_packed(view) is False  # no exception from the menu check
    assert plugin.is_valid_clear(view) is True
    assert "metadata" in plugin.cmd_clear(view)
    assert plugin.is_valid_clear(view) is False and A.load_state(view) is None


def test_detect_task_can_be_cancelled(plugin, tmp_path):
    from _samples import packed_elf

    view = packed_view(tmp_path, packed_elf(True, False, 8, 0x49).data, "packed.elf")
    task = plugin.UnpackTask(view, "detect")
    task.cancelled = True
    task.start()
    assert task.finished and task.error == "cancelled" and task.info is None
    assert any("Detect UPX cancelled" in message for _, message in bn.logs)
    assert plugin.cmd_detect(view).info is not None  # not cancelled: detected as usual


def test_progress_text(plugin, tmp_path):
    task = plugin.UnpackTask(packed_view(tmp_path), "mark")
    task._progress(3 << 20, 10 << 20)
    assert task.progress == "UPX Unpacker: Mark Original Entry Point - decompressing 3.0 / 10.0 MiB"
    task._progress((3 << 20) + 5, 10 << 20)  # same MiB: no update
    assert task.progress.endswith("3.0 / 10.0 MiB")
    task._progress(5 << 20, 0)
    assert task.progress.endswith("decompressing 5.0 MiB")


def test_task_error_paths(plugin, tmp_path, monkeypatch):
    bn._set_ui_enabled(True)
    view = packed_view(tmp_path)

    def crash(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(A, "unpack_view", crash)
    task = plugin.cmd_mark(view)
    assert task.finished and "RuntimeError: boom" in task.error
    assert any("crashed" in message for level, message in bn.logs if level == "error")
    assert "failed unexpectedly: RuntimeError: boom (see the log for details)" in boxes()[-1][2]

    def cancel(*args, **kwargs):
        raise CancelledError("stop")

    monkeypatch.setattr(A, "unpack_view", cancel)
    assert plugin.cmd_mark(view).error == "cancelled"
    assert any("Mark Original Entry Point cancelled" in m for _, m in bn.logs)


def test_task_cancel_flag_is_forwarded(plugin, tmp_path, monkeypatch):
    seen = {}

    def fake_unpack(bv, options=None, should_cancel=None, progress=None):
        seen["callback"] = should_cancel
        seen["progress"] = progress
        raise CancelledError("stop")

    monkeypatch.setattr(A, "unpack_view", fake_unpack)
    task = plugin.UnpackTask(packed_view(tmp_path), "mark")
    task.cancelled = True
    task.start()
    assert seen["callback"]() is True and task.error == "cancelled" and callable(seen["progress"])


def test_ui_helpers_survive_broken_interaction(plugin, tmp_path, monkeypatch):
    bn._set_ui_enabled(True)

    def broken(*args, **kwargs):
        raise RuntimeError("no UI")

    monkeypatch.setattr(bn.interaction, "show_markdown_report", broken)
    monkeypatch.setattr(bn.interaction, "show_message_box", broken)
    monkeypatch.setattr(bn.interaction, "get_save_filename_input", broken)
    view = packed_view(tmp_path)
    plugin.cmd_detect(view)
    assert any("could not show" in message for level, message in bn.logs if level == "warn")
    assert plugin.ask_output_path(view) == str(tmp_path / "packed.unpacked.exe")
    plugin._alert("visible error")
    assert ("error", "UPX Unpacker: visible error") in bn.logs
    monkeypatch.setattr(bn, "execute_on_main_thread", broken)
    plugin._on_main_thread(lambda: None)
    assert any("UI action failed" in m for level, m in bn.logs if level == "warn")
    monkeypatch.delattr(bn, "execute_on_main_thread")
    ran = []
    plugin._on_main_thread(lambda: ran.append(1))
    assert ran == [1]


def test_ui_detection_failure_falls_back(plugin, monkeypatch):
    def broken():
        raise RuntimeError("core not ready")

    monkeypatch.setattr(bn, "core_ui_enabled", broken)
    assert plugin._ui() is False


def test_register_transform_paths(monkeypatch):
    from upx_unpacker import plugin as module

    monkeypatch.setattr(module, "_REGISTERED", False)

    def explode():
        raise RuntimeError("no transform API")

    monkeypatch.setattr(A, "make_transform_class", explode)
    assert module.register() is True
    assert bn.Transform._registered == []
    assert any("transform registration failed" in message for _, message in bn.logs)

    monkeypatch.setattr(module, "_REGISTERED", False)
    monkeypatch.setattr(A, "make_transform_class", lambda: None)
    assert module.register() is True and module._TRANSFORM is None

    monkeypatch.setattr(module, "_REGISTERED", False)
    monkeypatch.undo()
    monkeypatch.setattr(module, "_REGISTERED", False)
    bn.Settings.values[A.SETTING_TRANSFORM] = False
    assert module.register() is True
    assert bn.Transform._registered == []


@pytest.mark.parametrize("key,schema", SETTINGS)
def test_settings_schema(plugin, key, schema):
    assert key.startswith("upx_unpacker.") and key in bn.Settings.schema
    assert schema["title"] and schema["description"] and "default" in schema
    assert bn.Settings.rejected == []


def test_settings_wording(plugin):
    schemas = dict(SETTINGS)
    assert schemas[A.SETTING_MAX_OUTPUT]["title"] == "Maximum Input / Output Size (MiB)"
    assert "Detect UPX never changes the view" in schemas[A.SETTING_ANNOTATE]["description"]
    assert "app.unpacked.exe" in schemas[A.SETTING_SUFFIX]["description"]


def test_detect_report_says_when_the_scan_stopped_early(plugin, tmp_path):
    bn._set_ui_enabled(True)
    view = packed_view(tmp_path, pe_sample(False).data + b"UPX!" * 1100, "noisy.exe")
    task = plugin.cmd_detect(view)
    assert task.info is None
    markdown = reports()[0][2]
    assert "No UPX structures were found in this file." in markdown
    assert "The scan stopped early: at least 1024 UPX! markers" in markdown
    assert any("No UPX packing detected, but the scan stopped early" in message for _, message in bn.logs)

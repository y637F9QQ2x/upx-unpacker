"""Adapter features behind the UX: annotation feedback, tags, navigation, clearing, probes."""

from __future__ import annotations

import json
import sys
import types

import binaryninja as bn
from _samples import packed_elf, packed_pe, pe_sample
from upx_unpacker import bn_adapter as A
from upx_unpacker.core.errors import LimitError
from upx_unpacker.core.unpack import unpack


def pe_view(data=None, filename="C:/samples/packed.exe", cls=None):
    data = packed_pe(False, 8, 0x26).data if data is None else data
    base = pe_sample(False).image_base
    if cls is None:
        return bn.make_view(data, view_type="PE", start=base, entry_point=base + 0x9000, filename=filename,
                            mapped_size=0x40000)
    return cls(data, base, view_type="PE", entry_point=base + 0x9000, filename=filename, mapped_size=0x40000)


def test_annotate_reports_what_changed():
    view = pe_view()
    result = A.unpack_view(view)
    note = A.annotate(view, result.info, result)
    assert note.oep_marked and note.oep_problem == "" and note.oep_address == view.start + result.oep
    assert note.actions == ["metadata", "entry-comment", "entry-tag", "oep-comment", "oep-symbol", "oep-tag"]
    assert any("marked the original entry point" in line and A.OEP_SYMBOL in line for line in note.lines)
    assert A.load_state(view)["unpack"]["complete"] is True
    again = A.annotate(view, result.info, result)
    assert any("kept your existing symbol" in line for line in again.lines) and again.oep_marked
    assert len(view.tags) == 2  # an earlier run's tags are not duplicated


def test_annotate_explains_an_unmapped_or_kept_oep():
    result = unpack(packed_elf(True, False, 8, 0x49).data)
    elf_view = bn.make_view(packed_elf(True, False, 8, 0x49).data, view_type="ELF", start=0x800000,
                            entry_point=0x800078, filename="/tmp/a.elf")
    note = A.annotate(elf_view, result.info, result)
    assert not note.oep_marked and "is not mapped in this view" in note.oep_problem
    view = pe_view()
    result = A.unpack_view(view)
    oep = view.start + result.oep
    view.set_comment_at(oep, "mine")
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, oep, "main"))
    note = A.annotate(view, result.info, result)
    assert not note.oep_marked and note.oep_problem.startswith("kept your existing comment and symbol")
    detection_only = A.annotate(view, result.info)
    assert detection_only.oep_address is None and detection_only.actions[0] == "metadata"


def test_tags_degrade_without_the_tag_api():
    class NoTags(bn.FakeBinaryView):
        create_tag_type = None
        get_tag_type = None

    view = pe_view(cls=NoTags)
    result = A.unpack_view(view)
    assert A.annotate(view, result.info, result).actions == ["metadata", "entry-comment", "oep-comment", "oep-symbol"]

    class LegacyTags(bn.FakeBinaryView):
        add_tag = None

        def create_user_data_tag(self, addr, tag_type, data):
            self._tags.append((addr, bn.Tag(tag_type, data)))

    assert "oep-tag" in A.annotate(pe_view(cls=LegacyTags), result.info, result).actions

    class OnlyCreate(bn.FakeBinaryView):
        add_tag = None
        get_tag_type = None

    assert "oep-tag" not in A.annotate(pe_view(cls=OnlyCreate), result.info, result).actions

    class BrokenTags(bn.FakeBinaryView):
        def get_tag_type(self, name):
            raise RuntimeError("tag API changed")

        def add_tag(self, *args):
            raise RuntimeError("tag API changed")

    assert "oep-tag" not in A.annotate(pe_view(cls=BrokenTags), result.info, result).actions
    assert any("could not add a tag" in m for level, m in bn.logs if level == "warn")


def test_clear_annotations_removes_only_plugin_items():
    view = pe_view()
    result = A.unpack_view(view)
    A.annotate(view, result.info, result)
    view.set_comment_at(view.start + 0x10, "user note")
    removed = A.clear_annotations(view)
    assert "metadata" in removed and any(r.startswith("symbol@") for r in removed)
    assert sum(r.startswith("comment@") for r in removed) == 2 and sum(r.startswith("tag@") for r in removed) == 2
    assert A.load_state(view) is None and view.get_symbol_at(view.start + result.oep) is None
    assert view.get_comment_at(view.start + 0x10) == "user note" and view.tags == []
    assert view.undo_log[-2:] == ["begin", "commit"]
    assert A.clear_annotations(view) == []


def test_clear_annotations_keeps_user_tags_of_type_upx_and_reports_each_address_once():
    view = pe_view()
    view.create_tag_type(A.TAG_TYPE, A.TAG_ICON)
    view.add_tag(0x10, A.TAG_TYPE, "manual triage: unpacking stub")  # the user's own tag of type "UPX"
    view.add_tag(0x10, A.TAG_TYPE, A.ENTRY_TAG_TEXT)
    view.add_tag(0x20, A.TAG_TYPE, A.ENTRY_TAG_TEXT)
    view.add_tag(0x20, A.TAG_TYPE, A.OEP_TAG_TEXT)  # two plugin tags at one address
    view.add_tag(0x30, A.TAG_TYPE, A.OEP_TAG_TEXT, False)  # an auto tag cannot be removed as a user tag
    removed = A.clear_annotations(view)
    assert removed == ["tag@0x10", "tag@0x20"]
    assert [(a, t.data) for a, t in view.tags] == [(0x10, "manual triage: unpacking stub"), (0x30, A.OEP_TAG_TEXT)]


def test_clear_annotations_survives_missing_or_failing_apis():
    class Minimal(bn.FakeBinaryView):
        def remove_metadata(self, key):
            raise RuntimeError("read only")

        def undefine_user_symbol(self, symbol):
            raise RuntimeError("read only")

        def get_symbols_by_name(self, name):
            return [s for s in self.symbols.values() if s.name == name]

        def set_comment_at(self, addr, comment):
            if not comment:
                raise RuntimeError("read only")
            super().set_comment_at(addr, comment)

        def remove_user_data_tags_of_type(self, addr, tag_type):
            raise RuntimeError("read only")

        def remove_user_data_tag(self, addr, tag):
            raise RuntimeError("read only")

    view = Minimal(b"\x00" * 64)
    view.store_metadata(A.STATE_KEY, "{}")
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 4, A.OEP_SYMBOL))
    view.set_comment_at(8, "[UPX] old")
    view.create_tag_type(A.TAG_TYPE, A.TAG_ICON)
    view.add_tag(8, A.TAG_TYPE, A.ENTRY_TAG_TEXT)
    view.create_tag_type("Other", "O")
    view.add_tag(9, "Other", "keep")
    assert A.clear_annotations(view) == []
    assert any("could not remove the stored metadata" in m for _, m in bn.logs)

    class Exploding(bn.FakeBinaryView):
        def get_symbols_by_name(self, name):
            raise RuntimeError("closed")

        @property
        def tags(self):
            raise RuntimeError("closed")

        @property
        def address_comments(self):
            raise RuntimeError("closed")

    assert A.clear_annotations(Exploding(b"\x00")) == []

    class LegacyRemoval(bn.FakeBinaryView):
        remove_user_data_tags_of_type = None
        tags = None

        def get_tags(self):
            return list(self._tags)

        def remove_user_data_tag(self, addr, tag):
            self._tags = [(a, t) for a, t in self._tags if t is not tag]

    legacy = LegacyRemoval(b"\x00" * 16)
    legacy.create_tag_type(A.TAG_TYPE, A.TAG_ICON)
    legacy.add_tag(3, A.TAG_TYPE, A.OEP_TAG_TEXT)
    assert A.clear_annotations(legacy) == ["tag@0x3"] and legacy._tags == []

    class SymbolTable(bn.FakeBinaryView):
        """``symbols`` maps names to lists like the real API."""

    table = SymbolTable(b"\x00" * 16)
    ours = bn.Symbol(bn.SymbolType.DataSymbol, 2, A.OEP_SYMBOL)
    table.symbols = {A.OEP_SYMBOL: [ours], "other": [bn.Symbol(bn.SymbolType.DataSymbol, 3, "other")]}
    table.undefine_user_symbol = lambda symbol: table.symbols.pop(A.OEP_SYMBOL)
    assert A.clear_annotations(table) == ["symbol@0x2"]


def test_navigate_to_prefers_the_view_then_the_file():
    view = pe_view()
    assert A.navigate_to(view, 0x401000) and view.navigations == [("Linear:PE", 0x401000)]

    class NoNavigate(bn.FakeBinaryView):
        navigate = None

    other = NoNavigate(b"x")
    assert A.navigate_to(other, 5) and other.file.navigations == [("Linear:Raw", 5)]

    broken = NoNavigate(b"x")

    def fail(view, offset):
        raise RuntimeError("no UI")

    broken.file.navigate = fail
    assert A.navigate_to(broken, 5) is False


def test_open_in_ui(monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninjaui", None)
    assert A.open_in_ui("x.exe") is False
    opened = []

    class Context:
        def openFilename(self, path):
            opened.append(path)
            return True

    context = types.SimpleNamespace(activeContext=lambda: Context())
    monkeypatch.setitem(sys.modules, "binaryninjaui", types.SimpleNamespace(UIContext=context))
    assert A.open_in_ui("x.exe") is True and opened == ["x.exe"]
    context.activeContext = lambda: None
    assert A.open_in_ui("x.exe") is False

    def explode():
        raise RuntimeError("no main window")

    context.activeContext = explode
    assert A.open_in_ui("x.exe") is False
    assert any("could not open" in m for level, m in bn.logs if level == "warn")


def test_looks_packed_probe_is_cached_and_cheap():
    A._PROBE_CACHE.clear()
    assert A.looks_packed(pe_view()) is True
    clean = pe_view(pe_sample(False).data)
    assert A.looks_packed(clean) is False
    clean.store_metadata(A.STATE_KEY, json.dumps({"version": A.STATE_VERSION}))
    assert A.looks_packed(clean) is False  # cached until forgotten
    A.forget_probe(clean)
    assert A.looks_packed(clean) is True  # an earlier detection counts
    assert A.looks_packed(bn.FakeBinaryView(b"")) is False

    class Exploding(bn.FakeBinaryView):
        def read(self, addr, length):
            raise RuntimeError("closed")

    assert A.looks_packed(Exploding(b"UPX!")) is False

    class NoFile:
        @property
        def file(self):
            raise RuntimeError("closed")

    assert A.looks_packed(NoFile()) is False
    A.forget_probe(NoFile())
    A._PROBE_CACHE.update({-k: True for k in range(1, A._PROBE_CACHE_MAX + 1)})
    assert A.looks_packed(pe_view()) is True and len(A._PROBE_CACHE) == 1


def test_explain_error_and_same_file(tmp_path):
    hint = A.explain_error(LimitError("file of 9 bytes exceeds the configured limit of 2 bytes"))
    assert "upx_unpacker.maxOutputMiB" in hint and "Maximum Input / Output Size" in hint
    assert A.explain_error(LimitError("too many relocations")) == "too many relocations"
    assert A.explain_error(ValueError()) == "ValueError"
    from upx_unpacker.core.errors import DecompressionError, TruncatedError

    assert A.explain_error(TruncatedError("range 0x10")).startswith("the packed data is damaged or was tampered with")
    assert "(corrupt LZMA stream)" in A.explain_error(DecompressionError("corrupt LZMA stream"))
    first = tmp_path / "a.bin"
    first.write_bytes(b"x")
    assert A.same_file(str(first), str(tmp_path / "." / "a.bin"))
    assert A.same_file(str(tmp_path / "new.bin"), str(tmp_path / "new.bin"))
    assert not A.same_file(str(first), None) and not A.same_file(str(first), str(tmp_path / "b.bin"))


def test_write_output_refuses_the_same_file_through_another_spelling(tmp_path):
    source = tmp_path / "in.exe"
    source.write_bytes(b"x")
    try:
        A.write_output(str(tmp_path / "." / "in.exe"), b"y", source=str(source))
    except ValueError as exc:
        assert "refusing to overwrite" in str(exc)
    else:  # pragma: no cover - must not happen
        raise AssertionError("overwrote the input")
    assert source.read_bytes() == b"x"


def test_transform_reports_incomplete_output():
    packed = bytearray(packed_pe(False, 8, 0).data)
    ph = A.detect_upx(bytes(packed)).packheader
    packed[ph.offset + 28] = 0x1A  # unsupported filter id
    packed[ph.offset + 31] = sum(packed[ph.offset + 4 : ph.offset + 31]) % 251
    out = A.make_transform_class()().decode(bytes(packed))
    assert out[:2] == b"MZ"
    assert any("INCOMPLETE" in m for level, m in bn.logs if level == "warn")


def test_unpack_view_forwards_progress():
    seen = []
    A.unpack_view(pe_view(), progress=lambda done, total: seen.append((done, total)))
    assert seen and seen[-1][0] == seen[-1][1] > 0

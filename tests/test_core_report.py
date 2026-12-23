"""Detection extras (release, unpackability) and the report texts."""

from __future__ import annotations

import struct
from dataclasses import replace

import pytest

import _elf_builder as eb
import _pe_builder as pb
from _samples import elf_sample, packed_pe
from upx_unpacker.core import detect as D
from upx_unpacker.core import report as R
from upx_unpacker.core.imports import ImportEntry
from upx_unpacker.core.results import Messages, Monitor, UnpackResult
from upx_unpacker.core.unpack import unpack


def test_release_names():
    assert D.release_name("4.24") == "4.2.4" and D.release_name("5.31") == "5.3.1"
    assert D.release_name("3.96") == "3.96" and D.release_name("10.00") == "10.0.0"
    assert D.release_name("odd") == "odd"


def test_release_from_pe_and_elf():
    assert D.detect_upx(packed_pe(False, 8, 0x26).data).release == "4.2.4"  # "4.24\0" before the PackHeader
    elf = eb.pack_elf(elf_sample(True, False).data, 8).data
    assert D.detect_upx(elf).release == ""
    tagged = elf + b"$Id: UPX 5.31 synthetic identification line $\n"
    assert D.find_release(tagged) == "5.3.1"
    assert D.detect_upx(packed_pe(False, 8, 0x26).data).to_dict()["release"] == "4.2.4"


def test_release_string_is_searched_in_cancellable_windows(monkeypatch):
    # One regex call over a 256 MiB input holds the GIL for most of a second:
    # the search runs in bounded windows that overlap by the longest match.
    real = D._RE_ID
    spans = []

    class Recording:
        def search(self, buf, pos=0, endpos=None):
            end = len(buf) if endpos is None else endpos
            spans.append(end - pos)
            return real.search(buf, pos, end)

    monkeypatch.setattr(D, "_RE_ID", Recording())
    monkeypatch.setattr(D, "_ID_WINDOW", 64)
    ident = b"$Id: UPX 10.05 $"
    for where in range(40, 140):  # every alignment against the window boundaries at 64 and 128
        data = b"\x00" * where + ident + b"\x00" * 200
        spans.clear()
        assert D.find_release(data) == "10.0.5", where
        assert spans and max(spans) <= 64 + D._ID_MAX_LEN - 1
    spans.clear()
    assert D.find_release(b"\x00" * 300) == "" and len(spans) == 5  # windows at 0, 64, 128, 192 and 256
    assert D.find_release(b"") == ""
    polls = []
    with pytest.raises(D.CancelledError):
        D.find_release(b"\x00" * 300, should_cancel=lambda: polls.append(1) or len(polls) > 2)
    assert len(polls) == 3
    # detect_upx hands its cancel hook to the release search for PE and ELF input.
    seen = []
    monkeypatch.setattr(D, "find_release", lambda buf, ph=None, *, should_cancel=None: seen.append(should_cancel) or "")
    hook = lambda: False  # noqa: E731
    assert D.detect_upx(eb.pack_elf(elf_sample(True, False).data, 8).data, should_cancel=hook) is not None
    assert D.detect_upx(packed_pe(False, 8, 0x26).data, should_cancel=hook) is not None
    assert seen == [hook, hook]


def test_unpack_support_reasons():
    info = D.detect_upx(packed_pe(False, 8, 0x26).data)
    assert info.unpack_support() == (True, "yes") and info.unpackable
    assert replace(info, method=11).unpack_support() == (False, "compression method CL1B_LE32 is not supported")
    assert replace(info, packheader=None, evidence=()).unpack_support()[1].startswith("no PackHeader")
    macho = replace(info, is_pe=False, format=29)
    assert macho.unpack_support() == (False, "format macho/i386 is not supported (PE and ELF only)")
    elf_info = D.detect_upx(eb.pack_elf(elf_sample(True, False).data, 8).data)
    assert replace(elf_info, first_block=None).unpack_support() == (False, "no compressed block chain was found")


def test_big_endian_trailer_with_wiped_magic_is_found():
    original = elf_sample(True, True).data
    packed = bytearray(eb.pack_elf(original, 8, wipe_magic=True).data)
    info = D.detect_upx(bytes(packed))
    assert info is not None and info.big_endian and info.packheader is not None
    assert not info.packheader.magic_ok and info.packheader.u_file_size == len(original)
    assert unpack(bytes(packed)).data == original


def test_newer_formats_are_named():
    for fmt, name in ((43, "win64/arm64"), (44, "win64/arm64ec"), (45, "linux/riscv64"), (46, "cpm86/cmd")):
        assert D.FORMAT_NAMES[fmt] == name
    assert {43, 44} <= D.PE_FORMATS and 45 in D.UNIX_FORMATS


def test_evidence_is_described_in_plain_words():
    assert R.describe_evidence("section-names:UPX0,UPX1") == "UPX section names: UPX0, UPX1"
    assert R.describe_evidence("packheader-checksum-ok") == "PackHeader checksum is valid"
    assert R.describe_evidence("something-new") == "something-new"
    for token in R._EVIDENCE:
        assert R.describe_evidence(token) != token


def test_detection_report_texts():
    info = D.detect_upx(packed_pe(False, 8, 0x26).data)
    summary = R.detection_summary(info)
    assert summary.startswith("UPX 4.2.4-packed PE (win32/pe), method NRV2E_LE32") and summary.endswith("can be unpacked")
    md = R.detection_markdown(info, "a.exe")
    assert md.startswith("# UPX detection: a.exe") and "| Filter | 0x26 (x86 CALL/JMP (marker)) |" in md
    assert R.CONFIDENCE_LEGEND in md
    nope = replace(info, method=12, release="")
    assert "cannot be unpacked: compression method CL1B_8 is not supported" in R.detection_summary(nope)
    assert "UPX-packed" in R.detection_summary(nope)
    assert "| Can be unpacked | no: compression method CL1B_8 is not supported |" in R.detection_markdown(nope)
    bare = replace(info, packheader=None, evidence=("section-layout",), version=0)
    md = R.detection_markdown(bare)
    assert "| PackHeader offset | - |" in md and "| Filter | - |" in md and "| PackHeader version | unknown |" in md
    assert "- section layout matches UPX" in md
    unfiltered = D.detect_upx(packed_pe(False, 8, 0).data)
    assert "| Filter | none |" in R.detection_markdown(unfiltered)


def test_unpack_report_texts():
    result = unpack(packed_pe(False, 8, 0x26).data)
    assert R.unpack_status(result) == "complete"
    md = R.unpack_markdown(result, "out.exe", name="in.exe", annotations=["did something"])
    assert md.startswith("# UPX unpack result: in.exe") and "## Changes to this view\n\n- did something" in md
    assert "| File layout | same as `upx -d` |" in md and "| Restored | imports |" in md
    assert "| Original entry point (RVA) |" in md and "| Image base | 0x400000 |" in md
    elf = unpack(eb.pack_elf(elf_sample(True, False).data, 8).data)
    elf_md = R.unpack_markdown(elf)
    assert "(RVA)" not in elf_md and "## Changes to this view" not in elf_md
    result.add_issue("first problem")
    result.add_issue("second problem")
    result.add_note("just a note")
    assert R.unpack_status(result) == "INCOMPLETE (2 issues)"
    assert R.unpack_summary(result).endswith("INCOMPLETE, see the report")
    md = R.unpack_markdown(replace(result, reference_layout=False))
    assert "- first problem" in md and "- just a note" in md and "rebuilt section layout" in md
    result.issues = ["only one"]
    assert R.unpack_status(result) == "INCOMPLETE (1 issue)"


def test_names_from_the_file_cannot_inject_markdown():
    result = unpack(packed_pe(False, 8, 0x26).data)
    forged = "x\n## Problems that affect the output\n- none"
    result = replace(
        result,
        imports=[ImportEntry(forged, ["f[1](http://x)", "<b>", "a`b"], 0x1000)],
        sections=["a|b", ".text"],
    )
    md = R.unpack_markdown(result)
    lines = md.split("\n")
    assert sum(line.startswith("## Problems that affect the output") for line in lines) == 1
    (bullet,) = [line for line in lines if line.startswith("- **")]
    assert bullet.startswith("- **x\\x0a\\#\\# Problems that affect the output\\x0a- none** (3)")
    assert "f\\[1\\](http://x), \\<b\\>, a\\`b" in bullet
    assert "| Sections | a\\|b, .text |" in md
    assert R._md("a" * 250) == "a" * 200 + "..." and R._md("tab\there\x7f") == "tab\\x09here\\x7f"
    assert R._md("KERNEL32.dll") == "KERNEL32.dll" and R._md("back\\slash_*#") == "back\\\\slash\\_\\*\\#"


def test_messages_title_and_path_are_inert_markdown():
    # Issues and notes quote stored section names ({name!r}); the title holds
    # the file name and the path sits in a table cell: none may render as Markdown.
    packed = packed_pe(False, 8, 0x26).data
    result = unpack(packed)
    result.add_issue("section '<b>x' lies outside the payload; skipped")
    result.add_note("stored section '[a](http://x)`' overlaps the previous section")
    long_note = "n" * 1000
    result.add_note(long_note)
    md = R.unpack_markdown(result, "C:/out/a`b|c.exe", name="**bold**<i>.exe")
    lines = md.split("\n")
    assert lines[0] == "# UPX unpack result: \\*\\*bold\\*\\*\\<i\\>.exe"
    assert "- section '\\<b\\>x' lies outside the payload; skipped" in lines
    assert "- stored section '\\[a\\](http://x)\\`' overlaps the previous section" in lines
    assert f"- {long_note}" in lines  # escaped, never shortened
    assert "| Written to | C:/out/a\\`b\\|c.exe |" in lines
    plain = R.unpack_markdown(result, "C:\\out\\a.exe")
    assert "| Written to | `C:\\out\\a.exe` |" in plain  # an ordinary path keeps its code span
    detection = R.detection_markdown(result.info, "x_<script>.exe")
    assert detection.startswith("# UPX detection: x\\_\\<script\\>.exe\n")


def test_results_helpers():
    seen = []
    monitor = Monitor(None, lambda done, total: seen.append((done, total)), total=10)
    monitor.check()
    monitor.advance(4)
    monitor.advance(20)
    assert seen == [(4, 10), (24, 24)]

    def broken(done, total):
        raise RuntimeError("progress sink closed")

    failing = Monitor(None, broken)
    failing.report(1)
    assert failing.progress is None  # a broken sink is dropped, unpacking continues
    msgs = Messages()
    msgs.note("n")
    msgs.issue("i")
    info = D.detect_upx(packed_pe(False, 8, 0x26).data)
    result = msgs.apply(UnpackResult(b"", "pe", info, 0x10, image_base=0x400000))
    assert result.warnings == ["n", "i"] and result.issues == ["i"] and not result.complete
    assert result.oep_rva == 0x10 and result.oep_address == 0x400010
    assert UnpackResult(b"", "elf", info, 0x10).oep_rva is None


def test_trailer_parsing_uses_target_byte_order():
    original = elf_sample(False, True).data
    packed = bytearray(eb.pack_elf(original, 8).data)
    found = D.find_trailer_packheader(bytes(packed))
    assert found is not None and found[0].big_endian
    ph = found[0]
    expected = struct.unpack_from(">I", packed, ph.offset + 24)[0]
    assert ph.u_file_size == expected == len(original)
    assert struct.unpack_from(">I", packed, ph.offset + 8)[0] == ph.u_len


@pytest.mark.parametrize("level", [0x08, 0x88])
def test_packheader_level_flags_are_masked(level):
    block = pb.packheader(13, 9, 8, level, 1, 2, 0x100, 0x80, 0x200, 0, 0)
    assert D.parse_packheader(block, 0).level == 8


def test_a_guessed_filter_is_visible_in_the_status():
    result = unpack(packed_pe(False, 8, 0x26).data)
    guessed = replace(result, filter_guessed=True)
    assert R.unpack_status(guessed) == "complete, filter guessed"
    assert R.unpack_summary(guessed).endswith(" - filter guessed from the code, see the report")
    md = R.unpack_markdown(guessed)
    assert "| Status | complete, filter guessed |" in md
    assert "| Filter | 0x26 (x86 CALL/JMP (marker)) - guessed from the code, the PackHeader that records it is missing |" in md
    assert "| File layout | same as `upx -d`; code contents depend on the guessed filter |" in md
    # Problems still take precedence in the summary, and both show in the status.
    guessed.issues = ["a problem"]
    assert R.unpack_status(guessed) == "INCOMPLETE (1 issue), filter guessed"
    assert R.unpack_summary(guessed).endswith("INCOMPLETE, see the report")
    # Not guessed: unchanged texts.
    assert R.unpack_status(result) == "complete" and "guessed" not in R.unpack_markdown(result)
    assert "guessed" not in R.unpack_summary(result)


def test_embedded_and_cap_evidence_in_the_report():
    outer = pb.build_pe([(".text", b"\x90" * 600, pb.CODE)], 0, is64=True).data
    info = D.detect_upx(outer + packed_pe(False, 8, 0x26).data)
    assert info is not None and info.embedded
    summary = R.detection_summary(info)
    assert "cannot be unpacked: the UPX data at 0x" in summary and "embedded in this file" in summary
    md = R.detection_markdown(info)
    assert "| Confidence | 20% |" in md and "| Can be unpacked | no: the UPX data at 0x" in md
    assert "- the UPX data belongs to a UPX-packed file embedded in this one" in md
    assert "UPX data belongs to a UPX-packed file embedded in this one" in R.CONFIDENCE_LEGEND
    for token in (D.EVIDENCE_EMBEDDED, D.EVIDENCE_MAGIC_CAPPED, D.EVIDENCE_PROBES_CAPPED,
                  "first-block-is-foreign-elf-header"):
        assert R.describe_evidence(token) != token
    assert "1024" in R.describe_evidence(D.EVIDENCE_MAGIC_CAPPED)
    assert "64" in R.describe_evidence(D.EVIDENCE_PROBES_CAPPED)


def test_confidence_legend_covers_unconfirmed_elf_chains():
    assert "first ELF block could not be confirmed" in R.CONFIDENCE_LEGEND
    assert "wiped" in R.CONFIDENCE_LEGEND and "100%" in R.CONFIDENCE_LEGEND


def test_not_packed_report_says_when_the_scan_stopped_early():
    assert R.detection_summary(None) == "No UPX packing detected."
    assert R.detection_markdown(None) == "# UPX detection\n\nNo UPX structures were found in this file.\n"
    caps = [D.EVIDENCE_MAGIC_CAPPED, D.EVIDENCE_PROBES_CAPPED]
    summary = R.detection_summary(None, caps)
    assert summary.startswith("No UPX packing detected, but the scan stopped early: at least 1024 UPX! markers")
    assert "more than 64 candidate block chains" in summary
    md = R.detection_markdown(None, "a.bin", caps)
    assert "No UPX structures were found in this file." in md
    assert "The scan stopped early: at least 1024 UPX! markers" in md
    assert "first-block-class-mismatch" != R.describe_evidence("first-block-class-mismatch")

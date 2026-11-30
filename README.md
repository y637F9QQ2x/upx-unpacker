# UPX Unpacker

Detects and unpacks UPX-packed PE and ELF files inside Binary Ninja. The
unpacker is an independent pure-Python implementation of the UPX container
format: no external tools, native code or network access. It restores the
file the way `upx -d` does, and it has been checked against real UPX output.

## What you get

- **The same file as `upx -d`.** The test corpus (`tests/corpus`) holds 42
  files packed by the official UPX 3.96, 4.2.4 and 5.3.1 releases. For each
  one the output is compared with `upx -d` output from the same release.
  - ELF output is byte-identical (and identical to the original file).
  - PE output matches the `upx -d` of UPX 5.3.1 byte for byte, apart from the
    PE checksum, which the plugin recomputes (`upx -d` leaves it at 0).
  - Older releases' `upx -d` leaves out PE data that the plugin restores, so
    for files packed by them the output differs from that release's `upx -d`
    and matches what UPX 5.3.1's `upx -d` produces, which is closer to the
    original file:
    - UPX 4.2.4 clears the debug directory entry;
    - UPX 3.96 clears it too, writes `SizeOfHeaders` 0x1000 instead of the
      original value, and for EXE files leaves the base relocations empty
      (a zero directory entry and a zeroed `.reloc` section). On the corpus
      files its `upx -d` output differs from the plugin's in 636 bytes
      (`w32_exe.exe`), 36 bytes (`w64_exe.exe`, `--lzma`) and 5 bytes
      (`w32_dll.dll`).

    The corpus manifest lists these fields per sample (`normalize`); the
    tests compare the output with them zeroed, and check that the output for
    the older files equals UPX 5.3.1's `upx -d` output.
  - `--exact` PE files come back as the original file.
- **Detection** of PE (PE32 / PE32+, x86, x64, ARM64, ARM) and ELF
  (32/64-bit, little and big endian) files:
  - the `UPX!` PackHeader, validated by its checksum;
  - the ELF `l_info` / `p_info` / `b_info` block chain and the trailing
    PackHeader, with the big-endian field order of the big-endian formats;
  - the UPX release that packed the file (for example `UPX 4.2.4`), when its
    identification string is still present;
  - whether this plugin can unpack the file, and if not, why;
  - fallbacks for tampered files:
    - a PackHeader whose magic was wiped is still found through its checksum;
    - an ELF block chain without magic is found by a structure scan;
    - a PE file whose PackHeader was wiped or overwritten is recognised by its
      section layout.
- **Decompression**: NRV2B, NRV2D and NRV2E with 8-, 16- and 32-bit bit
  buffers (UPX methods 2-10), LZMA (method 14) and raw DEFLATE (method 15).
  LZMA streams with `lc + lp > 4`, which the standard-library decoder
  refuses, use a built-in decoder. Every decoder bounds its output and
  rejects corrupt or truncated input.
- **Branch filters**, undone exactly as UPX defines them:
  - x86 / x64: `0x11`-`0x19` (absolute CALL/JMP), `0x24`-`0x26`, `0x36`,
    `0x46` (marker CALL/JMP), `0x49` (CALL/JMP plus 6-byte Jcc, the default
    for x86 and x64), `0x80`-`0x87` (MRU variants);
  - ARM `0x50` / `0x51` (BL, little / big endian), ARM64 `0x52` / `0x53`,
    PowerPC `0xd0` and RISC-V `0x55`.
- **PE restoration**:
  - original headers and section table, sections at their original file
    offsets, and the overlay;
  - the import directory rebuilt at its original RVA, including kernel32
    imports by ordinal;
  - base relocations: the preprocessed pointers are restored and the
    `.reloc` table is rebuilt;
  - exports that UPX moved (DLLs, with forwarders);
  - resources that UPX kept uncompressed (icons, version information,
    manifest), the icon-group count, and the resource directory where UPX
    cleared it.
- **ELF restoration**:
  - every `PT_LOAD` segment and the data between and after them (for example
    `-z separate-code` gaps, section headers and debug information);
  - shared libraries: the uncompressed prefix, the writable segments and the
    original `DT_INIT` value;
  - the older whole-file stream formats (`linux/i386`, `linux/sh386`,
    `bsd/i386`).
- **Damaged input is recovered where possible**:
  - payload sizes in the PackHeader that are wrong;
  - no PackHeader at all: the payload, the filter and the `--exact` layout
    are found by probing. The filter is read from the loader code where
    possible (whether its loop converts CALL, JMP or both, and the marker
    byte) and checked against the call targets; the report then says
    `complete, filter guessed`;
  - zeroed or inflated `p_info` values and zeroed block methods;
  - a PE import table that is damaged part-way: the DLLs before the damage
    are restored and the report says where it stopped.
- **Checksums**: the Adler-32 checksums of PE and ELF payloads are verified.
  A mismatch is listed in the report, or refused when you enable
  *Verify Checksums*.

## Usage

The commands are in the Plugins menu and the command palette under
**UPX Unpacker**:

| Command | What it does | Changes the open view? |
|---|---|---|
| `Detect UPX` | Reports the format, UPX release, method, filter and confidence, and whether the file can be unpacked, with the evidence in plain words. | No |
| `Unpack to File...` | Unpacks the file behind the current view and asks where to save it (default `<name>.unpacked<.ext>` next to the input). | Only if *Annotate View After Unpacking* is on (the default) |
| `Unpack and Open...` | Like *Unpack to File...*, but opens the result in a new tab right away. | As above |
| `Mark Original Entry Point` | Unpacks in memory and bookmarks where the original entry point will be once the code is decompressed: a `[UPX]` comment, the label `upx_original_entry` and a `UPX` tag. Then it moves the view there. The view stays packed, so the bytes at that address are not the real code yet. Use *Unpack to File...* to analyse the code. Only the PE or ELF view has load addresses (a rebased view is marked at the rebased address); in the Raw view the command reports that the entry point is not mapped. | Yes |
| `Clear Annotations` | Removes every comment, label, tag and metadata entry that UPX Unpacker added, in one undo step. Offered only after the plugin stored something in the view. | Yes |

The unpack and mark commands are offered only for files that look UPX packed:
the file contains `UPX!` or `UPX0`/`UPX1`, or *Detect UPX* found UPX structures
in it (useful for files whose markers were wiped).

All work runs in a cancellable background task that reports how many MiB have
been decompressed so far. Each report shows:

- **Status** - `complete`, or `INCOMPLETE` when something could not be
  restored. Examples are an unsupported filter, a checksum mismatch or an
  import table that could not be rebuilt. The problems are listed under
  *Problems that affect the output*. An incomplete result is also flagged in
  the report title and logged as a warning. `filter guessed` is added when
  the PackHeader was missing and the branch filter had to be inferred from
  the code (also shown in the *Filter* row and the report title, and logged
  as a warning): the branch targets are then only as right as that guess.
- **Notes** - informational messages, such as the payload having been found
  by probing.
- The original entry point as a virtual address and, for PE files, also as an
  RVA, plus what was restored (relocations, resources and so on).
- **Changes to this view** - which comments, labels and tags were added, or
  why the entry point could not be marked: it is not mapped in this view, or
  you already have your own comment or label there. Existing user comments
  and labels are never overwritten.

### Transform

A decode transform named **UPX** is registered:

- **In the hex view**: select the whole file (or open the Raw view), choose
  *Transform > Unpack > UPX* and copy or save the result.
- **From Python**: `binaryninja.Transform["UPX"].decode(data)` returns the
  unpacked bytes.

Failures are written to the log.

### Settings

Under *Settings > UPX Unpacker*:

| Setting | Key | Default | Meaning |
|---|---|---|---|
| Maximum Input / Output Size (MiB) | `upx_unpacker.maxOutputMiB` | 256 | Largest input file and largest decompressed payload. A size error names this setting. |
| Verify Checksums | `upx_unpacker.verifyChecksums` | false | Refuse to unpack when a stored Adler-32 checksum does not match (by default the mismatch is reported). |
| Output Name Suffix | `upx_unpacker.outputSuffix` | `.unpacked` | Inserted before the extension of the default output name (`app.exe` becomes `app.unpacked.exe`). |
| Annotate View After Unpacking | `upx_unpacker.annotateView` | true | Unpack to File / Unpack and Open also annotate the packed view. Detect UPX never changes the view; Mark Original Entry Point always does. |
| Register UPX Transform | `upx_unpacker.registerTransform` | true | Register the `UPX` transform (after a restart). |

### Python API

The core package has no Binary Ninja dependency. From a source checkout:

```python
from upx_unpacker.core.detect import detect_upx
from upx_unpacker.core.unpack import unpack

data = open("packed.exe", "rb").read()
info = detect_upx(data)          # None if no UPX structures were found
print(info.release, info.unpack_support())
result = unpack(data)            # raises a ParseError subclass on failure
open("unpacked.exe", "wb").write(result.data)
print(hex(result.oep_address), result.complete, result.issues, result.notes)
```

## Limitations

- Only PE (`win32/pe`, `win64/pe`, ARM64 and ARM PE) and ELF formats are
  unpacked. Other UPX formats (Mach-O, DOS, Linux kernel images, ...) are
  detected and reported as not supported.
- The CL1B, ZSTD and BZIP2 methods are not supported.
- Android shared libraries packed with `--android-shlib`, and shared
  libraries packed by UPX 3.9x (whose first block is not the ELF header), are
  rejected with a clear error.
- On Linux, UPX only packs shared libraries that have `DT_INIT`, and that case
  is covered by the corpus. The restoration of a hooked `DT_INIT_ARRAY[0]`
  follows the UPX sources but is tested only with synthetic files.
- UPX removes a PE certificate when it packs, so a signature cannot be
  restored. Like `upx -d`, the rebuilt file has no import-address-table or
  bound-import directory entry.
- When a PE file has lost its PackHeader, the filter is recovered from the
  loader code and the call targets. For i386 files the loader's unfilter
  loop names the filter (on the corpus every i386 filter is recovered
  exactly); x64 and ARM PE files have a single candidate filter, ARM64 two.
  It is still inference, so the status says `filter guessed`. When the
  loader code is modified as well, the choice rests on the call targets
  alone.
- Windows CE (`arm/pe`) files are handled as the UPX sources describe, but
  none are part of the corpus.
- Decompression is pure Python: NRV runs at roughly 8-20 MB/s and LZMA uses
  the standard-library decoder. The built-in LZMA decoder for `lc + lp > 4`
  is much slower.

## Development

```
python -m pytest tests/
```

The tests use a fake `binaryninja` package (`tests/fake_binaryninja`), so
Binary Ninja is not needed to run them. `tests/corpus/tools/build.sh`
documents how the real-UPX corpus was produced: generated sources, compilers,
UPX releases and options.

## License

MIT, Copyright (c) 2026 Kazuma Matsumoto. See [LICENSE](LICENSE).

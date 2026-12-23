# UPX Unpacker

Detects and unpacks UPX-packed PE and ELF files inside Binary Ninja. It is a
small Python re-implementation of what `upx -d` does for these formats, with
no external tools, native code or network access. UPX itself stays the
authoritative unpacker; this plugin aims to give the same result without
leaving Binary Ninja, and its output has been compared with real UPX output.

## What you get

- **The same file as `upx -d`.** During development the output was compared
  with `upx -d` output for 42 files packed by the official UPX 3.96, 4.2.4
  and 5.3.1 releases (x86, x64, ARM, ARM64, PowerPC, MIPS and RISC-V; each
  file against `upx -d` of the release that packed it). Release 1.0.0
  shipped those files; the current tree does not, because they are compiled
  binaries that contain UPX's own loader code (see *Development*), but the
  comparison can be re-run as an opt-in test.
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
      (a zero directory entry and a zeroed `.reloc` section).

    The corpus manifest lists these fields per sample (`normalize`); the
    comparison zeroes them, and checks that the output for the older files
    equals UPX 5.3.1's `upx -d` output.
  - `--exact` PE files come back as the original file.
- **Detection** of PE (PE32 / PE32+: x86, x64 and ARM64) and ELF (32/64-bit,
  little and big endian) files:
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
- **Branch filters**, undone so that the branch targets match `upx -d`:
  - x86 / x64: `0x11`-`0x19` (absolute CALL/JMP), `0x24`-`0x26`, `0x36`,
    `0x46` (marker CALL/JMP), `0x49` (CALL/JMP plus 6-byte Jcc), `0x80`-`0x87`
    (MRU variants);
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
    are found by probing. The filter is inferred from the call and jump
    targets alone, so the report then says `complete, filter guessed` (see
    *Limitations*);
  - zeroed or inflated `p_info` values and zeroed block methods;
  - a PE import table that is damaged part-way: the DLLs before the damage
    are restored and the report says where it stopped.
- **Checksums**: the Adler-32 checksums of PE and ELF payloads are verified.
  A mismatch is listed in the report, or refused when you enable
  *Verify Checksums*.

## Installation

- **Extension Manager:** `Plugins > Manage Extensions`, search for
  `UPX Unpacker` and install it (once it is listed there).
- **Manually:** clone or unpack this repository into the Binary Ninja user
  plugin folder (`Plugins > Open Plugin Folder...`) and restart Binary Ninja:

  ```
  git clone https://github.com/y637F9QQ2x/upx-unpacker
  ```

Requires Binary Ninja build 10601 or newer with Python 3. There are no Python
dependencies outside the standard library.

## Usage

The commands are in the **Plugins > UPX Unpacker** menu and in the command
palette:

| Command | What it does | Changes the open view? |
|---|---|---|
| Plugins > UPX Unpacker > `Detect UPX` | Reports the format, UPX release, method, filter and confidence, and whether the file can be unpacked, with the evidence in plain words. | No |
| Plugins > UPX Unpacker > `Unpack to File...` | Unpacks the file behind the current view and asks where to save it (default `<name>.unpacked<.ext>` next to the input). | Only if *Annotate View After Unpacking* is on (the default) |
| Plugins > UPX Unpacker > `Unpack and Open...` | Like *Unpack to File...*, but opens the result in a new tab right away. | As above |
| Plugins > UPX Unpacker > `Mark Original Entry Point` | Unpacks in memory and bookmarks where the original entry point will be once the code is decompressed: a `[UPX]` comment, the label `upx_original_entry` and a `UPX` tag. Then it moves the view there. The view stays packed, so the bytes at that address are not the real code yet. Use *Unpack to File...* to analyse the code. Only the PE or ELF view has load addresses (a rebased view is marked at the rebased address); in the Raw view the command reports that the entry point is not mapped. | Yes |
| Plugins > UPX Unpacker > `Clear Annotations` | Removes every comment, label, tag and metadata entry that UPX Unpacker added, in one undo step. Offered only after the plugin stored something in the view. | Yes |

The unpack and mark commands are offered only for files that look UPX packed:
`UPX!` appears within 64 KiB of the start or end of the file, `UPX0` or `UPX1`
(case-sensitive) appears within its first 4 KiB, or *Detect UPX* found UPX
structures in it (useful for files whose markers were wiped or whose sections
were renamed).

Detection and unpacking run in a cancellable background task that reports how
many MiB have been decompressed; Clear Annotations and the Transform run
immediately. Each report shows:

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

The transform runs synchronously on the calling thread (from the Transform
menu, the UI thread) and cannot be cancelled. Input larger than *Maximum
Input / Output Size* is refused with a log message; use *Unpack to File...*
for large files. On the UI thread the transform also gives up after 30
seconds and logs a warning; *Unpack to File...* runs in the background with
no time limit and can be cancelled. Called from Python on another thread (or
headless), the transform has no time limit. Failures are written to the log.

### Settings

Under *Settings > UPX Unpacker*:

| Setting | Key | Default | Meaning |
|---|---|---|---|
| Maximum Input / Output Size (MiB) | `upx_unpacker.maxOutputMiB` | 256 | Largest input file, decompressed payload and unpacked file (1-256). A size error names this setting. |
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

- Only PE (`win32/pe`, `win64/pe` and ARM64 PE) and ELF formats are
  unpacked. Other UPX formats (Windows CE `arm/pe`, Mach-O, DOS, Linux kernel
  images, ...) are detected and reported as not supported.
- The CL1B, ZSTD and BZIP2 methods are not supported.
- A UPX-packed file embedded in another file is reported as embedded, with
  its offset, and is not unpacked: carve it out and open it on its own. This
  is recognised for a PE file whose PackHeader lies in the overlay or was
  written for the other bitness (and that has no UPX section names or
  layout itself), and for an ELF file whose block chain decompresses to an
  ELF header of another byte order, or of another class and machine. A block
  chain whose ELF header has this file's machine but another class is taken
  as this file's own (with an altered class field). An embedded file that
  matches the outer file in these respects is still reported as the file
  itself.
- Android shared libraries packed with `--android-shlib`, and shared
  libraries packed by UPX 3.9x (whose first block is not the ELF header), are
  rejected with a clear error.
- On Linux, UPX packs shared libraries that have `DT_INIT`, and that case is
  restored. A library whose UPX loader is reached through `DT_INIT_ARRAY` or
  `DT_PREINIT_ARRAY` instead is unpacked, but that entry is not restored, so
  the result is marked INCOMPLETE.
- UPX removes a PE certificate when it packs, so a signature cannot be
  restored. Like `upx -d`, the rebuilt file has no import-address-table or
  bound-import directory entry.
- When a PE file has lost its PackHeader, the filter is inferred from the
  call and jump targets alone, which is a guess (the status says
  `filter guessed`). On the real-UPX files above, the output still matched
  `upx -d` for the filters UPX chose by default (`0x26` for x86, `0x49` for
  x64, `0x52` for ARM64) and for `0x25` and `0x46`; the CALL-only filters
  `0x11` and `0x14` were taken for related filters, so some branch targets
  stayed wrong, and for the JMP-only filter `0x12` no filter was found (the
  result is INCOMPLETE).
- Decompression is pure Python: NRV runs at roughly 8-20 MB/s and LZMA uses
  the standard-library decoder. The built-in LZMA decoder for `lc + lp > 4`
  (also used on Python builds without the `lzma` module) is much slower.

## Prior art

UPX Unpacker is a small helper that stands on the work of others, with
gratitude to:

- [UPX](https://github.com/upx/upx), the Ultimate Packer for eXecutables, by
  Markus F.X.J. Oberhumer, Laszlo Molnar and John F. Reiser (GPL-2.0-or-later,
  with the UPX exception for compressed executables). UPX defines the packed
  format, this plugin builds on and adapts its source code (see below), and
  `upx -d` remains the authoritative way to unpack it. This plugin only tries
  to reproduce its result inside Binary Ninja for the formats listed above,
  and `upx -d` output was the reference for every comparison.
- [UCL](http://www.oberhumer.com/opensource/ucl/) by Markus F.X.J. Oberhumer
  (GPL-2.0-or-later), the compression library behind the NRV2B, NRV2D and
  NRV2E formats. The NRV2B, NRV2D and NRV2E decoders in this plugin are
  adapted from its decompressors.
- The [LZMA SDK](https://www.7-zip.org/sdk.html) by Igor Pavlov (public
  domain), whose LZMA specification the built-in decoder follows.
- [UnpacMe for Binary Ninja](https://github.com/Vector35/unpacme) by
  Vector 35 (MIT), which sends files to the unpac.me automated unpacking
  service and loads the results.
- [Un{i}packer](https://github.com/unipacker/unipacker) by the Un{i}packer
  project (GPL-2.0), an emulation-based unpacker for Windows binaries that
  also handles UPX.

The UPX container format has no separate public specification, and this
plugin's handling of it builds on and adapts the UPX and UCL source code.
The layouts of the PackHeader, of the ELF `l_info`, `p_info` and `b_info`
headers and of the extra information UPX stores in PE files, the numbers UPX
uses for its formats, compression methods and filters, the branch filters
(the `ctojr` filters among them), the decoding of UPX's compressed relocation
table, the rebuilding of the import table and the NRV2B, NRV2D and NRV2E
decoders follow the UPX and UCL source code closely, translated to Python
with added bounds checks, size limits and error reporting. The plugin keeps
UPX's own names for most of these structures and fields, so they can be
looked up in the UPX source. Because it is derived from UPX and UCL, UPX
Unpacker is licensed under the same GPL-2.0-or-later (see *License*). No code
from the other projects listed above is used; the rest of the implementation
follows the public PE/COFF and ELF specifications, RFC 1951 (DEFLATE) and the
LZMA specification. The output was checked against `upx -d` on the real-UPX
files described under *Development*; formats, methods and filters that none
of those files use have been tested only with files generated by the tests.
UPX Unpacker is not affiliated with or endorsed by the UPX authors or any of
the projects above. Any mistakes in it are ours alone; when `upx -d` can
unpack a file, it remains the reference to rely on.

## Development

Run the tests as CI does (Python 3.10-3.13 on Linux and Windows):

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

`coverage report` fails when the line and branch coverage of
`upx_unpacker/core` drops below 90%. The tests use a fake `binaryninja`
package (`tests/fake_binaryninja`), so Binary Ninja is not needed to run them.
The packed files they use are generated by the tests themselves
(`tests/_pe_builder.py`, `tests/_elf_builder.py`).

The comparison with real UPX output is opt-in. Release 1.0.0 shipped its 42
packed files (they remain in the history of that tag); they were removed in
1.0.1 and the current tree does not contain them, because they are compiled
binaries: every one of them contains UPX's own loader code (GPL-2.0-or-later
with the UPX exception) and some contain C runtime startup code.
`tests/corpus/manifest.json` records each file's name, the UPX
release and options that packed it and the expected hashes, and
`tests/corpus/PROVENANCE.md` and `tests/corpus/tools/build.sh` document how
the files were produced: generated sources, compilers, UPX releases and
options.

Optional tests are skipped unless their environment variable is set:

| Variable | Effect |
|---|---|
| `UPX_UNPACKER_CORPUS=<dir>` | Compare the output with `upx -d` for the real-UPX files in `<dir>` (the xz-compressed files named in `tests/corpus/manifest.json`). |
| `UPX_UNPACKER_REAL_BINARIES=1` | Also check the PE checksum against Windows system files (`kernel32.dll`, `ntdll.dll`, ...). |
| `UPX_UNPACKER_PERF=1` | Run the wall-clock benchmark: 256 MiB of zero padding after an ELF trailer is skipped within seconds. |

## License

Parts of UPX Unpacker are adapted from UPX and UCL (see *Prior art*), so the
plugin is released under their license, GPL-2.0-or-later. It bundles no
third-party data. Release 1.0.0 shipped the 42 real-UPX test files; the
current tree does not (see `tests/corpus/PROVENANCE.md`).

GPL-2.0-or-later, see [LICENSE](LICENSE).

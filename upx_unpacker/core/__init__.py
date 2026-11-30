"""Pure-Python core of the UPX unpacker (standard library only, no Binary Ninja imports).

Modules:

* :mod:`.detect`      - PackHeader / l_info / p_info / b_info parsing and detection
* :mod:`.nrv`         - NRV2B / NRV2D / NRV2E decompressors
* :mod:`.codecs`      - method dispatch (NRV, LZMA, DEFLATE)
* :mod:`.filters`     - x86 call/jump target filters
* :mod:`.imports`     - UPX compressed import table
* :mod:`.pe`, :mod:`.pe_rebuild`   - PE parsing and reconstruction
* :mod:`.elf`, :mod:`.elf_rebuild` - ELF parsing and reconstruction
* :mod:`.unpack`      - end-to-end unpacking
* :mod:`.report`      - text / Markdown reports
"""

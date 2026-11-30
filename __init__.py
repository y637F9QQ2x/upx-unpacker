try:
    from .upx_unpacker.plugin import register as _r

    _r()
except ImportError:
    pass

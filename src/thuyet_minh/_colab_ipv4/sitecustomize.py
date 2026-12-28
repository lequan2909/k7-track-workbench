"""Ép urllib3 trong subprocess `colab` CLI dùng IPv4 để tránh treo khi máy chủ bị IPv6 blackhole."""

import contextlib
import socket

with contextlib.suppress(ImportError, AttributeError):
    import urllib3.util.connection as _urllib3_cn

    _urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

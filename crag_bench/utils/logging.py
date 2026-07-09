"""Lightweight rich-aware logging used across the suite."""

from __future__ import annotations

import logging
import os

_CONFIGURED = False


def get_logger(name: str = "crag_bench") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        level = os.environ.get("CRAG_LOG", "INFO").upper()
        try:
            from rich.logging import RichHandler
            handler = RichHandler(rich_tracebacks=True, show_path=False)
            fmt = "%(message)s"
        except Exception:
            handler = logging.StreamHandler()
            fmt = "[%(levelname)s] %(name)s: %(message)s"
        logging.basicConfig(level=level, format=fmt, handlers=[handler])
        _CONFIGURED = True
    return logging.getLogger(name)

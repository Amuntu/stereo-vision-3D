"""File helpers that survive Windows: a file another process is reading (live mode, an editor,
an antivirus scanner) cannot be replaced on Windows - os.replace raises PermissionError
[WinError 5/32]. These helpers retry briefly instead of crashing a scan."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def atomic_write_text(path, text: str, retries: int = 60, delay_s: float = 0.05) -> None:
    """Write via a temp file + atomic rename; retry while the target is locked by a reader."""
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    last = None
    for _ in range(max(1, retries)):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as e:                 # target open in another process (Windows)
            last = e
            time.sleep(delay_s)
    # last resort: write in place (not atomic, but the data is not lost)
    try:
        path.write_text(text, encoding="utf-8")
        tmp.unlink(missing_ok=True)
    except OSError:
        raise last


def read_json(path, retries: int = 20, delay_s: float = 0.05, default=None):
    """Read a JSON file that another process may be rewriting right now."""
    path = Path(path)
    for _ in range(max(1, retries)):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except (PermissionError, json.JSONDecodeError, UnicodeDecodeError):
            time.sleep(delay_s)
    return default

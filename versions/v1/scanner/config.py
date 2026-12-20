"""Configuration loading with attribute access and path resolution."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


class Cfg(dict):
    """dict that also allows cfg.section.key access (read-only convenience)."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(f"config key '{item}' not found") from exc
        return Cfg(value) if isinstance(value, dict) and not isinstance(value, Cfg) else value

    def __getitem__(self, item):
        value = dict.__getitem__(self, item)
        return Cfg(value) if isinstance(value, dict) and not isinstance(value, Cfg) else value


def load_config(path: str | Path | None = None) -> Cfg:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cfg = Cfg(data)
    base = path.resolve().parent
    resolved = {}
    for key, value in data.get("paths", {}).items():
        p = Path(value)
        resolved[key] = str(p if p.is_absolute() else (base / p))
    cfg["paths"] = resolved
    cfg["_config_path"] = str(path.resolve())
    return cfg


def path_of(cfg: Cfg, key: str, mkdir: bool = True) -> Path:
    p = Path(cfg.paths[key])
    if mkdir:
        p.mkdir(parents=True, exist_ok=True)
    return p


def snapshot(cfg: Cfg) -> dict:
    """Plain-dict deep copy, safe to dump to YAML/JSON next to results."""
    return copy.deepcopy(dict(cfg))

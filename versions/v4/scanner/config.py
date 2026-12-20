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


def set_value(config_path: str | Path, section: str, key: str, value) -> None:
    """Change ONE value in config.yaml in place, keeping every comment and the layout.
    Works for 'section.key' (2 levels) and 'section.sub.key' (pass section='section.sub')."""
    path = Path(config_path)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    parts = section.split(".")
    depth, inside, done = 0, [False] * len(parts), False
    yaml_val = yaml.safe_dump(value, default_flow_style=True).strip()
    if yaml_val.endswith("\n..."):
        yaml_val = yaml_val[:-4].strip()
    yaml_val = yaml_val.replace("\n...", "")
    for i, line in enumerate(lines):
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        if not stripped.strip() or stripped.startswith("#"):
            continue
        level = indent // 2
        name = stripped.split(":", 1)[0].strip()
        if level < len(parts):                       # walking down the section path
            if name == parts[level] and all(inside[:level]):
                inside[level] = True
                for j in range(level + 1, len(parts)):
                    inside[j] = False
            elif level <= len(parts) - 1:
                for j in range(level, len(parts)):
                    inside[j] = False
            continue
        if all(inside) and level == len(parts) and name == key:
            head, _, rest = line.partition(":")
            comment = ""
            if "#" in rest:
                val_part, _, c = rest.partition("#")
                pad = " " * max(1, len(val_part) - len(" " + yaml_val))
                comment = pad + "#" + c.rstrip("\n")
            lines[i] = f"{head}: {yaml_val}{comment}\n"
            done = True
            break
    if not done:
        raise KeyError(f"{section}.{key} not found in {path}")
    path.write_text("".join(lines), encoding="utf-8")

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


DEFAULTS_DIR = Path(__file__).resolve().parent / "defaults"


def _merge(base: dict, over: dict) -> dict:
    """Deep merge: values of `over` win, sections missing in `over` come from `base`."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


# settings that are properties of ONE rig/room: never filled in from the package defaults
_RIG_SPECIFIC = (("scene", "plate_center_px"), ("reconstruction", "silhouette", "roi"))


def load_defaults(path: Path) -> dict:
    """Built-in defaults for a config file."""
    f = DEFAULTS_DIR / "config.yaml"
    if not f.exists():
        return {}
    d = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    for keys in _RIG_SPECIFIC:
        node = d
        for k in keys[:-1]:
            node = node.get(k, {}) if isinstance(node, dict) else {}
        if isinstance(node, dict) and keys[-1] in node:
            node[keys[-1]] = None
    d.pop("paths", None)
    return d


CONFIG_VERSION = 8

# values that were DEFAULTS in older versions and are known to be worse now: a config without
# config_version (older than v8) that still holds one of them gets the current default instead
_LEGACY_DEFAULTS = {
    ("reconstruction", "refine", "max_inward_mm"): (6.0, 2.5),
    ("reconstruction", "refine", "min_points"): (6,),
    ("reconstruction", "axis", "silhouette_refine"): (True,),
    ("scan", "raw_frames"): (8, 6),
    ("reconstruction", "multiframe", "enabled"): (True,),
    ("reconstruction", "axis", "self_calibrate"): (True,),
}
_LEGACY_DROP = (("reconstruction", "refine", "enabled"), ("reconstruction", "refine", "offset_smoothing_iters"),
                ("reconstruction", "axis", "use_cache_only"))


def _migrate(user: dict, defaults: dict) -> list:
    """Update an old config in memory (the file is not touched). Returns what changed."""
    if int(user.get("config_version", 0) or 0) >= CONFIG_VERSION:
        return []
    changed = []
    for keys, olds in _LEGACY_DEFAULTS.items():
        node, dnode = user, defaults
        for k in keys[:-1]:
            node = node.get(k) if isinstance(node, dict) else None
            dnode = dnode.get(k) if isinstance(dnode, dict) else None
        if isinstance(node, dict) and isinstance(dnode, dict) and keys[-1] in node and keys[-1] in dnode:
            if node[keys[-1]] in olds and node[keys[-1]] != dnode[keys[-1]]:
                changed.append(f"{'.'.join(keys)}: {node[keys[-1]]} -> {dnode[keys[-1]]}")
                node[keys[-1]] = copy.deepcopy(dnode[keys[-1]])
    for keys in _LEGACY_DROP:
        node = user
        for k in keys[:-1]:
            node = node.get(k) if isinstance(node, dict) else None
        if isinstance(node, dict) and keys[-1] in node:
            node.pop(keys[-1])
    return changed


def load_config(path: str | Path | None = None) -> Cfg:
    """Load a config file on top of the built-in defaults: a config.yaml from an OLDER version
    (missing sections/keys) works unchanged - every missing setting gets its current default."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    if not isinstance(user, dict):
        raise ValueError(f"{path} is not a valid config file (expected 'section: values')")
    defaults = load_defaults(path)
    migrated = _migrate(user, defaults)
    data = _merge(defaults, user)
    data["_migrated"] = migrated
    data["paths"] = _merge({"calib_images": "data/calibration/stereo_images", "calib_dir": "data/calibration",
                            "scans_dir": "data/scans", "output_dir": "data/output"}, data.get("paths") or {})
    cfg = Cfg(data)
    base = path.resolve().parent
    resolved = {}
    for key, value in data.get("paths", {}).items():
        p = Path(value)
        resolved[key] = str(p if p.is_absolute() else (base / p))
    _select_calibration(user, resolved, cfg)
    cfg["paths"] = resolved
    cfg["_config_path"] = str(path.resolve())
    return cfg


def _select_calibration(user, resolved, cfg):
    """Several calibrations live in data/calibrations/<name>; calib_dir / calib_images point at the
    ACTIVE one (or SCANNER_CALIB=<name>). An absolute calib_dir in the file, or SCANNER_CALIB_DIR,
    is used as it is."""
    import os
    from . import workspace as ws
    explicit = os.environ.get("SCANNER_CALIB_DIR")
    if explicit:
        resolved["calib_dir"] = str(Path(explicit).resolve())
        resolved["calib_images"] = str(Path(explicit).resolve() / "stereo_images")
        cfg["_calibration"] = Path(explicit).name
        return
    if Path(str((user.get("paths") or {}).get("calib_dir", "data/calibration"))).is_absolute():
        cfg["_calibration"] = Path(resolved["calib_dir"]).name
        return
    resolved.setdefault("calibrations_dir", str(ws.data_root(resolved) / ws.CAL_DIR))
    try:
        ws.ensure_layout(resolved)
    except OSError:
        pass
    name = ws.active_calibration(resolved)
    d = Path(resolved["calibrations_dir"]) / name
    resolved["calib_dir"] = str(d)
    resolved["calib_images"] = str(d / "stereo_images")
    cfg["_calibration"] = name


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
        if not stripped.strip() or stripped.startswith("#") or stripped.startswith("- ") or stripped.strip() == "-":
            continue                                 # comments and items of block-style lists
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
            # the old value may continue on the next lines (block-style list / mapping): remove it
            j = i + 1
            while j < len(lines):
                st = lines[j].lstrip(" ")
                ind = len(lines[j]) - len(st)
                if not st.strip():
                    break
                if (st.startswith("- ") or st.strip() == "-") and ind >= indent or ind > indent:
                    del lines[j]
                    continue
                break
            done = True
            break
    if not done:
        # the key (or its section) is missing - an older config file: add it, keep the rest as is
        lines = _insert_key(lines, parts, key, yaml_val)
    path.write_text("".join(lines), encoding="utf-8")


def _insert_key(lines, parts, key, yaml_val):
    """Insert 'key: value' under the section path `parts`, creating missing sections."""
    found, inside = -1, [False] * len(parts)     # index of the deepest existing header
    depth_found = 0
    for i, line in enumerate(lines):
        stripped = line.lstrip(" ")
        if not stripped.strip() or stripped.startswith("#"):
            continue
        level = (len(line) - len(stripped)) // 2
        name = stripped.split(":", 1)[0].strip()
        if level < len(parts):
            if name == parts[level] and all(inside[:level]):
                inside[level] = True
                for j in range(level + 1, len(parts)):
                    inside[j] = False
                if level + 1 > depth_found or (level + 1 == depth_found):
                    found, depth_found = i, level + 1
            else:
                for j in range(level, len(parts)):
                    inside[j] = False
    new = [("  " * d) + f"{parts[d]}:\n" for d in range(depth_found, len(parts))]
    new.append(("  " * len(parts)) + f"{key}: {yaml_val}\n")
    if found < 0:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        return lines + ["\n"] + new
    return lines[:found + 1] + new + lines[found + 1:]

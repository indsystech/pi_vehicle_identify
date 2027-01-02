"""Config loading / saving.

Uses ruamel.yaml round-trip mode so that saving ROI coordinates from the
dashboard keeps all comments and ordering in config.yaml intact.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq

BASE_DIR = Path(__file__).resolve().parent
_yaml = YAML()
_yaml.preserve_quotes = True
_yaml.width = 4096
_yaml.indent(mapping=2, sequence=4, offset=2)   # matches the style of the shipped config.yaml
_yaml.representer.add_representer(
    type(None), lambda r, _d: r.represent_scalar("tag:yaml.org,2002:null", "null"))
_lock = threading.Lock()


def resolve_path(p: str | os.PathLike) -> Path:
    """Paths in config are relative to the application directory."""
    path = Path(p)
    return path if path.is_absolute() else (BASE_DIR / path)


def load_config(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        cfg = _yaml.load(f)
    validate(cfg)
    return cfg


def validate(cfg: Any) -> None:
    bays = cfg.get("bays") or []
    if not bays:
        raise ValueError("config.yaml: at least one bay must be defined under 'bays'")
    ids = [int(b["id"]) for b in bays]
    if len(ids) != len(set(ids)):
        raise ValueError("config.yaml: bay ids must be unique")
    for b in bays:
        if "camera" not in b or "sensor" not in b:
            raise ValueError(f"config.yaml: bay {b.get('id')} needs 'camera' and 'sensor' sections")


def _flow_seq(items) -> CommentedSeq:
    seq = CommentedSeq(items)
    seq.fa.set_flow_style()
    return seq


def save_roi(path: str | os.PathLike, cfg: Any, bay_id: int,
             roi: list[int] | None, polygon: list[list[int]] | None) -> None:
    """Update ROI of one bay in the in-memory config AND atomically on disk."""
    def apply(b: Any) -> None:
        b["roi"] = _flow_seq([int(v) for v in roi]) if roi else None
        b["roi_polygon"] = (
            _flow_seq([_flow_seq([int(x), int(y)]) for x, y in polygon])
            if polygon else None
        )
    _update_bay(path, cfg, bay_id, apply)


def save_auto_process(path: str | os.PathLike, cfg: Any, bay_id: int, enabled: bool, source: str) -> None:
    """Persist the dashboard's Auto Process toggle / motion source for one bay."""
    def apply(b: Any) -> None:
        ap = b.get("auto_process")
        if ap is None:
            ap = b["auto_process"] = CommentedMap()
        ap["enabled"] = bool(enabled)
        ap["source"] = str(source)
    _update_bay(path, cfg, bay_id, apply)


def _update_bay(path: str | os.PathLike, cfg: Any, bay_id: int, apply) -> None:
    with _lock:
        # Re-read from disk so manual edits made meanwhile are not lost.
        with open(path, "r", encoding="utf-8") as f:
            disk = _yaml.load(f)
        for target in (disk, cfg):
            for b in target["bays"]:
                if int(b["id"]) == int(bay_id):
                    apply(b)
                    break
            else:
                raise KeyError(f"bay {bay_id} not found")
        d = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(prefix=".config.", suffix=".yaml", dir=d)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                _yaml.dump(disk, f)
            if os.path.exists(path):
                shutil.copyfile(path, str(path) + ".bak")
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

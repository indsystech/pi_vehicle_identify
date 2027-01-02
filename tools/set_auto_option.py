#!/usr/bin/env python3
"""Set auto_process options of one bay in config.yaml without touching anything else
(ROI, comments and other settings are preserved).

  sudo -u anpr /opt/anpr/venv/bin/python /opt/anpr/tools/set_auto_option.py \
       --config /opt/anpr/config.yaml --bay 1 onvif_username=onvif onvif_password='secret'

Values that look like numbers / true / false are stored as such. Restart the service afterwards.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config_loader import _update_bay, load_config  # noqa: E402
from ruamel.yaml.comments import CommentedMap  # noqa: E402


def parse_value(v: str):
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--bay", type=int, required=True)
    ap.add_argument("pairs", nargs="+", metavar="key=value")
    a = ap.parse_args()
    updates = {}
    for p in a.pairs:
        if "=" not in p:
            ap.error(f"expected key=value, got {p!r}")
        k, v = p.split("=", 1)
        updates[k.strip()] = parse_value(v)
    cfg = load_config(a.config)

    def apply(b):
        ap_ = b.get("auto_process")
        if ap_ is None:
            ap_ = b["auto_process"] = CommentedMap()
        for k, v in updates.items():
            ap_[k] = v

    _update_bay(a.config, cfg, a.bay, apply)
    shown = {k: ("****" if "password" in k else v) for k, v in updates.items()}
    print(f"bay {a.bay} auto_process updated: {shown}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Check a bay camera without starting the service.

    python tools/test_camera.py --bay 1            # ISAPI snapshot + RTSP check
    python tools/test_camera.py --bay 1 --pipeline # also run the full ANPR pipeline on a burst

Saves the images to /tmp/anpr_buffer/camera_test_bay<N>_*.jpg
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from camera_client import CameraClient, decode_frame  # noqa: E402
from config_loader import BASE_DIR, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bay", type=int, default=1)
    ap.add_argument("--config", default=str(BASE_DIR / "config.yaml"))
    ap.add_argument("--pipeline", action="store_true", help="run detection + OCR on a 3-frame burst")
    ap.add_argument("--out", default="/tmp/anpr_buffer")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(a.config)
    bay = next((b for b in cfg["bays"] if int(b["id"]) == a.bay), None)
    if bay is None:
        print(f"bay {a.bay} not in config"); return 2
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cam = CameraClient(a.bay, bay["camera"])
    ok = True

    print(f"\n== Bay {a.bay}  camera {cam.ip}  ({cam.type})")
    print(f"   ISAPI: {cam.snapshot_url}")
    t = time.time()
    try:
        jpg = cam.snapshot_jpeg()
        img = decode_frame(jpg)
        p = out / f"camera_test_bay{a.bay}_isapi.jpg"; p.write_bytes(jpg)
        print(f"   OK  {img.shape[1]}x{img.shape[0]}  {len(jpg)/1024:.0f} KB  {1000*(time.time()-t):.0f} ms -> {p}")
        if img.shape[1] < 2560:
            print("   NOTE: main stream is below 2560x1440 - set 4MP in camera Video settings for best OCR")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"   FAIL {e}")

    if cam.type != "mock":
        print(f"   RTSP : {cam.rtsp_url.replace(cam.password, '****') if cam.password else cam.rtsp_url}")
        t = time.time()
        frames = cam._rtsp_burst(1, 0.0)
        if frames:
            p = out / f"camera_test_bay{a.bay}_rtsp.jpg"; cv2.imwrite(str(p), frames[0])
            print(f"   OK  {frames[0].shape[1]}x{frames[0].shape[0]}  {1000*(time.time()-t):.0f} ms -> {p}")
        else:
            print("   FAIL RTSP (fallback only - not fatal if ISAPI works)")

    if a.pipeline:
        from vision_pipeline import VisionPipeline
        vp = VisionPipeline(cfg.get("vision") or {}, cfg.get("storage") or {}, cfg.get("plate") or {})
        vp.load()
        cap = cam.capture_burst(int(cfg["capture"]["burst_count"]), float(cfg["capture"]["burst_interval_s"]))
        print(f"\n   burst: {len(cap.frames)} frames via {cap.source} {cap.error}")
        if cap.frames:
            res = vp.analyze_burst(cap.frames, bay.get("roi"), bay.get("roi_polygon"), bay.get("name", ""))
            snap, plate = res.pop("snapshot_jpeg"), res.pop("plate_jpeg")
            if snap:
                (out / f"camera_test_bay{a.bay}_annotated.jpg").write_bytes(snap)
            if plate:
                (out / f"camera_test_bay{a.bay}_plate.jpg").write_bytes(plate)
            for k, v in res.items():
                print(f"   {k:20s}: {v}")
    cam.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

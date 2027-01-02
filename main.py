#!/usr/bin/env python3
"""ANPR Dock Service - entrypoint.

  * FastAPI server: dashboard (/), ROI calibration (/calibrate), JSON API,
    ESP32 sensor webhook, media from the RAM-disk buffer.
  * SensorManager: per-bay debounce state machine (GPIO / ultrasonic / webhook / MQTT).
  * ONE worker thread consuming ONE queue.Queue -> bays never run inference at the
    same time, so peak RAM stays bounded on the 2 GB Raspberry Pi 4B.

Run:  python main.py --config config.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import logging
import os
import queue
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse

from camera_client import CameraClient
from config_loader import BASE_DIR, load_config, save_auto_process, save_roi
from motion_detector import SOURCES as MOTION_SOURCES, MotionMonitor
from sensor_manager import SensorManager, parse_presence
from storage_sync import Storage, lan_ip
from vision_pipeline import VisionPipeline

log = logging.getLogger("main")
START_TIME = time.time()
TEMPLATE = BASE_DIR / "templates" / "index.html"


# ======================================================================
class AnprService:
    def __init__(self, config_path: str):
        self.config_path = config_path
        self.cfg = load_config(config_path)
        self.cameras = {int(b["id"]): CameraClient(int(b["id"]), b["camera"]) for b in self.cfg["bays"]}
        self.storage = Storage(self.cfg)
        cap = self.cfg.get("capture") or {}
        self.burst_count = int(cap.get("burst_count", 3))
        self.burst_interval = float(cap.get("burst_interval_s", 0.5))
        self.jobs: "queue.Queue[tuple[int, str, float]]" = queue.Queue(maxsize=int(cap.get("queue_max", 8)))
        self._queued: set[tuple[int, str]] = set()
        self._qlock = threading.Lock()
        self.pipeline = VisionPipeline(self.cfg.get("vision") or {}, self.cfg.get("storage") or {},
                                       self.cfg.get("plate") or {})
        self.sensors = SensorManager(self.cfg, on_capture=self.enqueue,
                                     on_departure=self.storage.departure_event)
        self.motion = {int(b["id"]): MotionMonitor(int(b["id"]), b, self.cameras[int(b["id"])], self.enqueue)
                       for b in self.cfg["bays"]}
        self.busy: Optional[dict] = None
        self.last_error: dict[int, str] = {}
        self.jobs_done = 0
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._preview_lock = threading.Lock()

    def bay_cfg(self, bay_id: int) -> dict:
        for b in self.cfg["bays"]:
            if int(b["id"]) == int(bay_id):
                return b
        raise KeyError(bay_id)

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self.storage.start()
        self._worker = threading.Thread(target=self._work_loop, name="anpr-worker", daemon=True)
        self._worker.start()
        self.sensors.start()
        for m in self.motion.values():
            m.start()                 # no-op unless auto_process.enabled
        threading.Thread(target=self._memory_guard, name="mem-guard", daemon=True).start()
        log.info("Service started - dashboard at http://%s:%s/", lan_ip(),
                 (self.cfg.get("server") or {}).get("port", 8080))

    def stop(self) -> None:
        log.info("Stopping service")
        self._stop.set()
        for m in self.motion.values():
            m.stop()
        self.sensors.stop()
        if self._worker:
            self._worker.join(timeout=10)
        for c in self.cameras.values():
            c.close()
        self.storage.stop()

    def _memory_guard(self) -> None:
        """Last line of defence against slow leaks: if RSS stays above the limit while
        the worker is idle, exit so systemd restarts a clean process (Restart=always)."""
        limit = float((self.cfg.get("server") or {}).get("max_rss_mb", 680))
        try:
            import psutil
            proc = psutil.Process()
        except Exception:  # noqa: BLE001
            return
        strikes = 0
        while not self._stop.wait(30):
            rss = proc.memory_info().rss / 1048576
            if rss > limit and self.busy is None and self.jobs.empty():
                gc.collect()
                rss = proc.memory_info().rss / 1048576
                strikes = strikes + 1 if rss > limit else 0
                log.warning("RSS %.0f MB above limit %.0f MB (strike %d/3)", rss, limit, strikes)
                if strikes >= 3:
                    log.critical("Memory limit exceeded - exiting for a clean systemd restart")
                    logging.shutdown()
                    os._exit(3)
            else:
                strikes = 0

    # ---------------------------------------------------------------- queue
    def enqueue(self, bay_id: int, reason: str) -> bool:
        key = (int(bay_id), reason)
        with self._qlock:
            if key in self._queued:
                return reason == "sensor"          # already pending -> treat as accepted
            try:
                self.jobs.put_nowait((int(bay_id), reason, time.time()))
            except queue.Full:
                return False
            self._queued.add(key)
        log.info("Bay %s: capture job queued (%s), queue=%d", bay_id, reason, self.jobs.qsize())
        return True

    def _work_loop(self) -> None:
        try:
            self.pipeline.load()
        except Exception:  # noqa: BLE001
            log.exception("pipeline load failed")
        while not self._stop.is_set():
            try:
                bay_id, reason, queued_at = self.jobs.get(timeout=1.0)
            except queue.Empty:
                continue
            with self._qlock:
                self._queued.discard((bay_id, reason))
            self.busy = {"bay_id": bay_id, "reason": reason, "since": time.time()}
            result = None
            try:
                result = self._run_job(bay_id, reason, queued_at)
            except Exception as e:  # noqa: BLE001
                log.exception("Bay %s: job failed", bay_id)
                self.last_error[bay_id] = f"job failed: {e}"
            finally:
                self.sensors.capture_done(bay_id, result, reason)
                self.busy = None
                self.jobs_done += 1
                self.jobs.task_done()
                gc.collect()

    def _run_job(self, bay_id: int, reason: str, queued_at: float) -> Optional[dict]:
        bay = self.bay_cfg(bay_id)
        cam = self.cameras[bay_id]
        t0 = time.time()
        log.info("Bay %s: capturing burst of %d (%s)", bay_id, self.burst_count, reason)
        cap = cam.capture_burst(self.burst_count, self.burst_interval)
        if not cap.frames:
            self.last_error[bay_id] = f"camera: {cap.error or 'no frames'}"
            log.error("Bay %s: no frames captured: %s", bay_id, cap.error)
            return None
        frames = cap.frames
        cap.frames = []
        roi = list(bay.get("roi")) if bay.get("roi") else None
        poly = [list(p) for p in bay.get("roi_polygon")] if bay.get("roi_polygon") else None
        res = self.pipeline.analyze_burst(frames, roi, poly, str(bay.get("name", f"Bay {bay_id}")))
        del frames
        res["capture_source"] = cap.source
        if cap.error:
            res["error"] = cap.error
        rec = self.storage.save_detection(bay_id, str(bay.get("name", "")), res, reason)
        self.last_error[bay_id] = ""
        log.info("Bay %s: RESULT plate=%s conf=%.2f type=%s color=%s (%d ms, waited %d ms)",
                 bay_id, rec.get("plate_formatted") or rec.get("plate") or "-", rec.get("confidence", 0),
                 rec.get("vehicle_type"), rec.get("vehicle_color"),
                 int((time.time() - t0) * 1000), int((t0 - queued_at) * 1000))
        return rec

    # --------------------------------------------------------------- status
    def status(self) -> dict:
        bays = self.sensors.status()
        for b in bays:
            cam = self.cameras[b["bay_id"]]
            b["camera_ip"] = cam.ip
            b["camera_type"] = cam.type
            b["camera_last_ok"] = cam.last_ok or None
            b["last_error"] = self.last_error.get(b["bay_id"], "") or cam.last_error
            b["queued"] = any(k[0] == b["bay_id"] for k in self._queued)
            b["processing"] = bool(self.busy and self.busy["bay_id"] == b["bay_id"])
            b.update(self.motion[b["bay_id"]].status())
        return {
            "site": (self.cfg.get("site") or {}).get("name", "ANPR"),
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "bays": bays,
            "system": system_stats(self),
        }


def system_stats(svc: AnprService) -> dict:
    out: dict[str, Any] = {
        "uptime_s": int(time.time() - START_TIME),
        "queue": svc.jobs.qsize(),
        "busy": svc.busy,
        "jobs_done": svc.jobs_done,
        "models_ready": svc.pipeline.ready,
        "model_errors": svc.pipeline.errors,
        "ocr": svc.pipeline.ocr.flavour if svc.pipeline.ocr else None,
        "outbox": svc.storage.outbox_count(),
        "webhook_enabled": bool((svc.cfg.get("webhook") or {}).get("enabled")),
        "webhook_last_error": svc.storage.webhook_last_error,
        "buffer_mb": svc.storage.buffer_usage_mb(),
    }
    try:
        import psutil
        p = psutil.Process()
        out["rss_mb"] = round(p.memory_info().rss / 1048576, 1)
        vm = psutil.virtual_memory()
        out["mem_avail_mb"] = round(vm.available / 1048576)
        out["cpu_pct"] = psutil.cpu_percent(interval=None)
    except Exception:  # noqa: BLE001
        pass
    try:
        out["cpu_temp_c"] = round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000, 1)
    except (OSError, ValueError):
        pass
    return out


# ======================================================================
def create_app(svc: AnprService) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        svc.start()
        yield
        svc.stop()

    app = FastAPI(title="ANPR Dock Service", lifespan=lifespan, docs_url="/docs", redoc_url=None)
    token = str((svc.cfg.get("server") or {}).get("api_token") or "")
    page_cache: dict[str, str] = {}

    def page() -> HTMLResponse:
        if "html" not in page_cache or os.environ.get("ANPR_DEV"):
            page_cache["html"] = TEMPLATE.read_text(encoding="utf-8")
        return HTMLResponse(page_cache["html"], headers={"Cache-Control": "no-cache"})

    def check_bay(bay_id: int) -> None:
        if bay_id not in svc.cameras:
            raise HTTPException(404, f"unknown bay {bay_id}")

    # ---------------------------------------------------------------- pages
    @app.get("/", response_class=HTMLResponse)
    def index():
        return page()

    @app.get("/calibrate", response_class=HTMLResponse)
    def calibrate():
        return page()

    # ------------------------------------------------------------------ API
    @app.get("/api/health")
    def health():
        return {"ok": True, "models_ready": svc.pipeline.ready, "uptime_s": int(time.time() - START_TIME)}

    @app.get("/api/status")
    def status():
        return svc.status()

    @app.post("/api/auto/{bay_id}")
    async def set_auto(bay_id: int, request: Request):
        """Auto Process toggle: JSON {"enabled": bool, "source": "pi"|"camera"}."""
        check_bay(bay_id)
        try:
            body = await request.json()
            enabled = bool(body["enabled"])
        except Exception:  # noqa: BLE001
            raise HTTPException(400, 'JSON body {"enabled": true|false, "source": "pi"|"camera"} required')
        mon = svc.motion[bay_id]
        source = str(body.get("source") or mon.source).lower()
        if source not in MOTION_SOURCES:
            raise HTTPException(400, f"source must be one of {list(MOTION_SOURCES)}")
        await asyncio.to_thread(mon.configure, enabled, source)
        save_auto_process(svc.config_path, svc.cfg, bay_id, enabled, source)
        return {"ok": True, "bay_id": bay_id, **mon.status()}

    @app.post("/api/trigger/{bay_id}")
    def trigger(bay_id: int):
        check_bay(bay_id)
        if not svc.enqueue(bay_id, "manual"):
            raise HTTPException(409, "a manual capture for this bay is already queued (or queue full)")
        return JSONResponse({"queued": True, "bay_id": bay_id, "queue": svc.jobs.qsize()}, status_code=202)

    async def _sensor(bay_id: int, request: Request, present: Optional[str]):
        check_bay(bay_id)
        if token:
            given = request.headers.get("x-api-key") or request.query_params.get("token")
            if given != token:
                raise HTTPException(401, "invalid api token")
        value: Any = present
        if value is None:
            body = await request.body()
            value = body or b"0"
        state = parse_presence(value)
        svc.sensors.set_presence(bay_id, state, source="webhook")
        return {"ok": True, "bay_id": bay_id, "present": state}

    @app.post("/api/sensor/{bay_id}")
    async def sensor_post(bay_id: int, request: Request, present: Optional[str] = None):
        return await _sensor(bay_id, request, present)

    @app.get("/api/sensor/{bay_id}")
    async def sensor_get(bay_id: int, request: Request, present: Optional[str] = None):
        if present is None:
            raise HTTPException(400, "use ?present=1 or ?present=0")
        return await _sensor(bay_id, request, present)

    @app.get("/api/detections")
    def detections(limit: int = 100, q: str = "", bay: Optional[int] = None):
        return {"items": svc.storage.list_detections(limit, q.strip(), bay)}

    @app.get("/api/export/csv")
    def export_csv():
        fn = f"anpr_logs_{datetime.now():%Y%m%d_%H%M}.csv"
        return StreamingResponse(svc.storage.export_csv(), media_type="text/csv; charset=utf-8",
                                 headers={"Content-Disposition": f'attachment; filename="{fn}"'})

    @app.get("/api/camera/{bay_id}/preview")
    def preview(bay_id: int, width: int = 1280):
        check_bay(bay_id)
        if not svc._preview_lock.acquire(timeout=15):
            raise HTTPException(429, "another preview is in progress")
        try:
            data, w, h = svc.cameras[bay_id].preview_jpeg(max(320, min(width, 2560)))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"camera error: {e}") from e
        finally:
            svc._preview_lock.release()
            gc.collect()
        return Response(data, media_type="image/jpeg",
                        headers={"X-Orig-Width": str(w), "X-Orig-Height": str(h),
                                 "Cache-Control": "no-store"})

    @app.get("/api/config/roi")
    def get_roi():
        return {"bays": [{"bay_id": int(b["id"]), "name": b.get("name"),
                          "roi": list(b["roi"]) if b.get("roi") else None,
                          "roi_polygon": [list(p) for p in b["roi_polygon"]] if b.get("roi_polygon") else None}
                         for b in svc.cfg["bays"]]}

    @app.post("/api/config/roi")
    async def set_roi(request: Request):
        try:
            body = await request.json()
            bay_id = int(body["bay_id"])
        except Exception:  # noqa: BLE001
            raise HTTPException(400, "JSON body {bay_id, roi:[x1,y1,x2,y2]|null, roi_polygon?} required")
        check_bay(bay_id)
        roi = body.get("roi")
        poly = body.get("roi_polygon")
        if roi is not None:
            try:
                x1, y1, x2, y2 = [int(round(float(v))) for v in roi]
            except Exception:  # noqa: BLE001
                raise HTTPException(400, "roi must be 4 numbers")
            x1, x2 = sorted((max(0, x1), max(0, x2)))
            y1, y2 = sorted((max(0, y1), max(0, y2)))
            if x2 - x1 < 32 or y2 - y1 < 32 or x2 > 10000 or y2 > 10000:
                raise HTTPException(400, "roi too small or out of range")
            roi = [x1, y1, x2, y2]
        if poly is not None:
            try:
                poly = [[int(round(float(x))), int(round(float(y)))] for x, y in poly]
            except Exception:  # noqa: BLE001
                raise HTTPException(400, "roi_polygon must be [[x,y],...]")
            if len(poly) < 3:
                poly = None
        save_roi(svc.config_path, svc.cfg, bay_id, roi, poly)
        log.info("Bay %s ROI saved: roi=%s polygon=%s", bay_id, roi, poly)
        return {"ok": True, "bay_id": bay_id, "roi": roi, "roi_polygon": poly}

    @app.get("/media/{rel:path}")
    def media(rel: str):
        p = svc.storage.media_path(rel)
        if p is None:
            raise HTTPException(404, "not found (images are kept for 1 hour)")
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    return app


# ======================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="ANPR Dock Service")
    ap.add_argument("--config", default=str(BASE_DIR / "config.yaml"))
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)-7s %(name)-8s %(message)s")
    svc = AnprService(args.config)
    level = str((svc.cfg.get("logging") or {}).get("level", "INFO")).upper()
    logging.getLogger().setLevel(getattr(logging, level, logging.INFO))
    srv = svc.cfg.get("server") or {}
    uvicorn.run(create_app(svc), host=args.host or srv.get("host", "0.0.0.0"),
                port=args.port or int(srv.get("port", 8080)), workers=1,
                log_level="warning", access_log=False)


if __name__ == "__main__":
    main()

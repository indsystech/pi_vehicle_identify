"""Storage + sync.

* RAM-disk image buffer (/tmp/anpr_buffer, tmpfs) - annotated snapshots, plate crops
  and rolling 400 px thumbnails; files older than 1 h are deleted, total size capped.
* SQLite (anpr_logs.db): last N detections for the dashboard + webhook outbox.
* Webhook dispatcher thread: POSTs JSON events; if the backend is offline they stay in
  the SQLite outbox and are retried in order with exponential backoff.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import logging
import os
import socket
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

import cv2
import numpy as np
import requests

from config_loader import resolve_path

log = logging.getLogger("storage")

SUBDIRS = ("snapshots", "plates", "thumbs")

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    ts_iso TEXT NOT NULL,
    bay_id INTEGER NOT NULL,
    bay_name TEXT,
    plate TEXT,
    plate_formatted TEXT,
    plate_valid INTEGER,
    confidence REAL,
    vehicle_type TEXT,
    vehicle_color TEXT,
    trigger TEXT,
    snapshot TEXT,
    plate_img TEXT,
    thumb TEXT,
    plate_thumb TEXT,
    extra TEXT
);
CREATE INDEX IF NOT EXISTS ix_det_ts ON detections(ts);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created REAL NOT NULL,
    payload TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt REAL NOT NULL DEFAULT 0,
    last_error TEXT
);
"""


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))     # no packet is sent
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


class Storage:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.sc = cfg.get("storage") or {}
        self.wc = cfg.get("webhook") or {}
        self.site = cfg.get("site") or {}
        self.port = int((cfg.get("server") or {}).get("port", 8080))
        self.buffer = Path(self.sc.get("buffer_dir", "/tmp/anpr_buffer"))
        self.history_limit = int(self.sc.get("history_limit", 100))
        for d in SUBDIRS:
            (self.buffer / d).mkdir(parents=True, exist_ok=True)

        db_path = resolve_path(self.sc.get("db_path", "data/anpr_logs.db"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._db = sqlite3.connect(str(db_path), check_same_thread=False, timeout=10)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)
        self._db.commit()
        self._lock = threading.Lock()

        self._stop = threading.Event()
        self._wake = threading.Event()
        self._threads: list[threading.Thread] = []
        self._http = requests.Session()
        self.webhook_last_ok: float = 0.0
        self.webhook_last_error: str = ""

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._threads = [
            threading.Thread(target=self._dispatch_loop, name="webhook", daemon=True),
            threading.Thread(target=self._cleanup_loop, name="cleaner", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        for t in self._threads:
            t.join(timeout=3)
        with self._lock:
            self._db.close()

    # --------------------------------------------------------------- images
    def _write(self, rel: str, data: bytes) -> str:
        p = self.buffer / rel
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)
        return rel

    def _thumb(self, data: bytes, width: int) -> bytes:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return b""
        h, w = img.shape[:2]
        if w > width:
            img = cv2.resize(img, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        del img
        return buf.tobytes() if ok else b""

    def save_images(self, bay_id: int, ts: float, snapshot: bytes, plate: bytes) -> dict[str, str]:
        stamp = datetime.fromtimestamp(ts).strftime("%Y%m%d_%H%M%S") + f"_{int(ts * 1000) % 1000:03d}"
        base = f"bay{bay_id}_{stamp}"
        tw = int(self.sc.get("thumbnail_width", 400))
        out = {"snapshot": "", "plate_img": "", "thumb": "", "plate_thumb": ""}
        try:
            if snapshot:
                out["snapshot"] = self._write(f"snapshots/{base}.jpg", snapshot)
                t = self._thumb(snapshot, tw)
                if t:
                    out["thumb"] = self._write(f"thumbs/{base}.jpg", t)
            if plate:
                out["plate_img"] = self._write(f"plates/{base}_plate.jpg", plate)
                t = self._thumb(plate, tw)
                if t:
                    out["plate_thumb"] = self._write(f"thumbs/{base}_plate.jpg", t)
        except OSError as e:
            log.error("Saving images failed: %s", e)
        return out

    def media_path(self, rel: str) -> Optional[Path]:
        """Resolve /media/<rel> safely inside the buffer dir."""
        p = (self.buffer / rel).resolve()
        root = self.buffer.resolve()
        if root not in p.parents or not p.is_file():
            return None
        return p

    # ----------------------------------------------------------- detections
    def save_detection(self, bay_id: int, bay_name: str, result: dict, trigger: str) -> dict:
        ts = time.time()
        ts_iso = datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")
        snap = result.pop("snapshot_jpeg", b"") or b""
        plate = result.pop("plate_jpeg", b"") or b""
        files = self.save_images(bay_id, ts, snap, plate)
        extra = {k: result.get(k) for k in ("votes", "candidates", "frames_processed", "processing_ms",
                                             "vehicle_type_conf", "vehicle_color_conf", "capture_source",
                                             "error")}
        rec = {
            "ts": ts, "ts_iso": ts_iso, "bay_id": bay_id, "bay_name": bay_name,
            "plate": result.get("plate_number", ""), "plate_formatted": result.get("plate_formatted", ""),
            "plate_valid": 1 if result.get("plate_valid") else 0,
            "confidence": float(result.get("confidence") or 0.0),
            "vehicle_type": result.get("vehicle_type", "Unknown"),
            "vehicle_color": result.get("vehicle_color", "Unknown"),
            "trigger": trigger, **files, "extra": json.dumps(extra, default=str),
        }
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO detections (ts, ts_iso, bay_id, bay_name, plate, plate_formatted, plate_valid,"
                " confidence, vehicle_type, vehicle_color, trigger, snapshot, plate_img, thumb, plate_thumb,"
                " extra) VALUES (:ts,:ts_iso,:bay_id,:bay_name,:plate,:plate_formatted,:plate_valid,"
                ":confidence,:vehicle_type,:vehicle_color,:trigger,:snapshot,:plate_img,:thumb,:plate_thumb,"
                ":extra)", rec)
            rec["id"] = cur.lastrowid
            self._db.execute("DELETE FROM detections WHERE id NOT IN "
                             "(SELECT id FROM detections ORDER BY id DESC LIMIT ?)", (self.history_limit,))
            self._db.commit()

        if self.wc.get("enabled"):
            self.enqueue_event(self._payload("arrival", rec, snap))
        del snap, plate
        return self._public(rec)

    def _payload(self, event: str, rec: dict, snapshot: bytes = b"") -> dict:
        mode = str(self.wc.get("snapshot_mode", "path")).lower()
        snap_field: Optional[str] = None
        snap_url = None
        if rec.get("snapshot"):
            snap_url = f"http://{lan_ip()}:{self.port}/media/{rec['snapshot']}"
        if mode == "base64" and snapshot:
            snap_field = base64.b64encode(snapshot).decode("ascii")
        elif mode == "path" and rec.get("snapshot"):
            snap_field = str(self.buffer / rec["snapshot"])
        return {
            "event": event,
            "device_id": self.site.get("device_id", ""),
            "site": self.site.get("name", ""),
            "bay_id": rec.get("bay_id"),
            "timestamp": rec.get("ts_iso"),
            "plate_number": rec.get("plate", ""),
            "plate_formatted": rec.get("plate_formatted", ""),
            "plate_valid": bool(rec.get("plate_valid")),
            "confidence": round(float(rec.get("confidence") or 0), 4),
            "vehicle_type": rec.get("vehicle_type"),
            "vehicle_color": rec.get("vehicle_color"),
            "trigger": rec.get("trigger"),
            "snapshot_base64_or_path": snap_field,
            "snapshot_url": snap_url,
        }

    def departure_event(self, bay_id: int, vehicle: Optional[dict], arrived_at: float) -> None:
        if not self.wc.get("enabled"):
            return
        now = time.time()
        p = {
            "event": "departure",
            "device_id": self.site.get("device_id", ""),
            "site": self.site.get("name", ""),
            "bay_id": bay_id,
            "timestamp": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds"),
            "plate_number": (vehicle or {}).get("plate", ""),
            "plate_formatted": (vehicle or {}).get("plate_formatted", ""),
            "vehicle_type": (vehicle or {}).get("vehicle_type"),
            "vehicle_color": (vehicle or {}).get("vehicle_color"),
            "dwell_seconds": int(now - arrived_at) if arrived_at else None,
        }
        self.enqueue_event(p)

    @staticmethod
    def _public(rec: dict) -> dict:
        d = dict(rec)
        if isinstance(d.get("extra"), str):
            try:
                d["extra"] = json.loads(d["extra"])
            except ValueError:
                d["extra"] = {}
        d["plate_valid"] = bool(d.get("plate_valid"))
        d["confidence_pct"] = round(100 * float(d.get("confidence") or 0), 1)
        for k in ("snapshot", "plate_img", "thumb", "plate_thumb"):
            d[k + "_url"] = f"/media/{d[k]}" if d.get(k) else ""
        return d

    def list_detections(self, limit: int = 100, q: str = "", bay_id: Optional[int] = None) -> list[dict]:
        sql = "SELECT * FROM detections WHERE 1=1"
        args: list[Any] = []
        if bay_id:
            sql += " AND bay_id = ?"
            args.append(int(bay_id))
        if q:
            like = f"%{q.replace(' ', '').upper()}%"
            sql += " AND (plate LIKE ? OR UPPER(vehicle_type) LIKE ? OR UPPER(vehicle_color) LIKE ?)"
            args += [like, f"%{q.upper()}%", f"%{q.upper()}%"]
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(max(1, min(int(limit), 1000)))
        with self._lock:
            rows = [dict(r) for r in self._db.execute(sql, args).fetchall()]
        return [self._public(r) for r in rows]

    def export_csv(self) -> Iterator[str]:
        rows = self.list_detections(limit=1000)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["Timestamp", "Dock Bay", "Plate Number", "Plate (raw)", "Valid", "Confidence %",
                    "Vehicle Type", "Vehicle Color", "Trigger", "Snapshot"])
        yield "\ufeff" + buf.getvalue()          # BOM so Excel opens UTF-8 correctly
        for r in rows:
            buf.seek(0); buf.truncate()
            w.writerow([r["ts_iso"], r["bay_name"] or r["bay_id"], r["plate_formatted"] or r["plate"],
                        r["plate"], "yes" if r["plate_valid"] else "no", r["confidence_pct"],
                        r["vehicle_type"], r["vehicle_color"], r["trigger"], r["snapshot"]])
            yield buf.getvalue()

    # -------------------------------------------------------------- webhook
    def enqueue_event(self, payload: dict) -> None:
        with self._lock:
            self._db.execute("INSERT INTO outbox (created, payload) VALUES (?, ?)",
                             (time.time(), json.dumps(payload, default=str)))
            maxrows = int(self.wc.get("outbox_max_rows", 5000))
            self._db.execute("DELETE FROM outbox WHERE id NOT IN "
                             "(SELECT id FROM outbox ORDER BY id DESC LIMIT ?)", (maxrows,))
            self._db.commit()
        self._wake.set()

    def _dispatch_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=5)
            self._wake.clear()
            if not self.wc.get("enabled") or not self.wc.get("url"):
                continue
            try:
                self._flush_outbox()
            except Exception:  # noqa: BLE001
                log.exception("webhook dispatcher error")

    def _flush_outbox(self) -> None:
        headers = {"Content-Type": "application/json"}
        if self.wc.get("auth_header"):
            headers["Authorization"] = str(self.wc["auth_header"])
        max_backoff = float(self.wc.get("max_retry_backoff_s", 300))
        while not self._stop.is_set():
            now = time.time()
            with self._lock:
                row = self._db.execute("SELECT id, payload, attempts FROM outbox WHERE next_attempt <= ? "
                                       "ORDER BY id LIMIT 1", (now,)).fetchone()
            if row is None:
                return
            try:
                r = self._http.post(self.wc["url"], data=row["payload"], headers=headers,
                                    timeout=float(self.wc.get("timeout_s", 5)))
                if 200 <= r.status_code < 300:
                    with self._lock:
                        self._db.execute("DELETE FROM outbox WHERE id = ?", (row["id"],))
                        self._db.commit()
                    self.webhook_last_ok = time.time()
                    self.webhook_last_error = ""
                    continue
                if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
                    # permanent rejection: drop it so the queue is not blocked forever
                    log.error("Webhook rejected event %s with HTTP %s - dropped", row["id"], r.status_code)
                    with self._lock:
                        self._db.execute("DELETE FROM outbox WHERE id = ?", (row["id"],))
                        self._db.commit()
                    continue
                err = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                err = type(e).__name__
            attempts = row["attempts"] + 1
            delay = min(max_backoff, 5 * (2 ** min(attempts, 10)))
            self.webhook_last_error = f"{err} (retry in {int(delay)}s)"
            log.warning("Webhook send failed (%s); %d queued, retry in %ds", err, self.outbox_count(), delay)
            with self._lock:
                self._db.execute("UPDATE outbox SET attempts=?, next_attempt=?, last_error=? WHERE id=?",
                                 (attempts, now + delay, err, row["id"]))
                self._db.commit()
            # keep order: wait for the head of the queue before sending newer ones
            self._wake.wait(timeout=delay)
            self._wake.clear()

    def outbox_count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM outbox").fetchone()[0])

    # -------------------------------------------------------------- cleanup
    def _cleanup_loop(self) -> None:
        interval = float(self.sc.get("cleanup_interval_s", 300))
        while not self._stop.is_set():
            try:
                self.cleanup()
            except Exception:  # noqa: BLE001
                log.exception("cleanup failed")
            self._stop.wait(interval)

    def cleanup(self) -> dict:
        now = time.time()
        max_age = float(self.sc.get("max_file_age_s", 3600))
        keep_thumbs = int(self.sc.get("thumbnails_keep", 50))
        removed = 0
        files: list[tuple[float, int, Path]] = []
        for sub in SUBDIRS:
            d = self.buffer / sub
            if not d.is_dir():
                d.mkdir(parents=True, exist_ok=True)
                continue
            entries = []
            for p in d.iterdir():
                try:
                    st = p.stat()
                except OSError:
                    continue
                entries.append((st.st_mtime, st.st_size, p))
            entries.sort(key=lambda e: e[0], reverse=True)
            for i, (mt, sz, p) in enumerate(entries):
                too_old = sub != "thumbs" and now - mt > max_age
                too_many = sub == "thumbs" and i >= keep_thumbs * 2      # snapshot + plate thumb
                stale_tmp = p.suffix == ".tmp" and now - mt > 60
                if too_old or too_many or stale_tmp:
                    try:
                        p.unlink(); removed += 1
                    except OSError:
                        pass
                else:
                    files.append((mt, sz, p))
        # global size cap: drop oldest (snapshots first, thumbnails last)
        cap = float(self.sc.get("max_buffer_mb", 20)) * 1024 * 1024
        total = sum(f[1] for f in files)
        if total > cap:
            files.sort(key=lambda f: (f[2].parent.name == "thumbs", f[0]))
            for mt, sz, p in files:
                if total <= cap:
                    break
                try:
                    p.unlink(); removed += 1; total -= sz
                except OSError:
                    pass
        if removed:
            log.info("Buffer cleanup: removed %d files, %.1f MB in use", removed, total / 1048576)
        return {"removed": removed, "bytes": total}

    def buffer_usage_mb(self) -> float:
        total = 0
        for sub in SUBDIRS:
            d = self.buffer / sub
            if d.is_dir():
                for p in d.iterdir():
                    try:
                        total += p.stat().st_size
                    except OSError:
                        pass
        return round(total / 1048576, 2)

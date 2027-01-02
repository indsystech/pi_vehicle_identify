"""Hikvision camera client.

Primary path : ISAPI JPEG snapshot over HTTP Digest auth
               http://<ip>/ISAPI/Streaming/channels/101/picture
Fallback     : RTSP main stream, opened only for the burst and released at once
               rtsp://<user>:<pass>@<ip>:554/Streaming/Channels/101

Frames are returned as raw JPEG bytes when possible (≈0.5 MB each instead of
an 11 MB decoded 2560x1440 array) so the burst stays cheap in RAM; decoding
happens one frame at a time inside the worker.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Union
from urllib.parse import quote

import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth

from config_loader import resolve_path

log = logging.getLogger("camera")

# Force TCP for RTSP (UDP drops packets on busy PoE switches -> smeared frames)
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")

Frame = Union[bytes, np.ndarray]   # JPEG bytes or decoded BGR image


def decode_frame(frame: Frame) -> np.ndarray | None:
    if isinstance(frame, np.ndarray):
        return frame
    arr = np.frombuffer(frame, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    del arr
    return img


@dataclass
class CaptureResult:
    frames: list[Frame]
    source: str          # "isapi" | "rtsp" | "mock" | "none"
    error: str = ""


class CameraClient:
    def __init__(self, bay_id: int, cfg: dict):
        self.bay_id = bay_id
        self.cfg = cfg
        self.type = str(cfg.get("type", "hikvision")).lower()
        self.ip = cfg.get("ip", "")
        self.user = str(cfg.get("username", "admin"))
        self.password = str(cfg.get("password", ""))
        self.http_port = int(cfg.get("http_port", 80))
        self.rtsp_port = int(cfg.get("rtsp_port", 554))
        self.channel = int(cfg.get("channel", 101))
        self.timeout = float(cfg.get("timeout_s", 4.0))
        self.rtsp_fallback = bool(cfg.get("rtsp_fallback", True))
        # capture_mode: "auto" = ISAPI snapshot, RTSP fallback | "rtsp" = RTSP only
        # (use "rtsp" for cameras without ISAPI, e.g. Prama firmware with ISAPI disabled)
        self.rtsp_only = str(cfg.get("capture_mode", "auto")).lower() == "rtsp" and self.type != "mock"
        self._session: requests.Session | None = None
        self._lock = threading.Lock()   # one HTTP request at a time per camera
        self.last_ok: float = 0.0
        self.last_error: str = ""
        self._main_size: tuple[int, int] | None = None   # (w, h) of the capture channel

    # ------------------------------------------------------------------ URLs
    @property
    def snapshot_url(self) -> str:
        port = "" if self.http_port == 80 else f":{self.http_port}"
        return f"http://{self.ip}{port}/ISAPI/Streaming/channels/{self.channel}/picture"

    @property
    def rtsp_url(self) -> str:
        return self.rtsp_url_for(self.channel)

    def rtsp_url_for(self, channel: int) -> str:
        u, p = quote(self.user, safe=""), quote(self.password, safe="")
        return f"rtsp://{u}:{p}@{self.ip}:{self.rtsp_port}/Streaming/Channels/{int(channel)}"

    def main_size(self) -> tuple[int, int] | None:
        """(width, height) of captured frames - ROI coordinates are in this space."""
        if self._main_size is None and self.type != "mock":
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            try:
                if cap.isOpened():
                    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    if w and h:
                        self._main_size = (w, h)
            finally:
                cap.release()
        return self._main_size

    def _sess(self) -> requests.Session:
        if self._session is None:
            s = requests.Session()
            s.auth = HTTPDigestAuth(self.user, self.password)
            s.headers["Connection"] = "keep-alive"
            self._session = s
        return self._session

    # ------------------------------------------------------------- snapshots
    def snapshot_jpeg(self) -> bytes:
        """Fetch one full-resolution JPEG via ISAPI. Raises on failure."""
        if self.type == "mock":
            return self._mock_jpeg()
        with self._lock:
            try:
                r = self._sess().get(self.snapshot_url, timeout=self.timeout)
            except requests.RequestException:
                # stale keep-alive / digest nonce: rebuild the session once
                self._session = None
                r = self._sess().get(self.snapshot_url, timeout=self.timeout)
        if r.status_code == 401:
            raise RuntimeError("ISAPI 401 Unauthorized - check camera username/password")
        r.raise_for_status()
        data = r.content
        if len(data) < 1000 or data[:2] != b"\xff\xd8":
            raise RuntimeError(f"ISAPI returned non-JPEG ({r.headers.get('Content-Type')}, {len(data)} B)")
        self.last_ok = time.time()
        return data

    def _mock_jpeg(self) -> bytes:
        p = resolve_path(self.cfg.get("mock_image", ""))
        if not Path(p).is_file():
            raise RuntimeError(f"mock_image not found: {p}")
        return Path(p).read_bytes()

    def capture_burst(self, count: int = 3, interval_s: float = 0.5) -> CaptureResult:
        """Capture `count` frames spaced `interval_s` apart (ISAPI, RTSP fallback)."""
        if self.rtsp_only:
            rtsp_frames = self._rtsp_burst(count, interval_s)
            if rtsp_frames:
                self.last_error = ""
                return CaptureResult(rtsp_frames, "rtsp")
            self.last_error = "RTSP capture failed"
            return CaptureResult([], "none", self.last_error)

        frames: list[Frame] = []
        err = ""
        t0 = time.monotonic()
        for i in range(count):
            target = t0 + i * interval_s
            delay = target - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            try:
                frames.append(self.snapshot_jpeg())
            except Exception as e:  # noqa: BLE001
                err = str(e)
                log.warning("Bay %s: ISAPI snapshot %d/%d failed: %s", self.bay_id, i + 1, count, e)
                if not frames:
                    break          # first frame failed -> go straight to RTSP
        if frames:
            self.last_error = ""
            return CaptureResult(frames, "mock" if self.type == "mock" else "isapi")

        if self.rtsp_fallback and self.type != "mock":
            rtsp_frames = self._rtsp_burst(count, interval_s)
            if rtsp_frames:
                self.last_error = f"ISAPI failed ({err}); used RTSP"
                return CaptureResult(rtsp_frames, "rtsp", self.last_error)
            err = f"{err}; RTSP fallback failed"
        self.last_error = err
        return CaptureResult([], "none", err)

    def _rtsp_burst(self, count: int, interval_s: float) -> list[np.ndarray]:
        log.info("Bay %s: opening RTSP %s", self.bay_id,
                 self.rtsp_url.replace(quote(self.password, safe=""), "****"))
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        frames: list[np.ndarray] = []
        try:
            if not cap.isOpened():
                log.error("Bay %s: RTSP open failed", self.bay_id)
                return frames
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            # discard first frames (may be grey until the next I-frame arrives)
            for _ in range(5):
                cap.grab()
            next_t = time.monotonic()
            deadline = next_t + count * interval_s + self.timeout
            while len(frames) < count and time.monotonic() < deadline:
                if not cap.grab():
                    continue
                if time.monotonic() >= next_t:
                    ok, img = cap.retrieve()
                    if ok and img is not None:
                        frames.append(img)
                        next_t = time.monotonic() + interval_s
            if frames:
                self.last_ok = time.time()
                self._main_size = (frames[0].shape[1], frames[0].shape[0])
            return frames
        finally:
            cap.release()        # never keep the RTSP session open

    def _preview_isapi_or_fallback(self) -> np.ndarray | None:
        try:
            return decode_frame(self.snapshot_jpeg())
        except Exception as e:  # noqa: BLE001
            if not (self.rtsp_fallback and self.type != "mock"):
                raise
            log.warning("Bay %s preview: ISAPI failed (%s), trying RTSP", self.bay_id, e)
            got = self._rtsp_burst(1, 0.0)
            if not got:
                raise RuntimeError(f"camera unreachable: {e}") from e
            return got[0]

    def preview_jpeg(self, max_width: int = 1280, quality: int = 80) -> tuple[bytes, int, int]:
        """Single snapshot downscaled for the browser. Returns (jpeg, orig_w, orig_h)."""
        if self.rtsp_only:
            got = self._rtsp_burst(1, 0.0)
            if not got:
                raise RuntimeError("camera unreachable: RTSP capture failed")
            img = got[0]
        else:
            img = self._preview_isapi_or_fallback()
        if img is None:
            raise RuntimeError("could not decode snapshot")
        h, w = img.shape[:2]
        if w > max_width:
            img = cv2.resize(img, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        del img
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return buf.tobytes(), w, h

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None

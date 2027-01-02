"""Auto Process: queue a capture when movement is seen in a bay.

Two selectable motion sources per bay (config `auto_process.source`, or the dashboard):

  pi      The Pi watches the camera's low-resolution sub-stream (default channel 102,
          640x360) and detects movement itself by background subtraction, only inside
          the bay's ROI. No camera configuration needed; costs some CPU while enabled.
  camera  The camera's own motion detection, received over ONVIF (PullPoint events:
          RuleEngine/CellMotionDetector/Motion and VideoSource/MotionAlarm). Requires, in
          the camera web UI: Network > Advanced Settings > ONVIF enabled (Digest) with an
          ONVIF user, and Event > Motion Detection enabled. Zones/sensitivity are set in
          the camera, not here.

Both sources feed the same trigger logic:
  * movement must last `settle_s` before it counts (ignores single-frame noise),
  * one capture per movement episode; an episode ends after `quiet_s` without movement,
  * at most one capture per `cooldown_s`,
  * trigger_on "start": capture as soon as movement is confirmed
    trigger_on "stop" : capture when the episode ends (vehicle has come to rest).
The capture itself goes through the normal job queue with reason "motion".
"""
from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from typing import Any, Callable, Optional

import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth

log = logging.getLogger("motion")

SOURCES = ("pi", "camera")
DEFAULTS = {
    "enabled": False,
    "source": "pi",
    "trigger_on": "start",       # start | stop
    "settle_s": 1.0,
    "quiet_s": 3.0,
    "cooldown_s": 30.0,
    # pi source
    "pi_channel": 102,           # sub-stream
    "pi_analyze_fps": 5.0,
    "pi_pixel_threshold": 25,    # grey-level change that counts as a changed pixel
    "pi_min_area": 0.02,         # fraction of ROI pixels that must change (0.02 = 2 %)
    # camera source
    "onvif_scheme": "http",
    "onvif_username": "",        # ONVIF user (separate from the web login on Prama/Hikvision); empty = camera login
    "onvif_password": "",
}
ANALYZE_WIDTH = 320


class MotionMonitor:
    def __init__(self, bay_id: int, bay_cfg: dict, camera: Any,
                 on_trigger: Callable[[int, str], bool]):
        self.bay_id = bay_id
        self.bay_cfg = bay_cfg            # live dict: ROI edits from the dashboard are seen here
        self.camera = camera
        self.on_trigger = on_trigger
        raw = dict(bay_cfg.get("auto_process") or {})
        self.opts = {**DEFAULTS, **raw}
        self.enabled = bool(self.opts["enabled"])
        self.source = str(self.opts["source"]).lower()
        if self.source not in SOURCES:
            self.source = "pi"

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._resp: Any = None                # open HTTP session of the camera source

        # live state
        self.raw_motion_until = 0.0
        self.level = 0.0                  # pi: changed fraction of ROI
        self.error = ""
        self.connected = False
        self.last_motion: Optional[float] = None
        self.last_trigger: Optional[float] = None
        self.triggers = 0
        self._motion_start: Optional[float] = None
        self._in_episode = False
        self._episode_triggered = False
        self._episode_last_motion = 0.0

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self._lock:
            if not self.enabled or self._threads:
                return
            self._stop = threading.Event()
            self._reset_state()
            backend = self._pi_loop if self.source == "pi" else self._camera_loop
            self._threads = [
                threading.Thread(target=backend, args=(self._stop,), name=f"motion-{self.source}-{self.bay_id}", daemon=True),
                threading.Thread(target=self._eval_loop, args=(self._stop,), name=f"motion-eval-{self.bay_id}", daemon=True),
            ]
            for t in self._threads:
                t.start()
            log.info("Bay %s: Auto Process ON (source=%s, trigger_on=%s)", self.bay_id, self.source,
                     self.opts["trigger_on"])

    def stop(self) -> None:
        with self._lock:
            if not self._threads:
                return
            self._stop.set()
            resp = self._resp
            if resp is not None:
                try:
                    resp.close()          # drops the camera (ONVIF) connection
                except Exception:  # noqa: BLE001
                    pass
            threads, self._threads = self._threads, []
        for t in threads:
            t.join(timeout=8)
        self.connected = False
        log.info("Bay %s: Auto Process OFF", self.bay_id)

    def configure(self, enabled: bool, source: Optional[str] = None) -> None:
        if source is not None:
            source = str(source).lower()
            if source not in SOURCES:
                raise ValueError(f"source must be one of {SOURCES}")
        self.stop()
        self.enabled = bool(enabled)
        if source:
            self.source = source
        self.error = ""
        self.level = 0.0
        if self.enabled:
            self.start()

    def _reset_state(self) -> None:
        self.raw_motion_until = 0.0
        self.level = 0.0
        self.error = ""
        self._motion_start = None
        self._in_episode = False
        self._episode_triggered = False

    # --------------------------------------------------------- trigger logic
    def _eval_loop(self, stop: threading.Event) -> None:
        settle = float(self.opts["settle_s"])
        quiet = float(self.opts["quiet_s"])
        cooldown = float(self.opts["cooldown_s"])
        on_stop = str(self.opts["trigger_on"]).lower() == "stop"
        while not stop.wait(0.2):
            now = time.time()
            motion = now < self.raw_motion_until
            if motion:
                self.last_motion = now
            if not self._in_episode:
                if not motion:
                    self._motion_start = None
                    continue
                if self._motion_start is None:
                    self._motion_start = now
                if now - self._motion_start >= settle:
                    self._in_episode = True
                    self._episode_triggered = False
                    self._episode_last_motion = now
                    log.info("Bay %s: movement detected (%s)", self.bay_id, self.source)
                    if not on_stop:
                        self._fire(now, cooldown)
            else:
                if motion:
                    self._episode_last_motion = now
                    if not on_stop and not self._episode_triggered:
                        self._fire(now, cooldown)          # cooldown may have expired meanwhile
                elif now - self._episode_last_motion >= quiet:
                    log.info("Bay %s: movement ended", self.bay_id)
                    if on_stop and not self._episode_triggered:
                        self._fire(now, cooldown)
                    self._in_episode = False
                    self._motion_start = None

    def _fire(self, now: float, cooldown: float) -> None:
        if self.last_trigger and now - self.last_trigger < cooldown:
            return
        self._episode_triggered = True
        self.last_trigger = now
        if self.on_trigger(self.bay_id, "motion"):
            self.triggers += 1
        else:
            log.warning("Bay %s: motion capture not queued (already pending or queue full)", self.bay_id)

    # ------------------------------------------------------- source: pi
    def _roi_mask(self, w: int, h: int, main_size: Optional[tuple[int, int]]) -> Optional[np.ndarray]:
        roi, poly = self.bay_cfg.get("roi"), self.bay_cfg.get("roi_polygon")
        if not (roi or poly) or not main_size:
            return None
        sx, sy = w / main_size[0], h / main_size[1]
        mask = np.zeros((h, w), np.uint8)
        if poly:
            pts = np.array([[int(x * sx), int(y * sy)] for x, y in poly], np.int32)
            cv2.fillPoly(mask, [pts], 255)
        else:
            x1, y1, x2, y2 = [int(v) for v in roi]
            cv2.rectangle(mask, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), 255, -1)
        return mask if mask.any() else None

    def _pi_loop(self, stop: threading.Event) -> None:
        url = self.camera.rtsp_url_for(int(self.opts["pi_channel"]))
        period = 1.0 / max(0.5, float(self.opts["pi_analyze_fps"]))
        thr = int(self.opts["pi_pixel_threshold"])
        min_area = float(self.opts["pi_min_area"])
        while not stop.is_set():
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            try:
                if not cap.isOpened():
                    raise RuntimeError("cannot open sub-stream (RTSP)")
                self.connected, self.error = True, ""
                bg: Optional[np.ndarray] = None
                mask: Optional[np.ndarray] = None
                mask_key: Any = None
                next_t = 0.0
                fails = 0
                while not stop.is_set():
                    if not cap.grab():               # keep reading every frame -> no lag build-up
                        fails += 1
                        if fails > 25:
                            raise RuntimeError("sub-stream stopped delivering frames")
                        continue
                    fails = 0
                    now = time.time()
                    if now < next_t:
                        continue
                    next_t = now + period
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        continue
                    h0, w0 = frame.shape[:2]
                    small = cv2.resize(frame, (ANALYZE_WIDTH, max(1, int(h0 * ANALYZE_WIDTH / w0))),
                                       interpolation=cv2.INTER_AREA)
                    del frame
                    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
                    h, w = g.shape
                    key = (str(self.bay_cfg.get("roi")), str(self.bay_cfg.get("roi_polygon")), w, h)
                    if key != mask_key:              # ROI changed from the dashboard (or first frame)
                        main = self.camera.main_size() if (self.bay_cfg.get("roi") or self.bay_cfg.get("roi_polygon")) else None
                        mask, mask_key = self._roi_mask(w, h, main), key
                    if bg is None:
                        bg = g.astype(np.float32)
                        continue
                    diff = cv2.absdiff(g, cv2.convertScaleAbs(bg))
                    cv2.accumulateWeighted(g, bg, 0.05)
                    changed = diff > thr
                    if mask is not None:
                        total = int(np.count_nonzero(mask))
                        n = int(np.count_nonzero(changed & (mask > 0)))
                    else:
                        total, n = changed.size, int(np.count_nonzero(changed))
                    self.level = round(n / max(1, total), 4)
                    if self.level >= min_area:
                        self.raw_motion_until = now + 0.6
            except Exception as e:  # noqa: BLE001
                self.error = f"pi motion: {e}"
                log.warning("Bay %s: %s (retry in 5 s)", self.bay_id, self.error)
            finally:
                cap.release()
                self.connected = False
                self.level = 0.0
            stop.wait(5)

    # ------------------------------------------------- source: camera (ONVIF)
    _MSG_RE = re.compile(r"<(?:\w+:)?NotificationMessage\b.*?</(?:\w+:)?NotificationMessage>", re.S)
    _TOPIC_RE = re.compile(r"<(?:\w+:)?Topic\b[^>]*>\s*([^<]+?)\s*<")
    _ADDR_RE = re.compile(r"<(?:\w+:)?SubscriptionReference>.*?<(?:\w+:)?Address>\s*([^<]+?)\s*<", re.S)

    def _soap(self, sess: requests.Session, url: str, action: str, body: str, timeout: float) -> str:
        env = ('<?xml version="1.0" encoding="UTF-8"?>'
               '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
               'xmlns:wsa="http://www.w3.org/2005/08/addressing" '
               'xmlns:tev="http://www.onvif.org/ver10/events/wsdl" '
               'xmlns:wsnt="http://docs.oasis-open.org/wsn/b-2">'
               f'<s:Header><wsa:Action>{action}</wsa:Action>'
               f'<wsa:MessageID>urn:uuid:{uuid.uuid4()}</wsa:MessageID><wsa:To>{url}</wsa:To></s:Header>'
               f'<s:Body>{body}</s:Body></s:Envelope>')
        r = sess.post(url, data=env, timeout=(5, timeout), verify=False,
                      headers={"Content-Type": f'application/soap+xml; charset=utf-8; action="{action}"'})
        if r.status_code == 401:
            raise RuntimeError("camera rejected the ONVIF username/password")
        if r.status_code == 404 and "ONVIF" in r.text:
            raise RuntimeError("ONVIF is disabled on the camera (Network > Advanced Settings > ONVIF)")
        if r.status_code != 200:
            fault = re.search(r"<(?:\w+:)?Text[^>]*>([^<]+)<", r.text)
            raise RuntimeError(f"ONVIF HTTP {r.status_code}{': ' + fault.group(1) if fault else ''}")
        return r.text

    def _camera_loop(self, stop: threading.Event) -> None:
        """ONVIF PullPoint subscription; motion = CellMotionDetector IsMotion / VideoSource MotionAlarm State."""
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        scheme = str(self.opts["onvif_scheme"]).lower()
        events_url = f"{scheme}://{self.camera.ip}/onvif/Events"
        user = str(self.opts.get("onvif_username") or self.camera.user)
        pw = str(self.opts.get("onvif_password") or self.camera.password)
        ev = "http://www.onvif.org/ver10/events/wsdl"
        while not stop.is_set():
            sess = requests.Session()
            sess.auth = HTTPDigestAuth(user, pw)
            self._resp = sess                 # stop() closes it to break a pending pull
            sub = None
            try:
                txt = self._soap(sess, events_url, f"{ev}/EventPortType/CreatePullPointSubscriptionRequest",
                                 "<tev:CreatePullPointSubscription><tev:InitialTerminationTime>PT60S"
                                 "</tev:InitialTerminationTime></tev:CreatePullPointSubscription>", 10)
                m = self._ADDR_RE.search(txt)
                if not m:
                    raise RuntimeError("camera returned no ONVIF subscription address")
                sub = m.group(1)
                self.connected, self.error = True, ""
                log.info("Bay %s: listening to camera motion events (ONVIF)", self.bay_id)
                cam_motion = False
                renew_at = time.time() + 30
                while not stop.is_set():
                    txt = self._soap(sess, sub, f"{ev}/PullPointSubscription/PullMessagesRequest",
                                     "<tev:PullMessages><tev:Timeout>PT2S</tev:Timeout>"
                                     "<tev:MessageLimit>32</tev:MessageLimit></tev:PullMessages>", 10)
                    for mm in self._MSG_RE.finditer(txt):
                        blk = mm.group(0)
                        t = self._TOPIC_RE.search(blk)
                        topic = t.group(1) if t else ""
                        if "CellMotionDetector/Motion" in topic:
                            v = re.search(r'Name="IsMotion"\s+Value="(\w+)"', blk)
                        elif "VideoSource/MotionAlarm" in topic:
                            v = re.search(r'Name="State"\s+Value="(\w+)"', blk)
                        else:
                            continue
                        if v:
                            cam_motion = v.group(1).lower() == "true"
                    now = time.time()
                    self.raw_motion_until = now + 3.0 if cam_motion else 0.0
                    self.level = 1.0 if cam_motion else 0.0
                    if now >= renew_at:
                        self._soap(sess, sub, "http://docs.oasis-open.org/wsn/bw-2/SubscriptionManager/RenewRequest",
                                   "<wsnt:Renew><wsnt:TerminationTime>PT60S</wsnt:TerminationTime></wsnt:Renew>", 10)
                        renew_at = now + 30
            except Exception as e:  # noqa: BLE001
                if not stop.is_set():
                    self.error = f"camera motion: {e}"
                    log.warning("Bay %s: %s (retry in 10 s)", self.bay_id, self.error)
            finally:
                if sub:
                    try:
                        self._soap(sess, sub, "http://docs.oasis-open.org/wsn/bw-2/SubscriptionManager/UnsubscribeRequest",
                                   "<wsnt:Unsubscribe/>", 3)
                    except Exception:  # noqa: BLE001
                        pass
                self._resp = None
                self.connected = False
                self.level = 0.0
                self.raw_motion_until = 0.0
                sess.close()
            stop.wait(10)

    # ------------------------------------------------------------ reporting
    def status(self) -> dict:
        now = time.time()
        return {
            "auto_enabled": self.enabled,
            "auto_source": self.source,
            "auto_trigger_on": str(self.opts["trigger_on"]).lower(),
            "auto_connected": self.connected,
            "motion": self.enabled and now < self.raw_motion_until,
            "motion_level": self.level if self.enabled else 0.0,
            "motion_threshold": float(self.opts["pi_min_area"]) if self.source == "pi" else None,
            "last_motion": self.last_motion,
            "last_motion_trigger": self.last_trigger,
            "motion_triggers": self.triggers,
            "auto_error": self.error if self.enabled else "",
        }

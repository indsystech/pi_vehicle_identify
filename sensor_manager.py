"""Presence sensors + per-bay debounce state machine.

    EMPTY --present--> DEBOUNCING --present for N s--> CAPTURING --job done--> OCCUPIED_LOCKED
      ^                    |  (clear -> EMPTY)                                    |  clear
      |                                                                           v
      +-------------------------- clear for M s ----------------------------- DEPARTING
                                                       (present again -> OCCUPIED_LOCKED)

Sensor inputs per bay (config `sensor.mode`):
  gpio        optocoupler-isolated digital input via gpiozero (DigitalInputDevice)
  ultrasonic  HC-SR04 / JSN-SR04T via gpiozero DistanceSensor
  webhook     ESP32 (WT32-ETH01) POSTs to /api/sensor/{bay_id}
  mqtt        ESP32 publishes to a topic
  simulated   presence set from the dashboard / API (bench testing)
  manual      no sensor: captures only via the dashboard 'Start Processing' button

One tick thread evaluates all bays every `tick_s`; it never blocks on capture -
captures are pushed to the single worker queue through `on_capture`.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from enum import Enum
from typing import Any, Callable, Optional

log = logging.getLogger("sensor")


class BayState(str, Enum):
    EMPTY = "EMPTY"
    DEBOUNCING = "DEBOUNCING"
    CAPTURING = "CAPTURING"
    OCCUPIED_LOCKED = "OCCUPIED_LOCKED"
    DEPARTING = "DEPARTING"


CAPTURE_TIMEOUT_S = 90.0


class Bay:
    def __init__(self, bay_cfg: dict, sm_cfg: dict):
        self.id = int(bay_cfg["id"])
        self.name = str(bay_cfg.get("name", f"Bay {self.id}"))
        self.sensor_cfg = dict(bay_cfg.get("sensor") or {})
        self.mode = str(self.sensor_cfg.get("mode", "simulated")).lower()
        self.debounce_s = float(sm_cfg.get("debounce_s", 3.0))
        self.depart_s = float(sm_cfg.get("depart_s", 10.0))
        self.ext_timeout_s = float(sm_cfg.get("webhook_sensor_timeout_s", 0) or 0)

        self.state = BayState.EMPTY
        self.state_since = time.time()
        self.present = False              # last raw reading
        self.ext_present = False          # value pushed by webhook / mqtt / simulator
        self.ext_updated = 0.0
        self.distance_m: Optional[float] = None
        self.sensor_error = ""
        self.device: Any = None
        self.current: Optional[dict] = None       # vehicle currently parked (set by capture)
        self.last_detection: Optional[dict] = None
        self.capture_busy = False
        self.arrived_at: Optional[float] = None

    def set_state(self, st: BayState) -> None:
        if st != self.state:
            log.info("Bay %s: %s -> %s", self.id, self.state.value, st.value)
            self.state = st
            self.state_since = time.time()


class SensorManager:
    def __init__(self, cfg: dict,
                 on_capture: Callable[[int, str], bool],
                 on_departure: Optional[Callable[[int, Optional[dict], float], None]] = None):
        self.cfg = cfg
        sm_cfg = cfg.get("state_machine") or {}
        self.tick_s = float(sm_cfg.get("tick_s", 0.1))
        self.bays: dict[int, Bay] = {int(b["id"]): Bay(b, sm_cfg) for b in cfg["bays"]}
        self.on_capture = on_capture
        self.on_departure = on_departure
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._mqtt = None

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        for bay in self.bays.values():
            self._init_device(bay)
        if any(b.mode == "mqtt" for b in self.bays.values()):
            self._start_mqtt()
        self._thread = threading.Thread(target=self._loop, name="sensor-tick", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        for bay in self.bays.values():
            try:
                if bay.device is not None:
                    bay.device.close()
            except Exception:  # noqa: BLE001
                pass
        if self._mqtt is not None:
            try:
                self._mqtt.loop_stop()
                self._mqtt.disconnect()
            except Exception:  # noqa: BLE001
                pass

    def _init_device(self, bay: Bay) -> None:
        sc = bay.sensor_cfg
        try:
            if bay.mode == "gpio":
                from gpiozero import DigitalInputDevice  # imported lazily (absent on PCs)
                bay.device = DigitalInputDevice(int(sc.get("gpio_pin", 17)),
                                                pull_up=bool(sc.get("pull_up", True)),
                                                bounce_time=None)
                log.info("Bay %s: GPIO input on BCM%s (pull_up=%s)", bay.id,
                         sc.get("gpio_pin"), sc.get("pull_up", True))
            elif bay.mode == "ultrasonic":
                from gpiozero import DistanceSensor
                bay.device = DistanceSensor(echo=int(sc.get("echo_pin", 24)),
                                            trigger=int(sc.get("trigger_pin", 23)),
                                            max_distance=4.0, queue_len=5)
                log.info("Bay %s: ultrasonic trig=BCM%s echo=BCM%s", bay.id,
                         sc.get("trigger_pin"), sc.get("echo_pin"))
            elif bay.mode in ("webhook", "mqtt", "simulated", "manual"):
                log.info("Bay %s: sensor mode '%s'", bay.id, bay.mode)
            else:
                raise ValueError(f"unknown sensor mode '{bay.mode}'")
        except Exception as e:  # noqa: BLE001
            bay.sensor_error = f"{bay.mode} init failed: {e}"
            log.error("Bay %s: %s (bay stays EMPTY; manual capture still works)", bay.id, bay.sensor_error)
            bay.device = None

    def _start_mqtt(self) -> None:
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            log.error("paho-mqtt not installed; MQTT sensor mode unavailable")
            return
        mc = self.cfg.get("mqtt") or {}
        topics = {str(b.sensor_cfg.get("mqtt_topic")): b.id
                  for b in self.bays.values() if b.mode == "mqtt"}
        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=mc.get("client_id", "anpr"))
        except AttributeError:      # paho-mqtt 1.x
            client = mqtt.Client(client_id=mc.get("client_id", "anpr"))
        if mc.get("username"):
            client.username_pw_set(mc["username"], mc.get("password") or None)

        def on_connect(c, _u, _f, rc, *_a):
            log.info("MQTT connected (rc=%s); subscribing %s", rc, list(topics))
            for t in topics:
                c.subscribe(t, qos=1)

        def on_message(_c, _u, msg):
            bay_id = topics.get(msg.topic)
            if bay_id is not None:
                self.set_presence(bay_id, parse_presence(msg.payload), source="mqtt")

        client.on_connect = on_connect
        client.on_message = on_message
        client.reconnect_delay_set(min_delay=1, max_delay=30)
        try:
            client.connect_async(mc.get("host", "127.0.0.1"), int(mc.get("port", 1883)), keepalive=30)
            client.loop_start()
            self._mqtt = client
        except Exception as e:  # noqa: BLE001
            log.error("MQTT connect failed: %s", e)

    # --------------------------------------------------------------- inputs
    def set_presence(self, bay_id: int, present: bool, source: str = "api") -> bool:
        with self._lock:
            bay = self.bays.get(int(bay_id))
            if bay is None:
                return False
            bay.ext_present = bool(present)
            bay.ext_updated = time.time()
            log.debug("Bay %s presence=%s via %s", bay_id, present, source)
            return True

    def _read(self, bay: Bay) -> bool:
        if bay.mode == "gpio":
            if bay.device is None:
                return False
            return bool(bay.device.is_active)
        if bay.mode == "ultrasonic":
            if bay.device is None:
                return False
            d = float(bay.device.distance)       # metres, max 4.0
            bay.distance_m = round(d, 2)
            return d < float(bay.sensor_cfg.get("present_below_m", 1.5))
        if bay.mode == "manual":
            return False
        # webhook / mqtt / simulated
        if bay.ext_timeout_s > 0 and bay.ext_present and \
                time.time() - bay.ext_updated > bay.ext_timeout_s:
            return False
        return bay.ext_present

    # ---------------------------------------------------------- state logic
    def _loop(self) -> None:
        while not self._stop.is_set():
            for bay in self.bays.values():
                try:
                    with self._lock:
                        self._step(bay)
                except Exception:  # noqa: BLE001
                    log.exception("Bay %s: state machine error", bay.id)
            self._stop.wait(self.tick_s)

    def _step(self, bay: Bay) -> None:
        now = time.time()
        try:
            present = self._read(bay)
            if bay.device is not None:
                bay.sensor_error = ""
        except Exception as e:  # noqa: BLE001
            bay.sensor_error = f"read failed: {e}"
            present = False
        bay.present = present
        elapsed = now - bay.state_since
        st = bay.state

        if st == BayState.EMPTY:
            if present:
                bay.set_state(BayState.DEBOUNCING)
        elif st == BayState.DEBOUNCING:
            if not present:
                bay.set_state(BayState.EMPTY)
            elif elapsed >= bay.debounce_s:
                bay.set_state(BayState.CAPTURING)
                bay.arrived_at = now
                bay.current = None
                bay.capture_busy = True
                if not self.on_capture(bay.id, "sensor"):
                    log.error("Bay %s: capture queue full - vehicle locked without read", bay.id)
                    bay.capture_busy = False
                    bay.set_state(BayState.OCCUPIED_LOCKED)
        elif st == BayState.CAPTURING:
            if not bay.capture_busy or elapsed > CAPTURE_TIMEOUT_S:
                if bay.capture_busy:
                    log.error("Bay %s: capture timed out", bay.id)
                    bay.capture_busy = False
                bay.set_state(BayState.OCCUPIED_LOCKED)
        elif st == BayState.OCCUPIED_LOCKED:
            if not present:
                bay.set_state(BayState.DEPARTING)
        elif st == BayState.DEPARTING:
            if present:
                bay.set_state(BayState.OCCUPIED_LOCKED)
            elif elapsed >= bay.depart_s:
                departed, arrived = bay.current, bay.arrived_at
                bay.current = None
                bay.arrived_at = None
                bay.set_state(BayState.EMPTY)
                if self.on_departure:
                    try:
                        self.on_departure(bay.id, departed, arrived or now)
                    except Exception:  # noqa: BLE001
                        log.exception("on_departure callback failed")

    # ------------------------------------------------------ worker callback
    def capture_done(self, bay_id: int, result: Optional[dict], reason: str) -> None:
        with self._lock:
            bay = self.bays.get(int(bay_id))
            if bay is None:
                return
            if result is not None:
                bay.last_detection = result
                if reason == "sensor" or bay.state in (BayState.OCCUPIED_LOCKED,
                                                       BayState.DEPARTING,
                                                       BayState.CAPTURING):
                    bay.current = result
            if reason == "sensor":
                bay.capture_busy = False

    # ------------------------------------------------------------- reporting
    def status(self) -> list[dict]:
        now = time.time()
        out = []
        with self._lock:
            for bay in self.bays.values():
                out.append({
                    "bay_id": bay.id,
                    "name": bay.name,
                    "state": bay.state.value,
                    "state_for_s": round(now - bay.state_since, 1),
                    "sensor_mode": bay.mode,
                    "sensor_present": bay.present,
                    "sensor_error": bay.sensor_error,
                    "distance_m": bay.distance_m,
                    "arrived_at": bay.arrived_at,
                    "current": bay.current,
                    "last_detection": bay.last_detection,
                })
        return out


def parse_presence(payload: Any) -> bool:
    """Accept 1/0, true/false, on/off, occupied/empty or JSON {"present": ...}."""
    if isinstance(payload, (bytes, bytearray)):
        payload = payload.decode("utf-8", "ignore")
    if isinstance(payload, bool):
        return payload
    if isinstance(payload, (int, float)):
        return payload != 0
    if isinstance(payload, dict):
        for k in ("present", "occupied", "vehicle", "state", "value"):
            if k in payload:
                return parse_presence(payload[k])
        return False
    s = str(payload).strip()
    if s.startswith("{"):
        try:
            return parse_presence(json.loads(s))
        except ValueError:
            return False
    return s.lower() in ("1", "true", "on", "yes", "present", "occupied", "high")

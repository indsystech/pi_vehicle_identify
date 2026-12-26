import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sensor_manager import BayState, SensorManager, parse_presence  # noqa: E402

CFG = {
    "state_machine": {"debounce_s": 0.3, "depart_s": 0.4, "tick_s": 0.02},
    "bays": [{"id": 1, "name": "B1", "sensor": {"mode": "simulated"}}],
}


def wait_for(pred, timeout=3.0):
    t = time.time()
    while time.time() - t < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_full_cycle():
    jobs, departures = [], []
    sm = SensorManager(CFG, on_capture=lambda b, r: jobs.append((b, r)) or True,
                       on_departure=lambda b, v, t: departures.append((b, v)))
    sm.start()
    try:
        bay = sm.bays[1]
        sm.set_presence(1, True)
        assert wait_for(lambda: bay.state == BayState.DEBOUNCING)
        assert wait_for(lambda: bay.state == BayState.CAPTURING)
        assert jobs == [(1, "sensor")]
        sm.capture_done(1, {"plate": "TN37AB1234"}, "sensor")
        assert wait_for(lambda: bay.state == BayState.OCCUPIED_LOCKED)
        assert bay.current["plate"] == "TN37AB1234"
        sm.set_presence(1, False)
        assert wait_for(lambda: bay.state == BayState.DEPARTING)
        sm.set_presence(1, True)                     # bounce back -> still occupied
        assert wait_for(lambda: bay.state == BayState.OCCUPIED_LOCKED)
        sm.set_presence(1, False)
        assert wait_for(lambda: bay.state == BayState.EMPTY)
        assert departures and departures[0][1]["plate"] == "TN37AB1234"
        assert bay.current is None and bay.last_detection["plate"] == "TN37AB1234"
    finally:
        sm.stop()


def test_short_blip_ignored():
    jobs = []
    sm = SensorManager(CFG, on_capture=lambda b, r: jobs.append(b) or True)
    sm.start()
    try:
        sm.set_presence(1, True)
        assert wait_for(lambda: sm.bays[1].state == BayState.DEBOUNCING)
        sm.set_presence(1, False)
        assert wait_for(lambda: sm.bays[1].state == BayState.EMPTY)
        time.sleep(0.4)
        assert jobs == []
    finally:
        sm.stop()


def test_parse_presence():
    assert parse_presence(b"1") and parse_presence("true") and parse_presence('{"present": true}')
    assert not parse_presence("0") and not parse_presence(b'{"present": false}') and not parse_presence("off")

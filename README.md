# ANPR Dock Service (Raspberry Pi 4B)

Reads licence plates, vehicle type and colour for **2 loading-dock bays per Pi**, using
Hikvision DS-2CD3041G2E-I cameras and a presence sensor per bay. Inference runs on the CPU with
ONNX Runtime (YOLOv8n vehicle, YOLOv11n plate detector, PaddleOCR via RapidOCR), with no
PyTorch or TensorFlow. Includes a local web dashboard.

```
sensor ─► state machine ─► queue.Queue ─► ONE worker: 3-frame burst ─► YOLO ─► plate ─► OCR ─► vote
                                                                        │
              dashboard  ◄── SQLite (last 100) ◄─────────────────────────┤
              backend    ◄── webhook + SQLite retry outbox ◄─────────────┘
```

## Files

| File | Purpose |
|---|---|
| `config.yaml` | cameras, credentials, sensors, ROI, webhook, all tuning |
| `main.py` | FastAPI server (dashboard + API) and the single worker thread |
| `camera_client.py` | ISAPI digest-auth snapshot, with RTSP fallback opened only on trigger |
| `sensor_manager.py` | per-bay state machine; GPIO / ultrasonic / webhook / MQTT / simulated inputs |
| `vision_pipeline.py` | ONNX YOLO, HSV colour (with IR night-mode check), deskew, RapidOCR |
| `plate_validator.py` | Indian regex (standard + BH), positional 0/O 1/I 8/B 5/S 2/Z fixes, voting |
| `storage_sync.py` | RAM-disk images and cleanup, SQLite history, webhook outbox |
| `templates/index.html` | dashboard + ROI calibration (inline CSS/JS, works fully offline) |
| `models/` | `yolov8n.onnx` (official Ultralytics export), `plate_detector.onnx` |
| `setup.sh`, `deploy/anpr.service` | installer and systemd unit |
| `tools/test_camera.py` | test a camera and the pipeline without the service |
| `tools/quantize_models.py` | optional INT8 quantisation using your own dock snapshots |
| `samples/` | synthetic test images for `camera.type: mock` |

## Installing on the Pi

1. Flash **Raspberry Pi OS Lite 64-bit**, enable SSH, and give the Pi a static IP on the camera LAN.
2. On the Pi (it needs internet access for the install), run:
   ```bash
   sudo apt-get install -y git
   git clone https://github.com/indsystech/pi_vehicle_identify.git
   cd pi_vehicle_identify && chmod +x setup.sh && sudo ./setup.sh
   sudo reboot          # once only, to enable the memory cgroup limit
   ```
   To update later, run `cd ~/pi_vehicle_identify && git pull && sudo ./setup.sh`. Your
   `/opt/anpr/config.yaml` is kept.
4. Edit `/opt/anpr/config.yaml` (camera IPs and passwords, sensor mode and pins), then run
   `sudo systemctl restart anpr`.
5. Open `http://<pi-ip>:8080/` and press **Start Processing** on a bay, or **Process Both Bays**.
6. Open `http://<pi-ip>:8080/calibrate`, draw the ROI for each bay, and click **Save ROI**.

Useful commands:
```bash
journalctl -u anpr -f                                    # live logs
sudo -u anpr /opt/anpr/venv/bin/python /opt/anpr/tools/test_camera.py --bay 1 --pipeline
sudo systemctl restart anpr
```

## Camera settings (Hikvision web UI)

* **Video → Main stream**: 2560×1440, H.264 or H.265. The ISAPI snapshot uses main-stream resolution.
* **Network → Advanced → Integration protocol**: ISAPI enabled. Authentication: digest (the default).
* **Image → Exposure**: shutter 1/250 s or faster, so plates are sharp when vehicles move slowly.
  Use **WDR** if the dock door causes back-light.
* Use a dedicated user (for example `anpr`) with only "Live view" rights, instead of `admin`.
* Point the camera so the plate is **≥ 130 px wide** in the 2560 px image. 200–300 px is ideal.

## Running without sensors (current default)

Both bays ship with `sensor.mode: manual`. No GPIO is used, and processing starts only when you
press **Start Processing** on the dashboard, or call `POST /api/trigger/{bay_id}` from another
program. When the sensors are installed later, change `mode` to `gpio`, `webhook` or `mqtt`.

## Running next to the kiosk program

The two programs can share the Pi. What to check:

* **RAM:** ANPR uses about 250–350 MB on the Pi. A Chromium kiosk typically uses 300–600 MB. Both
  fit in 2 GB, but use at least a 1 GB swap or zram as a safety net (`setup.sh` warns if free RAM
  is low). Check with `free -m` while both are running.
* **CPU:** the service runs with `Nice=5`, `CPUWeight=50` and 2 inference threads, so the kiosk
  screen gets priority and stays responsive. A capture simply takes a little longer.
* **Port:** the dashboard uses **8080**. If the kiosk already uses 8080, change `server.port` in
  `config.yaml`. `setup.sh` detects the clash and tells you.
* **Separate processes:** ANPR runs as its own systemd service and user (`anpr`) in `/opt/anpr`,
  with its own Python venv. It does not touch the kiosk's files, browser or autostart.
* **Optional:** the kiosk browser can show the dashboard itself, at `http://localhost:8080/`.

## Sensor wiring

**Opto-isolated digital input** (`mode: gpio`). The sensor's 12/24 V output drives the
optocoupler LED, for example PC817 with a 2.2 kΩ series resistor at 24 V. The transistor side goes
between the GPIO and GND. With `pull_up: true`, the pin reads LOW when a vehicle is present.

| Bay | BCM | Physical pin |
|---|---|---|
| 1 | GPIO17 | 11 |
| 2 | GPIO27 | 13 |
| GND | — | 9 / 14 |

**Ultrasonic** (`mode: ultrasonic`, HC-SR04 / JSN-SR04T): the **ECHO line must go through a
5 V → 3.3 V divider** (1 kΩ / 2 kΩ). Set `present_below_m`.

**ESP32 WT32-ETH01 via HTTP** (`mode: webhook`). On every change, the ESP32 sends:
```
POST http://<pi-ip>:8080/api/sensor/1      body: {"present": true}
# or simply GET http://<pi-ip>:8080/api/sensor/1?present=1
```
If `server.api_token` is set, add the header `X-API-Key: <token>`. Set
`state_machine.webhook_sensor_timeout_s` (for example `30`) and have the ESP32 resend its state
every 10 s, so that an ESP32 that goes offline does not leave a bay looking occupied.

**MQTT** (`mode: mqtt`): publish `1`/`0` or `{"present":true}` to `dock/bay1/presence`.

**Bench test with no hardware**: set `camera.type: mock` and `sensor.mode: simulated`.
The dashboard then shows *Simulate arrival / departure* buttons.

## Webhook payload

```json
{"event":"arrival","device_id":"anpr-pi-01","bay_id":1,"timestamp":"2026-12-26T15:56:13+05:30",
 "plate_number":"TN37AB1234","plate_formatted":"TN 37 AB 1234","plate_valid":true,"confidence":0.983,
 "vehicle_type":"Truck","vehicle_color":"White","trigger":"sensor",
 "snapshot_base64_or_path":"/tmp/anpr_buffer/snapshots/bay1_....jpg",
 "snapshot_url":"http://192.168.1.50:8080/media/snapshots/bay1_....jpg"}
```
A `departure` event (with `dwell_seconds`) is sent when the bay becomes EMPTY. If the backend is
down, events wait in SQLite and are retried in order with backoff of up to 5 minutes. HTTP 4xx
responses (other than 408 and 429) are logged and the event is dropped.

## Memory and SD-card protection

* Measured process RSS on a test PC: about 200 MB with all models loaded. The budget is 700 MB.
* One worker thread, so the two bays never run inference at the same time. Frames are decoded one
  at a time and freed with `gc.collect()` after each frame and each job.
* `MALLOC_ARENA_MAX=2`, the ORT CPU arena is disabled, and the unit has `MemoryHigh=700M`. A
  watchdog restarts the process if RSS stays above `server.max_rss_mb`.
* Images go to the `/tmp/anpr_buffer` tmpfs (64 MB). Snapshots older than 1 h are deleted, 50
  thumbnails are kept, and the buffer is capped at 20 MB. Only the small SQLite DB lives on the SD card.

## Performance

On a desktop CPU, a 3-frame burst takes about 3–4 s. Expect roughly **8–15 s per burst on a
Pi 4**. That is fine for docks, because the vehicle is parked. To make it faster:
* set `vision.plate_imgsz: 480`
* use `capture.burst_count: 2`
* INT8 models: after a few days of real traffic, run
  `tools/quantize_models.py --images /tmp/anpr_buffer/snapshots --bench` and point
  `vision.*_model` at the `_int8.onnx` files. Check accuracy on the dashboard before keeping them.

## Tests

```bash
pip install pytest && python -m pytest -q tests
```

Licences: the YOLOv8n and plate-detector weights are AGPL-3.0 (Ultralytics / morsetechlab).
Review them before commercial redistribution.

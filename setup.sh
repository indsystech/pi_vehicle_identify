#!/usr/bin/env bash
# =====================================================================
#  ANPR Dock Service - installer for Raspberry Pi 4B (64-bit Pi OS Lite)
#
#  Usage (from the copied project folder):
#      chmod +x setup.sh && sudo ./setup.sh
#
#  What it does
#    1. apt packages (python venv, gpiozero/lgpio)
#    2. copies the app to /opt/anpr and creates the 'anpr' service user
#    3. Python venv + requirements
#    4. ONNX models: uses models/ if present, otherwise downloads
#       (plate detector from Hugging Face; YOLOv8n exported from the official
#        Ultralytics weights in a throw-away venv)
#    5. tmpfs RAM disk at /tmp/anpr_buffer (64 MB) to protect the SD card
#    6. systemd unit 'anpr' (auto-start, auto-restart)
# =====================================================================
set -euo pipefail

INSTALL_DIR="${INSTALL_DIR:-/opt/anpr}"
SVC_USER="${SVC_USER:-anpr}"
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUFFER_DIR="/tmp/anpr_buffer"

PLATE_URL="https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1n.onnx"
YOLO_PT_URL="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"

c_ok()   { echo -e "\e[32m[ OK ]\e[0m $*"; }
c_info() { echo -e "\e[36m[....]\e[0m $*"; }
c_warn() { echo -e "\e[33m[WARN]\e[0m $*"; }
die()    { echo -e "\e[31m[FAIL]\e[0m $*"; exit 1; }

[[ $EUID -eq 0 ]] || die "run with sudo:  sudo ./setup.sh"
ARCH="$(uname -m)"
[[ "$ARCH" == "aarch64" ]] || c_warn "expected aarch64 (64-bit Pi OS), found $ARCH - continuing anyway"

# ------------------------------------------------------------------ 1. apt
c_info "Installing system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip python3-gpiozero python3-lgpio \
    curl ca-certificates sqlite3 >/dev/null
c_ok "system packages"

# ---------------------------------------------------------- 2. user + copy
if ! id "$SVC_USER" &>/dev/null; then
    useradd --system --home-dir "$INSTALL_DIR" --shell /usr/sbin/nologin "$SVC_USER"
fi
for g in gpio video; do getent group "$g" >/dev/null && usermod -aG "$g" "$SVC_USER"; done

mkdir -p "$INSTALL_DIR"
if [[ "$SRC_DIR" != "$INSTALL_DIR" ]]; then
    c_info "Copying application to $INSTALL_DIR"
    # keep an existing config.yaml (camera IPs, ROIs) on re-install
    if [[ -f "$INSTALL_DIR/config.yaml" ]]; then
        cp "$INSTALL_DIR/config.yaml" "$INSTALL_DIR/config.yaml.keep"
    fi
    tar -C "$SRC_DIR" --exclude=venv --exclude=data --exclude='__pycache__' --exclude='.pytest_cache' -cf - . \
        | tar -C "$INSTALL_DIR" -xf -
    if [[ -f "$INSTALL_DIR/config.yaml.keep" ]]; then
        mv "$INSTALL_DIR/config.yaml.keep" "$INSTALL_DIR/config.yaml"
        c_warn "kept existing $INSTALL_DIR/config.yaml (new template: $SRC_DIR/config.yaml)"
    fi
fi
mkdir -p "$INSTALL_DIR/data" "$INSTALL_DIR/models"
c_ok "application in $INSTALL_DIR"

# ------------------------------------------------------------------ 3. venv
c_info "Creating Python venv (system site-packages for gpiozero/lgpio)"
if [[ ! -x "$INSTALL_DIR/venv/bin/python" ]]; then
    python3 -m venv --system-site-packages "$INSTALL_DIR/venv"
fi
"$INSTALL_DIR/venv/bin/pip" install -q --upgrade pip wheel
c_info "Installing Python requirements (a few minutes on a Pi 4)"
"$INSTALL_DIR/venv/bin/pip" install -q -r "$INSTALL_DIR/requirements.txt"
c_ok "python requirements"

# ---------------------------------------------------------------- 4. models
cd "$INSTALL_DIR/models"
if [[ ! -s plate_detector.onnx ]]; then
    c_info "Downloading licence-plate detector (YOLOv11n, ~10 MB)"
    curl -fL --retry 3 -o plate_detector.onnx.part "$PLATE_URL" && mv plate_detector.onnx.part plate_detector.onnx
fi
c_ok "plate_detector.onnx"

if [[ ! -s yolov8n.onnx ]]; then
    c_warn "models/yolov8n.onnx missing - exporting from official Ultralytics weights"
    c_info "(temporary venv with CPU PyTorch, ~600 MB download, removed afterwards)"
    TMPV="$(mktemp -d /var/tmp/yolo-export.XXXX)"
    python3 -m venv "$TMPV/venv"
    "$TMPV/venv/bin/pip" install -q --upgrade pip
    "$TMPV/venv/bin/pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
    "$TMPV/venv/bin/pip" install -q ultralytics onnx onnxslim
    curl -fL --retry 3 -o "$TMPV/yolov8n.pt" "$YOLO_PT_URL"
    (cd "$TMPV" && "$TMPV/venv/bin/python" -c \
        "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx', imgsz=640, opset=12, simplify=True)")
    cp "$TMPV/yolov8n.onnx" ./yolov8n.onnx
    rm -rf "$TMPV"
fi
c_ok "yolov8n.onnx"

c_info "Verifying models with ONNX Runtime and warming up RapidOCR"
"$INSTALL_DIR/venv/bin/python" - <<'PY'
import onnxruntime as ort, sys
for m in ("yolov8n.onnx", "plate_detector.onnx"):
    s = ort.InferenceSession(m, providers=["CPUExecutionProvider"])
    i, o = s.get_inputs()[0], s.get_outputs()[0]
    print(f"   {m}: in {i.shape} {i.type} -> out {o.shape}")
try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    from rapidocr import RapidOCR          # downloads its models on first use
RapidOCR()
print("   RapidOCR OK")
PY
c_ok "models verified"
cd "$INSTALL_DIR"

# ------------------------------------------------------------ 5. RAM disk
if ! grep -q "$BUFFER_DIR" /etc/fstab; then
    echo "tmpfs $BUFFER_DIR tmpfs defaults,noatime,nosuid,nodev,size=64m,mode=1777 0 0" >> /etc/fstab
fi
mkdir -p "$BUFFER_DIR"
mountpoint -q "$BUFFER_DIR" || mount "$BUFFER_DIR"
systemctl daemon-reload
c_ok "tmpfs RAM disk at $BUFFER_DIR ($(df -h "$BUFFER_DIR" | awk 'NR==2{print $2}'))"

# Enable the memory cgroup so MemoryMax= in the unit is enforced (needs a reboot)
NEED_REBOOT=0
CMDLINE=/boot/firmware/cmdline.txt; [[ -f $CMDLINE ]] || CMDLINE=/boot/cmdline.txt
if [[ -f $CMDLINE ]] && ! grep -q "cgroup_enable=memory" "$CMDLINE"; then
    sed -i '1 s/$/ cgroup_enable=memory cgroup_memory=1/' "$CMDLINE"
    NEED_REBOOT=1
    c_ok "memory cgroup enabled in $CMDLINE (takes effect after reboot)"
fi

# ------------------------------------------------- 5b. other apps (kiosk)
PORT_CFG="$(grep -E '^\s*port:' "$INSTALL_DIR/config.yaml" | head -1 | awk '{print $2}')"
PORT_CFG="${PORT_CFG:-8080}"
if ss -ltnp 2>/dev/null | grep -v anpr | grep -q ":$PORT_CFG "; then
    if ! systemctl is-active --quiet anpr.service; then
        c_warn "port $PORT_CFG is already used by another program:"
        ss -ltnp | grep ":$PORT_CFG " || true
        c_warn "change 'server: port:' in $INSTALL_DIR/config.yaml (e.g. 8090) and re-run setup"
    fi
fi
if pgrep -f -i "chromium|kiosk|firefox|electron" >/dev/null; then
    c_info "kiosk/browser detected - ANPR runs with lower CPU priority (Nice=5, 2 ORT threads)"
fi
FREE_MB="$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"
c_info "RAM available now: ${FREE_MB} MB (ANPR needs ~250-350 MB)"
[[ "$FREE_MB" -lt 450 ]] && c_warn "low free RAM - consider: sudo dphys-swapfile setup with CONF_SWAPSIZE=1024 (or zram)"

# ---------------------------------------------------------------- 6. systemd
chown -R "$SVC_USER:$SVC_USER" "$INSTALL_DIR"
sed -e "s#__DIR__#$INSTALL_DIR#g" -e "s#__USER__#$SVC_USER#g" \
    "$INSTALL_DIR/deploy/anpr.service" > /etc/systemd/system/anpr.service
systemctl daemon-reload
systemctl enable anpr.service >/dev/null
systemctl restart anpr.service
sleep 3
if systemctl is-active --quiet anpr.service; then c_ok "service 'anpr' running"; else
    c_warn "service not active yet - check: journalctl -u anpr -n 50"; fi

IP="$(hostname -I | awk '{print $1}')"
PORT="$(grep -E '^\s*port:' "$INSTALL_DIR/config.yaml" | head -1 | awk '{print $2}')"
echo
echo "=================================================================="
echo " Dashboard        : http://$IP:${PORT:-8080}/"
echo " ROI calibration  : http://$IP:${PORT:-8080}/calibrate"
echo " Edit settings    : sudo nano $INSTALL_DIR/config.yaml && sudo systemctl restart anpr"
echo " Test camera      : sudo -u $SVC_USER $INSTALL_DIR/venv/bin/python $INSTALL_DIR/tools/test_camera.py --bay 1"
echo " Live logs        : journalctl -u anpr -f"
[[ $NEED_REBOOT -eq 1 ]] && echo " >>> Reboot once to activate the memory limit: sudo reboot"
echo "=================================================================="

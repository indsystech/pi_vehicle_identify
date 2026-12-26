"""Vision pipeline: ONNX Runtime YOLO (vehicle + plate), HSV colour, RapidOCR.

Per frame:
  A. ROI crop/mask  -> YOLOv8n (COCO car/motorcycle/bus/truck) -> vehicle box + type
  B. HSV dominant body colour inside the vehicle box (skip windshield/tyres/plate),
     IR night-mode detection (saturation ~ 0)
  C. Plate detector on the vehicle crop -> high-res crop from the ORIGINAL frame
     -> deskew -> RapidOCR (PaddleOCR det+rec ONNX) -> Indian plate normalisation
Per burst:
  majority vote of plate / type / colour (plate_validator.vote_*)

Memory: models are loaded once and stay resident (~150-250 MB total). Every
frame is decoded, processed and released before the next one is decoded;
only small JPEG-encoded annotation/crop bytes are kept between frames.
"""
from __future__ import annotations

import gc
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from camera_client import Frame, decode_frame
from config_loader import resolve_path
from plate_validator import PlateCandidate, normalize, vote_label, vote_plates

log = logging.getLogger("vision")
cv2.setNumThreads(2)

# BGR colours for drawing
C_ROI, C_VEH, C_PLATE = (0, 215, 255), (60, 200, 60), (40, 40, 230)


# =============================================================== ONNX YOLO
def _session(path: str, threads: int):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(threads))
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_cpu_mem_arena = False      # return activation memory to the OS between runs
    so.log_severity_level = 3
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[py:py + nh, px:px + nw] = resized
    del resized
    return canvas, r, px, py


class OnnxYolo:
    """Ultralytics YOLOv8/v11 ONNX (raw head (1,4+nc,N)) or end-to-end NMS (1,K,6)."""

    def __init__(self, path: str, imgsz: int = 640, threads: int = 3):
        self.path = path
        self.sess = _session(path, threads)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.fp16 = "float16" in inp.type
        shp = inp.shape
        self.imgsz = int(shp[2]) if isinstance(shp[2], int) and shp[2] > 0 else int(imgsz)
        log.info("Loaded %s (input %s %s, imgsz=%d)", os.path.basename(path), shp, inp.type, self.imgsz)

    def detect(self, img: np.ndarray, conf: float, classes: Optional[set[int]] = None,
               iou: float = 0.45, max_det: int = 20) -> list[tuple[float, float, float, float, float, int]]:
        canvas, r, px, py = letterbox(img, self.imgsz)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)   # NCHW float32 RGB
        del canvas
        if self.fp16:
            blob = blob.astype(np.float16)
        out = self.sess.run(None, {self.input_name: blob})[0]
        del blob
        pred = np.asarray(out[0], dtype=np.float32)
        del out

        dets: list[tuple[float, float, float, float, float, int]] = []
        if pred.ndim == 2 and pred.shape[1] == 6 and pred.shape[0] <= 1000 and pred.shape[0] > pred.shape[1]:
            # end-to-end export: x1,y1,x2,y2,score,cls
            for x1, y1, x2, y2, s, c in pred:
                if s >= conf and (classes is None or int(c) in classes):
                    dets.append((x1, y1, x2, y2, float(s), int(c)))
        else:
            if pred.shape[0] < pred.shape[1]:
                pred = pred.T                       # -> (N, 4+nc)
            scores_all = pred[:, 4:]
            cls = scores_all.argmax(axis=1)
            scores = scores_all[np.arange(len(cls)), cls]
            keep = scores >= conf
            if classes is not None:
                keep &= np.isin(cls, list(classes))
            if np.any(keep):
                b, s, c = pred[keep, :4], scores[keep], cls[keep]
                xywh = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]], 1)
                idx = cv2.dnn.NMSBoxes(xywh.tolist(), s.tolist(), conf, iou)
                for i in np.array(idx).flatten()[:max_det]:
                    x, y, w, h = xywh[i]
                    dets.append((x, y, x + w, y + h, float(s[i]), int(c[i])))
        del pred
        H, W = img.shape[:2]
        res = []
        for x1, y1, x2, y2, s, c in dets:
            x1 = float(np.clip((x1 - px) / r, 0, W - 1)); x2 = float(np.clip((x2 - px) / r, 0, W - 1))
            y1 = float(np.clip((y1 - py) / r, 0, H - 1)); y2 = float(np.clip((y2 - py) / r, 0, H - 1))
            if x2 - x1 > 2 and y2 - y1 > 2:
                res.append((x1, y1, x2, y2, s, c))
        return res


# ===================================================================== OCR
class PlateOCR:
    """RapidOCR wrapper supporting rapidocr_onnxruntime 1.x and rapidocr >= 2."""

    def __init__(self, threads: int = 3):
        # The text *detector* is only a fallback here (the plate detector already
        # localised the text); cap its input size - the default upscales small
        # crops to 736 px short side, which costs seconds per frame on a Pi.
        self.flavour = ""
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
            try:
                self.engine = RapidOCR(intra_op_num_threads=threads, inter_op_num_threads=1,
                                       det_limit_side_len=480, det_limit_type="max")
            except TypeError:
                self.engine = RapidOCR()
            self.flavour = "rapidocr_onnxruntime"
        except ImportError:
            from rapidocr import RapidOCR  # type: ignore
            try:
                self.engine = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": threads,
                                               "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                                               "Det.limit_side_len": 480, "Det.limit_type": "max"})
            except Exception:  # noqa: BLE001
                self.engine = RapidOCR()
            self.flavour = "rapidocr"
        log.info("OCR engine: %s", self.flavour)

    def _call(self, img: np.ndarray, use_det: bool = True) -> list[tuple[Optional[np.ndarray], str, float]]:
        try:
            out = self.engine(img, use_det=use_det, use_cls=False, use_rec=True)
        except TypeError:
            out = self.engine(img)
        items: list[tuple[Optional[np.ndarray], str, float]] = []
        if isinstance(out, tuple):                       # 1.x: (result, elapse)
            for it in (out[0] or []):
                if len(it) == 3:
                    items.append((np.asarray(it[0], dtype=np.float32), str(it[1]), float(it[2])))
                elif len(it) == 2:
                    items.append((None, str(it[0]), float(it[1])))
        else:                                            # >=2: RapidOCROutput
            txts = getattr(out, "txts", None) or ()
            scores = getattr(out, "scores", None) or ()
            boxes = getattr(out, "boxes", None)
            for i, t in enumerate(txts):
                box = np.asarray(boxes[i], dtype=np.float32) if boxes is not None and len(boxes) > i else None
                items.append((box, str(t), float(scores[i]) if i < len(scores) else 0.0))
        return items

    def read(self, plate: np.ndarray) -> tuple[str, float]:
        """Returns (text, confidence). Fast path: recognition-only (~20-60 ms on a Pi)
        on each text line; the slower det+rec path is used only if that fails."""
        text, conf = self._read_rec_only(plate)
        if text and conf >= 0.92 and normalize(text).valid:
            return text, conf
        t2, c2 = self._read_det(plate)
        if not t2:
            return text, conf
        if not text:
            return t2, c2
        # prefer a reading that forms a valid Indian plate, then higher confidence
        k1 = (normalize(text).valid, conf)
        k2 = (normalize(t2).valid, c2)
        return (t2, c2) if k2 > k1 else (text, conf)

    def _read_rec_only(self, plate: np.ndarray) -> tuple[str, float]:
        h, w = plate.shape[:2]
        # single-line Indian plate ~ 4.5:1, two-line (commercial/2-wheeler) ~ 1.7:1
        rows = [plate] if w / max(h, 1) >= 2.6 else split_lines(plate)
        texts, confs = [], []
        for r in rows:
            items = [it for it in self._call(r, use_det=False) if it[1].strip()]
            if items:
                _, t, s = max(items, key=lambda it: it[2])
                texts.append(t); confs.append(s)
        if not texts:
            return "", 0.0
        n = sum(max(len(t), 1) for t in texts)
        return "".join(texts), sum(c * max(len(t), 1) for t, c in zip(texts, confs)) / n

    def _read_det(self, plate: np.ndarray) -> tuple[str, float]:
        items = [it for it in self._call(plate, use_det=True) if it[1].strip()]
        if not items:
            items = [it for it in self._call(plate, use_det=False) if it[1].strip()]
        if not items:
            return "", 0.0
        boxed = [it for it in items if it[0] is not None]
        if len(boxed) > 1:
            # group into text lines (2-line commercial plates), ignore small "IND" text
            rows = []
            for box, txt, sc in boxed:
                ys, xs = box[:, 1], box[:, 0]
                rows.append([float(ys.mean()), float(ys.max() - ys.min()), float(xs.min()), txt, sc])
            max_h = max(r[1] for r in rows)
            rows = [r for r in rows if r[1] >= 0.45 * max_h]
            rows.sort(key=lambda r: r[0])
            lines: list[list[list]] = []
            for r in rows:
                if lines and abs(r[0] - lines[-1][0][0]) < 0.5 * max_h:
                    lines[-1].append(r)
                else:
                    lines.append([r])
            parts = [r for ln in lines for r in sorted(ln, key=lambda r: r[2])]
            text = "".join(p[3] for p in parts)
            n = sum(max(len(p[3]), 1) for p in parts)
            conf = sum(p[4] * max(len(p[3]), 1) for p in parts) / n
            return text, conf
        _, txt, sc = items[0] if len(items) == 1 else max(items, key=lambda it: it[2])
        return txt, sc


# ================================================================ helpers
def split_lines(plate: np.ndarray) -> list[np.ndarray]:
    """Split a two-line plate at the horizontal projection valley between text rows."""
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if th.mean() > 127:                       # light text on dark plate -> invert
        th = 255 - th
    h, w = th.shape
    x1, x2 = int(0.08 * w), int(0.92 * w)     # ignore left/right border + IND strip
    prof = th[:, x1:x2].sum(axis=1).astype(np.float32)
    prof = np.convolve(prof, np.ones(5) / 5, mode="same")
    lo, hi = int(0.3 * h), int(0.7 * h)
    if hi - lo < 3:
        return [plate]
    cut = lo + int(np.argmin(prof[lo:hi]))
    return [plate[:cut], plate[cut:]]


def deskew(plate: np.ndarray) -> np.ndarray:
    """Rotate a plate crop so its top/bottom borders are horizontal."""
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    h, w = gray.shape
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(20, w // 6),
                            minLineLength=max(20, int(w * 0.4)), maxLineGap=max(5, w // 30))
    if lines is None:
        return plate
    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):   # (N,1,4) in OpenCV 4, (N,4) in 5
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if abs(a) < 25:
            angles.append(a)
    if not angles:
        return plate
    ang = float(np.median(angles))
    if abs(ang) < 1.0:
        return plate
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(plate, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def find_plate_classical(img: np.ndarray) -> Optional[tuple[int, int, int, int, float]]:
    """Fallback plate localisation when no plate model is installed."""
    h0, w0 = img.shape[:2]
    s = 960 / w0 if w0 > 960 else 1.0
    small = cv2.resize(img, (int(w0 * s), int(h0 * s))) if s != 1.0 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    gx = np.absolute(cv2.Sobel(bh, cv2.CV_32F, 1, 0, ksize=-1))
    gx = cv2.normalize(gx, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gx = cv2.GaussianBlur(gx, (5, 5), 0)
    gx = cv2.morphologyEx(gx, cv2.MORPH_CLOSE, k)
    _, th = cv2.threshold(gx, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    th = cv2.dilate(cv2.erode(th, None, iterations=2), None, iterations=2)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    area_img = th.shape[0] * th.shape[1]
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        ar = w / max(h, 1)
        if 2.0 <= ar <= 6.5 and 0.002 * area_img < w * h < 0.15 * area_img:
            score = w * h
            if best is None or score > best[4]:
                best = (x, y, w, h, score)
    if best is None:
        return None
    x, y, w, h, _ = best
    return int(x / s), int(y / s), int((x + w) / s), int((y + h) / s), 0.3


COLOR_ORDER = ["White", "Silver/Grey", "Black", "Red", "Blue", "Yellow", "Green", "Brown"]


def classify_color(img: np.ndarray, vbox: Optional[tuple], pbox: Optional[tuple],
                   ir_std: float = 6.0, ir_mean: float = 12.0) -> tuple[str, float]:
    H, W = img.shape[:2]
    if vbox is None:
        return "Unknown", 0.0
    x1, y1, x2, y2 = [int(v) for v in vbox[:4]]
    bh, bw = y2 - y1, x2 - x1
    if bh < 20 or bw < 20:
        return "Unknown", 0.0
    # body band: skip windshield/roof (top 30%) and tyres/road (bottom 20%), trim 10% sides
    ry1, ry2 = y1 + int(0.30 * bh), y2 - int(0.20 * bh)
    rx1, rx2 = x1 + int(0.10 * bw), x2 - int(0.10 * bw)
    region = img[ry1:ry2, rx1:rx2]
    if region.size == 0:
        return "Unknown", 0.0
    mask = np.full(region.shape[:2], 255, np.uint8)
    if pbox is not None:
        px1, py1, px2, py2 = [int(v) for v in pbox[:4]]
        mask[max(0, py1 - ry1):max(0, py2 - ry1), max(0, px1 - rx1):max(0, px2 - rx1)] = 0
    # downsample to <= 120 px for speed
    sc = 120.0 / max(region.shape[:2])
    if sc < 1:
        region = cv2.resize(region, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (region.shape[1], region.shape[0]), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    sel = mask > 0
    h = hsv[..., 0][sel].astype(np.int16)
    s = hsv[..., 1][sel].astype(np.int16)
    v = hsv[..., 2][sel].astype(np.int16)
    if h.size < 50:
        return "Unknown", 0.0
    # IR night mode: Hikvision switches to greyscale -> saturation ~ 0 everywhere
    if float(s.std()) < ir_std and float(s.mean()) < ir_mean:
        return "Unknown (IR Night Mode)", 1.0

    counts = dict.fromkeys(COLOR_ORDER, 0)
    black = v < 50
    achrom = (~black) & (s < 45)
    white = achrom & (v >= 175)
    grey = achrom & (v < 175)
    chrom = ~(black | achrom)
    counts["Black"] = int(black.sum())
    counts["White"] = int(white.sum())
    counts["Silver/Grey"] = int(grey.sum())
    hc, vc, sc_ = h[chrom], v[chrom], s[chrom]
    counts["Red"] = int((((hc <= 8) | (hc >= 160)) & ~((hc <= 8) & (vc < 110))).sum())
    counts["Brown"] = int((((hc > 8) & (hc <= 20)) | ((hc <= 8) & (vc < 110)) |
                           ((hc > 20) & (hc < 34) & (vc < 120) & (sc_ < 150))).sum())
    counts["Yellow"] = int(((hc > 20) & (hc < 34) & ~((vc < 120) & (sc_ < 150))).sum())
    counts["Green"] = int(((hc >= 34) & (hc < 85)).sum())
    counts["Blue"] = int(((hc >= 85) & (hc < 160)).sum())
    total = sum(counts.values())
    if total == 0:
        return "Unknown", 0.0
    label = max(COLOR_ORDER, key=lambda k: counts[k])
    return label, round(counts[label] / total, 3)


def _clip_box(b, W, H):
    x1, y1, x2, y2 = b
    return max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))


def _enc(img: np.ndarray, quality: int = 82) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


# =============================================================== pipeline
@dataclass
class FrameResult:
    idx: int
    vehicle_type: str = "Unknown"
    vehicle_conf: float = 0.0
    vehicle_box: Optional[tuple] = None
    plate_box: Optional[tuple] = None
    plate_det_conf: float = 0.0
    plate: Optional[PlateCandidate] = None
    color: str = "Unknown"
    color_conf: float = 0.0
    snapshot_jpeg: bytes = b""     # annotated, downscaled
    plate_jpeg: bytes = b""
    ms: dict = field(default_factory=dict)


class VisionPipeline:
    def __init__(self, cfg: dict, storage_cfg: Optional[dict] = None, plate_cfg: Optional[dict] = None):
        self.cfg = cfg
        self.storage_cfg = storage_cfg or {}
        self.plate_cfg = plate_cfg or {}
        self.threads = int(cfg.get("threads", 3))
        self.vehicle: Optional[OnnxYolo] = None
        self.plate: Optional[OnnxYolo] = None
        self.ocr: Optional[PlateOCR] = None
        self.vclasses = {int(k): str(v) for k, v in (cfg.get("vehicle_classes") or
                         {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}).items()}
        self.errors: list[str] = []
        self.ready = False

    def load(self) -> None:
        t = time.time()
        vpath = str(resolve_path(self.cfg.get("vehicle_model", "models/yolov8n.onnx")))
        ppath = str(resolve_path(self.cfg.get("plate_model", "models/plate_detector.onnx")))
        try:
            self.vehicle = OnnxYolo(vpath, int(self.cfg.get("vehicle_imgsz", 640)), self.threads)
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"vehicle model: {e}")
            log.error("Vehicle model not loaded (%s) - type/colour will be Unknown", e)
        try:
            self.plate = OnnxYolo(ppath, int(self.cfg.get("plate_imgsz", 640)), self.threads)
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"plate model: {e} (using classical fallback)")
            log.error("Plate model not loaded (%s) - using classical OpenCV plate finder", e)
        try:
            self.ocr = PlateOCR(self.threads)
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"OCR: {e}")
            log.error("RapidOCR not available: %s", e)
        gc.collect()
        self.ready = True
        log.info("Vision pipeline ready in %.1fs", time.time() - t)

    # ------------------------------------------------------------ one frame
    def process_frame(self, img: np.ndarray, idx: int, roi: Optional[list], polygon: Optional[list],
                      bay_label: str = "") -> FrameResult:
        fr = FrameResult(idx)
        H, W = img.shape[:2]
        t0 = time.perf_counter()

        # --- ROI ---------------------------------------------------------
        if polygon and len(polygon) >= 3:
            pts = np.array(polygon, dtype=np.int32)
            x, y, w, h = cv2.boundingRect(pts)
            rx1, ry1, rx2, ry2 = _clip_box((x, y, x + w, y + h), W, H)
            roi_img = img[ry1:ry2, rx1:rx2].copy()
            m = np.zeros(roi_img.shape[:2], np.uint8)
            cv2.fillPoly(m, [pts - [rx1, ry1]], 255)
            roi_img[m == 0] = 0
            del m
        elif roi and len(roi) == 4:
            rx1, ry1, rx2, ry2 = _clip_box(roi, W, H)
            roi_img = img[ry1:ry2, rx1:rx2]
        else:
            rx1, ry1, rx2, ry2 = 0, 0, W, H
            roi_img = img
        if roi_img.size == 0:
            rx1, ry1, rx2, ry2, roi_img = 0, 0, W, H, img

        # --- A. vehicle ----------------------------------------------------
        if self.vehicle is not None:
            dets = self.vehicle.detect(roi_img, float(self.cfg.get("vehicle_conf", 0.35)),
                                       set(self.vclasses))
            if dets:
                # nearest vehicle in the bay = largest box (weighted by confidence)
                x1, y1, x2, y2, s, c = max(dets, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]) * (0.5 + d[4]))
                fr.vehicle_box = (x1 + rx1, y1 + ry1, x2 + rx1, y2 + ry1)
                fr.vehicle_type, fr.vehicle_conf = self.vclasses.get(c, "Unknown"), s
        t1 = time.perf_counter()

        # --- C. plate detection (on vehicle crop if found, else whole ROI) --
        if fr.vehicle_box is not None:
            vx1, vy1, vx2, vy2 = fr.vehicle_box
            ex, ey = 0.05 * (vx2 - vx1), 0.05 * (vy2 - vy1)
            sx1, sy1, sx2, sy2 = _clip_box((vx1 - ex - rx1, vy1 - ey - ry1, vx2 + ex - rx1, vy2 + ey - ry1),
                                           roi_img.shape[1], roi_img.shape[0])
        else:
            sx1, sy1, sx2, sy2 = 0, 0, roi_img.shape[1], roi_img.shape[0]
        search = roi_img[sy1:sy2, sx1:sx2]
        pb = None
        if search.size:
            if self.plate is not None:
                pd = self.plate.detect(search, float(self.cfg.get("plate_conf", 0.30)), None, max_det=5)
                if pd:
                    x1, y1, x2, y2, s, _ = max(pd, key=lambda d: d[4])
                    pb = (x1, y1, x2, y2, s)
            else:
                pb = find_plate_classical(search)
        del search
        if pb is not None:
            ox, oy = rx1 + sx1, ry1 + sy1
            x1, y1, x2, y2 = pb[0] + ox, pb[1] + oy, pb[2] + ox, pb[3] + oy
            fr.plate_box, fr.plate_det_conf = (x1, y1, x2, y2), float(pb[4])
        t2 = time.perf_counter()

        # --- plate crop from ORIGINAL full-res frame -> deskew -> OCR -------
        if fr.plate_box is not None and self.ocr is not None:
            x1, y1, x2, y2 = fr.plate_box
            pad = float(self.cfg.get("plate_pad", 0.08))
            px, py = pad * (x2 - x1), pad * (y2 - y1)
            cx1, cy1, cx2, cy2 = _clip_box((x1 - px, y1 - py, x2 + px, y2 + py), W, H)
            crop = img[cy1:cy2, cx1:cx2].copy()
            if crop.size:
                ch = crop.shape[0]
                if ch < 96:      # small plates: upscale for OCR detector
                    f = 96.0 / ch
                    crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
                elif ch > 240:
                    f = 240.0 / ch
                    crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                crop = deskew(crop)
                text, conf = self.ocr.read(crop)
                if text:
                    fr.plate = normalize(text, conf)
                    if conf < float(self.cfg.get("ocr_min_conf", 0.5)):
                        fr.plate.confidence *= 0.5
                fr.plate_jpeg = _enc(crop, 90)
            del crop
        t3 = time.perf_counter()

        # --- B. colour -------------------------------------------------------
        fr.color, fr.color_conf = classify_color(
            img, fr.vehicle_box, fr.plate_box,
            float(self.cfg.get("ir_saturation_std", 6.0)), float(self.cfg.get("ir_saturation_mean", 12.0)))
        t4 = time.perf_counter()

        fr.snapshot_jpeg = self._annotate(img, fr, (rx1, ry1, rx2, ry2), polygon, bay_label)
        fr.ms = {"vehicle": round((t1 - t0) * 1000), "plate_det": round((t2 - t1) * 1000),
                 "ocr": round((t3 - t2) * 1000), "color": round((t4 - t3) * 1000),
                 "total": round((time.perf_counter() - t0) * 1000)}
        del roi_img
        return fr

    def _annotate(self, img: np.ndarray, fr: FrameResult, roi_rect, polygon, label: str) -> bytes:
        H, W = img.shape[:2]
        maxw = int(self.storage_cfg.get("snapshot_max_width", 1920))
        s = min(1.0, maxw / W)
        out = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
        th = max(2, int(3 * s * W / 1920))
        fs = max(0.6, 1.0 * s * W / 1920)

        def P(x, y):
            return int(x * s), int(y * s)

        if polygon and len(polygon) >= 3:
            cv2.polylines(out, [np.array([P(x, y) for x, y in polygon], np.int32)], True, C_ROI, th)
        elif roi_rect != (0, 0, W, H):
            cv2.rectangle(out, P(*roi_rect[:2]), P(*roi_rect[2:]), C_ROI, th)
        if fr.vehicle_box is not None:
            x1, y1, x2, y2 = fr.vehicle_box
            cv2.rectangle(out, P(x1, y1), P(x2, y2), C_VEH, th)
            self._label(out, f"{fr.vehicle_type} {fr.vehicle_conf:.2f} | {fr.color}", P(x1, y1), C_VEH, fs, th)
        if fr.plate_box is not None:
            x1, y1, x2, y2 = fr.plate_box
            cv2.rectangle(out, P(x1, y1), P(x2, y2), C_PLATE, th)
            txt = fr.plate.formatted if fr.plate and fr.plate.text else "plate"
            if fr.plate:
                txt += f" {fr.plate.confidence:.2f}"
            lx, ly = P(x1, y2)
            self._label(out, txt, (lx, ly + int(36 * fs)), C_PLATE, fs, th)
        stamp = f"{label}  {time.strftime('%Y-%m-%d %H:%M:%S')}  frame {fr.idx + 1}"
        self._label(out, stamp, (10, int(40 * fs)), (40, 40, 40), fs, th)
        data = _enc(out, int(self.storage_cfg.get("jpeg_quality", 82)))
        del out
        return data

    @staticmethod
    def _label(img, text, org, color, fs, th):
        x, y = int(org[0]), int(org[1])
        (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, th - 1))
        y = max(tht + 6, min(y, img.shape[0] - 4))
        cv2.rectangle(img, (x, y - tht - 8), (x + tw + 8, y + base - 2), color, -1)
        cv2.putText(img, text, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255),
                    max(1, th - 1), cv2.LINE_AA)

    # ----------------------------------------------------------- whole burst
    def analyze_burst(self, frames: list[Frame], roi: Optional[list], polygon: Optional[list],
                      bay_label: str = "") -> dict[str, Any]:
        results: list[FrameResult] = []
        t0 = time.perf_counter()
        for i in range(len(frames)):
            img = decode_frame(frames[i])
            frames[i] = b""                      # drop the JPEG/array reference immediately
            if img is None:
                log.warning("frame %d: decode failed", i)
                continue
            try:
                fr = self.process_frame(img, i, roi, polygon, bay_label)
                results.append(fr)
                log.info("  frame %d: type=%s(%.2f) color=%s plate=%s conf=%.2f  %s", i + 1,
                         fr.vehicle_type, fr.vehicle_conf, fr.color,
                         fr.plate.text if fr.plate else "-", fr.plate.confidence if fr.plate else 0, fr.ms)
            finally:
                del img
                gc.collect()

        vote = vote_plates([r.plate for r in results],
                           allow_invalid=bool(self.plate_cfg.get("allow_invalid", True)),
                           min_length=int(self.plate_cfg.get("min_length", 6)))
        vtype, vtype_c = vote_label([(r.vehicle_type, r.vehicle_conf) for r in results])
        color, color_c = vote_label([(r.color, r.color_conf) for r in results])

        best = None
        if vote.plate:
            match = [r for r in results if r.plate and r.plate.text == vote.plate]
            if match:
                best = max(match, key=lambda r: r.plate.confidence)
        if best is None and results:
            best = max(results, key=lambda r: (r.plate is not None, r.plate_det_conf, r.vehicle_conf))
        out = {
            "plate_number": vote.plate,
            "plate_formatted": vote.formatted,
            "plate_valid": vote.valid,
            "confidence": vote.confidence,
            "votes": f"{vote.votes}/{vote.frames}",
            "vehicle_type": vtype,
            "vehicle_type_conf": vtype_c,
            "vehicle_color": color,
            "vehicle_color_conf": color_c,
            "candidates": vote.candidates,
            "frames_processed": len(results),
            "processing_ms": round((time.perf_counter() - t0) * 1000),
            "snapshot_jpeg": best.snapshot_jpeg if best else b"",
            "plate_jpeg": (best.plate_jpeg if best and best.plate_jpeg else
                           next((r.plate_jpeg for r in results if r.plate_jpeg), b"")),
        }
        results.clear()
        gc.collect()
        return out

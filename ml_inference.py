"""
ML inference for traffic violation and license plate using your .pt models.
Expects Ultralytics YOLO-style .pt weights (e.g. YOLOv8/v11 export).

Copy your models into this folder or set env vars:
  TRAFFIC_MODEL_PATH  -> best_traffic.pt  (violation classes)
  PLATE_MODEL_PATH    -> best_plate.pt    (plate detection; OCR used for text)
"""

import os
from pathlib import Path

import cv2

# Paths: prefer env, then project models/, then Downloads fallback
_BASE = Path(__file__).resolve().parent
_DOWNLOADS = Path.home() / "Downloads"
TRAFFIC_MODEL_PATH = os.environ.get(
    "TRAFFIC_MODEL_PATH",
    str(_BASE / "models" / "best_traffic.pt"),
)
PLATE_MODEL_PATH = os.environ.get(
    "PLATE_MODEL_PATH",
    str(_BASE / "models" / "best_plate.pt"),
)

# Fallback to user's Downloads if project models/ not present
if not Path(TRAFFIC_MODEL_PATH).is_file() and (_DOWNLOADS / "best_traffic.pt").is_file():
    TRAFFIC_MODEL_PATH = str(_DOWNLOADS / "best_traffic.pt")
if not Path(PLATE_MODEL_PATH).is_file() and (_DOWNLOADS / "best_plate.pt").is_file():
    PLATE_MODEL_PATH = str(_DOWNLOADS / "best_plate.pt")

_traffic_model = None
_plate_model = None
_ocr_reader = None

# Map model class names (snake_case, lowercase, etc.) to app display labels
VIOLATION_LABEL_MAP = {
    "over_speeding": "Over-speeding",
    "overspeeding": "Over-speeding",
    "over-speeding": "Over-speeding",
    "red_light": "Red Light Violation",
    "red_light_violation": "Red Light Violation",
    "red light": "Red Light Violation",
    "no_helmet": "No Helmet",
    "no helmet": "No Helmet",
    "wrong_lane": "Wrong Lane",
    "wrong lane": "Wrong Lane",
    "illegal_parking": "Illegal Parking",
    "illegal parking": "Illegal Parking",
    "no_seat_belt": "No Seat Belt",
    "no seat belt": "No Seat Belt",
    "seat_belt": "No Seat Belt",
    "other": "Other",
    "helmet": "No Helmet",
    "speeding": "Over-speeding",
    "parking": "Illegal Parking",
    "lane": "Wrong Lane",
}


def _normalize_violation_label(raw: str) -> str:
    """Map model class name to app violation category label."""
    if not raw:
        return raw
    key = raw.strip().lower().replace(" ", "_").replace("-", "_")
    return VIOLATION_LABEL_MAP.get(key, raw)


def _load_traffic_model():
    global _traffic_model
    if _traffic_model is None and Path(TRAFFIC_MODEL_PATH).is_file():
        try:
            from ultralytics import YOLO
            _traffic_model = YOLO(TRAFFIC_MODEL_PATH)
        except Exception as e:
            print(f"[ML] Traffic model load failed: {e}")
    return _traffic_model


def _load_plate_model():
    global _plate_model
    if _plate_model is None and Path(PLATE_MODEL_PATH).is_file():
        try:
            from ultralytics import YOLO
            _plate_model = YOLO(PLATE_MODEL_PATH)
        except Exception as e:
            print(f"[ML] Plate model load failed: {e}")
    return _plate_model


def _get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        try:
            import easyocr
            _ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        except Exception as e:
            print(f"[ML] EasyOCR init skipped: {e}")
    return _ocr_reader


def _image_from_path(file_path: str):
    """Load image; for video, return first frame."""
    path = Path(file_path)
    if not path.is_file():
        return None
    ext = path.suffix.lower()
    if ext in (".mp4", ".mov", ".avi", ".webm", ".mkv"):
        cap = cv2.VideoCapture(str(path))
        ok, frame = cap.read()
        cap.release()
        return frame if ok else None
    return cv2.imread(str(path))


def _run_traffic_model(image) -> str | None:
    """Run traffic violation model; return top predicted class name."""
    model = _load_traffic_model()
    if model is None or image is None:
        return None
    try:
        results = model.predict(image, verbose=False)
        if not results:
            return None
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return None
        # Highest confidence detection
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy()
        idx = conf.argmax()
        class_id = int(cls[idx])
        names = getattr(model, "names", {}) or {}
        raw = names.get(class_id, f"class_{class_id}")
        return _normalize_violation_label(str(raw))
    except Exception as e:
        print(f"[ML] Traffic inference error: {e}")
        return None


def _run_plate_detection_and_ocr(image) -> str | None:
    """Run plate model (YOLO), crop largest box, run OCR. Return plate text or None."""
    model = _load_plate_model()
    if model is None or image is None:
        return None
    try:
        results = model.predict(image, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None
        r = results[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        # Largest box by area (or highest conf)
        if len(boxes) == 0:
            return None
        idx = confs.argmax()
        x1, y1, x2, y2 = map(int, boxes[idx])
        h, w = image.shape[:2] 
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = image[y1:y2, x1:x2]
        # OCR on cropped plate
        reader = _get_ocr_reader()
        if reader is None:
            return "Plate detected"
        import numpy as np
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        text_list = reader.readtext(gray)
        if not text_list:
            return "Plate detected"
        # Prefer longest / most confident text (often the plate number)
        best = max(text_list, key=lambda x: (len(x[1].replace(" ", "")), x[2]))
        return best[1].strip() if best else "Plate detected"
    except Exception as e:
        print(f"[ML] Plate inference/OCR error: {e}")
        return None


def run_violation_and_plate_analysis(file_path: str) -> dict:
    """
    Run best_traffic.pt and best_plate.pt on the given image/video.
    For video, uses the first frame.
    Returns e.g. { "violation_category": "...", "license_plate": "..." }.
    """
    out = {}
    image = _image_from_path(file_path)
    if image is None:
        return out
    violation = _run_traffic_model(image)
    if violation:
        out["violation_category"] = violation
    plate = _run_plate_detection_and_ocr(image)
    if plate:
        out["license_plate"] = plate
    return out

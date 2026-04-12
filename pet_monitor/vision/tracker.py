"""Pet detection via OpenCV — HSV color blob or DNN (YOLOv8n ONNX)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import TrackerConfig
from ..utils.logger import get_logger

log = get_logger("tracker")


@dataclass
class Detection:
    """Bounding box of the tracked pet in pixel coordinates."""
    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> int:
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2

    @property
    def area(self) -> int:
        return self.w * self.h


class Tracker:
    def __init__(self, config: TrackerConfig):
        self.config = config
        self._net: cv2.dnn.Net | None = None
        self._class_names: list[str] = []

        if config.mode == "dnn":
            self._load_dnn()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> Detection | None:
        if self.config.mode == "dnn" and self._net is not None:
            return self._detect_dnn(frame)
        return self._detect_color(frame)

    def annotate(self, frame: np.ndarray, detection: Detection | None) -> np.ndarray:
        out = frame.copy()
        if detection is not None:
            cv2.rectangle(
                out,
                (detection.x, detection.y),
                (detection.x + detection.w, detection.y + detection.h),
                (0, 255, 0), 2,
            )
            cv2.circle(out, (detection.cx, detection.cy), 4, (0, 0, 255), -1)
            label = f"{detection.w}x{detection.h}"
            cv2.putText(
                out, label,
                (detection.x, detection.y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
            )
        return out

    # ------------------------------------------------------------------
    # HSV color-blob detection
    # ------------------------------------------------------------------

    def _detect_color(self, frame: np.ndarray) -> Detection | None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array(self.config.hsv_lower, dtype=np.uint8)
        upper = np.array(self.config.hsv_upper, dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        # Clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < self.config.min_area:
            return None

        x, y, w, h = cv2.boundingRect(largest)
        return Detection(x, y, w, h)

    # ------------------------------------------------------------------
    # DNN detection (YOLOv8n ONNX)
    # ------------------------------------------------------------------

    def _load_dnn(self):
        model_path = Path(self.config.model_path)
        if not model_path.exists():
            log.warning(f"DNN model not found at {model_path}; falling back to color mode")
            self.config.mode = "color"
            return

        self._net = cv2.dnn.readNetFromONNX(str(model_path))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        # COCO class names — cat is index 15
        self._class_names = [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
            "truck", "boat", "traffic light", "fire hydrant", "stop sign",
            "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
            "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
            "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
            "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
            "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
            "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
            "couch", "potted plant", "bed", "dining table", "toilet", "tv",
            "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
            "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
            "scissors", "teddy bear", "hair drier", "toothbrush",
        ]
        log.info(f"loaded DNN model from {model_path}")

    def _detect_dnn(self, frame: np.ndarray) -> Detection | None:
        h, w = frame.shape[:2]
        input_size = 640

        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255.0, (input_size, input_size),
            swapRB=True, crop=False,
        )
        self._net.setInput(blob)
        outputs = self._net.forward()

        # YOLOv8 output shape: (1, 84, 8400) → transpose to (8400, 84)
        preds = outputs[0].T

        best_det = None
        best_conf = self.config.confidence

        for pred in preds:
            cx, cy, bw, bh = pred[:4]
            class_scores = pred[4:]
            class_id = int(np.argmax(class_scores))
            conf = float(class_scores[class_id])

            if conf < best_conf:
                continue
            if class_id >= len(self._class_names):
                continue
            if self._class_names[class_id] != self.config.target_class:
                continue

            # Scale back to original frame
            x1 = int((cx - bw / 2) * w / input_size)
            y1 = int((cy - bh / 2) * h / input_size)
            bw_px = int(bw * w / input_size)
            bh_px = int(bh * h / input_size)

            best_det = Detection(x1, y1, bw_px, bh_px)
            best_conf = conf

        return best_det

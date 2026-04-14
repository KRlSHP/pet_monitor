"""Pet detection via OpenCV — HSV color blob or DNN (YOLOv8n ONNX)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import TrackerConfig
from ..utils.logger import get_logger

log = get_logger("tracker")


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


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
    # DNN detection (TinyYOLOv2 ONNX)
    # ------------------------------------------------------------------

    # Anchor priors from the ONNX Model Zoo TinyYOLOv2 spec (grid units)
    _ANCHORS = [1.08, 1.19, 3.42, 4.41, 6.63, 11.38, 9.42, 5.11, 16.62, 10.52]

    def _load_dnn(self):
        model_path = Path(self.config.model_path)
        if not model_path.exists():
            log.warning(f"DNN model not found at {model_path}; falling back to color mode")
            self.config.mode = "color"
            return

        self._net = cv2.dnn.readNetFromONNX(str(model_path))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        # PASCAL VOC class names (20 classes) — cat is index 7
        self._class_names = [
            "aeroplane", "bicycle", "bird", "boat", "bottle",
            "bus", "car", "cat", "chair", "cow", "diningtable",
            "dog", "horse", "motorbike", "person", "pottedplant",
            "sheep", "sofa", "train", "tvmonitor",
        ]
        log.info(f"loaded TinyYOLOv2 model from {model_path}")

    def _detect_dnn(self, frame: np.ndarray) -> Detection | None:
        h, w = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255.0, (416, 416),
            swapRB=True, crop=False,
        )
        self._net.setInput(blob)
        output = self._net.forward()  # (1, 125, grid_h, grid_w)

        num_anchors = 5
        num_classes = len(self._class_names)
        _, _, grid_h, grid_w = output.shape

        # Reshape to (num_anchors, grid_h, grid_w, 5+num_classes)
        out = output[0].reshape(num_anchors, 5 + num_classes, grid_h, grid_w)
        out = out.transpose(0, 2, 3, 1)

        best_det = None
        best_conf = self.config.confidence

        for a in range(num_anchors):
            for gy in range(grid_h):
                for gx in range(grid_w):
                    pred = out[a, gy, gx]

                    objectness = _sigmoid(pred[4])
                    class_probs = _softmax(pred[5:])
                    class_id = int(np.argmax(class_probs))
                    conf = objectness * float(class_probs[class_id])

                    if conf < best_conf:
                        continue
                    if self._class_names[class_id] != self.config.target_class:
                        continue

                    # Decode box to frame pixel coordinates
                    cx = (_sigmoid(pred[0]) + gx) / grid_w
                    cy = (_sigmoid(pred[1]) + gy) / grid_h
                    bw = self._ANCHORS[2 * a] * np.exp(pred[2]) / grid_w
                    bh = self._ANCHORS[2 * a + 1] * np.exp(pred[3]) / grid_h

                    x1 = int((cx - bw / 2) * w)
                    y1 = int((cy - bh / 2) * h)
                    bw_px = int(bw * w)
                    bh_px = int(bh * h)

                    best_det = Detection(x1, y1, bw_px, bh_px)
                    best_conf = conf

        return best_det

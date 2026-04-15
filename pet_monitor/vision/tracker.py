"""Pet detection via OpenCV — HSV color blob or DNN (YOLOv8n ONNX)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import TrackerConfig
from ..utils.logger import get_logger

log = get_logger("tracker")

# COCO class index for "cat". See https://github.com/ultralytics/ultralytics
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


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

    _INPUT_SIZE = 320  # square input; 320 is the speed/accuracy sweet spot on Pi

    def _load_dnn(self):
        model_path = Path(self.config.model_path)
        if not model_path.exists():
            log.warning(f"DNN model not found at {model_path}; falling back to color mode")
            self.config.mode = "color"
            return

        self._net = cv2.dnn.readNetFromONNX(str(model_path))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        self._class_names = COCO_CLASSES
        try:
            self._target_class_id = COCO_CLASSES.index(self.config.target_class)
        except ValueError:
            log.warning(
                f"target_class '{self.config.target_class}' not in COCO; "
                "defaulting to 'cat'"
            )
            self._target_class_id = COCO_CLASSES.index("cat")

        log.info(f"loaded YOLOv8 model from {model_path} (target='{self.config.target_class}')")

    def _detect_dnn(self, frame: np.ndarray) -> Detection | None:
        img_h, img_w = frame.shape[:2]
        size = self._INPUT_SIZE

        # Letterbox: preserve aspect ratio, pad to square
        scale = min(size / img_w, size / img_h)
        new_w, new_h = int(round(img_w * scale)), int(round(img_h * scale))
        resized = cv2.resize(frame, (new_w, new_h))
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2
        padded = np.full((size, size, 3), 114, dtype=np.uint8)
        padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        blob = cv2.dnn.blobFromImage(
            padded, 1 / 255.0, (size, size),
            swapRB=True, crop=False,
        )
        self._net.setInput(blob)
        output = self._net.forward()  # YOLOv8: (1, 84, N) — 4 box + 80 class scores

        # → (N, 84)
        preds = output[0].T
        box_xywh = preds[:, :4]                         # cx, cy, w, h in input px
        class_scores = preds[:, 4:]                     # (N, 80), already sigmoided
        cls_id_target = self._target_class_id

        # Filter to target class above confidence threshold
        target_scores = class_scores[:, cls_id_target]
        mask = target_scores >= self.config.confidence
        if not np.any(mask):
            return None

        box_xywh = box_xywh[mask]
        scores = target_scores[mask]

        # Convert xywh → xyxy (still in padded-input coordinates)
        x1 = box_xywh[:, 0] - box_xywh[:, 2] / 2
        y1 = box_xywh[:, 1] - box_xywh[:, 3] / 2
        x2 = box_xywh[:, 0] + box_xywh[:, 2] / 2
        y2 = box_xywh[:, 1] + box_xywh[:, 3] / 2
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        # NMS expects (x, y, w, h) in int
        nms_boxes = np.stack(
            [x1, y1, box_xywh[:, 2], box_xywh[:, 3]], axis=1
        ).tolist()
        keep = cv2.dnn.NMSBoxes(
            nms_boxes, scores.tolist(),
            score_threshold=float(self.config.confidence),
            nms_threshold=0.45,
        )
        if len(keep) == 0:
            return None

        keep_idx = np.array(keep).flatten()
        best_i = keep_idx[int(np.argmax(scores[keep_idx]))]
        bx1, by1, bx2, by2 = boxes_xyxy[best_i]

        # Undo letterbox: padded-input px → original frame px
        bx1 = (bx1 - pad_x) / scale
        by1 = (by1 - pad_y) / scale
        bx2 = (bx2 - pad_x) / scale
        by2 = (by2 - pad_y) / scale

        # Clamp to frame
        bx1 = max(0, min(img_w - 1, bx1))
        by1 = max(0, min(img_h - 1, by1))
        bx2 = max(0, min(img_w - 1, bx2))
        by2 = max(0, min(img_h - 1, by2))

        return Detection(
            int(bx1), int(by1),
            int(bx2 - bx1), int(by2 - by1),
        )

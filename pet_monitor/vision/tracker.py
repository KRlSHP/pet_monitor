from dataclasses import dataclass

from ..config import TrackerConfig


@dataclass
class Detection:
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
    """Detects the pet in a frame.

    Default implementation is a simple HSV color-blob tracker. Swap in a DNN
    (MobileNet-SSD, YOLOv8n) later by extending detect().
    """

    def __init__(self, config: TrackerConfig):
        self.config = config

    def detect(self, frame) -> Detection | None:
        if self.config.mode == "color":
            return self._detect_color(frame)
        # TODO: dnn mode
        return None

    def _detect_color(self, frame) -> Detection | None:
        import cv2
        import numpy as np

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array(self.config.hsv_lower, dtype=np.uint8)
        upper = np.array(self.config.hsv_upper, dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < self.config.min_area:
            return None
        x, y, w, h = cv2.boundingRect(largest)
        return Detection(x, y, w, h)

    def annotate(self, frame, detection: Detection | None):
        import cv2
        out = frame.copy()
        if detection is not None:
            cv2.rectangle(
                out,
                (detection.x, detection.y),
                (detection.x + detection.w, detection.y + detection.h),
                (0, 255, 0),
                2,
            )
            cv2.circle(out, (detection.cx, detection.cy), 4, (0, 0, 255), -1)
        return out
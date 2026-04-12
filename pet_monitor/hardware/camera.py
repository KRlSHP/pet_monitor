"""Camera frame source — Picamera2 on the Pi, cv2.VideoCapture on a laptop."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from ..config import CameraConfig
from ..utils.logger import get_logger


class Camera:
    def __init__(self, config: CameraConfig):
        self.config = config
        self.log = get_logger("camera")
        self._picam = None
        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self):
        try:
            from picamera2 import Picamera2
            self._picam = Picamera2()
            video_cfg = self._picam.create_video_configuration(
                main={
                    "size": (self.config.width, self.config.height),
                    "format": "RGB888",
                }
            )
            self._picam.configure(video_cfg)
            self._picam.start()
            self.log.info("using picamera2")
        except Exception as e:
            self.log.warning(f"picamera2 unavailable ({e}); falling back to cv2")
            self._cap = cv2.VideoCapture(0)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self):
        while self._running:
            frame = None
            if self._picam is not None:
                frame = self._picam.capture_array()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            elif self._cap is not None:
                ok, frame = self._cap.read()
                if not ok:
                    frame = None

            if frame is not None:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.01)

    def read(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._picam is not None:
            self._picam.stop()
        if self._cap is not None:
            self._cap.release()
        self.log.info("camera stopped")


# ------------------------------------------------------------------
# CLI: save frames to disk for offline tracker tuning
# ------------------------------------------------------------------

def _save_frames():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Capture frames to disk")
    parser.add_argument("--out", type=str, default="/tmp/pet_frames")
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = CameraConfig()
    cam = Camera(cfg)
    cam.start()
    time.sleep(1.0)  # let auto-exposure settle

    saved = 0
    while saved < args.count:
        frame = cam.read()
        if frame is None:
            time.sleep(0.05)
            continue
        path = out / f"frame_{saved:04d}.jpg"
        cv2.imwrite(str(path), frame)
        saved += 1
        time.sleep(0.1)

    cam.stop()
    print(f"saved {saved} frames to {out}")


if __name__ == "__main__":
    _save_frames()

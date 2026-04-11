import threading

from ..config import CameraConfig
from ..utils.logger import get_logger


class Camera:
    """Picamera2-backed frame source. Falls back to OpenCV VideoCapture."""

    def __init__(self, config: CameraConfig):
        self.config = config
        self.log = get_logger("camera")
        self._picam = None
        self._cap = None
        self._frame = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self):
        try:
            from picamera2 import Picamera2
            self._picam = Picamera2()
            video_config = self._picam.create_video_configuration(
                main={"size": (self.config.width, self.config.height), "format": "RGB888"}
            )
            self._picam.configure(video_config)
            self._picam.start()
        except Exception as e:
            self.log.warning(f"picamera2 unavailable ({e}); trying cv2.VideoCapture")
            import cv2
            self._cap = cv2.VideoCapture(0)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self):
        import cv2
        while self._running:
            frame = None
            if self._picam is not None:
                frame = self._picam.capture_array()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            elif self._cap is not None:
                ok, frame = self._cap.read()
                if not ok:
                    frame = None
            with self._lock:
                self._frame = frame

    def read(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._picam is not None:
            self._picam.stop()
        if self._cap is not None:
            self._cap.release()
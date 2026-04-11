import threading
import time

from ..config import StreamConfig
from ..utils.logger import get_logger


class StreamServer:
    """Tiny Flask MJPEG server. Point a phone browser at http://<pi>:8000/."""

    def __init__(self, config: StreamConfig):
        self.config = config
        self.log = get_logger("stream")
        self._thread: threading.Thread | None = None
        self._get_frame = None
        self._app = None

    def start(self, frame_getter):
        self._get_frame = frame_getter
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        from flask import Flask, Response

        app = Flask(__name__)
        self._app = app

        @app.route("/")
        def index():
            return (
                '<html><body style="margin:0;background:#000;">'
                '<img src="/video" style="width:100%;"/>'
                '</body></html>'
            )

        @app.route("/video")
        def video():
            return Response(
                self._mjpeg_generator(),
                mimetype="multipart/x-mixed-replace; boundary=frame",
            )

        app.run(
            host=self.config.host,
            port=self.config.port,
            threaded=True,
            use_reloader=False,
        )

    def _mjpeg_generator(self):
        import cv2
        while True:
            frame = self._get_frame() if self._get_frame else None
            if frame is None:
                time.sleep(0.03)
                continue
            ok, buf = cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality]
            )
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )

    def stop(self):
        # Flask's dev server doesn't expose a clean stop; daemon thread dies with process.
        pass

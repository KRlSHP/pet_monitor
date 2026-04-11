import threading
import time

from .config import Config
from .hardware.camera import Camera
from .hardware.robot import Robot
from .vision.tracker import Tracker
from .control.obstacle_avoidance import ObstacleAvoider
from .control.follower import Follower
from .control.toy_controller import ToyController
from .streaming.server import StreamServer
from .utils.logger import get_logger


class PetMonitor:
    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.log = get_logger("pet_monitor")

        self.robot = Robot(self.config)
        self.camera = Camera(self.config.camera)
        self.tracker = Tracker(self.config.tracker)
        self.avoider = ObstacleAvoider(self.robot, self.config.obstacle)
        self.follower = Follower(self.robot, self.config.drive)
        self.toy = ToyController(self.robot, self.config.toy)
        self.stream = StreamServer(self.config.stream)

        self._latest_frame = None
        self._frame_lock = threading.Lock()
        self._running = False

    def run(self):
        self._running = True
        self.camera.start()
        self.toy.start()
        self.stream.start(self._get_latest_frame)

        self.log.info("pet monitor running")
        while self._running:
            frame = self.camera.read()
            if frame is None:
                time.sleep(0.01)
                continue

            detection = self.tracker.detect(frame)

            if self.avoider.obstacle_ahead():
                self.avoider.react()
            elif detection is not None:
                self.follower.follow(detection, frame.shape)
            else:
                self.follower.idle()

            annotated = self.tracker.annotate(frame, detection)
            with self._frame_lock:
                self._latest_frame = annotated

    def _get_latest_frame(self):
        with self._frame_lock:
            return self._latest_frame

    def shutdown(self):
        self._running = False
        self.stream.stop()
        self.toy.stop()
        self.camera.stop()
        self.robot.stop()
        self.log.info("pet monitor stopped")
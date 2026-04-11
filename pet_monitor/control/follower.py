import time

from ..config import DriveConfig
from ..hardware.robot import Robot
from ..vision.tracker import Detection


class Follower:
    """Translates pet detections into drive commands."""

    def __init__(self, robot: Robot, config: DriveConfig):
        self.robot = robot
        self.config = config
        self._last_seen = 0.0

    def follow(self, detection: Detection, frame_shape):
        h, w = frame_shape[:2]
        offset_px = detection.cx - (w // 2)
        offset_norm = offset_px / (w / 2)
        steering = max(
            -self.config.steering_limit,
            min(self.config.steering_limit, offset_norm * self.config.steering_limit * self.config.turn_gain * 2),
        )

        # Move slower when the pet is already large in the frame (close up).
        target_fraction = detection.area / float(w * h)
        speed = self.config.max_speed if target_fraction < 0.25 else 0

        self.robot.drive(speed, steering)
        self._last_seen = time.time()

    def idle(self):
        if time.time() - self._last_seen > self.config.lost_target_timeout:
            self.robot.drive(0, 0)
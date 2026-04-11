import time

from ..config import ObstacleConfig
from ..hardware.robot import Robot


class ObstacleAvoider:
    """Ultrasonic-driven obstacle avoidance.

    Policy:
        distance < stop_distance -> back up and turn
        distance < slow_distance -> caller should throttle speed (see follower)
    """

    def __init__(self, robot: Robot, config: ObstacleConfig):
        self.robot = robot
        self.config = config
        self._last_scan = 0.0
        self._last_distance = float("inf")

    def _scan(self) -> float:
        now = time.time()
        if now - self._last_scan >= self.config.scan_interval:
            self._last_distance = self.robot.read_ultrasonic_cm()
            self._last_scan = now
        return self._last_distance

    def obstacle_ahead(self) -> bool:
        return self._scan() < self.config.stop_distance_cm

    def react(self):
        self.robot.drive(-self.config.__dict__.get("reverse_speed", 25), 0)
        time.sleep(0.4)
        self.robot.drive(20, 25)
        time.sleep(0.5)
        self.robot.drive(0, 0)
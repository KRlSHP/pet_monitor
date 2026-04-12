"""Non-blocking ultrasonic + grayscale obstacle avoidance.

Uses a simple state machine so the main loop keeps running (streaming,
detection) while the robot is reversing/turning away from an obstacle.
"""

from __future__ import annotations

import enum
import time

from ..config import ObstacleConfig
from ..hardware.robot import Robot
from ..utils.logger import get_logger


class _State(enum.Enum):
    CLEAR = "clear"
    BACKUP = "backup"
    TURN = "turn"


class ObstacleAvoider:
    def __init__(self, robot: Robot, config: ObstacleConfig):
        self.robot = robot
        self.config = config
        self.log = get_logger("obstacle")

        self._state = _State.CLEAR
        self._state_entered = 0.0
        self._last_scan = 0.0
        self._last_distance = float("inf")
        self._turn_direction = 1  # +1 right, -1 left — alternates

    # ------------------------------------------------------------------
    # Public API — called every main-loop tick
    # ------------------------------------------------------------------

    def obstacle_ahead(self) -> bool:
        """True when the robot should NOT follow the target."""
        if self._state != _State.CLEAR:
            return True  # still in an avoidance maneuver
        return self._scan() < self.config.stop_distance_cm or self._cliff_detected()

    def react(self):
        """Drive the avoidance state machine forward one tick."""
        now = time.time()

        if self._state == _State.CLEAR:
            self._enter(now, _State.BACKUP)

        elif self._state == _State.BACKUP:
            self.robot.drive(-self.config.reverse_speed, 0)
            if now - self._state_entered >= self.config.reverse_duration:
                self._enter(now, _State.TURN)

        elif self._state == _State.TURN:
            steering = 25 * self._turn_direction
            self.robot.drive(self.config.turn_speed, steering)
            if now - self._state_entered >= self.config.turn_duration:
                self._turn_direction *= -1  # alternate next time
                self._enter(now, _State.CLEAR)
                self.robot.drive(0, 0)

    @property
    def state(self) -> str:
        return self._state.value

    @property
    def last_distance(self) -> float:
        return self._last_distance

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _enter(self, now: float, state: _State):
        self.log.debug(f"{self._state.value} → {state.value}")
        self._state = state
        self._state_entered = now

    def _scan(self) -> float:
        now = time.time()
        if now - self._last_scan >= self.config.scan_interval:
            self._last_distance = self.robot.read_ultrasonic_cm()
            self._last_scan = now
        return self._last_distance

    def _cliff_detected(self) -> bool:
        """Check if any grayscale sensor reads below the cliff threshold."""
        values = self.robot.read_grayscale()
        return any(v < self.config.cliff_threshold for v in values)

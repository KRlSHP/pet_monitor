"""Non-blocking ultrasonic + grayscale obstacle avoidance.

State machine:
    CLEAR → BACKUP → SCAN_L → SCAN_R → ARC → CLEAR

SCAN_L/SCAN_R briefly rotate the robot body left and right to sample the
ultrasonic at two angles. ARC then drives a curved path toward the clearer
side until the front is open or the timeout expires.
"""

from __future__ import annotations

import enum
import time

from ..config import ObstacleConfig
from ..hardware.robot import Robot
from ..utils.logger import get_logger

# Hard steer used during scan rotations and arc — kept as a local constant
# so ObstacleConfig stays decoupled from DriveConfig.
_ARC_STEER = 35


class _State(enum.Enum):
    CLEAR  = "clear"
    BACKUP = "backup"
    SCAN_L = "scan_l"
    SCAN_R = "scan_r"
    ARC    = "arc"


class ObstacleAvoider:
    def __init__(self, robot: Robot, config: ObstacleConfig):
        self.robot = robot
        self.config = config
        self.log = get_logger("obstacle")

        self._state = _State.CLEAR
        self._state_entered = 0.0
        self._last_scan = 0.0
        self._last_distance = float("inf")

        self._left_dist  = float("inf")
        self._right_dist = float("inf")
        self._arc_dir    = 1   # +1 arc right, -1 arc left — chosen after scan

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
                self._enter(now, _State.SCAN_L)

        elif self._state == _State.SCAN_L:
            self.robot.drive(self.config.scan_speed, -_ARC_STEER)
            if now - self._state_entered >= self.config.scan_duration:
                self._left_dist = self.robot.read_ultrasonic_cm()
                self.log.debug(f"scan left: {self._left_dist:.1f} cm")
                self._enter(now, _State.SCAN_R)

        elif self._state == _State.SCAN_R:
            # Drive twice as long to swing from the left-scan position back
            # through centre and out to the right
            self.robot.drive(self.config.scan_speed, _ARC_STEER)
            if now - self._state_entered >= self.config.scan_duration * 2:
                self._right_dist = self.robot.read_ultrasonic_cm()
                self.log.debug(f"scan right: {self._right_dist:.1f} cm")
                self._arc_dir = 1 if self._right_dist >= self._left_dist else -1
                self.log.info(
                    f"arc {'right' if self._arc_dir == 1 else 'left'} "
                    f"(L={self._left_dist:.0f} R={self._right_dist:.0f} cm)"
                )
                self._enter(now, _State.ARC)

        elif self._state == _State.ARC:
            dist = self._scan()
            # Obstacle reappeared mid-arc — restart from backup
            if dist < self.config.stop_distance_cm:
                self.robot.drive(0, 0)
                self._enter(now, _State.BACKUP)
                return
            self.robot.drive(self.config.turn_speed, _ARC_STEER * self._arc_dir)
            elapsed = now - self._state_entered
            if dist > self.config.slow_distance_cm or elapsed >= self.config.arc_timeout:
                self.robot.drive(0, 0)
                self._enter(now, _State.CLEAR)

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

"""Non-blocking ultrasonic + grayscale obstacle avoidance.

State machine:
    CLEAR → BACKUP → SCAN_L → SETTLE → SCAN_R → ARC → CLEAR

SCAN_L/SCAN_R briefly rotate the robot body left and right to sample the
ultrasonic at two angles. SETTLE stops motion and swings the steering
servo from full-left to full-right so SCAN_R doesn't waste its window
fighting servo slew. ARC then drives a curved path toward the clearer
side until the front is open or the timeout expires.
"""

from __future__ import annotations

import enum
import time

from ..config import ObstacleConfig
from ..hardware.robot import Robot
from ..utils.logger import get_logger

class _State(enum.Enum):
    CLEAR   = "clear"
    BACKUP  = "backup"
    SCAN_L  = "scan_l"
    SETTLE  = "settle"
    SCAN_R  = "scan_r"
    ARC     = "arc"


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
        self._armed      = True  # hysteresis gate: must clear rearm_distance before re-triggering
        self._arc_clear_count = 0  # consecutive clear samples during ARC

    # ------------------------------------------------------------------
    # Public API — called every main-loop tick
    # ------------------------------------------------------------------

    def obstacle_ahead(self) -> bool:
        """True when the robot should NOT follow the target."""
        if self._state != _State.CLEAR:
            return True  # still in an avoidance maneuver

        dist = self._scan()

        # Hysteresis: after a maneuver completes we wait until we see a reading
        # beyond rearm_distance_cm before allowing a new trigger. Prevents a
        # noisy sensor sitting right at stop_distance_cm from kicking off
        # back-to-back maneuvers.
        if not self._armed:
            if dist > self.config.rearm_distance_cm:
                self._armed = True
            else:
                return self._cliff_detected()

        return dist < self.config.stop_distance_cm or self._cliff_detected()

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
            self.robot.drive(self.config.scan_speed, -self.config.arc_steer)
            if now - self._state_entered >= self.config.scan_duration:
                self._left_dist = self.robot.read_ultrasonic_cm()
                self.log.debug(f"scan left: {self._left_dist:.1f} cm")
                self._enter(now, _State.SETTLE)

        elif self._state == _State.SETTLE:
            # Stop motion and pre-position the servo for the right swing so
            # SCAN_R's full window is spent actually turning right, not
            # waiting for the servo to slew across.
            self.robot.drive(0, self.config.arc_steer)
            if now - self._state_entered >= self.config.settle_duration:
                self._enter(now, _State.SCAN_R)

        elif self._state == _State.SCAN_R:
            # Drive twice as long to swing from the left-scan position back
            # through centre and out to the right
            self.robot.drive(self.config.scan_speed, self.config.arc_steer)
            if now - self._state_entered >= self.config.scan_duration * 2:
                self._right_dist = self.robot.read_ultrasonic_cm()
                self.log.debug(f"scan right: {self._right_dist:.1f} cm")
                self._arc_dir = 1 if self._right_dist >= self._left_dist else -1
                self.log.info(
                    f"arc {'right' if self._arc_dir == 1 else 'left'} "
                    f"(L={self._left_dist:.0f} R={self._right_dist:.0f} cm)"
                )
                self._arc_clear_count = 0
                self._enter(now, _State.ARC)

        elif self._state == _State.ARC:
            dist = self._scan()
            # Obstacle reappeared mid-arc — restart from backup
            if dist < self.config.stop_distance_cm:
                self.robot.drive(0, 0)
                self._arc_clear_count = 0
                self._enter(now, _State.BACKUP)
                return
            self.robot.drive(self.config.turn_speed, self.config.arc_steer * self._arc_dir)

            # Require N consecutive clear samples before exiting; a single
            # clear reading mid-arc can be a gap alongside the obstacle, not
            # an actual clearance.
            if dist > self.config.slow_distance_cm:
                self._arc_clear_count += 1
            else:
                self._arc_clear_count = 0

            elapsed = now - self._state_entered
            sustained_clear = self._arc_clear_count >= self.config.arc_clear_samples
            if sustained_clear or elapsed >= self.config.arc_timeout:
                self.robot.drive(0, 0)
                self._armed = False  # re-arm only after we see rearm_distance_cm
                self._arc_clear_count = 0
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
        elapsed = now - self._state_entered if self._state_entered else 0.0
        self.log.debug(f"{self._state.value} → {state.value} (spent {elapsed:.2f}s)")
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

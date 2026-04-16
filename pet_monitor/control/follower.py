"""Translates pet detections into drive + camera-pan commands.

Uses a PD controller on the horizontal pixel offset to smooth steering,
and a search behavior (slow camera pan) when the target is lost.
"""

from __future__ import annotations

import time

from ..config import DriveConfig
from ..hardware.robot import Robot
from ..vision.tracker import Detection
from ..utils.logger import get_logger


class Follower:
    def __init__(self, robot: Robot, config: DriveConfig):
        self.robot = robot
        self.config = config
        self.log = get_logger("follower")

        self._last_seen = 0.0
        self._prev_error = 0.0
        self._filt_error = 0.0
        self._current_speed = 0
        self._current_steering = 0.0
        self._centered = False
        self._search_angle = 0.0
        self._search_dir = 1
        self._state = "idle"  # idle | following | searching | surging
        self._pan_angle = 0.0
        self._tilt_angle = 0.0
        self._search_started = 0.0
        self._surge_started = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def follow(self, detection: Detection, frame_shape: tuple):
        """Steer toward the detected pet."""
        h, w = frame_shape[:2]

        # --- PD steering on horizontal offset ---
        raw_error = (detection.cx - w // 2) / (w / 2)  # normalised -1..+1

        # Deadband — ignore small noise around centre
        if abs(raw_error) < 0.05:
            raw_error = 0.0

        # Low-pass filter the error to suppress per-frame detection jitter
        self._filt_error = 0.6 * self._filt_error + 0.4 * raw_error
        error = self._filt_error

        derivative = error - self._prev_error
        self._prev_error = error

        kp = self.config.turn_gain
        kd = kp * 0.1  # reduced — derivative on noisy pixel error amplifies jitter
        steering_raw = (kp * error + kd * derivative) * self.config.steering_limit
        steering_target = max(-self.config.steering_limit,
                              min(self.config.steering_limit, steering_raw))

        # --- Speed based on target proximity ---
        target_fraction = detection.area / float(w * h)
        if target_fraction > 0.35:
            # Pet fills >35% of frame → too close, stop
            target_speed = 0
        elif target_fraction > 0.15:
            # Moderate distance → slow approach
            target_speed = self.config.min_speed
        else:
            target_speed = self.config.max_speed

        # Hysteresis on the centering gate — avoids flipping between drive/stop
        # when |error| hovers around the threshold.
        enter_thresh = self.config.center_threshold
        exit_thresh = self.config.center_threshold * 1.5
        if self._centered:
            if abs(error) > exit_thresh:
                self._centered = False
        else:
            if abs(error) < enter_thresh:
                self._centered = True

        # If the pan servo is saturated in the direction of the error, the
        # camera cannot aim further — let the robot body turn instead of
        # waiting forever for a centering that will never happen.
        pan_saturated = (
            abs(self._pan_angle) >= self.config.pan_limit - 1e-3
            and error * self._pan_angle > 0
        )

        if not self._centered and not pan_saturated:
            target_speed = 0
            steering_target = 0.0

        # Ramp speed and steering smoothly
        self._current_speed = self._ramp(self._current_speed, target_speed)
        self._current_steering = self._ramp_steering(self._current_steering, steering_target)

        self.robot.drive(self._current_speed, self._current_steering)
        self._last_seen = time.time()
        self._state = "following"
        self._search_started = 0.0  # reset so next search gets a fresh window

        # Pan to keep the detection centred — larger step when far off-centre
        # so the camera visibly chases the object before the robot drives
        error_y = (detection.cy - h // 2) / (h / 2)   # -1..+1, positive = down
        pan_step = 8.0 if abs(error) > self.config.center_threshold else 3.0
        tilt_step = 2.0  # PLACEHOLDER
        self._pan_angle = max(-self.config.pan_limit,
                              min(self.config.pan_limit,
                                  self._pan_angle + error * pan_step))
        #self._tilt_angle = max(-self.config.tilt_limit,
        #                       min(self.config.tilt_limit,
        #                           self._tilt_angle + error_y * tilt_step))
        self.robot.set_cam_pan(self._pan_angle)
        #self.robot.set_cam_tilt(self._tilt_angle)

        # Keep search angle in sync so resuming search starts from here
        self._search_angle = self._pan_angle

    def idle(self):
        """Called each tick when no detection is present."""
        now = time.time()
        elapsed = now - self._last_seen if self._last_seen else float("inf")

        if elapsed < self.config.lost_target_timeout:
            # Brief loss — coast to a stop, don't search yet
            self.robot.set_cam_tilt(0.0)
            self._current_speed = self._ramp(self._current_speed, 0)
            self.robot.drive(self._current_speed, 0)
            self._state = "idle"
            self._search_started = 0.0  # reset timer while target is still recent
            return

        # --- Surge: after search_surge_timeout seconds, drive straight for surge_duration ---
        if self._state == "surging":
            if now - self._surge_started >= self.config.surge_duration:
                # Surge complete — back to search with a fresh timer
                self._search_started = now
                self._search()
            else:
                self._current_speed = self._ramp(self._current_speed, self.config.search_speed)
                self.robot.drive(self._current_speed, 0)
            return

        # Start the search timer on the first tick of sustained loss
        if self._search_started == 0.0:
            self._search_started = now

        if now - self._search_started >= self.config.search_surge_timeout:
            self._state = "surging"
            self._surge_started = now
            self._current_speed = self._ramp(self._current_speed, self.config.search_speed)
            self.robot.drive(self._current_speed, 0)
            return

        # Sustained loss — camera-pan search with circular drive
        self._search()

    @property
    def state(self) -> str:
        return self._state

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _ramp(self, current: int, target: int) -> int:
        step = self.config.ramp_step
        if current < target:
            return min(current + step, target)
        elif current > target:
            return max(current - step, target)
        return current

    def _ramp_steering(self, current: float, target: float) -> float:
        # Max steering change per tick — keeps the servo from snapping on noise.
        step = max(2.0, self.config.steering_limit * 0.15)
        if current < target:
            return min(current + step, target)
        elif current > target:
            return max(current - step, target)
        return current

    def _search(self):
        """Pan the camera and drive in a circle to find the target."""
        self._state = "searching"
        pan_step = 2    # degrees per tick

        self._search_angle += pan_step * self._search_dir
        if self._search_angle >= self.config.pan_limit:
            self._search_angle = self.config.pan_limit
            self._search_dir = -1
        elif self._search_angle <= -self.config.pan_limit:
            self._search_angle = -self.config.pan_limit
            self._search_dir = 1

        self.robot.set_cam_pan(self._search_angle)
        self._pan_angle = self._search_angle  # stay in sync with physical camera

        # Drive in a circle while the camera pans independently
        self._current_speed = self._ramp(self._current_speed, self.config.search_speed)
        self.robot.drive(self._current_speed, self.config.steering_limit)

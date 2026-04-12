"""Thin wrapper over the SunFounder PiCar-X SDK.

Keeps control logic decoupled from vendor code so it can be tested with stubs.
"""

from __future__ import annotations

import time

from ..config import Config
from ..utils.logger import get_logger


class Robot:
    def __init__(self, config: Config):
        self.config = config
        self.log = get_logger("robot")
        self._px = None
        self._grayscale = None
        self._toy_servo = None
        self._connect()

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def _connect(self):
        try:
            from picarx import Picarx
            self._px = Picarx()
            self.log.info("picarx connected")
        except ImportError:
            self.log.warning("picarx SDK not available — running in stub mode")
            return

        try:
            from robot_hat import ADC
            self._grayscale = [ADC("A0"), ADC("A1"), ADC("A2")]
        except Exception as e:
            self.log.warning(f"grayscale sensors unavailable: {e}")

        try:
            from robot_hat import Servo
            ch = self.config.toy.servo_channel
            self._toy_servo = Servo(f"P{ch}")
            self.log.info(f"toy servo on channel P{ch}")
        except Exception as e:
            self.log.warning(f"toy servo unavailable: {e}")

    # ------------------------------------------------------------------
    # Drive
    # ------------------------------------------------------------------

    def drive(self, speed: int, steering: float):
        if self._px is None:
            return
        self._px.set_dir_servo_angle(steering)
        if speed >= 0:
            self._px.forward(speed)
        else:
            self._px.backward(abs(speed))

    def stop(self):
        if self._px is None:
            return
        self._px.forward(0)
        self._px.set_dir_servo_angle(0)

    # ------------------------------------------------------------------
    # Sensors
    # ------------------------------------------------------------------

    def read_ultrasonic_cm(self) -> float:
        if self._px is None:
            return float("inf")
        try:
            val = self._px.ultrasonic.read()
            return float(val) if val and val > 0 else float("inf")
        except Exception:
            return float("inf")

    def read_grayscale(self) -> list[int]:
        """Return [left, center, right] grayscale values (0-4095, low = dark/cliff)."""
        if self._grayscale is None:
            return [4095, 4095, 4095]
        try:
            return [ch.read() for ch in self._grayscale]
        except Exception:
            return [4095, 4095, 4095]

    # ------------------------------------------------------------------
    # Servos
    # ------------------------------------------------------------------

    def set_cam_tilt(self, angle: float):
        if self._px is None:
            return
        self._px.set_cam_tilt_angle(angle)

    def set_cam_pan(self, angle: float):
        if self._px is None:
            return
        self._px.set_cam_pan_angle(angle)

    def set_toy_servo(self, angle: float):
        if self._toy_servo is None:
            return
        self._toy_servo.angle(angle)


# ------------------------------------------------------------------
# Standalone CLI test
# ------------------------------------------------------------------

def _self_test():
    import argparse
    parser = argparse.ArgumentParser(description="PiCar-X hardware self-test")
    parser.parse_args()

    cfg = Config()
    bot = Robot(cfg)

    print("=== Motor test ===")
    bot.drive(30, 0)
    time.sleep(0.5)
    bot.drive(-30, 0)
    time.sleep(0.5)
    bot.stop()

    print("=== Steering sweep ===")
    for angle in [-30, 0, 30, 0]:
        bot.drive(0, angle)
        time.sleep(0.4)

    print("=== Camera servos ===")
    for a in [-30, 0, 30, 0]:
        bot.set_cam_pan(a)
        time.sleep(0.3)
    for a in [-20, 0, 20, 0]:
        bot.set_cam_tilt(a)
        time.sleep(0.3)

    print("=== Toy servo ===")
    for a in [-30, 0, 30, 0]:
        bot.set_toy_servo(a)
        time.sleep(0.3)

    print("=== Ultrasonic ===")
    for _ in range(5):
        print(f"  {bot.read_ultrasonic_cm():.1f} cm")
        time.sleep(0.3)

    print("=== Grayscale ===")
    for _ in range(5):
        print(f"  {bot.read_grayscale()}")
        time.sleep(0.3)

    bot.stop()
    print("self-test complete")


if __name__ == "__main__":
    _self_test()

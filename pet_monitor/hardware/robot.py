from ..config import Config
from ..utils.logger import get_logger


class Robot:
    """Thin wrapper over the SunFounder PiCar-X SDK.

    Keeps the rest of the codebase decoupled from the vendor library so the
    control logic can be unit-tested with a stub.
    """

    def __init__(self, config: Config):
        self.config = config
        self.log = get_logger("robot")
        self._px = None
        self._connect()

    def _connect(self):
        try:
            from picarx import Picarx
            self._px = Picarx()
        except ImportError:
            self.log.warning("picarx SDK not available; running in stub mode")

    def drive(self, speed: int, steering: float):
        if self._px is None:
            return
        self._px.set_dir_servo_angle(steering)
        if speed >= 0:
            self._px.forward(speed)
        else:
            self._px.backward(-speed)

    def stop(self):
        if self._px is None:
            return
        self._px.stop()
        self._px.set_dir_servo_angle(0)

    def read_ultrasonic_cm(self) -> float:
        if self._px is None:
            return float("inf")
        try:
            return float(self._px.ultrasonic.read())
        except Exception:
            return float("inf")

    def set_cam_tilt(self, angle: float):
        if self._px is None:
            return
        self._px.set_cam_tilt_angle(angle)

    def set_cam_pan(self, angle: float):
        if self._px is None:
            return
        self._px.set_cam_pan_angle(angle)

    def set_toy_servo(self, angle: float):
        # TODO: wire this to a free Robot HAT PWM channel for the toy servo.
        pass
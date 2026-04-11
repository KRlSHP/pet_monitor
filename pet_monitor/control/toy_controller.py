import math
import threading
import time

from ..config import ToyConfig
from ..hardware.robot import Robot


class ToyController:
    """Sweeps the toy servo in a sinusoid so the attached feather/laser moves."""

    def __init__(self, robot: Robot, config: ToyConfig):
        self.robot = robot
        self.config = config
        self._thread: threading.Thread | None = None
        self._running = False

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        start = time.time()
        amp = (self.config.sweep_max - self.config.sweep_min) / 2
        mid = (self.config.sweep_max + self.config.sweep_min) / 2
        while self._running:
            t = time.time() - start
            phase = (t / self.config.sweep_period) * 2 * math.pi
            angle = mid + amp * math.sin(phase)
            self.robot.set_toy_servo(angle)
            time.sleep(0.02)

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
"""Sweeps the toy servo to animate a feather/laser attachment.

The sweep uses a sine wave with random jitter for unpredictable motion.
Can be set to only activate when a pet is being tracked (saves battery).
"""

from __future__ import annotations

import math
import random
import threading
import time

from ..config import ToyConfig
from ..hardware.robot import Robot
from ..utils.logger import get_logger


class ToyController:
    def __init__(self, robot: Robot, config: ToyConfig):
        self.robot = robot
        self.config = config
        self.log = get_logger("toy")
        self._thread: threading.Thread | None = None
        self._running = False
        self._engaged = False
        self._lock = threading.Lock()

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.log.info("toy controller started")

    def set_engaged(self, engaged: bool):
        """Enable or disable toy motion (called from the main loop)."""
        with self._lock:
            self._engaged = engaged

    def _loop(self):
        start = time.time()
        amp = (self.config.sweep_max - self.config.sweep_min) / 2
        mid = (self.config.sweep_max + self.config.sweep_min) / 2

        while self._running:
            with self._lock:
                active = self._engaged or not self.config.only_when_tracking

            if not active:
                self.robot.set_toy_servo(mid)
                time.sleep(0.1)
                continue

            t = time.time() - start
            phase = (t / self.config.sweep_period) * 2 * math.pi
            jitter = random.uniform(
                -self.config.jitter_amplitude,
                self.config.jitter_amplitude,
            )
            angle = mid + amp * math.sin(phase) + jitter
            angle = max(self.config.sweep_min, min(self.config.sweep_max, angle))

            self.robot.set_toy_servo(angle)
            time.sleep(0.02)

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.log.info("toy controller stopped")

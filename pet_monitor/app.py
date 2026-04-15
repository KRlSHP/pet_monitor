"""Main orchestration loop: capture → detect → avoid/follow → stream."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from .config import Config
from .hardware.camera import Camera
from .hardware.robot import Robot
from .vision.tracker import Tracker
from .control.obstacle_avoidance import ObstacleAvoider
from .control.follower import Follower
from .control.toy_controller import ToyController
from .streaming.server import StreamServer
from .utils.logger import get_logger


class PetMonitor:
    def __init__(self, config: Config | None = None):
        self.config = config or Config.load()
        self.log = get_logger("pet_monitor")

        self.robot = Robot(self.config)
        self.camera = Camera(self.config.camera)
        self.tracker = Tracker(self.config.tracker)
        self.avoider = ObstacleAvoider(self.robot, self.config.obstacle)
        self.follower = Follower(self.robot, self.config.drive)
        self.toy = ToyController(self.robot, self.config.toy)
        self.stream = StreamServer(self.config.stream)

        self._latest_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self._running = False
        self._fps = 0.0
        self.current_detection = None  # read-only for addon threads; set each vision tick

    def run(self):
        self._running = True
        self.camera.start()
        self.toy.start()
        self.stream.start(self._get_latest_frame, self._get_status)

        self.log.info("pet monitor running — press Ctrl-C to stop")

        tick = 0
        fps_start = time.time()
        tick_interval = 1.0 / self.config.camera.fps

        while self._running:
            tick_start = time.time()
            try:
                frame = self.camera.read()
                if frame is None:
                    time.sleep(0.01)
                    continue

                # E-stop from web UI — keep streaming but don't drive
                if self.stream.is_estopped:
                    self.robot.stop()
                    self.toy.set_engaged(False)
                    annotated = self._draw_hud(frame, None)
                    with self._frame_lock:
                        self._latest_frame = annotated
                else:
                    detection = self.tracker.detect(frame)
                    self.current_detection = detection  # expose for addon threads

                    # Obstacle avoidance takes priority
                    if False and self.avoider.obstacle_ahead():  # TEMP: disabled
                        self.avoider.react()
                        self.toy.set_engaged(False)
                    elif detection is not None:
                        self.follower.follow(detection, frame.shape)
                        self.toy.set_engaged(True)
                    else:
                        self.follower.idle()
                        self.toy.set_engaged(False)

                    annotated = self.tracker.annotate(frame, detection)
                    annotated = self._draw_hud(annotated, detection)

                    with self._frame_lock:
                        self._latest_frame = annotated

                # FPS counter
                tick += 1
                if tick % 30 == 0:
                    now = time.time()
                    self._fps = 30 / (now - fps_start) if now > fps_start else 0
                    fps_start = now

            except Exception:
                self.log.exception("error in main loop — continuing")

            # Throttle to camera FPS — no point processing faster than capture
            elapsed = time.time() - tick_start
            sleep_time = tick_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _draw_hud(self, frame: np.ndarray, detection) -> np.ndarray:
        """Overlay runtime info on the streamed frame."""
        out = frame
        h, w = out.shape[:2]
        lines = [
            f"FPS: {self._fps:.1f}",
            f"Dist: {self.avoider.last_distance:.0f}cm",
            f"Obst: {self.avoider.state}",
            f"Follow: {self.follower.state}",
        ]
        if self.stream.is_estopped:
            lines.append("** E-STOP **")

        y = 20
        for line in lines:
            cv2.putText(out, line, (8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            y += 18

        return out

    def _get_latest_frame(self) -> np.ndarray | None:
        with self._frame_lock:
            return self._latest_frame

    def _get_status(self) -> dict:
        return {
            "fps": round(self._fps, 1),
            "obstacle_state": self.avoider.state,
            "follower_state": self.follower.state,
            "ultrasonic_cm": round(self.avoider.last_distance, 1),
        }

    def shutdown(self):
        self._running = False
        self.stream.stop()
        self.toy.stop()
        self.camera.stop()
        self.robot.stop()
        self.log.info("pet monitor stopped")


def main():
    """Entry point for `pet-monitor` console script."""
    monitor = PetMonitor()
    try:
        monitor.run()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.shutdown()

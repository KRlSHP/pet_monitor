"""Reactive audio thread — plays WAV clips in response to pet state changes.

State machine:
  ABSENT → PRESENT  : play excited.wav
  PRESENT → ABSENT  : play pet_name.wav  (after 2 s grace period)
  PRESENT ≥ N s     : play treat.wav     (once per appearance)
  ultrasonic < Xcm  : play excited.wav   (pet is very close, 3 s cooldown)
  every M minutes   : play toy_squeak.wav (attract attention)

Reads pet state from monitor.current_detection (set each vision tick by app.py).
Reads distance from monitor.robot.read_ultrasonic_cm().
Shares audio_lock with PetNarratorThread to avoid ALSA device conflicts.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from ..utils.logger import get_logger
from . import audio_lock

log = get_logger("reactive_audio")


class ReactiveAudioThread(threading.Thread):
    def __init__(self, monitor, config):
        """
        Parameters
        ----------
        monitor : PetMonitor
            Live PetMonitor instance — used to read current_detection and robot.
        config : LLMConfig
            Tunable parameters (pet_name, thresholds, sounds_dir, …).
        """
        super().__init__(daemon=True, name="ReactiveAudioThread")
        self._monitor = monitor
        self._cfg = config
        self._stop_event = threading.Event()
        self._music = None
        self._sounds = Path(config.sounds_dir)

        self._was_in_frame = False
        self._in_frame_since: float | None = None
        self._treat_played = False
        self._last_squeak = time.time()

        self._init_music()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _init_music(self):
        try:
            from robot_hat import Music
            self._music = Music()
            log.info("robot_hat.Music initialised")
        except Exception as e:
            log.warning(f"robot_hat.Music unavailable — audio disabled: {e}")

    def _play(self, filename: str):
        """Non-blocking WAV playback, guarded by the shared audio_lock."""
        if self._music is None:
            return
        path = self._sounds / filename
        if not path.exists():
            log.warning(f"sound file missing: {path}")
            return
        # Run in a short-lived thread so the main loop never blocks on audio_lock
        threading.Thread(
            target=self._play_locked,
            args=(str(path),),
            daemon=True,
        ).start()

    def _play_locked(self, path: str):
        with audio_lock:
            try:
                self._music.sound_play(path)
            except Exception as e:
                log.warning(f"sound_play error: {e}")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        log.info("reactive audio thread started")
        while not self._stop_event.is_set():
            detection = self._monitor.current_detection
            in_frame = detection is not None
            dist = self._monitor.robot.read_ultrasonic_cm()

            # --- frame enter / exit transitions ---
            if in_frame and not self._was_in_frame:
                log.debug("pet entered frame → excited")
                self._play("excited.wav")
                self._in_frame_since = time.time()
                self._treat_played = False

            elif not in_frame and self._was_in_frame:
                # Grace period: wait 2 s in case it's just a momentary dropout
                if self._stop_event.wait(2.0):
                    break
                if self._monitor.current_detection is None:
                    log.debug("pet left frame → pet_name")
                    self._play("pet_name.wav")
                    self._in_frame_since = None

            # --- proximity trigger ---
            if in_frame and dist < self._cfg.proximity_threshold_cm:
                log.debug(f"pet close ({dist:.0f} cm) → excited")
                self._play("excited.wav")
                # cooldown — don't flood; wait then re-check stop event
                if self._stop_event.wait(3.0):
                    break

            # --- sustained engagement reward ---
            if in_frame and self._in_frame_since and not self._treat_played:
                if time.time() - self._in_frame_since >= self._cfg.sustained_reward_s:
                    log.debug("pet sustained in frame → treat")
                    self._play("treat.wav")
                    self._treat_played = True

            # --- periodic squeak to attract attention ---
            if time.time() - self._last_squeak >= self._cfg.squeak_interval_s:
                log.debug("periodic squeak")
                self._play("toy_squeak.wav")
                self._last_squeak = time.time()

            self._was_in_frame = in_frame
            self._stop_event.wait(0.5)

        log.info("reactive audio thread stopped")

    def stop(self):
        self._stop_event.set()

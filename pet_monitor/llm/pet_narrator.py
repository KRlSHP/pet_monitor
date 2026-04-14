"""Pet narrator thread — periodically captures a frame, sends it to GPT-4o
Vision, and speaks the response aloud via TTS.

Only fires when monitor.current_detection is not None (pet is in frame).
Shares audio_lock with ReactiveAudioThread to prevent ALSA conflicts.

TTS priority: Piper (offline, neural) → robot_hat.TTS (espeak fallback) → print-only.
"""

from __future__ import annotations

import base64
import threading
import time

import cv2

from ..utils.logger import get_logger
from . import audio_lock

log = get_logger("pet_narrator")

NARRATOR_PROMPT = (
    "You are a witty, warm narrator for a pet owner watching their cat or dog "
    "from a small robot camera. In 1-2 short sentences, describe what the pet is "
    "doing right now. Be concise and funny — your text will be spoken aloud. "
    "Never say 'I see' or 'the image shows'. Narrate like a playful nature "
    "documentary host for a household pet."
)


def _get_alsa_device() -> str:
    """Read defaults.pcm.card from /etc/asound.conf, return plughw:<card>,0."""
    try:
        text = open("/etc/asound.conf").read()
        for line in text.splitlines():
            if "defaults.pcm.card" in line:
                card = line.split()[-1]
                return f"plughw:{card},0"
    except Exception:
        pass
    return "plughw:0,0"


def _build_tts(model: str):
    """Return (speak_fn, engine_name). Falls back through Piper → espeak → print."""
    # --- Piper (offline, neural, best quality) ---
    try:
        from picarx.tts import Piper
        tts = Piper()
        tts.set_model(model)
        log.info("TTS engine: Piper")
        return tts.say, "piper"
    except Exception as e:
        log.warning(f"Piper unavailable ({e}); trying robot_hat.TTS")

    # --- Direct espeak → aplay pipe (bypasses PipeWire/PulseAudio routing) ---
    try:
        import subprocess
        subprocess.run(["espeak", "--version"], capture_output=True, check=True)
        # Discover the default ALSA card from /etc/asound.conf if present,
        # otherwise fall back to plughw:0,0
        alsa_device = _get_alsa_device()
        log.info(f"TTS engine: espeak→aplay (device={alsa_device})")
        def _espeak(text: str):
            raw = subprocess.run(
                ["espeak", "-v", "en", "--stdout", text],
                capture_output=True,
            )
            subprocess.run(
                ["aplay", "-D", alsa_device],
                input=raw.stdout,
                capture_output=True,
            )
        return _espeak, "espeak"
    except Exception as e:
        log.warning(f"espeak unavailable ({e}); TTS disabled (print-only)")

    return lambda text: log.info(f"[NARRATOR] {text}"), "print"


class PetNarratorThread(threading.Thread):
    def __init__(self, monitor, config, api_key: str):
        """
        Parameters
        ----------
        monitor : PetMonitor
            Live instance — used to read current_detection and camera frames.
        config : LLMConfig
            Tunable parameters (pet_name, narrator_interval, tts_model, …).
        api_key : str
            OpenAI API key (caller resolves env var priority).
        """
        super().__init__(daemon=True, name="PetNarratorThread")
        self._monitor = monitor
        self._cfg = config
        self._api_key = api_key
        self._stop_event = threading.Event()

        self._speak, self._tts_engine = _build_tts(config.tts_model)
        self._client = None
        self._init_client()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _init_client(self):
        if not self._api_key:
            log.warning("no OpenAI API key — narrator will print narration only")
            return
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=self._api_key)
            log.info("OpenAI client initialised")
        except Exception as e:
            log.warning(f"OpenAI SDK unavailable: {e}")

    # ------------------------------------------------------------------
    # Frame capture
    # ------------------------------------------------------------------

    def _capture_frame_b64(self) -> str | None:
        """Read the latest camera frame and return a base64-encoded JPEG string."""
        frame = self._monitor.camera.read()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    # ------------------------------------------------------------------
    # LLM call
    # ------------------------------------------------------------------

    def _get_narration(self, b64_image: str) -> str | None:
        if self._client is None:
            return None
        try:
            response = self._client.chat.completions.create(
                model="gpt-4o",
                max_tokens=80,
                messages=[
                    {"role": "system", "content": NARRATOR_PROMPT},
                    {"role": "user", "content": [
                        {
                            "type": "text",
                            "text": f"What is {self._cfg.pet_name} doing?",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64_image}",
                                "detail": "low",  # cheaper + faster; sufficient here
                            },
                        },
                    ]},
                ],
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            log.warning(f"OpenAI call failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        log.info(f"narrator thread started (interval={self._cfg.narrator_interval}s, tts={self._tts_engine})")
        # Brief warm-up — let camera exposure settle and TTS initialise
        self._stop_event.wait(5.0)

        while not self._stop_event.is_set():
            if self._monitor.current_detection is not None:
                # Small delay after detection to let motion settle (avoids blurry frames)
                self._stop_event.wait(2.0)
                if self._stop_event.is_set():
                    break

                b64 = self._capture_frame_b64()
                if b64:
                    narration = self._get_narration(b64)
                    if narration:
                        log.info(f"[NARRATOR] {narration}")
                        with audio_lock:
                            self._speak(narration)

            # Wait for the next narration interval (interruptible)
            self._stop_event.wait(self._cfg.narrator_interval)

        log.info("narrator thread stopped")

    def stop(self):
        self._stop_event.set()

"""Pet narrator thread — periodically captures a frame, sends it to a vision
LLM, and speaks the response aloud via TTS.

Backends (set via config.llm.narrator_backend):
  "gemini"  — Google Gemini 1.5 Flash (free tier: 15 req/min, 1500/day)
  "openai"  — GPT-4o Vision (~$0.001 per call)

Only fires when monitor.current_detection is not None (pet is in frame).
Shares audio_lock with ReactiveAudioThread to prevent ALSA conflicts.

TTS priority: Piper (offline, neural) → espeak→aplay pipe → print-only.
"""

from __future__ import annotations

import base64
import threading
import time

import cv2

from ..utils.logger import get_logger

log = get_logger("pet_narrator")

NARRATOR_PROMPT = (
    "You are a witty, warm narrator for a pet owner watching their cat or dog "
    "from a small robot camera. In 1-2 short sentences, describe what the pet is "
    "doing right now. Be concise and funny — your text will be spoken aloud. "
    "Never say 'I see' or 'the image shows'. Narrate like a playful nature "
    "documentary host for a household pet."
)


# ------------------------------------------------------------------
# TTS helpers
# ------------------------------------------------------------------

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
        log.warning(f"Piper unavailable ({e}); trying espeak")

    # --- Direct espeak → aplay pipe (bypasses PipeWire/PulseAudio routing) ---
    try:
        import subprocess
        subprocess.run(["espeak", "--version"], capture_output=True, check=True)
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


# ------------------------------------------------------------------
# Narrator thread
# ------------------------------------------------------------------

class PetNarratorThread(threading.Thread):
    def __init__(self, monitor, config, api_key: str = "", gemini_api_key: str = "",
                 on_narration=None):
        """
        Parameters
        ----------
        monitor : PetMonitor
            Live instance — used to read current_detection and camera frames.
        config : LLMConfig
            Tunable parameters (pet_name, narrator_interval, narrator_backend, …).
        api_key : str
            OpenAI API key (used when narrator_backend="openai").
        gemini_api_key : str
            Google Gemini API key (used when narrator_backend="gemini").
        on_narration : callable(str) | None
            Optional callback invoked with the narration text after each
            successful LLM call (e.g. to push text to the web UI).
        """
        super().__init__(daemon=True, name="PetNarratorThread")
        self._monitor = monitor
        self._cfg = config
        self._stop_event = threading.Event()
        self._on_narration = on_narration

        self._speak, self._tts_engine = _build_tts(config.tts_model)

        self._backend = config.narrator_backend
        self._openai_client = None
        self._gemini_model = None

        if self._backend == "gemini":
            self._init_gemini(gemini_api_key)
        else:
            self._init_openai(api_key)

    # ------------------------------------------------------------------
    # Client initialisation
    # ------------------------------------------------------------------

    def _init_gemini(self, key: str):
        if not key:
            log.warning("no Gemini API key — narrator will print only")
            return
        try:
            import google.generativeai as genai
            genai.configure(api_key=key)
            self._gemini_model = genai.GenerativeModel("gemini-2.5-flash")
            log.info("Gemini 1.5 Flash client initialised")
        except Exception as e:
            log.warning(f"google-generativeai unavailable: {e}")

    def _init_openai(self, key: str):
        if not key:
            log.warning("no OpenAI API key — narrator will print only")
            return
        try:
            from openai import OpenAI
            self._openai_client = OpenAI(api_key=key)
            log.info("OpenAI client initialised")
        except Exception as e:
            log.warning(f"OpenAI SDK unavailable: {e}")

    # ------------------------------------------------------------------
    # Frame capture
    # ------------------------------------------------------------------

    def _capture_frame(self):
        """Return (numpy frame, base64 JPEG string) or (None, None)."""
        frame = self._monitor.camera.read()
        if frame is None:
            return None, None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            return None, None
        return frame, base64.b64encode(buf.tobytes()).decode("utf-8")

    # ------------------------------------------------------------------
    # LLM calls
    # ------------------------------------------------------------------

    def _narrate_gemini(self, frame) -> str | None:
        if self._gemini_model is None:
            return None
        try:
            import PIL.Image
            import numpy as np
            pil_image = PIL.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            prompt = f"{NARRATOR_PROMPT}\n\nWhat is {self._cfg.pet_name} doing?"
            response = self._gemini_model.generate_content([prompt, pil_image])
            return response.text.strip()
        except Exception as e:
            log.warning(f"Gemini call failed: {e}")
            return None

    def _narrate_openai(self, b64_image: str) -> str | None:
        if self._openai_client is None:
            return None
        try:
            response = self._openai_client.chat.completions.create(
                model="gpt-4o",
                max_tokens=80,
                messages=[
                    {"role": "system", "content": NARRATOR_PROMPT},
                    {"role": "user", "content": [
                        {"type": "text", "text": f"What is {self._cfg.pet_name} doing?"},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_image}",
                            "detail": "low",
                        }},
                    ]},
                ],
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            log.warning(f"OpenAI call failed: {e}")
            return None

    def _get_narration(self, frame, b64_image: str) -> str | None:
        if self._backend == "gemini":
            return self._narrate_gemini(frame)
        return self._narrate_openai(b64_image)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        log.info(
            f"narrator thread started "
            f"(backend={self._backend}, interval={self._cfg.narrator_interval}s, tts={self._tts_engine})"
        )
        # Brief warm-up — let camera exposure settle and TTS initialise
        self._stop_event.wait(5.0)

        while not self._stop_event.is_set():
            if self._monitor.current_detection is not None:
                # Small delay to let motion settle (avoids blurry frames)
                self._stop_event.wait(2.0)
                if self._stop_event.is_set():
                    break

                frame, b64 = self._capture_frame()
                if frame is not None:
                    narration = self._get_narration(frame, b64)
                    if narration:
                        log.info(f"[NARRATOR] {narration}")
                        if self._on_narration:
                            self._on_narration(narration)
                        # Piper uses its own audio pipeline; espeak→aplay is a
                        # subprocess — neither conflicts with robot_hat.Music at
                        # the ALSA level, so no lock needed here.
                        self._speak(narration)

            # Wait for the next narration interval (interruptible)
            self._stop_event.wait(self._cfg.narrator_interval)

        log.info("narrator thread stopped")

    def stop(self):
        self._stop_event.set()

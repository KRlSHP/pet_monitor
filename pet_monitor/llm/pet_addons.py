"""Single entry point for the LLM + audio addon features.

Usage in main.py (after PetMonitor is constructed, before monitor.run()):

    from pet_monitor.llm.pet_addons import start_pet_addons, stop_pet_addons

    audio_t, narrator_t = start_pet_addons(monitor, api_key=api_key)
    try:
        monitor.run()           # blocks until Ctrl-C
    finally:
        stop_pet_addons(audio_t, narrator_t)
        monitor.shutdown()
"""

from __future__ import annotations

import os

from .reactive_audio import ReactiveAudioThread
from .pet_narrator import PetNarratorThread
from ..utils.logger import get_logger

log = get_logger("pet_addons")


def start_pet_addons(
    monitor,
    api_key: str = "",
    stream_server=None,
) -> tuple[ReactiveAudioThread, PetNarratorThread]:
    """Start both addon threads and return them for later cleanup.

    Parameters
    ----------
    monitor : PetMonitor
        The running PetMonitor instance (must be fully constructed).
    api_key : str
        OpenAI API key. If empty, falls back to the OPENAI_API_KEY env var,
        then to monitor.config.llm.openai_api_key. Narrator still runs but
        will only print narration (no GPT call) if no key is found.
    stream_server : StreamServer | None
        If provided, narrator text is pushed to the web UI via
        stream_server.push_narration(text).
    """
    cfg = monitor.config.llm

    # Resolve API keys: argument > env var > secret.py > config file
    secret_openai = ""
    secret_gemini = ""
    try:
        import secret
        secret_openai = getattr(secret, "OPENAI_API_KEY", "")
        secret_gemini = getattr(secret, "GEMINI_API_KEY", "")
    except ImportError:
        pass

    resolved_openai = (
        api_key
        or os.environ.get("OPENAI_API_KEY", "")
        or secret_openai
        or cfg.openai_api_key
    )
    resolved_gemini = (
        os.environ.get("GEMINI_API_KEY", "")
        or secret_gemini
        or cfg.gemini_api_key
    )

    on_narration = stream_server.push_narration if stream_server else None

    audio = ReactiveAudioThread(monitor=monitor, config=cfg)
    narrator = PetNarratorThread(
        monitor=monitor,
        config=cfg,
        api_key=resolved_openai,
        gemini_api_key=resolved_gemini,
        on_narration=on_narration,
    )

    audio.start()
    narrator.start()

    log.info(
        f"pet addons started — pet='{cfg.pet_name}', "
        f"narrator_interval={cfg.narrator_interval}s, "
        f"sounds_dir='{cfg.sounds_dir}'"
    )
    return audio, narrator


def stop_pet_addons(
    audio_thread: ReactiveAudioThread,
    narrator_thread: PetNarratorThread,
    timeout: float = 3.0,
) -> None:
    """Signal both threads to stop and wait for them to exit."""
    audio_thread.stop()
    narrator_thread.stop()
    audio_thread.join(timeout=timeout)
    narrator_thread.join(timeout=timeout)
    log.info("pet addons stopped")

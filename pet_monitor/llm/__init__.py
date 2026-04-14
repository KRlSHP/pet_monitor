"""LLM + audio addon package for pet_monitor.

Exposes a single threading.Lock shared between ReactiveAudioThread and
PetNarratorThread so they never fight over the ALSA audio device simultaneously.
"""

import threading

# Both reactive_audio and pet_narrator import this lock.
# robot_hat.Music (ALSA playback) and Piper/espeak TTS both write to the
# same audio device — concurrent writes produce garbled output.
audio_lock = threading.Lock()

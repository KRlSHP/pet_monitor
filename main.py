#!/usr/bin/env python3
"""Pet Monitor entry point.

Run directly:       python main.py
Or after install:   pet-monitor
"""

import os

from pet_monitor.app import PetMonitor
from pet_monitor.llm.pet_addons import start_pet_addons, stop_pet_addons


def main():
    monitor = PetMonitor()

    # Resolve OpenAI key: env var takes priority, then config.json "llm.openai_api_key"
    api_key = os.environ.get("OPENAI_API_KEY", "")

    audio_t, narrator_t = start_pet_addons(monitor, api_key=api_key,
                                            stream_server=monitor.stream)
    try:
        monitor.run()
    except KeyboardInterrupt:
        pass
    finally:
        stop_pet_addons(audio_t, narrator_t)
        monitor.shutdown()


if __name__ == "__main__":
    main()

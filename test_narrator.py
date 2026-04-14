import os, time
from pet_monitor.app import PetMonitor
from pet_monitor.llm.pet_narrator import PetNarratorThread

monitor = PetMonitor()
monitor.camera.start()
time.sleep(2)  # let exposure settle

# Fake a detection so the narrator thinks pet is in frame
from pet_monitor.vision.tracker import Detection
monitor.current_detection = Detection(x=100, y=100, w=200, h=200)

narrator = PetNarratorThread(
    monitor=monitor,
    config=monitor.config.llm,
    api_key=os.environ.get("OPENAI_API_KEY", ""),
)
narrator.start()

# Let it run one narration cycle (5s warmup + 2s settle + API call)
time.sleep(15)
narrator.stop()
monitor.camera.stop()

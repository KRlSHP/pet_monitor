# PiCar-X Pet Entertainer Add-on: Narrator + Reactive Sounds
### Feature Contribution Plan for Friend's Pet Entertainer Project

---

## 0. Existing Modules Audit (DO NOT Rebuild These)

Before writing a single line of code, understand what is **already available** from the installed stack: `robot-hat`, `vilib`, and `picarx`.

### `vilib` — Vision Library (already running in friend's tracker)
| What it does | How to use |
|---|---|
| Start camera + web stream | `Vilib.camera_start(vflip=False, hflip=False)` |
| Web stream URL | `http://<pi-ip>:9000/mjpg` (Flask, auto-started) |
| Take a snapshot to disk | `Vilib.take_photo(name, path)` → saves to `~/Pictures/` |
| Color detection (pet collar!) | `Vilib.color_detect("red")` → results in `Vilib.detect_obj_parameter['color_x/y/w/h/n']` |
| Face detection | `Vilib.face_detect_switch(True)` → results in `Vilib.detect_obj_parameter['human_x/y/w/h/n']` |
| Object detection (90 COCO classes, includes "cat" & "dog") | Via SunFounder Controller app widget P |

> ⚠️ **Key insight:** `vilib` already runs a background thread updating `detect_obj_parameter`. The friend's tracking code is already reading `color_x/y` or similar. **Your narrator/sound code hooks into the same shared dict — no new camera code needed.**

### `picarx.tts` — Text-to-Speech (built into picarx v2.1+)
```python
from picarx.tts import Piper          # Offline, neural, good quality
from picarx.tts import Espeak         # Offline, robotic, instant
from picarx.tts import Pico2Wave      # Offline, decent quality
from picarx.tts import OpenAI_TTS    # Online, natural voices (costs API credits)
```
- All share the same interface: `tts.say("some text")`
- **Recommended for this project:** `Piper` (offline = no latency/cost, good enough voice)
- `tts.say()` is **blocking** — use threading (see below)

### `robot_hat` — Legacy TTS + Music/Sound Effects
```python
from robot_hat import TTS, Music
tts = TTS()
tts.lang("en-US")
tts.say("Hello")                           # espeak-based
music = Music()
music.sound_play("sounds/meow.wav")        # play WAV file
music.sound_play_threading("sounds/...")   # non-blocking
```
> `robot_hat.Music.sound_play_threading()` is the **correct way to play short sound clips non-blocking**. Use this for reactive sounds (Feature #2).

### `picarx.llm` — LLM Integration (built into picarx v2.1+)
```python
from picarx.llm import OpenAI          # GPT-4o, GPT-4.1 etc.
from picarx.llm import Ollama          # Local LLM (needs separate Ollama install)
from picarx.llm import LLM            # Generic OpenAI-compatible base_url

llm = OpenAI(api_key=KEY, model="gpt-4o")
response = llm.prompt("Describe this", stream=False)  # returns string
```
- For **vision**: capture frame with `Picamera2` → encode to base64 → send to `gpt-4o` via standard OpenAI messages API (the `picarx.llm.OpenAI` wrapper may not support vision natively; use `openai` SDK directly for image input — see Phase 2 implementation note)

### `picamera2` — Direct Camera Frame Capture
```python
from picamera2 import Picamera2
cam = Picamera2()
cam.start()
cam.capture_file("/tmp/frame.jpg")   # snapshot to disk
```
> Used alongside vilib (vilib calls picamera2 internally). For LLM vision calls, capture a frame to `/tmp/` then encode to base64. **Do not init a second Picamera2 instance if vilib already started the camera** — use `Vilib.take_photo()` instead, or coordinate with friend's code.

---

## 1. Project Overview

**Goal:** Add two non-invasive features on top of the existing pet tracking robot:

| Feature | What it does |
|---|---|
| **#1 — Pet Narrator** | Every N seconds, capture a camera frame → send to GPT-4o Vision → speak a short funny/descriptive comment via TTS speaker |
| **#2 — Reactive Sounds** | When the pet is detected close (ultrasonic < threshold) or enters/exits frame, play a contextual sound clip (name call, treat sound, excited chirp) |

Both features run as **background threads** and attach to the friend's existing tracking loop via shared state — they do not modify the tracking logic.

---

## 2. Architecture

```
Friend's Existing Code (tracking loop)
│
├── Vilib (camera + color/object detect) ──► detect_obj_parameter dict (shared)
├── Picarx (motor + servo control)
└── [YOUR ADDITIONS — two new threads]
     │
     ├── Thread A: NarratorThread
     │    ├── reads: detect_obj_parameter (is pet in frame?)
     │    ├── every 30s: Vilib.take_photo() → base64 → OpenAI GPT-4o vision
     │    └── output: picarx.tts.Piper.say(llm_response)
     │
     └── Thread B: ReactiveAudioThread
          ├── reads: detect_obj_parameter['color_n'] or Picarx.ultrasonic
          └── output: robot_hat.Music.sound_play_threading(clip)
```

**Integration point:** The friend's tracking code should expose a simple shared `state` dict, e.g.:
```python
# In friend's main file
from multiprocessing import Manager
shared = Manager().dict()
shared['pet_in_frame'] = False
shared['pet_x'] = 0
shared['pet_y'] = 0
# Pass `shared` to your threads
```

---

## 3. Phase 1 — Reactive Audio (Feature #2)

**Complexity:** Low. No LLM, no network, instant results.

### 3.1 Sound Assets

Create a `sounds/` folder in the project directory with short `.wav` clips:

| Filename | When to play |
|---|---|
| `pet_name.wav` | Pet leaves frame (call it back) |
| `excited.wav` | Pet enters frame / approaches close |
| `treat.wav` | Pet stays in frame > 10 seconds (reward reinforcement) |
| `toy_squeak.wav` | Random every N minutes while tracking (keep engagement) |

> **Tip:** Generate these with `tts.say()` itself during setup, or use free `.wav` files. The `robot_hat.Music` class plays any `.wav` file.

### 3.2 Trigger Logic

```
pet_in_frame state machine:
  ABSENT → PRESENT:   play excited.wav
  PRESENT → ABSENT:   play pet_name.wav (after 2s grace period)
  PRESENT for 10s:    play treat.wav (once per session, cooldown)
  Ultrasonic < 25cm:  play excited.wav (pet is very close)
  Every 3min:         play toy_squeak.wav
```

### 3.3 Implementation File: `reactive_audio.py`

```python
import threading
import time
from robot_hat import Music
from picarx import Picarx

class ReactiveAudioThread(threading.Thread):
    def __init__(self, px: Picarx, detect_params, pet_name="Buddy"):
        super().__init__(daemon=True)
        self.px = px
        self.params = detect_params  # Vilib.detect_obj_parameter
        self.music = Music()
        self.pet_name = pet_name
        self.was_in_frame = False
        self.in_frame_since = None
        self.treat_played = False
        self.last_squeak = time.time()
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            pet_count = self.params.get('color_n', 0)  # or 'human_n' if face detect
            in_frame = pet_count > 0
            dist = self.px.ultrasonic.read()

            # State transitions
            if in_frame and not self.was_in_frame:
                self.music.sound_play_threading('sounds/excited.wav')
                self.in_frame_since = time.time()
                self.treat_played = False

            elif not in_frame and self.was_in_frame:
                time.sleep(2)  # grace period
                if self.params.get('color_n', 0) == 0:
                    self.music.sound_play_threading(f'sounds/pet_name.wav')

            # Proximity trigger
            if in_frame and dist is not None and dist < 25:
                self.music.sound_play_threading('sounds/excited.wav')
                time.sleep(3)  # cooldown

            # Sustained engagement reward
            if in_frame and self.in_frame_since:
                if time.time() - self.in_frame_since > 10 and not self.treat_played:
                    self.music.sound_play_threading('sounds/treat.wav')
                    self.treat_played = True

            # Periodic squeak to attract attention
            if time.time() - self.last_squeak > 180:
                self.music.sound_play_threading('sounds/toy_squeak.wav')
                self.last_squeak = time.time()

            self.was_in_frame = in_frame
            time.sleep(0.5)

    def stop(self):
        self._stop_event.set()
```

### 3.4 How to Hook Into Friend's Code

```python
# At the bottom of friend's main.py, after Vilib.camera_start():
from reactive_audio import ReactiveAudioThread

audio_thread = ReactiveAudioThread(
    px=px,
    detect_params=Vilib.detect_obj_parameter,
    pet_name="Whiskers"
)
audio_thread.start()
# ... rest of tracking loop runs normally
```

---

## 4. Phase 2 — Pet Narrator (Feature #1)

**Complexity:** Medium. Requires OpenAI API key and network on the Pi.

### 4.1 Narrator Concept

- Every **30 seconds** (configurable), if the pet is in frame:
  - Capture a frame with `Vilib.take_photo()` → save to `/tmp/narrator_frame.jpg`
  - Read the file → encode as base64
  - Send to **GPT-4o** with a custom system prompt tuned for pet humor
  - Speak the response with `Piper` TTS (offline, no extra cost)
- If pet is **not in frame**, skip (no wasted API calls)

### 4.2 System Prompt Design

```
You are a witty, warm narrator for a pet owner watching their cat/dog 
from a robot camera. In 1-2 short sentences, describe what the pet is 
doing right now in a funny or affectionate tone. Be concise — your text 
will be spoken aloud. Never say "I see" or "the image shows". 
Just narrate naturally as if you're a nature documentary host, but for 
a household pet. Examples:
- "Whiskers has entered the arena and is choosing to ignore the robot entirely."
- "A classic pre-zoomies stretching ritual is now underway."
```

### 4.3 Implementation File: `pet_narrator.py`

```python
import threading
import time
import base64
from openai import OpenAI as OpenAIClient
from vilib import Vilib
from picarx.tts import Piper

NARRATOR_PROMPT = """You are a witty, warm narrator for a pet owner watching 
their cat/dog from a robot camera. In 1-2 short sentences, describe what the 
pet is doing right now. Be concise and funny — your text will be spoken aloud. 
Never say 'I see' or 'the image shows'. Narrate like a playful nature documentary 
host for a household pet."""

class PetNarratorThread(threading.Thread):
    def __init__(self, detect_params, api_key: str, 
                 interval: int = 30, pet_name: str = "the pet"):
        super().__init__(daemon=True)
        self.params = detect_params
        self.client = OpenAIClient(api_key=api_key)
        self.tts = Piper()
        self.tts.set_model("en_US-amy-low")  # Change voice model as desired
        self.interval = interval
        self.pet_name = pet_name
        self._stop_event = threading.Event()
        self._tts_lock = threading.Lock()  # Prevent overlapping speech

    def _capture_frame(self) -> str | None:
        """Save a frame and return base64-encoded JPEG string."""
        import os
        path = "/tmp/"
        name = "narrator_frame"
        Vilib.take_photo(name, path)
        filepath = f"{path}{name}.jpg"
        if not os.path.exists(filepath):
            return None
        with open(filepath, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _get_narration(self, b64_image: str) -> str:
        """Send frame to GPT-4o Vision and return narration text."""
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                max_tokens=80,  # Keep it short for TTS
                messages=[
                    {"role": "system", "content": NARRATOR_PROMPT},
                    {"role": "user", "content": [
                        {"type": "text", "text": f"What is {self.pet_name} doing?"},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_image}",
                            "detail": "low"  # 'low' = cheaper + faster, sufficient here
                        }}
                    ]}
                ]
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"[Narrator] LLM error: {e}")
            return None

    def run(self):
        # Warm up TTS on first run
        time.sleep(5)
        while not self._stop_event.is_set():
            pet_in_frame = self.params.get('color_n', 0) > 0  # adjust key as needed

            if pet_in_frame:
                b64 = self._capture_frame()
                if b64:
                    narration = self._get_narration(b64)
                    if narration:
                        print(f"[Narrator] {narration}")
                        with self._tts_lock:
                            self.tts.say(narration)

            # Wait for next interval (interruptible)
            self._stop_event.wait(timeout=self.interval)

    def stop(self):
        self._stop_event.set()
```

### 4.4 How to Hook Into Friend's Code

```python
# In friend's main.py
from pet_narrator import PetNarratorThread
import os

narrator_thread = PetNarratorThread(
    detect_params=Vilib.detect_obj_parameter,
    api_key=os.environ.get("OPENAI_API_KEY"),  # set in environment or secret.py
    interval=30,           # narrate every 30s
    pet_name="Whiskers"    # personalize
)
narrator_thread.start()
```

> **API Key tip:** Store in `~/picar-x/secret.py` (consistent with SunFounder's own examples):
> ```python
> OPENAI_API_KEY = "sk-..."
> ```

---

## 5. Shared Integration File: `pet_addons.py`

A single clean entry point your friend can import:

```python
# pet_addons.py — drop this into friend's project folder

from reactive_audio import ReactiveAudioThread
from pet_narrator import PetNarratorThread
from vilib import Vilib
import os

def start_pet_addons(px, pet_name="Buddy", narrator_interval=30):
    """
    Call this AFTER Vilib.camera_start() in the main script.
    Returns (audio_thread, narrator_thread) for cleanup if needed.
    """
    audio = ReactiveAudioThread(
        px=px,
        detect_params=Vilib.detect_obj_parameter,
        pet_name=pet_name
    )

    narrator = PetNarratorThread(
        detect_params=Vilib.detect_obj_parameter,
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        interval=narrator_interval,
        pet_name=pet_name
    )

    audio.start()
    narrator.start()
    print(f"[Pet Addons] Reactive audio + narrator started for '{pet_name}'")
    return audio, narrator

def stop_pet_addons(audio_thread, narrator_thread):
    audio_thread.stop()
    narrator_thread.stop()
    audio_thread.join(timeout=3)
    narrator_thread.join(timeout=3)
```

**Friend's final integration (3 lines added to their code):**
```python
from pet_addons import start_pet_addons, stop_pet_addons

# After Vilib.camera_start():
audio_t, narrator_t = start_pet_addons(px, pet_name="Whiskers", narrator_interval=30)

# In finally/cleanup block:
stop_pet_addons(audio_t, narrator_t)
```

---

## 6. Implementation Order & Milestones

| Step | Task | Est. Time | Notes |
|---|---|---|---|
| **M1** | Audit friend's tracking code, identify which `detect_obj_parameter` key they use (`color_n` vs `human_n`) | 30 min | Critical — wrong key = nothing triggers |
| **M2** | Implement + test `ReactiveAudioThread` with dummy WAV files | 1–2 hrs | Phase 1, no API key needed |
| **M3** | Record/generate sound clips for `sounds/` folder | 1 hr | Use `tts.say()` + `arecord` to generate files |
| **M4** | Test Phase 1 with actual pet (or simulate with hand in frame) | 1 hr | Tune thresholds + cooldowns |
| **M5** | Set up OpenAI API key, test `_capture_frame()` + `_get_narration()` independently | 1 hr | Test vision call before threading |
| **M6** | Implement + test `PetNarratorThread`, tune prompt | 2 hrs | Adjust `interval`, `max_tokens` |
| **M7** | Integrate via `pet_addons.py`, end-to-end test with friend's code | 1 hr | Full integration |
| **M8** | (Optional) Add `detect_key` config param to support both color and face tracking modes | 30 min | Makes it flexible |

---

## 7. Known Pitfalls & Solutions

| Pitfall | Solution |
|---|---|
| `tts.say()` blocks the thread while speaking | Already handled — Narrator runs in its own thread; use `_tts_lock` to prevent overlap |
| `Picamera2` can't be opened twice | Use `Vilib.take_photo()` instead of creating a new `Picamera2` instance; vilib owns the camera |
| Narrator fires when pet just entered frame (blurry/transition frame) | Add a `time.sleep(2)` after detecting pet_in_frame before capturing |
| TTS + audio play at the same time = garbled output | `robot_hat.Music` uses ALSA; `Piper` TTS also uses ALSA — they share the audio device. Use a global `audio_lock = threading.Lock()` shared between both threads |
| `detect_obj_parameter` key name mismatch | Print `Vilib.detect_obj_parameter` at runtime to confirm exact keys friend's tracking mode uses |
| GPT-4o vision calls can take 2–5s on slow network | Already handled — narrator runs async; pet tracker is unaffected |
| OpenAI costs | `"detail": "low"` on image + `max_tokens=80` keeps each call to ~$0.001–0.002. 30s interval = ~120 calls/hour ≈ $0.15/hr max |

---

## 8. File Structure

```
~/picar-x/
├── example/
│   └── friend_pet_tracker.py     ← friend's existing file (modified minimally)
├── pet_addons/
│   ├── __init__.py
│   ├── pet_addons.py             ← your entry point
│   ├── reactive_audio.py         ← Feature #2
│   ├── pet_narrator.py           ← Feature #1
│   └── sounds/
│       ├── excited.wav
│       ├── treat.wav
│       ├── toy_squeak.wav
│       └── pet_name.wav
└── secret.py                     ← OPENAI_API_KEY (never commit this)
```

---

## 9. Future Enhancements (Post-MVP)

- **Engagement scoring:** Log narrator output over time → weekly "what your pet was up to" summary
- **Mood detection:** Add a second LLM prompt asking "does the pet look happy, calm, or restless?" → trigger different sounds accordingly  
- **Owner notification:** If narrator detects pet hasn't moved in 20 minutes, send a Telegram message to the owner
- **Custom voice:** Use `OpenAI_TTS` with voice `"nova"` for a warmer narrator voice when network is available
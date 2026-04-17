# Pet Monitor Robot — Project Documentation

**Authors:** Tuan Tran, Krish Patel
**Course:** COSC 4P78

---

## 1. What Is It and What Does It Do?

The Pet Monitor is an autonomous mobile robot designed to track, follow, and entertain a household pet — a cat or dog — while its owner is away. Built on a SunFounder PiCar-X platform running a Raspberry Pi, the robot continuously watches for the pet using its camera, drives to keep the pet in frame, animates a small toy servo to engage the animal, and plays reactive audio cues through a speaker in response to the pet's behaviour. On top of this core tracking system, a large language model (LLM) layer periodically analyses the camera feed and generates a short witty narration — spoken aloud on the robot and broadcast to a live web interface that the owner can view remotely from any browser on the same network.

In summary, the robot does the following autonomously and simultaneously:

- **Detects the pet** using either HSV colour-blob tracking (fast, tuned to a collar colour) or a YOLOv8n neural network model (class-aware, works without a special collar).
- **Follows the pet** around the room using proportional-derivative (PD) steering and camera pan servos to keep the target centred.
- **Avoids obstacles** — walls, furniture legs, and table edges — using a front-facing ultrasonic sensor and three grayscale cliff-detection sensors on the underside.
- **Animates a toy** (feather/laser pointer on a servo) with a sine-wave sweep and random jitter to attract the pet's attention.
- **Plays reactive audio** triggered by the pet entering/leaving frame, coming close to the robot, or at random intervals to attract attention.
- **Narrates the scene** by sending camera frames to Google's Gemma 3 12B vision model and speaking the response aloud via text-to-speech.
- **Streams a live annotated video feed** to a browser with an emergency stop/resume control, a status readout, and a chat-style panel showing the narrator's commentary.

---

## 2. Reproducing This Project

### 2.1 Hardware

| Component | Notes |
|-----------|-------|
| SunFounder PiCar-X kit | Includes chassis, two DC drive motors, three servo motors, PiCar-X HAT, and robot HAT |
| Raspberry Pi 5 (4 GB RAM) | Pi 4 will also work; Pi 5 gives headroom for DNN inference |
| Raspberry Pi Camera Module (CSI) | Or a USB webcam; CSI is lower latency |
| I2S stereo amplifier module | We used the SunFounder-recommended MAX98357A board driven by `i2samp.sh`; connects via I2S GPIO pins |
| Small speaker | 4Ω / 3W. Keep the volume at a moderate level — driving a small speaker at full ALSA volume (100%) caused our speaker to overheat. Aim for 60–70% in `alsamixer`. |
| MicroSD card ≥ 32 GB | For Raspberry Pi OS (Bookworm 64-bit recommended) |
| USB power bank or LiPo + regulator | The PiCar-X HAT can accept a LiPo; runtime is roughly 1–1.5 hours with full motion + LLM calls |

### 2.2 Software Dependencies

**Operating system:** Raspberry Pi OS Bookworm (64-bit). Enable I2C, SPI, and the camera interface via `raspi-config`.

**SunFounder SDKs** (must be installed from source before the Python package):
```bash
git clone https://github.com/sunfounder/robot-hat.git
cd robot-hat && sudo python3 setup.py install
cd ~
git clone https://github.com/sunfounder/picar-x.git
cd picar-x && sudo python3 setup.py install
```

**Python packages** (Python ≥ 3.11):
```
opencv-python
numpy
flask
picamera2
google-generativeai      # Gemini / Gemma API
openai                   # optional fallback
Pillow                   # for Gemini image sending
```

**Audio stack:**
- Run `i2samp.sh` (provided by SunFounder) once to configure the I2S amplifier as ALSA card 3.
- Set `/etc/asound.conf` to make card 3 the default PCM device.
- `espeak` must be installed system-wide (`sudo apt install espeak`) as TTS fallback.
- Piper TTS (optional, better voice quality) via `picarx.tts`.

**API Keys:**  
Create a `secret.py` at the project root:
```python
GEMINI_API_KEY = "your-google-ai-key"
OPENAI_API_KEY = ""   # optional
```
A free Google AI Studio account gives access to Gemma 3 12B at 30 requests per minute — sufficient for narration every 10 seconds.

### 2.3 Models and Assets

- **YOLOv8n ONNX** (`pet_monitor/models/yolov8n.onnx`): export from Ultralytics with `imgsz=320`. Required only if `tracker.mode` is set to `"dnn"` in config. The 12.7 MB file is included in the repository.
- **Sound clips** (`sounds/`): four short WAV files (`excited.wav`, `pet_name.wav`, `treat.wav`, `toy_squeak.wav`). Generate them on the Pi with `espeak -w sounds/excited.wav "text"` to get properly-headered RIFF WAV files.

### 2.4 Configuration and Calibration

All tunable parameters are in `pet_monitor/config.py` as Python dataclasses and can be overridden at runtime by placing a `config.json` at the project root. After deployment, the following calibration steps are necessary:

1. **HSV colour range** — run `python scripts/tune_hsv.py` with a saved frame of your pet wearing a brightly coloured collar. Adjust the six trackbars until only the collar is white in the mask view, then copy the printed values into `config.json`.
2. **Obstacle distances** — hold a flat object at known distances in front of the robot while watching the HUD readout, then set `obstacle.stop_distance_cm` and `obstacle.slow_distance_cm` accordingly.
3. **Cliff threshold** — place the robot at a table edge and read grayscale sensor values from the logs to set `obstacle.cliff_threshold`.
4. **Drive tuning** — start with `max_speed: 40` and `turn_gain: 0.4`, then walk around with the tracking target and adjust until following is smooth without oscillation.

---

## 3. Software Architecture and Processes

### 3.1 Overall Structure

The software is organised as a Python package (`pet_monitor/`) with a thin entry point in `main.py`. At startup, a central `PetMonitor` object is created and all subsystems are instantiated from it. Two additional daemon threads (the reactive audio thread and the narrator thread) are started before the main loop begins.

```
main.py
└── PetMonitor (app.py) — main orchestration loop
    ├── Camera (hardware/camera.py)
    ├── Robot (hardware/robot.py)           ← PiCar-X SDK wrapper
    ├── Tracker (vision/tracker.py)         ← HSV or YOLOv8n detection
    ├── ObstacleAvoider (control/obstacle_avoidance.py)
    ├── Follower (control/follower.py)
    ├── ToyController (control/toy_controller.py)
    └── StreamServer (streaming/server.py)  ← Flask MJPEG + web UI

Addon threads (llm/)
├── ReactiveAudioThread    ← robot_hat.Music triggered by pet state
└── PetNarratorThread      ← Gemma 3 12B vision LLM + TTS
```

### 3.2 Main Loop

The main loop in `app.py` runs at the camera's native frame rate (default 30 FPS). Each iteration:

1. **Capture** — read the latest frame from the camera's background thread (non-blocking; the camera always has the most recent frame ready).
2. **Detect** — pass the frame to the tracker, which returns a `Detection(x, y, w, h)` bounding box or `None`. The result is written to `monitor.current_detection`, a shared field read by both addon threads.
3. **Avoid obstacles** — query the `ObstacleAvoider`. If it reports an obstacle or cliff, it takes control of the drive hardware for its maneuver and the follow step is skipped entirely.
4. **Follow or idle** — if a detection exists, the `Follower` computes a steering angle and speed and drives the robot. If not, the follower coasts to a stop and eventually enters search mode.
5. **Annotate and stream** — draw a bounding box, FPS counter, and sensor readout onto the frame, then store it for the web streaming thread to pick up.

### 3.3 Vision and Detection

The tracker supports two modes, switchable via config without restarting:

**Colour mode** processes each frame in HSV colour space, applies a threshold mask to isolate the pet's collar colour, cleans up noise with morphological operations, and returns the bounding rectangle of the largest contiguous blob above a minimum area. This is fast (runs in a few milliseconds) but requires a brightly coloured collar and prior calibration with the HSV tuner script.

**DNN mode** runs YOLOv8n inference at 320×320 resolution using OpenCV's built-in `cv2.dnn` module (no PyTorch or CUDA required). Frames are letterboxed to preserve aspect ratio before inference. The output tensor `(1, 84, N)` is transposed to `(N, 84)`, the target class scores are filtered by confidence threshold, and non-maximum suppression deduplicates overlapping boxes. The result is mapped back from padded-input coordinates to original frame coordinates. This works on any cat or dog without a collar, at the cost of roughly 300–500 ms per frame on the Pi — acceptable but not ideal for fast movements.

### 3.4 Obstacle Avoidance State Machine

The ultrasonic sensor is polled every 50 ms. The obstacle avoider runs a five-state machine:

```
CLEAR → BACKUP → SCAN_L → SETTLE → SCAN_R → ARC → CLEAR
```

When an obstacle is detected closer than `stop_distance_cm`, the robot reverses (`BACKUP`). It then scans left and right with the drive wheels to sample the ultrasonic at two angles (`SCAN_L`, `SETTLE`, `SCAN_R`). A `SETTLE` pause was added between the two scan legs after we found that the servo takes time to slew from full-left to full-right; without it, `SCAN_R` spent part of its window waiting for the servo rather than actually measuring the right-side clearance. After comparing the two distance readings, the robot arcs toward the clearer side (`ARC`) until it sees several consecutive clear readings or a timeout fires, then returns to `CLEAR`.

A re-arming gate prevents the trigger from firing again immediately after a maneuver: the robot must see a reading beyond `rearm_distance_cm` (50 cm) before a new obstacle event can begin. This avoids rapid back-to-back triggering when the sensor noise hovers around the threshold.

The three grayscale sensors on the underside detect cliff edges (e.g. the top of a table) — if any sensor reads below `cliff_threshold`, the cliff response takes priority over the ultrasonic trigger.

### 3.5 Pet Following and Camera Control

The follower uses a PD controller on the normalised horizontal pixel offset of the detected centroid from the frame centre (range −1 to +1). A low-pass filter (0.6 weight on the previous filtered value) smooths the noisy per-frame detection output before it reaches the controller, and a 0.05 deadband around centre prevents the robot from jittering when the target is almost centred.

Speed is determined by how much of the frame the pet's bounding box occupies: if it fills more than 35% of the frame the robot stops (too close), if it fills 15–35% it moves slowly, and below 15% it runs at full speed to close the gap.

The camera's pan servo independently tracks the target — for small lateral offsets the camera moves rather than the entire robot, which is more efficient and less disruptive. If the pan servo hits its mechanical limit in the same direction as the centroid error, the controller recognises that panning alone cannot centre the target and allows the robot body to steer instead.

When the target is lost, the follower enters `searching`: it sweeps the camera across a 120° arc while driving in a slow circle. If the target has not been recovered after a longer timeout, it briefly surges straight forward to explore new ground before returning to the camera sweep.

### 3.6 Reactive Audio

The `ReactiveAudioThread` polls `monitor.current_detection` and the ultrasonic sensor every 500 ms and maintains a simple pet-presence state machine. Transitions trigger `robot_hat.Music.sound_play()` on corresponding WAV clips:

| Trigger | Sound |
|---------|-------|
| Pet enters frame (ABSENT → PRESENT) | `excited.wav` |
| Pet leaves frame (after 2 s grace period) | `pet_name.wav` — calls the pet back |
| Pet stays in frame for ≥ 3 s | `treat.wav` — played once per appearance |
| Ultrasonic reads < 25 cm while pet is in frame | `excited.wav` with a 3 s cooldown |
| Every 3 minutes regardless of detection state | `toy_squeak.wav` — attract attention |

The 2-second grace period before the "pet left" sound prevents false triggers from momentary detection dropouts (common when the pet turns its head away from the camera briefly). Each `sound_play` call is dispatched in a short-lived sub-thread so the main 500 ms polling loop is never blocked by audio I/O.

### 3.7 LLM Narration

The `PetNarratorThread` fires every 10 seconds whenever a detection is present. It captures the current camera frame, converts it to a PIL Image, and sends it to Google's Gemma 3 12B instruction-tuned model via the `google-generativeai` SDK with a fixed system prompt:

> *"You are a witty, warm narrator for a pet owner watching their cat or dog from a small robot camera. In 1–2 short sentences, describe what the pet is doing right now…"*

The response is then spoken aloud by the robot via text-to-speech. The TTS engine is selected at startup through a priority chain: Piper offline neural TTS is tried first (best voice quality, no network required), then an `espeak → aplay` subprocess pipe (robot voice but always reliable), and finally a print-to-log fallback if neither is available.

The narration text is simultaneously pushed to the web interface via a Server-Sent Events (SSE) endpoint (`/narrator-stream`). The browser listens for these events, appends each narration as a timestamped chat bubble, and reads it aloud through the browser's built-in Web Speech API — so the owner hears the narration on their laptop or phone, independent of the robot's speaker. A toggle button in the UI lets them mute the browser voice without stopping the chat feed.

### 3.8 Web Interface

A Flask server runs in a daemon thread and exposes a minimal set of endpoints:

- `/` — the HTML dashboard, served with the video feed embedded as an `<img>` tag pointing at `/video`
- `/video` — MJPEG stream (multipart/x-mixed-replace)
- `/stop` and `/go` — emergency stop and resume (POST)
- `/status` — JSON snapshot of robot state (FPS, obstacle state, follower state, ultrasonic distance)
- `/narrator-stream` — SSE stream of narration text

The emergency stop sets a `threading.Event`; the main loop checks it every iteration and calls `robot.stop()` rather than driving, while still capturing, detecting, and streaming. This means the owner can freeze the robot's movement remotely while retaining the live video feed.

### 3.9 Configuration System

Every tunable parameter in the system is defined as a field in a nested dataclass hierarchy in `config.py`. At startup, `Config.load()` reads a `config.json` from the working directory (if it exists) and recursively merges only the keys present in the file onto the defaults. This means you can override a single field like `{"drive": {"max_speed": 50}}` without having to specify every other parameter. All parameters that require physical calibration are marked `# PLACEHOLDER` in the source code.

---

## 4. Challenges Encountered

### 4.1 Obstacle Detection Coverage Gaps

The PiCar-X only has a single ultrasonic sensor mounted at the front. This means the robot has no awareness of obstacles on its sides or behind it. In practice this became apparent during the obstacle avoidance testing: while the front of the robot would successfully reverse away from a wall, the rear would sometimes swing into furniture during the arc turn. We partially mitigated this by limiting the arc steering angle (`arc_steer: 35°`) and requiring several consecutive clear readings before exiting the arc rather than a single clear sample, which slows down the maneuver but reduces false clearances that turned out to be a gap alongside the obstacle rather than actual open space. A more complete solution would require side-facing sensors or a bump sensor, which the kit does not include.

### 4.2 I2S Audio Hardware Setup

Getting audio output from the Pi to the I2S amplifier module required running SunFounder's `i2samp.sh` configuration script, which patches the device tree overlay and registers the amplifier as ALSA card 3. This was not obvious from the documentation and we spent time assuming the amplifier was faulty before realising the kernel overlay had not been applied. After running the script, a second problem emerged: ALSA was defaulting to card 0 (HDMI) rather than card 3, so audio commands completed silently with no error. The fix was to write an `/etc/asound.conf` that sets `defaults.pcm.card 3`.

Even after that, `espeak` was routing through PipeWire/PulseAudio rather than directly to ALSA, producing silence on the physical speaker despite working in `aplay` tests. We resolved this by bypassing PulseAudio entirely: instead of asking `espeak` to play directly, we pipe its raw PCM output through `aplay -D plughw:3,0`, which writes straight to the hardware device.

A separate but related issue was that generating WAV files for the reactive audio using `espeak --stdout > file.wav` produces raw headerless PCM data, not a valid RIFF WAV file. `robot_hat.Music.sound_play()` reads the RIFF header to determine sample rate and format and would fail silently on these files. The correct command is `espeak -w file.wav "text"`, which writes a properly-headered file.

### 4.3 Audio Contention Between TTS and Music Playback

The narrator's TTS engine (Piper) and the reactive audio's `robot_hat.Music` playback both ultimately write to the same ALSA hardware device. Our first approach was to protect both with a shared threading lock (`audio_lock`) so that only one could play at a time. This introduced a subtle problem: when the reactive audio thread was holding the lock mid-playback, the narrator thread would block on lock acquisition, and Piper would apparently time out or fail silently in the threaded context — the narration text would appear in the logs but no audio would be produced.

The resolution was to remove the lock from the narrator's TTS call entirely. Piper and the subprocess-based `espeak → aplay` pipeline each open and close the ALSA device independently and briefly; the hardware mixer handles simultaneous streams without corruption. The lock is still used by `robot_hat.Music` internally, but there is no need to coordinate it with Piper at the Python layer.

### 4.4 Speaker Overheating

During extended testing, the small speaker became noticeably hot and produced a faint burning smell when the ALSA output volume was set to maximum. This was not a failure of any software component but is worth noting as a hardware operating constraint: small speakers designed for intermittent use can overheat if driven continuously at full amplitude. We reduced the volume to approximately 65% via `alsamixer -c 3` and the problem did not recur.

### 4.5 LLM API Quotas

We initially integrated GPT-4o Vision for the narrator. Despite having an active ChatGPT Plus subscription, the OpenAI API uses a completely separate billing account — Plus is a subscription for the chat product, not the API. Our free API tier had zero credits remaining, so every vision call returned a 429 rate-limit error. We switched to Google Gemini/Gemma, which offers a genuinely free API tier. Our initial choice, Gemini 2.5 Flash, was limited to 5 requests per minute on the free tier, requiring a 35-second interval between narrations to avoid hitting the limit. We later switched to Gemma 3 12B, which allows 30 requests per minute — enough to narrate every 10 seconds comfortably.

### 4.6 DNN Inference Speed on the Pi

YOLOv8n at 320×320 takes roughly 300–500 ms per inference on the Raspberry Pi 5 CPU with OpenCV's DNN backend. This does not block the main loop (detection runs synchronously within it), which means the effective tracking frame rate drops to 2–3 FPS when in DNN mode. For the purposes of pet tracking, where the subject moves slowly relative to the robot's response time, this is acceptable. For a higher-frame-rate requirement, the options would be to use a lighter model (YOLOv8-nano at a smaller input size), run inference in a background thread and use the latest available result, or use a hardware accelerator such as a Coral USB Edge TPU.

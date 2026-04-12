# Pet Monitor — Full Implementation Plan

## Context
The scaffold at `/run/media/krish/HDD/Documents/School/Sixth Year/COSC 4P78/pet_monitor` lays out the module boundaries for a SunFounder PiCar-X pet entertainer on a Raspberry Pi 5: OpenCV tracker, ultrasonic obstacle avoidance, Flask MJPEG stream, and a toy-servo sweeper. Every file is boilerplate — imports wire up, but nothing has been tested against hardware.

This plan sequences the build so each stage is independently verifiable. The ordering principle: **bring up one subsystem at a time, bottom-up (hardware → perception → control → UX), and keep the robot physically safe at each step** (wheels up on a box until obstacle avoidance is trusted).

## Implementation Order

### Stage 0 — Environment bring-up (Pi-side, no code changes yet)
1. Flash Raspberry Pi OS (64-bit Bookworm) to the SD card.
2. Enable I2C, SPI, and the camera via `raspi-config`.
3. Install SunFounder's libraries following [picar-x-v20.rtfd.io](https://picar-x-v20.rtfd.io):
   - `robot-hat`
   - `picar-x`
   - Verify with `picarx`'s built-in `0.basic/` example scripts.
4. Create a venv on the Pi, `pip install -r requirements.txt`.
5. Confirm `picamera2` works with `libcamera-hello` and a short Python snippet.

**Verify:** the vendor example scripts drive motors, sweep servos, and read the ultrasonic. If these don't work, nothing downstream will.

### Stage 1 — Hardware wrapper ([pet_monitor/hardware/robot.py](pet_monitor/hardware/robot.py))
1. Flesh out `Robot._connect()` — pick up `Picarx()` cleanly and log hardware version.
2. Calibrate wheels: the PiCar-X needs a one-time `picarx_dir_servo` + motor direction calibration. Store the offsets in a `config.json` loaded by `config.py`.
3. Decide which free PWM channel on the Robot HAT drives the toy servo (the kit uses P0, P1, P2 for steering/cam-pan/cam-tilt; P3–P11 are free). Wire `set_toy_servo()` to that channel via `robot_hat.Servo`.
4. Add a simple CLI (`python -m pet_monitor.hardware.robot --test`) that drives forward 0.5s, reverses, sweeps each servo, prints ultrasonic.

**Verify:** run the CLI with the car on blocks. All actuators respond; ultrasonic prints plausible distances when you wave your hand.

### Stage 2 — Camera pipeline ([pet_monitor/hardware/camera.py](pet_monitor/hardware/camera.py))
1. Confirm `Picamera2` path works; keep `cv2.VideoCapture` as a dev-laptop fallback for offline tracker tuning.
2. Add a `--save` test mode that writes 60 frames to disk so you can iterate on tracker HSV ranges without the robot.

**Verify:** `python -m pet_monitor.hardware.camera --save /tmp/frames` produces readable JPEGs.

### Stage 3 — MJPEG streaming ([pet_monitor/streaming/server.py](pet_monitor/streaming/server.py))
Do this early — it's your remote debugger for every later stage.
1. Wire `StreamServer` to the live camera via a tiny harness script (no tracker, no drive).
2. Open `http://<pi-ip>:8000/` on your phone over the same Wi-Fi.
3. Note that SunFounder Controller app is a separate product — we're streaming directly to a browser, which is simpler and avoids vendor lock-in. Document this deviation in README.

**Verify:** smooth video on phone browser; measure latency (expect 200–500ms).

### Stage 4 — Vision tracker ([pet_monitor/vision/tracker.py](pet_monitor/vision/tracker.py))
1. Start with the HSV color blob path already scaffolded. Build an offline tuner script (`scripts/tune_hsv.py`) with OpenCV trackbars that loads a saved frame and lets you dial in H/S/V ranges — target a bright colored collar or toy, not cat fur (fur segmentation is unreliable).
2. Save tuned ranges into `config.py` defaults.
3. Once working, add a `mode="dnn"` branch using a small ONNX model (MobileNet-SSD or YOLOv8n) via `cv2.dnn` for true cat detection. This is a stretch goal — the color-blob approach gets a working demo first.

**Verify:** run `app.py` with motors disabled; stream shows green bounding box tracking the collar across the frame.

### Stage 5 — Obstacle avoidance ([pet_monitor/control/obstacle_avoidance.py](pet_monitor/control/obstacle_avoidance.py))
1. Bench-test the ultrasonic at known distances (ruler + cardboard). Calibrate `stop_distance_cm` and `slow_distance_cm`.
2. Fix the hack in `react()` — replace `self.config.__dict__.get("reverse_speed", 25)` with a real field in `ObstacleConfig`.
3. Replace the blocking `time.sleep` reverse/turn sequence with a non-blocking state machine (`AVOIDING_BACKUP → AVOIDING_TURN → CLEAR`) driven by the main loop's tick so streaming and detection keep running during avoidance.
4. Add a "front cliff" check via the PiCar-X's grayscale sensor (edge-of-table detection) — it's included in the kit and would otherwise go unused.

**Verify:** put the car on the floor (tracker off), walk toward it — it should back up and turn before bumping your foot. Edge of a table should trigger a stop.

### Stage 6 — Follower control ([pet_monitor/control/follower.py](pet_monitor/control/follower.py))
1. Replace the proportional-only steering with a small PID (or P+D) on the x-offset to smooth out jitter.
2. Add a "search" behavior to `idle()` — after the lost-target timeout, slowly pan the camera servo looking for the target instead of just stopping.
3. Add speed ramping so direction changes aren't jerky on carpet.

**Verify:** car on floor with obstacle avoidance enabled, walk around with a colored ball — it follows without oscillation and gives up gracefully when you hide the ball.

### Stage 7 — Toy controller ([pet_monitor/control/toy_controller.py](pet_monitor/control/toy_controller.py))
1. Physically mount the feather/laser to the chosen servo (see Stage 1.3).
2. Tune `sweep_min`, `sweep_max`, `sweep_period` so the motion is "interesting" — probably faster and more erratic than a pure sine. Consider adding small random jitter each period.
3. Add an "engage" API: only sweep when a pet is actively being tracked, go still otherwise to save batteries.

**Verify:** with the cat present, car follows and toy sweeps; cat ideally engages.

### Stage 8 — Integration polish ([pet_monitor/app.py](pet_monitor/app.py))
1. Add graceful error handling in the main loop — a camera hiccup shouldn't crash the whole app.
2. Overlay FPS, ultrasonic reading, and current behavior state on the streamed frame (useful for remote debugging).
3. Add a `/stop` and `/go` Flask route so you can e-stop from your phone.
4. Systemd unit file so the monitor auto-starts on boot.

**Verify:** leave the car running unattended for 30 minutes; check logs for crashes, check battery drain.

### Stage 9 — Stretch goals (optional)
- DNN-based cat detection (Stage 4 branch).
- Recording clips to disk when the cat is detected.
- Web UI with manual drive override.
- Push notification when the cat interacts.

## Critical files (already scaffolded)
- [main.py](main.py) — entry point
- [pet_monitor/app.py](pet_monitor/app.py) — orchestration loop
- [pet_monitor/config.py](pet_monitor/config.py) — all tunables
- [pet_monitor/hardware/robot.py](pet_monitor/hardware/robot.py) — PiCar-X SDK wrapper (Stage 1)
- [pet_monitor/hardware/camera.py](pet_monitor/hardware/camera.py) — Picamera2 (Stage 2)
- [pet_monitor/streaming/server.py](pet_monitor/streaming/server.py) — Flask MJPEG (Stage 3)
- [pet_monitor/vision/tracker.py](pet_monitor/vision/tracker.py) — OpenCV (Stage 4)
- [pet_monitor/control/obstacle_avoidance.py](pet_monitor/control/obstacle_avoidance.py) — Stage 5
- [pet_monitor/control/follower.py](pet_monitor/control/follower.py) — Stage 6
- [pet_monitor/control/toy_controller.py](pet_monitor/control/toy_controller.py) — Stage 7

## New files to add along the way
- `config.json` — runtime calibration offsets (Stage 1)
- `scripts/tune_hsv.py` — offline HSV tuner (Stage 4)
- `pet_monitor/hardware/robot.py --test` CLI entry (Stage 1)
- `deploy/pet-monitor.service` — systemd unit (Stage 8)

## End-to-end verification
Once Stages 1–7 are done:
1. Place the car on the floor in an open room.
2. SSH in, `python main.py`, open `http://<pi>:8000/` on phone.
3. Walk by with a tuned colored target; confirm the car tracks, avoids your feet, and the toy sweeps.
4. Block the camera — car should stop within `lost_target_timeout`.
5. Push car toward a wall — ultrasonic avoidance should trigger.
6. Run for 15 minutes unattended; no crashes, no thermal throttling in `vcgencmd measure_temp`.

## Key risks
- **Ultrasonic false positives on soft surfaces** (carpet, couches). May need lower stop threshold or a secondary check using the grayscale sensor.
- **Cat doesn't engage** with color-tracked toy. Mitigation: make the sweep erratic, attach something genuinely interesting (catnip, feather).
- **Wi-Fi latency** makes the stream lag; mitigate with lower resolution or motion JPEG quality.
- **Battery life** is 1.5h per spec — the cat will outlast the robot. Plan for a dock or swap routine.

# Pet Monitor — Implementation Plan

## Status: Code Complete — Ready for Hardware Testing

All source files are fully implemented. The remaining work is hardware bring-up,
calibration, and real-world tuning that can only happen on the physical Pi + PiCar-X.

## What's been built

| Module | File | Status |
|--------|------|--------|
| Config (JSON overrides, all tunables) | `pet_monitor/config.py` | Done |
| Robot wrapper (motors, servos, ultrasonic, grayscale) | `pet_monitor/hardware/robot.py` | Done |
| Camera (Picamera2 + cv2 fallback, frame-save CLI) | `pet_monitor/hardware/camera.py` | Done |
| HSV color tracker + YOLOv8n DNN fallback | `pet_monitor/vision/tracker.py` | Done |
| HSV tuner GUI | `scripts/tune_hsv.py` | Done |
| Obstacle avoidance (state machine, cliff detect) | `pet_monitor/control/obstacle_avoidance.py` | Done |
| PD follower (search behavior, speed ramp) | `pet_monitor/control/follower.py` | Done |
| Toy servo (jitter, engage API) | `pet_monitor/control/toy_controller.py` | Done |
| MJPEG stream + HUD + e-stop web UI | `pet_monitor/streaming/server.py` | Done |
| Main loop (error handling, FPS counter, HUD) | `pet_monitor/app.py` | Done |
| Systemd unit | `deploy/pet-monitor.service` | Done |
| Package config | `pyproject.toml` | Done |

## Next Steps — Hardware Bring-up

### 1. Pi Environment Setup
```bash
# On the Raspberry Pi 5:
sudo raspi-config   # enable I2C, SPI, camera
cd ~
git clone https://github.com/sunfounder/robot-hat.git
cd robot-hat && sudo python3 setup.py install
cd ~
git clone https://github.com/sunfounder/picar-x.git
cd picar-x && sudo python3 setup.py install

# Clone this project
git clone <your-repo> ~/pet_monitor
cd ~/pet_monitor
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. Hardware Self-Test
```bash
# Wheels up on a box!
python -m pet_monitor.hardware.robot
```
Verify: motors spin both directions, all 3 servos sweep, ultrasonic prints
distances, grayscale prints values.

### 3. Camera Verification
```bash
python -m pet_monitor.hardware.camera --out /tmp/frames --count 30
```
Verify: 30 readable JPEGs in `/tmp/frames/`.

### 4. Stream Test (no driving)
Start the app, but the robot will be in stub-mode-safe since it's on blocks:
```bash
python main.py
```
Open `http://<pi-ip>:8000/` on your phone. Verify live video with HUD overlay.

### 5. HSV Calibration — CRITICAL
Put a brightly colored collar on your pet (or use a colored ball for testing).
```bash
python scripts/tune_hsv.py --image /tmp/frames/frame_0010.jpg
```
Adjust trackbars until only the collar is white in the mask. Copy the printed
values into `config.json`:
```json
{
  "tracker": {
    "hsv_lower": [H_LO, S_LO, V_LO],
    "hsv_upper": [H_HI, S_HI, V_HI]
  }
}
```

### 6. Ultrasonic Calibration
Hold a flat object (book, cardboard) at known distances. Check the HUD readout:
- If readings are consistently off, the sensor may need an offset.
- Tune `stop_distance_cm` (default 20) and `slow_distance_cm` (default 40)
  in `config.json`.

### 7. Grayscale / Cliff Calibration
Place the car at a table edge. Read grayscale values from the HUD or logs.
Set `cliff_threshold` in `config.json` to a value that reliably detects edges
vs. normal floor.

### 8. Drive Tuning (wheels on ground, open space)
Values to tune in `config.json`:
```json
{
  "drive": {
    "max_speed": 40,       // start low, increase as confidence grows
    "min_speed": 15,       // below this the motors stall on your surface
    "turn_gain": 0.4,      // higher = more aggressive steering
    "ramp_step": 5         // higher = snappier acceleration
  }
}
```
Walk around with the colored target. The car should follow smoothly without
oscillation. Adjust `turn_gain` first — if it overshoots, lower it; if it's
sluggish, raise it.

### 9. Toy Servo Setup
- Physically mount a feather or laser pointer to the chosen servo.
- Set `toy.servo_channel` in `config.json` to the PWM channel you wired (P3-P11).
- Tune `sweep_min`, `sweep_max`, `sweep_period` so the motion looks playful.

### 10. Systemd Auto-Start (optional)
```bash
sudo cp deploy/pet-monitor.service /etc/systemd/system/
# Edit paths in the service file to match your install
sudo systemctl daemon-reload
sudo systemctl enable pet-monitor
sudo systemctl start pet-monitor
```

### 11. Long-Run Soak Test
Leave running for 30+ minutes. Check:
- `journalctl -u pet-monitor -f` for crashes
- `vcgencmd measure_temp` for thermal throttle
- Battery drain rate vs. spec (1.5h)

## Placeholder Values Summary

These are all marked with `# PLACEHOLDER` in `config.py` and need real-world
calibration:

| Config Key | Default | What to Do |
|------------|---------|------------|
| `drive.max_speed` | 40 | Increase until it tracks well but doesn't crash |
| `drive.turn_gain` | 0.4 | Tune until steering doesn't oscillate |
| `obstacle.stop_distance_cm` | 20 | Measure with a ruler |
| `obstacle.slow_distance_cm` | 40 | Measure with a ruler |
| `obstacle.cliff_threshold` | 50 | Read grayscale at table edge |
| `tracker.hsv_lower` | (0,100,100) | Use `scripts/tune_hsv.py` |
| `tracker.hsv_upper` | (15,255,255) | Use `scripts/tune_hsv.py` |
| `tracker.model_path` | models/yolov8n.onnx | Supply ONNX file for DNN mode |
| `toy.servo_channel` | 0 | Set to actual PWM channel (P3-P11) |
| `toy.sweep_min/max` | -30/30 | Depends on physical mount |

## Stretch Goals
- [ ] DNN mode: export YOLOv8n to ONNX, drop into `models/`, set `tracker.mode: "dnn"`
- [ ] Record clips when pet is detected
- [ ] Manual drive override from web UI (virtual joystick)
- [ ] Push notifications via ntfy.sh or similar
- [ ] Battery voltage monitoring via Robot HAT ADC

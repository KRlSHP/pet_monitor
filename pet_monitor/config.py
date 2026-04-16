"""Central configuration with JSON override support.

All placeholder values marked with "# PLACEHOLDER" need real-world calibration.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class CameraConfig:
    width: int = 640
    height: int = 480
    fps: int = 30


@dataclass
class DriveConfig:
    max_speed: int = 70              # PLACEHOLDER — 0-100, tune on your surface
    min_speed: int = 15              # below this the motors stall
    turn_gain: float = 2.0           # PLACEHOLDER — pixel-offset → steering multiplier
    steering_limit: int = 45         # max servo deflection degrees
    lost_target_timeout: float = 2.0 # seconds before entering search mode
    ramp_step: int = 5               # speed increment per tick for smooth accel
    search_speed: int = 20           # drive speed while circling during search
    pan_limit: int = 60              # max camera pan degrees left/right
    tilt_limit: int = 30             # max camera tilt degrees up/down
    center_threshold: float = 0.2    # normalised horizontal error (-1..1) below which robot may drive
    search_surge_timeout: float = 30.0  # seconds in search before driving forward briefly
    surge_duration: float = 5.0         # seconds to drive straight during a surge


@dataclass
class ObstacleConfig:
    stop_distance_cm: float = 20.0   # PLACEHOLDER — calibrate with ruler
    slow_distance_cm: float = 40.0   # PLACEHOLDER
    rearm_distance_cm: float = 50.0  # must read beyond this after a maneuver before re-triggering
    reverse_speed: int = 25
    reverse_duration: float = 1.5
    turn_speed: int = 20
    turn_duration: float = 0.5
    scan_interval: float = 0.05
    cliff_threshold: int = 50       # PLACEHOLDER — grayscale value below which = cliff
    scan_speed: int = 12            # forward speed during left/right scan rotations
    scan_duration: float = 0.35     # seconds per scan leg (SCAN_R uses 2x to cross centre)
    arc_timeout: float = 4.0        # give up arc and return to CLEAR after this many seconds
    arc_steer: int = 35             # steering deflection used during scan/arc
    settle_duration: float = 0.25   # pause between SCAN_L and SCAN_R to let the servo slew
    arc_clear_samples: int = 3      # consecutive clear ultrasonic reads required to exit ARC


@dataclass
class ToyConfig:
    servo_channel: int = 0           # PLACEHOLDER — pick a free Robot HAT PWM (P3-P11)
    sweep_min: int = -30             # PLACEHOLDER — depends on physical mount
    sweep_max: int = 30              # PLACEHOLDER
    sweep_period: float = 1.5
    jitter_amplitude: int = 10       # random variation added each cycle
    only_when_tracking: bool = True  # stop toy when no pet detected


@dataclass
class StreamConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    jpeg_quality: int = 80


@dataclass
class TrackerConfig:
    mode: str = "color"  # "color" or "dnn"

    # --- color mode ---
    # PLACEHOLDER — run scripts/tune_hsv.py to find values for your pet's collar
    hsv_lower: tuple = (0, 100, 50)
    hsv_upper: tuple = (10, 255, 255)
    min_area: int = 1500

    # --- dnn mode ---
    model_path: str = "pet_monitor/models/yolov8n.onnx"  # export from ultralytics with imgsz=320
    confidence: float = 0.35  # YOLOv8 scores are class-only; 0.35 is a sensible default
    target_class: str = "cat"


@dataclass
class LLMConfig:
    pet_name: str = "Buddy"                  # spoken name used in narration + sound triggers
    narrator_interval: int = 10              # seconds between vision narration calls (Gemma 3 12B: 30 RPM free tier)
    narrator_backend: str = "gemini"         # "gemini" (free tier) or "openai"
    openai_api_key: str = ""                 # fallback if OPENAI_API_KEY env var not set
    gemini_api_key: str = ""                 # fallback if GEMINI_API_KEY env var not set
    tts_model: str = "en_US-amy-low"         # Piper voice model
    proximity_threshold_cm: float = 25.0    # ultrasonic distance that triggers excited sound
    sustained_reward_s: float = 3.0         # seconds in-frame before treat sound plays
    squeak_interval_s: float = 180.0        # seconds between random toy-squeak sounds
    sounds_dir: str = "sounds"              # path to WAV clips folder (relative to cwd)


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    drive: DriveConfig = field(default_factory=DriveConfig)
    obstacle: ObstacleConfig = field(default_factory=ObstacleConfig)
    toy: ToyConfig = field(default_factory=ToyConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    @classmethod
    def load(cls, path: str | Path = "config.json") -> Config:
        """Load config, merging any JSON overrides on top of defaults."""
        cfg = cls()
        p = Path(path)
        if p.exists():
            overrides = json.loads(p.read_text())
            _merge(cfg, overrides)
        return cfg

    def save(self, path: str | Path = "config.json") -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


def _merge(cfg, overrides: dict):
    """Recursively apply dict overrides onto a nested dataclass."""
    for key, value in overrides.items():
        sub = getattr(cfg, key, None)
        if sub is None:
            continue
        if isinstance(value, dict):
            _merge(sub, value)
        else:
            setattr(cfg, key, value)

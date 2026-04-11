from dataclasses import dataclass, field


@dataclass
class CameraConfig:
    width: int = 640
    height: int = 480
    fps: int = 30


@dataclass
class DriveConfig:
    max_speed: int = 40          # 0-100, PiCar-X motor units
    turn_gain: float = 0.4       # pixel-offset -> steering angle
    steering_limit: int = 30     # degrees
    lost_target_timeout: float = 2.0  # seconds before giving up


@dataclass
class ObstacleConfig:
    stop_distance_cm: float = 20.0
    slow_distance_cm: float = 40.0
    scan_interval: float = 0.1


@dataclass
class ToyConfig:
    servo_channel: int = 2       # which PiCar-X servo drives the toy
    sweep_min: int = -30
    sweep_max: int = 30
    sweep_period: float = 1.5


@dataclass
class StreamConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    jpeg_quality: int = 80


@dataclass
class TrackerConfig:
    # Default: HSV color tracking. Swap to a DNN model later if needed.
    mode: str = "color"
    hsv_lower: tuple = (0, 0, 0)
    hsv_upper: tuple = (180, 255, 60)
    min_area: int = 1500


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    drive: DriveConfig = field(default_factory=DriveConfig)
    obstacle: ObstacleConfig = field(default_factory=ObstacleConfig)
    toy: ToyConfig = field(default_factory=ToyConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
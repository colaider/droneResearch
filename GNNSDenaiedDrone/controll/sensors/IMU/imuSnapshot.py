from dataclasses import dataclass
from math import isfinite
from numbers import Integral

Vector3 = tuple[float, float, float]


@dataclass(frozen=True)
class IMUSnapshot:
    timestamp_ns: int
    acceleration: Vector3
    angular_velocity: Vector3
    attitude: Vector3
    velocity: Vector3
    position: Vector3

    def __post_init__(self):
        object.__setattr__(self, "timestamp_ns", int(self.timestamp_ns))
        for name in ("acceleration", "angular_velocity", "attitude", "velocity", "position"):
            vector = tuple(float(value) for value in getattr(self, name))
            object.__setattr__(self, name, vector)

    @classmethod
    def from_imu(cls, imu, timestamp_ns: int) -> "IMUSnapshot":
        return cls(
            timestamp_ns=timestamp_ns,
            acceleration=tuple(imu.get_acceleration()),
            angular_velocity=tuple(imu.get_angular_velocity()),
            attitude=tuple(imu.get_attitude()),
            velocity=tuple(imu.get_velocity()),
            position=tuple(imu.get_position()),
        )

    @property
    def timestamp(self) -> float:
        return self.timestamp_ns * 1e-9

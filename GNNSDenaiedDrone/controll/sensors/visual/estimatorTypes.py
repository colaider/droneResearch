from dataclasses import dataclass, field
from typing import Literal

import numpy as np

@dataclass(frozen=True)
class StereoFrame:
    left: np.ndarray
    right: np.ndarray
    left_timestamp: float
    right_timestamp: float
    sequence_id: int
    pixel_format: Literal['BGR', 'GRAY'] | None = None
    skip_preprocessing: bool = False
    left_timestamp_ns: int | None = None
    right_timestamp_ns: int | None = None

    def __post_init__(self):
        if self.pixel_format is None:
            inferred = 'GRAY' if isinstance(self.left, np.ndarray) and self.left.ndim == 2 else 'BGR'
            object.__setattr__(self, 'pixel_format', inferred)

        for field_name in ("left_timestamp_ns", "right_timestamp_ns"):
            timestamp = getattr(self, field_name)

            if timestamp is None:
                seconds_field = field_name.removesuffix("_ns")
                timestamp = int(round(float(getattr(self, seconds_field)) * 1e9))
                object.__setattr__(self, field_name, timestamp)

            else:
                object.__setattr__(self, field_name, int(timestamp))

    @property
    def timestamp(self):
        return float(self.left_timestamp)

    @property
    def timestamp_ns(self):
        return int(self.left_timestamp_ns)

    @property
    def stereo_skew(self):
        return abs(float(self.right_timestamp) - float(self.left_timestamp))


@dataclass
class Frame:
    frames: list = field(default_factory=list)
    gray_frames: list = field(default_factory=list)
    idx: int = 0
    left_timestamp: float | None = None
    right_timestamp: float | None = None
    left_timestamp_ns: int | None = None
    right_timestamp_ns: int | None = None

    @property
    def timestamp(self):
        return self.left_timestamp

    @property
    def timestamp_ns(self):
        return self.left_timestamp_ns

    def display_copy(self):
        return Frame(
            frames=[image.copy() for image in self.frames],
            gray_frames=self.gray_frames,
            idx=self.idx,
            left_timestamp=self.left_timestamp,
            right_timestamp=self.right_timestamp,
            left_timestamp_ns=self.left_timestamp_ns,
            right_timestamp_ns=self.right_timestamp_ns,
        )


@dataclass
class Tracks:
    frame_idx: int
    old_points: np.ndarray
    new_points: np.ndarray
    flow: np.ndarray
    triangles: np.ndarray
    links: np.ndarray

    @classmethod
    def empty(cls, frame_idx):
        return cls(frame_idx, *(np.empty((0, 2), np.float32) for _ in range(3)),
                   np.empty((0, 3), int), np.empty((0, 2), int))


@dataclass
class StereoDepth:
    right_points: np.ndarray
    depths: np.ndarray
    valid: np.ndarray
    scores: np.ndarray
    sigma_depth: np.ndarray


@dataclass
class FrameDepth:
    stereo: StereoDepth
    points: np.ndarray
    colors: np.ndarray
    sigma: np.ndarray
    median: float
    valid_fraction: float
    view: np.ndarray

from dataclasses import dataclass
from typing import Tuple
import numpy as np

_AXES = {'x': (1.0, 0.0, 0.0), 'y': (0.0, 1.0, 0.0), 'z': (0.0, 0.0, 1.0)}


@dataclass
class StereoCameraConfig:
    res: Tuple[int, int] = (630, 400)
    near: float = 0.01
    far: float = 100.0

    left_focal: float = 316
    right_focal: float = 316

    left_up: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    right_up: Tuple[float, float, float] = (0.0, 1.0, 0.0)

    baseline: float = 0.060
    baseline_axis: str = 'x'
    mount_pos: Tuple[float, float, float] = (baseline / 2, 0.0, 0.0)
    camera_offset_from_yaw_center: Tuple[float, float] = (0.0, 0.0)
    look_dir: Tuple[float, float, float] = (0.0, 0.0, -1.0)
    link_idx_local: int = 0
    epipolar_direction: Tuple[float, float] | None = None

    def __post_init__(self):
        offset = np.asarray(self.camera_offset_from_yaw_center, dtype=float)

    def fov_of(self, side):
        focal = self.left_focal if side == 'left' else self.right_focal
        return float(np.degrees(2.0 * np.arctan(self.res[1] / (2.0 * focal))))

    def camera_pos(self, side):
        sign = -1.0 if side == 'left' else 1.0
        return tuple(np.array(self.mount_pos) * sign)

    def camera_options(self, side):
        pos = self.camera_pos(side)
        lookat = tuple(np.array(pos) + np.array(self.look_dir))
        up = self.left_up if side == 'left' else self.right_up
        return dict(pos=pos, lookat=lookat, up=up, link_idx_local=self.link_idx_local,
                    res=self.res, fov=self.fov_of(side))

    @property
    def focal_px(self):
        return self.left_focal

    @property
    def fov(self):
        return self.fov_of('left')

    def camera_axes(self, side="left"):
        z = -np.array(self.look_dir, float)
        z /= np.linalg.norm(z)

        up = np.array(self.left_up if side == "left" else self.right_up, float)
        x = np.cross(up, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return np.column_stack([x, y, z])

    def backproject(self, pts, depth):
        W, H = self.res
        f = self.focal_px
        p_cam = np.column_stack([(pts[:, 0] - W / 2) * depth / f,
                                 -(pts[:, 1] - H / 2) * depth / f,
                                 -depth])
        return np.einsum('ij,nj->ni', self.camera_axes(), p_cam) + np.array(self.camera_pos('left'))

    def disparity_direction(self):
        if self.epipolar_direction is not None:
            direction = np.asarray(self.epipolar_direction, dtype=float)
            return direction / np.linalg.norm(direction)

        x, y, _ = self.camera_axes().T
        shift = np.array(self.camera_pos('right')) - np.array(self.camera_pos('left'))
        d = np.array([-shift @ x, shift @ y])
        return d / np.linalg.norm(d)


STEREO_CAM_FOCAL_PX = 319.32
STEREO_CAM = StereoCameraConfig(
    res=(640, 400),
    left_focal=STEREO_CAM_FOCAL_PX,
    right_focal=STEREO_CAM_FOCAL_PX,
    baseline=0.0600,
    mount_pos=(0.0600 / 2, 0.0, 0.0),
    camera_offset_from_yaw_center=(0.02, 0.0),
    epipolar_direction=(1.0, 0.0),
)

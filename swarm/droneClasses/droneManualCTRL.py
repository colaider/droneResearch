import types

import cv2
import numpy as np
import genesis as gs
import genesis.utils.geom as gu

from swarm.droneClasses.dronePositionCTRL import DronePositionCTRL
from swarm.droneClasses.droneRealism import (
    KF,
    MotorLagFilter,
    aerodynamic_drag_force_body_frame,
    ground_effect_extra_thrust,
)

def _camera_show_with_key(self):
    for i, frame in enumerate(self.postpocessed_frames):
        cv2.imshow(str(i), frame)
    return cv2.waitKey(1)


class DroneManualCTRL(DronePositionCTRL):
    CUSTOM_MAX_RPM = 27500
    CUSTOM_HOVER_RPM = 15146

    def __init__(self, drone_entity, dt: float = 0.01, start_z: float = 1.2):
        super().__init__(drone_entity, dt)

        drone_entity.camera_show = types.MethodType(_camera_show_with_key, drone_entity)

        self.max_rpm = self.CUSTOM_MAX_RPM
        self.hover_rpm = self.CUSTOM_HOVER_RPM
        self.hover_throttle = self.hover_rpm / self.max_rpm

        self.kp[0] = self.kp[1] = 0.10
        self.kd[0] = self.kd[1] = 0.0005
        self.kp[2] = 0.22
        self.kd[2] = 0.0022
        self.ki[2] = 0.09

        self.setpoint = np.array([0.0, 0.0, start_z, 0.0])
        self.move_step = 0.05
        self.vert_step = 0.05
        self.yaw_step = np.radians(3)
        self.min_z = 0.2

        self._motor_lag = MotorLagFilter(n_motors=4)
        self._prop_links = None
        self._body_link = None

    def set_propeller_rpm(self, rpms):
        cmd_rpm = np.clip(rpms * self.max_rpm, 0, self.max_rpm)
        actual_rpm = self._motor_lag.step(cmd_rpm, self.dt)
        self.drone.set_propellers_rpm(actual_rpm)

        if self._prop_links is None:
            self._prop_links = [self.drone.get_link(f"prop{i}_link") for i in range(4)]
            self._body_link = self.drone.get_link("base_link")

        height_m = float(self.drone.get_pos()[2])
        for link, rpm in zip(self._prop_links, actual_rpm):
            base_thrust = KF * rpm ** 2
            extra = ground_effect_extra_thrust(base_thrust, height_m)
            if extra > 0.0:
                link.apply_external_force(
                    force=[0.0, 0.0, extra],
                    ref=gs.link_ref_frame.link_COM,
                    local=True,
                )

        world_vel = self.drone.get_vel().numpy()
        body_vel = gu.inv_transform_by_quat(world_vel, self.drone.get_quat().numpy())
        drag_force = aerodynamic_drag_force_body_frame(body_vel)
        self._body_link.apply_external_force(
            force=list(drag_force),
            ref=gs.link_ref_frame.link_COM,
            local=True,
        )

    def handle_key(self, key: int):
        if key < 0:
            return
        yaw = self.setpoint[3]
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        right = np.array([np.sin(yaw), -np.cos(yaw)])
        key_char = chr(key & 0xFF).lower()

        if key_char == 'w':
            self.setpoint[:2] += forward * self.move_step

        elif key_char == 's':
            self.setpoint[:2] -= forward * self.move_step

        elif key_char == 'a':
            self.setpoint[:2] -= right * self.move_step

        elif key_char == 'd':
            self.setpoint[:2] += right * self.move_step

        elif key_char == 'r':
            self.setpoint[2] += self.vert_step

        elif key_char == 'f':
            self.setpoint[2] = max(self.min_z, self.setpoint[2] - self.vert_step)

        elif key_char == 'q':
            self.setpoint[3] += self.yaw_step

        elif key_char == 'e':
            self.setpoint[3] -= self.yaw_step

    def fly(self):
        self.position_control(self.setpoint)

import math

KF = 1.07e-8
PROP_RADIUS_M = 0.065

MOTOR_TAU_S = 0.02


class MotorLagFilter:
    def __init__(self, n_motors: int, tau_s: float = MOTOR_TAU_S):
        self.tau_s = tau_s
        self.rpm = [0.0] * n_motors

    def reset(self, rpm=0.0):
        self.rpm = [rpm] * len(self.rpm)

    def step(self, cmd_rpm, dt: float):
        alpha = 1.0 - math.exp(-dt / self.tau_s)
        self.rpm = [r + (c - r) * alpha for r, c in zip(self.rpm, cmd_rpm)]
        return self.rpm


Z_MIN_M = PROP_RADIUS_M / 3.0
Z_MAX_M = 4.0 * PROP_RADIUS_M


def ground_effect_extra_thrust(base_thrust_n: float, height_m: float) -> float:
    if height_m >= Z_MAX_M:
        return 0.0
    z = max(height_m, Z_MIN_M)
    ratio = (PROP_RADIUS_M / (4.0 * z)) ** 2
    augmentation = 1.0 / (1.0 - ratio) - 1.0
    return base_thrust_n * augmentation


AIR_DENSITY_KG_M3 = 1.225

_MOTOR_SPAN_X_M = 2 * 0.094 + 2 * PROP_RADIUS_M
_MOTOR_SPAN_Y_M = 2 * 0.074 + 2 * PROP_RADIUS_M
DRAG_AREA_XY_M2 = 0.07 * (_MOTOR_SPAN_X_M + _MOTOR_SPAN_Y_M) / 2.0
DRAG_AREA_Z_M2 = math.pi / 4.0 * _MOTOR_SPAN_X_M * _MOTOR_SPAN_Y_M

DRAG_COEFF_XY = 0.7
DRAG_COEFF_Z = 1.0


def aerodynamic_drag_force_body_frame(body_vel_xyz):
    vx, vy, vz = body_vel_xyz
    fx = -0.5 * AIR_DENSITY_KG_M3 * DRAG_COEFF_XY * DRAG_AREA_XY_M2 * vx * abs(vx)
    fy = -0.5 * AIR_DENSITY_KG_M3 * DRAG_COEFF_XY * DRAG_AREA_XY_M2 * vy * abs(vy)
    fz = -0.5 * AIR_DENSITY_KG_M3 * DRAG_COEFF_Z * DRAG_AREA_Z_M2 * vz * abs(vz)
    return (fx, fy, fz)

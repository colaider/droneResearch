import numpy as np
from collections import deque

class FusionKalmanFilter:
    def __init__(self, command_gain=0.4, process_var=(0.05, 0.05, 0.03, 0.01, 0.5, 0.5, 0.3, 1.0), accel_var=(0.8, 0.8, 0.8), camera_var=(1.3, 1.3, 1e6, 0.3), camera_staleness_rate=(0.5, 0.5, 0.0, 0.1, 2.0, 2.0, 0.0, 0.1), expected_cam_interval=1.0 / 30.0, history_seconds=2.0, dt_nominal=0.01):
        self.dim = 8
        self.k = command_gain
        self.x = np.zeros(self.dim)
        self.P = np.eye(self.dim)
        self.Q_rate = np.diag(process_var)
        self.Q_cam_stale = np.diag(camera_staleness_rate)
        self.R_accel = np.diag(accel_var)
        self.R_camera = np.diag(camera_var)
        self.expected_cam_interval = expected_cam_interval
        self._last_cam_id = None
        self._time_since_cam = 0.0
        self.gravity = np.array([0.0, 0.0, 9.81])

        self.H_accel = np.zeros((3, self.dim))
        self.H_accel[0, 4] = 1.0
        self.H_accel[1, 5] = 1.0
        self.H_accel[2, 6] = 1.0

        self.H_camera = np.zeros((4, self.dim))
        self.H_camera[0, 4] = 1.0
        self.H_camera[1, 5] = 1.0
        self.H_camera[2, 6] = 1.0
        self.H_camera[3, 7] = 1.0

        history_len = max(10, int(history_seconds / dt_nominal) + 10)
        self.history = deque(maxlen=history_len)
        self.now = 0.0

    def predict(self, dt, imu_accel_body=None, attitude=None, command=None):
        self.x[0] += self.x[4] * dt
        self.x[1] += self.x[5] * dt
        self.x[2] += self.x[6] * dt
        self.x[3] += self.x[7] * dt

        if imu_accel_body is not None and attitude is not None:
            R = self.rotation_matrix(attitude)
            accel_world = R @ np.asarray(imu_accel_body, float)[:3] - self.gravity
            self.x[4:7] += accel_world * dt

        elif command is not None:
            u = np.asarray(command, float)
            self.x[4:7] += self.k * (u[:3] - self.x[4:7]) * dt

        if command is not None:
            u = np.asarray(command, float)
            self.x[7] += self.k * (u[3] - self.x[7]) * dt

        F = np.eye(self.dim)
        F[0, 4] = dt
        F[1, 5] = dt
        F[2, 6] = dt
        F[3, 7] = dt
        self.P = F @ self.P @ F.T + self.Q_rate * dt

        self._time_since_cam += dt
        overdue = self._time_since_cam - self.expected_cam_interval

        if overdue > 0:
            effective_dt = min(dt, overdue)
            self.P += self.Q_cam_stale * effective_dt

    def _update(self, x, P, z, H, R):
        z = np.asarray(z, float)
        y = z - H @ x
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x_new = x + K @ y
        P_new = (np.eye(len(x)) - K @ H) @ P
        return x_new, P_new

    def update_accel(self, v):
        v = np.asarray(v, float)[:3]
        self.x, self.P = self._update(self.x, self.P, v, self.H_accel, self.R_accel)

    def update_camera(self, v):
        v = np.asarray(v, float)[:4]
        self.x, self.P = self._update(self.x, self.P, v, self.H_camera, self.R_camera)
        self._time_since_cam = 0.0

    def _snapshot(self, dt, imu_accel_body, attitude, command, v_accel):
        self.history.append({
            "t": self.now,
            "dt": dt,
            "imu_accel_body": None if imu_accel_body is None else np.asarray(imu_accel_body, float).copy(),
            "attitude":       None if attitude       is None else np.asarray(attitude, float).copy(),
            "command":        None if command        is None else np.asarray(command, float).copy(),
            "v_accel":        None if v_accel        is None else np.asarray(v_accel, float).copy(),
            "x_pre": self.x.copy(),
            "P_pre": self.P.copy(),
        })

    def update_camera_oosm(self, v_camera, t_measurement):
        if not self.history or t_measurement >= self.now:
            self.update_camera(v_camera)
            return

        if t_measurement < self.history[0]["t"]:
            lag = self.now - t_measurement
            R_inflated = self.R_camera + np.eye(4) * lag ** 2
            v = np.asarray(v_camera, float)[:4]
            self.x, self.P = self._update(self.x, self.P, v, self.H_camera, R_inflated)
            self._time_since_cam = 0.0
            return

        split_idx = 0
        for i, snap in enumerate(self.history):
            if snap["t"] >= t_measurement:
                split_idx = i
                break

        snap = self.history[split_idx]
        self.x = snap["x_pre"].copy()
        self.P = snap["P_pre"].copy()
        self.now = snap["t"]

        v = np.asarray(v_camera, float)[:4]
        self.x, self.P = self._update(self.x, self.P, v, self.H_camera, self.R_camera)

        replay = list(self.history)[split_idx:]
        self.history.clear()
        self._time_since_cam = 0.0

        for snap in replay:
            self._snapshot(
                dt=snap["dt"],
                imu_accel_body=snap["imu_accel_body"],
                attitude=snap["attitude"],
                command=snap["command"],
                v_accel=snap["v_accel"],
            )
            self.predict(
                dt=snap["dt"],
                imu_accel_body=snap["imu_accel_body"],
                attitude=snap["attitude"],
                command=snap["command"],
            )
            if snap["v_accel"] is not None:
                self.update_accel(snap["v_accel"])
            self.now += snap["dt"]

    def step(self, command, v_accel, dt, v_camera=None, camera_id=None, camera_timestamp=None, attitude=None):
        self._snapshot(
            dt=dt,
            imu_accel_body=v_accel,
            attitude=attitude,
            command=command,
            v_accel=v_accel,
        )

        self.predict(dt, imu_accel_body=v_accel, attitude=attitude, command=command)
        if v_accel is not None:
            self.update_accel(v_accel)
        self.now += dt

        if v_camera is not None and camera_id != self._last_cam_id:
            if camera_timestamp is None or camera_timestamp >= self.now:
                self.update_camera(v_camera)

            else:
                self.update_camera_oosm(v_camera, camera_timestamp)

            self._last_cam_id = camera_id

        return self.x.copy()

    def get(self):
        return self.x.copy()

    def get_position(self):
        return self.x[0:3].copy()

    def get_yaw(self):
        return float(self.x[3])

    def get_velocity(self):
        return self.x[4:7].copy()

    def get_yaw_rate(self):
        return float(self.x[7])

    def reset_position(self, p=None, yaw=None):
        if p is None:
            p = np.zeros(3)
        self.x[0:3] = np.asarray(p, float)
        if yaw is not None:
            self.x[3] = float(yaw)
        self.P[0:4, :] = 0.0
        self.P[:, 0:4] = 0.0
        self.P[0, 0] = self.P[1, 1] = self.P[2, 2] = 0.01
        self.P[3, 3] = 0.01

    def camera_is_stale(self):
        return self._time_since_cam > 2.0 * self.expected_cam_interval

    @staticmethod
    def rotation_matrix(attitude):
        roll, pitch, yaw = attitude
        cr, sr = np.cos(roll),  np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw),   np.sin(yaw)
        return np.array([
            [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
            [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
            [-sp,    cp*sr,             cp*cr           ]
        ])

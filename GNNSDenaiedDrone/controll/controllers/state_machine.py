import time

import numpy as np

class StateMachine:
    def __init__(self, sensors, controller, reader, altitude=0.0, warmup_steps=200, calib_samples=200, send=False, find_hover=False, hover_start=0.20, hover_ramp=0.03, hover_max=0.70, lift_alt=0.08, lift_hold=15):
        self.sensors = sensors
        self.controller = controller
        self.reader = reader
        self.altitude = altitude
        self.warmup_steps = warmup_steps
        self.calib_samples = calib_samples
        self.send = send

        self.find_hover = find_hover
        self.hover_start = hover_start
        self.hover_ramp = hover_ramp
        self.hover_max = hover_max
        self.lift_alt = lift_alt
        self.lift_hold = lift_hold
        self.hover_throttle = None

        self.stage = "WARMUP"
        self.setpoint = np.array([0.0, 0.0, altitude, 0.0])
        self.last_cmd = None
        self._i = 0

        self._hover_t0 = None
        self._ground_alt = 0.0
        self._throttle = 0.0
        self._lift_count = 0

    def step(self):
        if self.stage == "WARMUP":
            if self._i >= self.warmup_steps:
                self.sensors.start_calibration(self.calib_samples)
                self.stage = "CALIBRATE"

        elif self.stage == "CALIBRATE":
            if not self.sensors.is_calibrating():
                self.controller.reset()

                if self.find_hover:
                    self.stage = "FIND_HOVER"

                else:
                    self.setpoint = np.array([0.0, 0.0, self.altitude, 0.0])
                    self.stage = "HOVER"

        elif self.stage == "FIND_HOVER":
            self._step_find_hover()

        elif self.stage == "HOVER":
            self.last_cmd = self.controller.update(self.sensors, self.setpoint)
            if self.send:
                self.reader.send(self.last_cmd)

        elif self.stage == "DONE":
            self.last_cmd = np.array([0.0, 0.0, 0.0, 0.0])
            if self.send:
                self.reader.send(self.last_cmd)

        self._i += 1
        return self.stage

    def _step_find_hover(self):
        now = time.monotonic()

        if self._hover_t0 is None:
            self._hover_t0 = now
            self._ground_alt = self.sensors.get_baro_position()
            print(f"[FIND_HOVER] start: ground={self._ground_alt:+.2f} m, "
                  f"ramp {self.hover_ramp:.3f}/s from {self.hover_start:.2f} to {self.hover_max:.2f}",
                  flush=True)

        self._throttle = min(self.hover_max, self.hover_start + self.hover_ramp * (now - self._hover_t0))
        self.last_cmd = np.array([0.0, 0.0, 0.0, self._throttle])
        if self.send:
            self.reader.send(self.last_cmd)
        climb = self.sensors.get_baro_position() - self._ground_alt
        self._lift_count = self._lift_count + 1 if climb > self.lift_alt else 0

        if self._lift_count >= self.lift_hold:
            self.hover_throttle = self._throttle
            print(f"[FIND_HOVER] LIFT at throttle={self._throttle:.3f} (climb {climb:+.2f} m). "
                  f"Use hover_throttle ~ {self._throttle:.3f}. Cutting throttle.", flush=True)
            self._cut()

        elif self._throttle >= self.hover_max:
            print(f"[FIND_HOVER] reached max throttle {self.hover_max:.2f} with no lift "
                  f"(climb {climb:+.2f} m) -- aborting. Check props/arming or raise hover_max.",
                  flush=True)
            self._cut()

    def _cut(self):
        self.last_cmd = np.array([0.0, 0.0, 0.0, 0.0])
        if self.send:
            self.reader.send(self.last_cmd)
        self.stage = "DONE"

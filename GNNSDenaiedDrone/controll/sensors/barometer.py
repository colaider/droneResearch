class Barometer:
    def __init__(self, vel_ema=0.8):
        self.vel_ema = vel_ema
        self._offset = 0.0
        self._alt = 0.0
        self._vel = 0.0
        self._prev_alt = None
        self._calib = None

    def update(self, raw_altitude, dt):
        raw = float(raw_altitude)

        if self._calib is not None:
            self._accumulate_calibration(raw)
            return

        self._alt = raw - self._offset

        if self._prev_alt is not None and dt > 0:
            raw_vel = (self._alt - self._prev_alt) / dt
            b = self.vel_ema
            self._vel = b * self._vel + (1 - b) * raw_vel

        self._prev_alt = self._alt

    def start_calibration(self, n=400):
        self._calib = {"sum": 0.0, "count": 0, "n": int(n)}

    def _accumulate_calibration(self, raw):
        c = self._calib
        c["sum"] += raw
        c["count"] += 1
        if c["count"] < c["n"]:
            return
        self._offset = c["sum"] / c["count"]
        self._alt = 0.0
        self._vel = 0.0
        self._prev_alt = 0.0
        self._calib = None

    def is_calibrating(self):
        return self._calib is not None

    def get_altitude(self):
        return self._alt

    def get_velocity(self):
        return self._vel

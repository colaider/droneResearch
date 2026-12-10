from collections import deque
from threading import Lock

from sensors.IMU.imuSnapshot import IMUSnapshot

class IMUBridge:
    def __init__(self, capacity=50):
        self._snapshots = deque(maxlen=capacity)
        self._last_timestamp_ns = None
        self._lock = Lock()

    @property
    def snapshots(self):
        with self._lock:
            return tuple(self._snapshots)

    def closest(self, timestamp_ns, max_delta_ns=None):
        with self._lock:
            if not self._snapshots:
                return None
            snapshot = min(self._snapshots, key=lambda item: abs(item.timestamp_ns - timestamp_ns))
        if max_delta_ns is not None and abs(snapshot.timestamp_ns - timestamp_ns) > max_delta_ns:
            return None
        return snapshot

    def between(self, start_timestamp_ns, end_timestamp_ns):
        if end_timestamp_ns <= start_timestamp_ns:
            return ()
        with self._lock:
            return tuple(
                snapshot for snapshot in self._snapshots
                if start_timestamp_ns < snapshot.timestamp_ns <= end_timestamp_ns
            )

    def capture(self, imu, timestamp_ns):
        if timestamp_ns is None:
            return None
        snapshot = IMUSnapshot.from_imu(imu, timestamp_ns)
        with self._lock:
            if snapshot.timestamp_ns == self._last_timestamp_ns:
                return None
            self._snapshots.append(snapshot)
            self._last_timestamp_ns = snapshot.timestamp_ns
        return snapshot

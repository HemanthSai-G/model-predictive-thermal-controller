from collections import deque
from dataclasses import dataclass
import math
import numpy as np

VALID_FAULT_MODES = ("none", "open_circuit", "stuck_at", "drift", "spike")


@dataclass
class SensorParams:
    calibration_offset_c: float = 0.0
    noise_std_c: float = 0.25
    quantization_step_c: float = 0.25  # MAX31855KASA 0.25 C/LSB
    sampling_interval_s: float = 0.5
    moving_average_window: int = 3
    fault_mode: str = "none"
    fault_start_time_s: float = 300.0
    spike_amplitude_c: float = 45.0
    spike_duration_s: float = 2.0
    drift_rate_c_per_s: float = 0.05
    random_seed: int = 42


@dataclass
class SensorReading:
    timestamp_s: float
    measured_temp_c: float
    raw_temp_c: float
    fault_flag: str


def validate_sensor_params(p):
    if not math.isfinite(p.calibration_offset_c) or not math.isfinite(p.drift_rate_c_per_s):
        raise ValueError("offset and drift must be finite")
    if p.noise_std_c < 0 or p.quantization_step_c < 0 or p.sampling_interval_s <= 0:
        raise ValueError("invalid sensor noise, quantization or sampling interval")
    if p.moving_average_window < 1 or p.fault_start_time_s < 0:
        raise ValueError("invalid filter window or fault start time")
    if p.fault_mode not in VALID_FAULT_MODES:
        raise ValueError(f"bad fault mode: {p.fault_mode}")


class ThermocoupleSensor:
    def __init__(self, params):
        validate_sensor_params(params)
        self.params = SensorParams(**params.__dict__)
        self.reset()

    def reset(self):
        self._rng = np.random.default_rng(self.params.random_seed)
        self._buf = deque(maxlen=self.params.moving_average_window)
        self._last_t = None
        self._last_reading = None
        self._stuck_val = None

    def _quantize(self, val):
        q = self.params.quantization_step_c
        if q <= 0:
            return val
        return round(val / q) * q

    def read(self, actual_temp_c, timestamp_s):
        if self._last_t is not None and self._last_reading is not None:
            if (timestamp_s - self._last_t) < (self.params.sampling_interval_s - 1e-9):
                return SensorReading(timestamp_s, self._last_reading.measured_temp_c,
                                     self._last_reading.raw_temp_c, self._last_reading.fault_flag)

        noise = float(self._rng.normal(0.0, self.params.noise_std_c))
        raw = self._quantize(actual_temp_c + self.params.calibration_offset_c + noise)
        flag = "OK"

        active = self.params.fault_mode != "none" and timestamp_s >= self.params.fault_start_time_s
        if active:
            if self.params.fault_mode == "open_circuit":
                r = SensorReading(timestamp_s, float("nan"), float("nan"), "OPEN_CIRCUIT")
                self._last_t = timestamp_s
                self._last_reading = r
                return r
            elif self.params.fault_mode == "stuck_at":
                flag = "STUCK_AT"
                if self._stuck_val is None:
                    if self._last_reading is not None and math.isfinite(self._last_reading.raw_temp_c):
                        self._stuck_val = self._last_reading.raw_temp_c
                    else:
                        self._stuck_val = raw
                raw = self._stuck_val
            elif self.params.fault_mode == "drift":
                flag = "DRIFT"
                raw = self._quantize(raw + self.params.drift_rate_c_per_s * (timestamp_s - self.params.fault_start_time_s))
            elif self.params.fault_mode == "spike":
                if (timestamp_s - self.params.fault_start_time_s) <= self.params.spike_duration_s:
                    raw = self._quantize(raw + self.params.spike_amplitude_c)
                    r = SensorReading(timestamp_s, raw, raw, "SPIKE")
                    self._last_t = timestamp_s
                    self._last_reading = r
                    return r

        self._buf.append(raw)
        meas = float(np.mean(self._buf))
        r = SensorReading(timestamp_s, meas, raw, flag)
        self._last_t = timestamp_s
        self._last_reading = r
        return r

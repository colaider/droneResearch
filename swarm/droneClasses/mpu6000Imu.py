import math

DEG2RAD = math.pi / 180.0
G_TO_MS2 = 9.80665

GYRO_NOISE_DENSITY_DEG_S_RTHZ = 0.005
ACCEL_NOISE_DENSITY_UG_RTHZ = 400.0
GYRO_LF_NOISE_PP_DEG_S = 0.033
GYRO_ZRO_TOL_DEG_S = 20.0
ACCEL_OFFSET_TOL_G = 0.05


def compute_mpu6000_imu_noise(fs_hz: float = 100.0, calib_duration_s: float = 2.0, calib_odr_hz: float = 1000.0):
    dt = 1.0 / fs_hz

    gyro_noise_deg_s = GYRO_NOISE_DENSITY_DEG_S_RTHZ * math.sqrt(fs_hz / 2.0)
    gyro_noise_rad_s = gyro_noise_deg_s * DEG2RAD

    accel_noise_density_ms2_rthz = (ACCEL_NOISE_DENSITY_UG_RTHZ * 1e-6) * G_TO_MS2
    accel_noise_ms2 = accel_noise_density_ms2_rthz * math.sqrt(fs_hz / 2.0)

    n_calib_samples = calib_duration_s * calib_odr_hz
    gyro_noise_at_calib_odr_deg_s = GYRO_NOISE_DENSITY_DEG_S_RTHZ * math.sqrt(calib_odr_hz / 2.0)
    gyro_bias_deg_s = gyro_noise_at_calib_odr_deg_s / math.sqrt(n_calib_samples)
    gyro_bias_rad_s = gyro_bias_deg_s * DEG2RAD

    accel_noise_at_calib_odr_ms2 = accel_noise_density_ms2_rthz * math.sqrt(calib_odr_hz / 2.0)
    accel_bias_ms2 = accel_noise_at_calib_odr_ms2 / math.sqrt(n_calib_samples)

    gyro_lf_sigma_deg_s = GYRO_LF_NOISE_PP_DEG_S / 6.0
    gyro_walk_coeff_deg_s_rts = gyro_lf_sigma_deg_s / math.sqrt(10.0)
    gyro_random_walk_deg_s = gyro_walk_coeff_deg_s_rts * math.sqrt(dt)
    gyro_random_walk_rad_s = gyro_random_walk_deg_s * DEG2RAD

    lf_to_density_ratio_sqrt_hz = gyro_lf_sigma_deg_s / GYRO_NOISE_DENSITY_DEG_S_RTHZ
    accel_lf_sigma_ms2 = accel_noise_density_ms2_rthz * lf_to_density_ratio_sqrt_hz
    accel_walk_coeff_ms2_rts = accel_lf_sigma_ms2 / math.sqrt(10.0)
    accel_random_walk_ms2 = accel_walk_coeff_ms2_rts * math.sqrt(dt)

    return {
        "gyro_noise": (gyro_noise_rad_s,) * 3,
        "acc_noise": (accel_noise_ms2,) * 3,
        "gyro_bias": (gyro_bias_rad_s,) * 3,
        "acc_bias": (accel_bias_ms2,) * 3,
        "gyro_random_walk": (gyro_random_walk_rad_s,) * 3,
        "acc_random_walk": (accel_random_walk_ms2,) * 3,
    }

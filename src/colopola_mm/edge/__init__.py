"""Edge preprocessing, ARM NEON ctypes wrapper, and INA260 power telemetry."""

from .neon_wrapper import PolarNeonPreprocessor
from .pipeline import (
    RAW_36_STATES,
    STATES_M22,
    STATES_M22_M33,
    STATES_M22_M33_M44,
    load_all_36_raw_bgr_frames,
    load_red_channel_frames,
    run_from_raw_frames_dict,
    run_naive_36_fullres_f64,
    run_naive_36_raw_input,
    run_opt_4_downfirst_f32,
    run_opt_8_downfirst_f32,
    run_opt_8_fullres_f32,
)
from .power import INA260PowerMonitor, find_ina260_hwmon

__all__ = [
    "RAW_36_STATES",
    "STATES_M22",
    "STATES_M22_M33",
    "STATES_M22_M33_M44",
    "load_red_channel_frames",
    "load_all_36_raw_bgr_frames",
    "run_from_raw_frames_dict",
    "run_naive_36_fullres_f64",
    "run_naive_36_raw_input",
    "run_opt_8_fullres_f32",
    "run_opt_8_downfirst_f32",
    "run_opt_4_downfirst_f32",
    "PolarNeonPreprocessor",
    "INA260PowerMonitor",
    "find_ina260_hwmon",
]

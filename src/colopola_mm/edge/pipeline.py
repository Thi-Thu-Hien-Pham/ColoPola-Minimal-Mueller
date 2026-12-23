"""
Optimized 36-Polarized-Image -> Mueller Matrix Preprocessing Pipelines.

Pure NumPy + OpenCV implementation so identical code executes on the Windows host
and on the Xilinx Kria KV260 (ARM Cortex-A53 aarch64).
"""

import os
import time
from typing import Callable, Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

RAW_36_STATES: Tuple[str, ...] = (
    "HH", "HL", "HM", "HP", "HR", "HV",
    "LH", "LL", "LM", "LP", "LR", "LV",
    "MH", "ML", "MM", "MP", "MR", "MV",
    "PH", "PL", "PM", "PP", "PR", "PV",
    "RH", "RL", "RM", "RP", "RR", "RV",
    "VH", "VL", "VM", "VP", "VR", "VV",
)

STATES_M22: Tuple[str, ...] = ("HH", "HV", "VH", "VV")
STATES_M22_M33: Tuple[str, ...] = ("HH", "HV", "VH", "VV", "PP", "PM", "MP", "MM")
STATES_M22_M33_M44: Tuple[str, ...] = (
    "HH", "HV", "VH", "VV",
    "PP", "PM", "MP", "MM",
    "RR", "RL", "LR", "LL",
)


def _find_state_path(sample_dir: str, state: str) -> str:
    for ext in (".png", ".tif", ".tiff", ".PNG", ".TIF", ".TIFF"):
        cand = os.path.join(sample_dir, state + ext)
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"Missing polarization state '{state}' in {sample_dir}")


def load_red_channel_frames(
    sample_dir: str,
    states: Iterable[str],
    target_hw: Optional[Tuple[int, int]] = None,
) -> Dict[str, np.ndarray]:
    """Load only the specified polarization states and extract the 633 nm red channel."""
    frames: Dict[str, np.ndarray] = {}
    for st in states:
        path = _find_state_path(sample_dir, st)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to read {path}")
        red = img[:, :, 2]
        if target_hw is not None and red.shape != target_hw:
            red = cv2.resize(red, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
        frames[st] = red
    return frames


def load_all_36_raw_bgr_frames(sample_dir: str) -> Dict[str, np.ndarray]:
    """Preload all 36 raw 900x900x3 BGR frames into memory (simulating camera DMA capture)."""
    frames: Dict[str, np.ndarray] = {}
    for st in RAW_36_STATES:
        path = _find_state_path(sample_dir, st)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to read {path}")
        frames[st] = img
    return frames


def _compute_all_16_mueller_f64(m: Dict[str, np.ndarray]) -> Tuple[np.ndarray, ...]:
    m11 = m["HH"] + m["HV"] + m["VH"] + m["VV"]
    m12 = m["HH"] + m["HV"] - m["VH"] - m["VV"]
    m13 = m["PH"] + m["PV"] - m["MH"] - m["MV"]
    m14 = m["RH"] + m["RV"] - m["LH"] - m["LV"]

    m21 = m["HH"] - m["HV"] + m["VH"] - m["VV"]
    m22 = m["HH"] - m["HV"] - m["VH"] + m["VV"]
    m23 = m["PH"] - m["PV"] - m["MH"] + m["MV"]
    m24 = m["RH"] - m["RV"] - m["LH"] + m["LV"]

    m31 = m["HP"] - m["HM"] + m["VP"] - m["VM"]
    m32 = m["HP"] - m["HM"] - m["VP"] + m["VM"]
    m33 = m["PP"] - m["PM"] - m["MP"] + m["MM"]
    m34 = m["RP"] - m["RM"] - m["LP"] + m["LM"]

    m41 = m["HR"] - m["HL"] + m["VR"] - m["VL"]
    m42 = m["HR"] - m["HL"] - m["VR"] + m["VL"]
    m43 = m["PR"] - m["PL"] - m["MR"] + m["ML"]
    m44 = m["RR"] - m["RL"] - m["LR"] + m["LL"]
    return (
        m11, m12, m13, m14,
        m21, m22, m23, m24,
        m31, m32, m33, m34,
        m41, m42, m43, m44,
    )


def _minmax_u8_to_norm(arr: np.ndarray) -> np.ndarray:
    """Reproduce ColoPola per-image min-max scaling -> uint8 quantization -> [-1, 1] float32."""
    vmin = float(arr.min())
    vmax = float(arr.max())
    if vmax - vmin > 1e-8:
        scaled = (255.0 * (arr - vmin) / (vmax - vmin)).astype(np.uint8)
    else:
        scaled = np.zeros(arr.shape, dtype=np.uint8)
    return scaled


def _normalize_mueller_map(
    raw_elem: np.ndarray,
    m11_safe: np.ndarray,
    norm_mode: str,
    target_hw: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    norm_elem = raw_elem / m11_safe
    if norm_mode == "minmax":
        u8 = _minmax_u8_to_norm(norm_elem)
        if target_hw is not None and u8.shape != target_hw:
            u8 = cv2.resize(u8, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
        return (u8.astype(np.float32) / 255.0 - 0.5) * 2.0
    if norm_mode == "physical":
        phys = np.clip(norm_elem, -1.0, 1.0).astype(np.float32)
        if target_hw is not None and phys.shape != target_hw:
            phys = cv2.resize(phys, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
        return phys
    raise ValueError(f"Unknown norm_mode: {norm_mode}")


def _safe_m11_from_sum(m11: np.ndarray, eps: float = 1.0) -> np.ndarray:
    mask = m11 > 0.0
    fill = float(m11[mask].mean()) if np.any(mask) else eps
    return np.where(m11 <= 0.0, fill, m11)


def _compute_naive_36_fullres_f64_from_frames(
    raw_bgr: Dict[str, np.ndarray],
    target_hw: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    m_f64 = {st: raw_bgr[st][:, :, 2].astype(np.float64) for st in RAW_36_STATES}
    mueller = _compute_all_16_mueller_f64(m_f64)
    m11_raw = mueller[0]
    m11_safe = _safe_m11_from_sum(m11_raw)

    scaled_16 = [np.full_like(m11_raw, 255.0, dtype=np.float64)]
    for x in range(1, 16):
        norm_elem = mueller[x] / m11_safe
        vmin = float(np.min(norm_elem))
        vmax = float(np.max(norm_elem))
        if vmax - vmin > 1e-8:
            scaled = 255.0 * (norm_elem - vmin) / (vmax - vmin)
        else:
            scaled = np.zeros_like(norm_elem)
        scaled_16.append(scaled)

    # m22 is index 5 (row 1, col 1), m33 is index 10 (row 2, col 2)
    m22_u8 = cv2.resize(scaled_16[5].astype(np.uint8), (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
    m33_u8 = cv2.resize(scaled_16[10].astype(np.uint8), (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
    m22 = (m22_u8.astype(np.float32) / 255.0 - 0.5) * 2.0
    m33 = (m33_u8.astype(np.float32) / 255.0 - 0.5) * 2.0
    out = np.stack([m22, m33, m22], axis=0)[None, ...]
    return np.ascontiguousarray(out, dtype=np.float32)


def _compute_naive_36_raw_input_from_frames(
    raw_bgr: Dict[str, np.ndarray],
    target_hw: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    chans = np.empty((1, 36, target_hw[0], target_hw[1]), dtype=np.float32)
    for j, st in enumerate(RAW_36_STATES):
        red = raw_bgr[st][:, :, 2]
        if red.shape != target_hw:
            red = cv2.resize(red, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
        chans[0, j] = (red.astype(np.float32) / 255.0 - 0.5) * 2.0
    return chans


def _compute_opt_8_fullres_f32_from_frames(
    raw_bgr: Dict[str, np.ndarray],
    norm_mode: str = "minmax",
    target_hw: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    hh = raw_bgr["HH"][:, :, 2].astype(np.float32)
    hv = raw_bgr["HV"][:, :, 2].astype(np.float32)
    vh = raw_bgr["VH"][:, :, 2].astype(np.float32)
    vv = raw_bgr["VV"][:, :, 2].astype(np.float32)
    pp = raw_bgr["PP"][:, :, 2].astype(np.float32)
    pm = raw_bgr["PM"][:, :, 2].astype(np.float32)
    mp = raw_bgr["MP"][:, :, 2].astype(np.float32)
    mm = raw_bgr["MM"][:, :, 2].astype(np.float32)

    m11 = hh + hv + vh + vv
    m11_safe = _safe_m11_from_sum(m11)
    m22 = _normalize_mueller_map((hh - hv - vh + vv), m11_safe, norm_mode, target_hw=target_hw)
    m33 = _normalize_mueller_map((pp - pm - mp + mm), m11_safe, norm_mode, target_hw=target_hw)
    return np.ascontiguousarray(np.stack([m22, m33, m22], axis=0)[None, ...], dtype=np.float32)


def _compute_opt_8_downfirst_f32_from_frames(
    raw_bgr: Dict[str, np.ndarray],
    norm_mode: str = "minmax",
    target_hw: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    def prep(st: str) -> np.ndarray:
        red = raw_bgr[st][:, :, 2]
        if red.shape != target_hw:
            red = cv2.resize(red, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
        return red.astype(np.float32)

    hh, hv, vh, vv = prep("HH"), prep("HV"), prep("VH"), prep("VV")
    pp, pm, mp, mm = prep("PP"), prep("PM"), prep("MP"), prep("MM")

    m11 = hh + hv + vh + vv
    m11_safe = _safe_m11_from_sum(m11)
    m22 = _normalize_mueller_map((hh - hv - vh + vv), m11_safe, norm_mode, target_hw=None)
    m33 = _normalize_mueller_map((pp - pm - mp + mm), m11_safe, norm_mode, target_hw=None)
    return np.ascontiguousarray(np.stack([m22, m33, m22], axis=0)[None, ...], dtype=np.float32)


def _compute_opt_4_downfirst_f32_from_frames(
    raw_bgr: Dict[str, np.ndarray],
    norm_mode: str = "minmax",
    target_hw: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    def prep(st: str) -> np.ndarray:
        red = raw_bgr[st][:, :, 2]
        if red.shape != target_hw:
            red = cv2.resize(red, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
        return red.astype(np.float32)

    hh, hv, vh, vv = prep("HH"), prep("HV"), prep("VH"), prep("VV")
    m11 = hh + hv + vh + vv
    m11_safe = _safe_m11_from_sum(m11)
    m22 = _normalize_mueller_map((hh - hv - vh + vv), m11_safe, norm_mode, target_hw=None)
    return np.ascontiguousarray(np.stack([m22, m22, m22], axis=0)[None, ...], dtype=np.float32)


def _run_disk_pipeline(
    sample_dir: str,
    states: Tuple[str, ...],
    compute_fn: Callable[[Dict[str, np.ndarray]], np.ndarray],
) -> Tuple[np.ndarray, Dict[str, float]]:
    t0 = time.perf_counter()
    raw_bgr: Dict[str, np.ndarray] = {}
    for st in states:
        path = _find_state_path(sample_dir, st)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to read {path}")
        raw_bgr[st] = img
    t1 = time.perf_counter()
    tensor = compute_fn(raw_bgr)
    t2 = time.perf_counter()
    return tensor, {
        "n_frames_loaded": len(states),
        "t_io_ms": (t1 - t0) * 1000.0,
        "t_compute_ms": (t2 - t1) * 1000.0,
        "t_total_ms": (t2 - t0) * 1000.0,
    }


def run_naive_36_fullres_f64(sample_dir: str) -> Tuple[np.ndarray, Dict[str, float]]:
    return _run_disk_pipeline(sample_dir, RAW_36_STATES, _compute_naive_36_fullres_f64_from_frames)


def run_naive_36_raw_input(sample_dir: str) -> Tuple[np.ndarray, Dict[str, float]]:
    return _run_disk_pipeline(sample_dir, RAW_36_STATES, _compute_naive_36_raw_input_from_frames)


def run_opt_8_fullres_f32(sample_dir: str, norm_mode: str = "minmax") -> Tuple[np.ndarray, Dict[str, float]]:
    return _run_disk_pipeline(
        sample_dir,
        STATES_M22_M33,
        lambda frames: _compute_opt_8_fullres_f32_from_frames(frames, norm_mode=norm_mode),
    )


def run_opt_8_downfirst_f32(sample_dir: str, norm_mode: str = "minmax") -> Tuple[np.ndarray, Dict[str, float]]:
    return _run_disk_pipeline(
        sample_dir,
        STATES_M22_M33,
        lambda frames: _compute_opt_8_downfirst_f32_from_frames(frames, norm_mode=norm_mode),
    )


def run_opt_4_downfirst_f32(sample_dir: str, norm_mode: str = "minmax") -> Tuple[np.ndarray, Dict[str, float]]:
    return _run_disk_pipeline(
        sample_dir,
        STATES_M22,
        lambda frames: _compute_opt_4_downfirst_f32_from_frames(frames, norm_mode=norm_mode),
    )


def run_from_raw_frames_dict(
    raw_bgr: Dict[str, np.ndarray],
    mode: str,
    norm_mode: str = "minmax",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run any pipeline directly on pre-captured 36-frame RAM dictionary (simulating live camera DMA)."""
    t0 = time.perf_counter()
    if mode == "naive_36_fullres_f64":
        tensor = _compute_naive_36_fullres_f64_from_frames(raw_bgr)
        n_used = 36
    elif mode == "naive_36_raw_input":
        tensor = _compute_naive_36_raw_input_from_frames(raw_bgr)
        n_used = 36
    elif mode == "opt_8_fullres_f32":
        tensor = _compute_opt_8_fullres_f32_from_frames(raw_bgr, norm_mode=norm_mode)
        n_used = 8
    elif mode == "opt_8_downfirst_f32":
        tensor = _compute_opt_8_downfirst_f32_from_frames(raw_bgr, norm_mode=norm_mode)
        n_used = 8
    elif mode == "opt_4_downfirst_f32":
        tensor = _compute_opt_4_downfirst_f32_from_frames(raw_bgr, norm_mode=norm_mode)
        n_used = 4
    else:
        raise ValueError(f"Unknown pipeline mode: {mode}")
    t1 = time.perf_counter()
    return tensor, {
        "n_frames_loaded": n_used,
        "t_io_ms": 0.0,
        "t_compute_ms": (t1 - t0) * 1000.0,
        "t_total_ms": (t1 - t0) * 1000.0,
    }

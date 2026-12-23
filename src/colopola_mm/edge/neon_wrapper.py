"""
Python ctypes wrapper around compiled `libpolar_neon.so` (C++17 + ARM NEON).

Supports both:
- `run_nchw_f32`: `(1, 3, 224, 224) float32` for ARM CPU ONNX Runtime
- `run_nhwc_i8`: `(1, 224, 224, 3) int8` directly for Xilinx Vitis AI `vart.Runner` DPU
"""

import ctypes
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np

STATES_8 = ("HH", "HV", "VH", "VV", "PP", "PM", "MP", "MM")
STATES_4 = ("HH", "HV", "VH", "VV")


class PolarNeonPreprocessor:
    """Zero-allocation ctypes wrapper for `libpolar_neon.so`."""

    def __init__(self, so_path: Optional[str] = None, dst_h: int = 224, dst_w: int = 224):
        if so_path is None:
            pkg_dir = os.path.abspath(os.path.dirname(__file__))
            repo_root = os.path.abspath(os.path.join(pkg_dir, "..", "..", ".."))
            cand_dirs = [
                os.path.join(repo_root, "edge", "cpp"),
                os.path.abspath(os.path.join(pkg_dir, "..")),
                pkg_dir,
                os.getcwd(),
                "/workspace",
            ]
            for d in cand_dirs:
                cand = os.path.join(d, "libpolar_neon.so")
                if os.path.exists(cand):
                    so_path = cand
                    break
        if so_path is None or not os.path.exists(so_path):
            raise FileNotFoundError(f"Could not find libpolar_neon.so (checked {so_path})")

        self.so_path = so_path
        self.dst_h = dst_h
        self.dst_w = dst_w
        self.lib = ctypes.CDLL(so_path)

        u8_ptr = ctypes.POINTER(ctypes.c_uint8)
        u8_ptr_ptr = ctypes.POINTER(u8_ptr)
        f32_ptr = ctypes.POINTER(ctypes.c_float)
        i8_ptr = ctypes.POINTER(ctypes.c_int8)

        self.lib.polar_preprocess_nchw_f32.argtypes = [
            u8_ptr_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32_ptr,
        ]
        self.lib.polar_preprocess_nchw_f32.restype = None

        self.lib.polar_preprocess_nhwc_i8.argtypes = [
            u8_ptr_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, i8_ptr,
        ]
        self.lib.polar_preprocess_nhwc_i8.restype = None

        self._ptrs_8 = (u8_ptr * 8)()
        self._ptrs_4 = (u8_ptr * 4)()
        self._out_nchw = np.empty((1, 3, dst_h, dst_w), dtype=np.float32)
        self._out_nhwc_i8 = np.empty((1, dst_h, dst_w, 3), dtype=np.int8)

    def _bind_ptrs(self, raw_bgr: Dict[str, np.ndarray], n_states: int) -> Tuple[ctypes.Array, int, int]:
        states = STATES_8 if n_states >= 8 else STATES_4
        ptrs = self._ptrs_8 if n_states >= 8 else self._ptrs_4
        first = raw_bgr[states[0]]
        src_h, src_w = int(first.shape[0]), int(first.shape[1])
        for i, st in enumerate(states):
            arr = raw_bgr[st]
            if not arr.flags["C_CONTIGUOUS"]:
                arr = np.ascontiguousarray(arr)
                raw_bgr[st] = arr
            ptrs[i] = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        return ptrs, src_h, src_w

    def run_nchw_f32(
        self,
        raw_bgr: Dict[str, np.ndarray],
        n_states: int = 8,
        norm_mode: str = "minmax",
        num_threads: int = 4,
        copy_out: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        ptrs, src_h, src_w = self._bind_ptrs(raw_bgr, n_states)
        mode_id = 0 if norm_mode == "minmax" else 1
        out = np.empty_like(self._out_nchw) if copy_out else self._out_nchw

        t0 = time.perf_counter()
        self.lib.polar_preprocess_nchw_f32(
            ptrs,
            int(n_states),
            src_h,
            src_w,
            self.dst_h,
            self.dst_w,
            mode_id,
            int(num_threads),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        t1 = time.perf_counter()
        return out, {
            "n_frames_loaded": 8 if n_states >= 8 else 4,
            "t_total_ms": (t1 - t0) * 1000.0,
        }

    def run_nhwc_i8(
        self,
        raw_bgr: Dict[str, np.ndarray],
        n_states: int = 8,
        norm_mode: str = "minmax",
        num_threads: int = 4,
        in_scale: float = 64.0,
        copy_out: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        ptrs, src_h, src_w = self._bind_ptrs(raw_bgr, n_states)
        mode_id = 0 if norm_mode == "minmax" else 1
        out = np.empty_like(self._out_nhwc_i8) if copy_out else self._out_nhwc_i8

        t0 = time.perf_counter()
        self.lib.polar_preprocess_nhwc_i8(
            ptrs,
            int(n_states),
            src_h,
            src_w,
            self.dst_h,
            self.dst_w,
            mode_id,
            int(num_threads),
            float(in_scale),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )
        t1 = time.perf_counter()
        return out, {
            "n_frames_loaded": 8 if n_states >= 8 else 4,
            "t_total_ms": (t1 - t0) * 1000.0,
        }

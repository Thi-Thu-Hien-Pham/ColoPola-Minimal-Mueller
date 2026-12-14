"""
8-State Linear Mueller Re-Inversion & Semi-Empirical Polarimetric Perturbation Utilities.
"""

from typing import Dict, List

import cv2
import numpy as np

from .mueller import MM_INDEX

LIN_8_STATES: List[str] = ["HH", "HV", "VH", "VV", "PP", "PM", "MP", "MM"]


def stokes_linear(theta_rad: float) -> np.ndarray:
    """Return ideal normalized linear Stokes vector [1, cos(2*theta), sin(2*theta), 0]."""
    c2 = np.cos(2.0 * theta_rad)
    s2 = np.sin(2.0 * theta_rad)
    return np.array([1.0, c2, s2, 0.0], dtype=np.float64)


def per_slice_minmax_scale(arr: np.ndarray) -> np.ndarray:
    """Scale `(N, C, H, W)` independently per slice and per channel to `[-1.0, +1.0]`."""
    out = np.empty_like(arr, dtype=np.float32)
    for i in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            sl = arr[i, c].astype(np.float32)
            mn, mx = float(sl.min()), float(sl.max())
            if mx - mn > 1e-8:
                out[i, c] = 2.0 * (sl - mn) / (mx - mn) - 1.0
            else:
                out[i, c] = 0.0
    return out


def verify_8state_analytical_parity(
    raw36_uint8: np.ndarray,
    phys15_f16: np.ndarray,
    raw_states: List[str],
) -> float:
    """Verify 8 linear frames {HH,HV,VH,VV,PP,PM,MP,MM} match full 36-state [m22, m33] identically."""
    idx = {s: raw_states.index(s) for s in LIN_8_STATES}
    r64 = raw36_uint8.astype(np.float64)
    m11 = r64[:, idx["HH"]] + r64[:, idx["HV"]] + r64[:, idx["VH"]] + r64[:, idx["VV"]]
    m22_raw = r64[:, idx["HH"]] - r64[:, idx["HV"]] - r64[:, idx["VH"]] + r64[:, idx["VV"]]
    m33_raw = r64[:, idx["PP"]] - r64[:, idx["PM"]] - r64[:, idx["MP"]] + r64[:, idx["MM"]]

    max_diff = 0.0
    for i in range(raw36_uint8.shape[0]):
        m11_i = m11[i]
        pos = m11_i[m11_i > 1.0]
        fill = float(pos.mean()) if pos.size > 0 else 1.0
        m11_safe = np.where(m11_i <= 1.0, fill, m11_i)
        m22_8 = np.clip(m22_raw[i] / m11_safe, -1.0, 1.0).astype(np.float16)
        m33_8 = np.clip(m33_raw[i] / m11_safe, -1.0, 1.0).astype(np.float16)
        d22 = float(np.max(np.abs(m22_8.astype(np.float32) - phys15_f16[i, MM_INDEX["m22"]].astype(np.float32))))
        d33 = float(np.max(np.abs(m33_8.astype(np.float32) - phys15_f16[i, MM_INDEX["m33"]].astype(np.float32))))
        max_diff = max(max_diff, d22, d33)
    return max_diff


def reconstruct_m22_m33_stretched_from_8_states(
    hh: np.ndarray,
    hv: np.ndarray,
    vh: np.ndarray,
    vv: np.ndarray,
    pp: np.ndarray,
    pm: np.ndarray,
    mp: np.ndarray,
    mm: np.ndarray,
) -> np.ndarray:
    """Reconstruct per-slice min-max stretched `[m22, m33]` in `[-1, 1]` from 8 linear intensity frames."""
    m11 = hh + hv + vh + vv
    m22_r = hh - hv - vh + vv
    m33_r = pp - pm - mp + mm
    out = np.empty((hh.shape[0], 2, hh.shape[1], hh.shape[2]), dtype=np.float32)
    for i in range(hh.shape[0]):
        m11_i = m11[i]
        pos = m11_i[m11_i > 1.0]
        fill = float(pos.mean()) if pos.size > 0 else 1.0
        m11_safe = np.where(m11_i <= 1.0, fill, m11_i)
        for c_idx, raw_c in enumerate((m22_r[i], m33_r[i])):
            norm_c = raw_c / m11_safe
            mn, mx = float(norm_c.min()), float(norm_c.max())
            if mx - mn > 1e-8:
                out[i, c_idx] = 2.0 * (norm_c - mn) / (mx - mn) - 1.0
            else:
                out[i, c_idx] = 0.0
    return out


def simulate_angle_misalignment_8_states(
    raw36_uint8: np.ndarray,
    raw_states: List[str],
    test_idx: np.ndarray,
    delta_deg: float,
) -> np.ndarray:
    """
    Synthesize 8 linear projections from the full 36-state Mueller tensor under a uniform
    polarizer/analyzer angular offset `delta_deg` (PSG `+delta_deg`, PSA `-delta_deg`).
    """
    r64 = raw36_uint8[test_idx].astype(np.float64)
    st = {s: r64[:, raw_states.index(s)] for s in raw_states}
    M = np.zeros((len(test_idx), 224, 224, 4, 4), dtype=np.float64)
    M[..., 0, 0] = st["HH"] + st["HV"] + st["VH"] + st["VV"]
    M[..., 0, 1] = st["HH"] + st["HV"] - st["VH"] - st["VV"]
    M[..., 0, 2] = st["PH"] + st["PV"] - st["MH"] - st["MV"]
    M[..., 0, 3] = st["RH"] + st["RV"] - st["LH"] - st["LV"]

    M[..., 1, 0] = st["HH"] - st["HV"] + st["VH"] - st["VV"]
    M[..., 1, 1] = st["HH"] - st["HV"] - st["VH"] + st["VV"]
    M[..., 1, 2] = st["PH"] - st["PV"] - st["MH"] + st["MV"]
    M[..., 1, 3] = st["RH"] - st["RV"] - st["LH"] + st["LV"]

    M[..., 2, 0] = st["HP"] - st["HM"] + st["VP"] - st["VM"]
    M[..., 2, 1] = st["HP"] - st["HM"] - st["VP"] + st["VM"]
    M[..., 2, 2] = st["PP"] - st["PM"] - st["MP"] + st["MM"]
    M[..., 2, 3] = st["RP"] - st["RM"] - st["LP"] + st["LM"]

    M[..., 3, 0] = st["HR"] - st["HL"] + st["VR"] - st["VL"]
    M[..., 3, 1] = st["HR"] - st["HL"] - st["VR"] + st["VL"]
    M[..., 3, 2] = st["PR"] - st["PL"] - st["MR"] + st["ML"]
    M[..., 3, 3] = st["RR"] - st["RL"] - st["LR"] + st["LL"]

    d_rad = np.deg2rad(delta_deg)
    angles = {"H": 0.0, "V": np.pi / 2.0, "P": np.pi / 4.0, "M": 3.0 * np.pi / 4.0}
    proj: Dict[str, np.ndarray] = {}
    for g_name, g_ang in angles.items():
        sg = stokes_linear(g_ang + d_rad)
        for a_name, a_ang in angles.items():
            if (g_name in ("H", "V") and a_name in ("H", "V")) or (g_name in ("P", "M") and a_name in ("P", "M")):
                sa = stokes_linear(a_ang - d_rad)
                val = np.einsum("a,nhwab,b->nhw", sa, M, sg) * 0.25
                proj[g_name + a_name] = np.clip(val, 0.0, None)

    return reconstruct_m22_m33_stretched_from_8_states(
        proj["HH"], proj["HV"], proj["VH"], proj["VV"],
        proj["PP"], proj["PM"], proj["MP"], proj["MM"],
    )


def invert_8state_to_224(
    hh: np.ndarray,
    hv: np.ndarray,
    vh: np.ndarray,
    vv: np.ndarray,
    pp: np.ndarray,
    pm: np.ndarray,
    mp: np.ndarray,
    mm: np.ndarray,
) -> np.ndarray:
    """Bit-exact ColoPola reconstruction of `[m22, m33]` at native resolution, resized to `224x224` in `[-1, 1]`."""
    m11 = hh + hv + vh + vv
    m22_r = hh - hv - vh + vv
    m33_r = pp - pm - mp + mm
    pos = m11[m11 > 0]
    m11_mean = float(pos.mean()) if pos.size > 0 else 1.0
    m11_safe = np.where(m11 == 0, m11_mean, m11)

    chans = []
    for raw_c in (m22_r, m33_r):
        norm_c = raw_c / m11_safe
        mn, mx = float(norm_c.min()), float(norm_c.max())
        if mx - mn > 1e-8:
            sc = (255.0 * (norm_c - mn) / (mx - mn)).astype(np.uint8)
        else:
            sc = np.zeros_like(norm_c, dtype=np.uint8)
        sc_224 = cv2.resize(sc, (224, 224), interpolation=cv2.INTER_AREA)
        chans.append((sc_224.astype(np.float32) / 255.0 - 0.5) / 0.5)
    return np.stack(chans, axis=0)


def angle_perturbed_8state_to_224(frames: Dict[str, np.ndarray], delta_deg: float) -> np.ndarray:
    """Evaluate native-resolution 8-state `[m22, m33]` reconstruction under angular misalignment `delta_deg`."""
    if delta_deg == 0.0:
        return invert_8state_to_224(
            frames["HH"], frames["HV"], frames["VH"], frames["VV"],
            frames["PP"], frames["PM"], frames["MP"], frames["MM"],
        )
    h, w = frames["HH"].shape
    M = np.zeros((h, w, 4, 4), dtype=np.float64)
    st = frames
    M[..., 0, 0] = st["HH"] + st["HV"] + st["VH"] + st["VV"]
    M[..., 0, 1] = st["HH"] + st["HV"] - st["VH"] - st["VV"]
    M[..., 0, 2] = st["PH"] + st["PV"] - st["MH"] - st["MV"]
    M[..., 0, 3] = st["RH"] + st["RV"] - st["LH"] - st["LV"]
    M[..., 1, 0] = st["HH"] - st["HV"] + st["VH"] - st["VV"]
    M[..., 1, 1] = st["HH"] - st["HV"] - st["VH"] + st["VV"]
    M[..., 1, 2] = st["PH"] - st["PV"] - st["MH"] + st["MV"]
    M[..., 1, 3] = st["RH"] - st["RV"] - st["LH"] + st["LV"]
    M[..., 2, 0] = st["HP"] - st["HM"] + st["VP"] - st["VM"]
    M[..., 2, 1] = st["HP"] - st["HM"] - st["VP"] + st["VM"]
    M[..., 2, 2] = st["PP"] - st["PM"] - st["MP"] + st["MM"]
    M[..., 2, 3] = st["RP"] - st["RM"] - st["LP"] + st["LM"]
    M[..., 3, 0] = st["HR"] - st["HL"] + st["VR"] - st["VL"]
    M[..., 3, 1] = st["HR"] - st["HL"] - st["VR"] + st["VL"]
    M[..., 3, 2] = st["PR"] - st["PL"] - st["MR"] + st["ML"]
    M[..., 3, 3] = st["RR"] - st["RL"] - st["LR"] + st["LL"]

    d_rad = np.deg2rad(delta_deg)
    angles = {"H": 0.0, "V": np.pi / 2.0, "P": np.pi / 4.0, "M": 3.0 * np.pi / 4.0}
    proj: Dict[str, np.ndarray] = {}
    for gn, ga in angles.items():
        sg = stokes_linear(ga + d_rad)
        for an, aa in angles.items():
            if (gn in ("H", "V") and an in ("H", "V")) or (gn in ("P", "M") and an in ("P", "M")):
                sa = stokes_linear(aa - d_rad)
                proj[gn + an] = np.clip(np.einsum("a,hwab,b->hw", sa, M, sg) * 0.25, 0.0, None)
    return invert_8state_to_224(
        proj["HH"], proj["HV"], proj["VH"], proj["VV"],
        proj["PP"], proj["PM"], proj["MP"], proj["MM"],
    )

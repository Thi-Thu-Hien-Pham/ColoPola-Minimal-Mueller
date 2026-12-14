"""
Mueller Matrix Inversion, Mueller Matrix Transformation (MMT), and Lu-Chipman Decomposition.

This module provides utilities for analyzing polarization-resolved imagery through the
Mueller matrix formalism. It includes routines for loading raw 36-state polarimetric data,
computing the 4x4 Mueller matrix elements, extracting scalar and spatial MMT parameters,
and performing the vectorized Lu-Chipman polar decomposition.
"""

import os
from typing import Dict, List

import cv2
import numpy as np

RAW_36_STATES: List[str] = [
    "HH", "HL", "HM", "HP", "HR", "HV",
    "LH", "LL", "LM", "LP", "LR", "LV",
    "MH", "ML", "MM", "MP", "MR", "MV",
    "PH", "PL", "PM", "PP", "PR", "PV",
    "RH", "RL", "RM", "RP", "RR", "RV",
    "VH", "VL", "VM", "VP", "VR", "VV",
]

ALL_MM_ELEMENTS: List[str] = [
    "m12", "m13", "m14",
    "m21", "m22", "m23", "m24",
    "m31", "m32", "m33", "m34",
    "m41", "m42", "m43", "m44",
]

MM_INDEX: Dict[str, int] = {elem: idx for idx, elem in enumerate(ALL_MM_ELEMENTS)}


def load_sample_polarimetric_images(sample_folder: str) -> Dict[str, np.ndarray]:
    """
    Load 36 polarimetric images by their exact state name from a given folder.

    Args:
        sample_folder: Path to the directory containing the 36 raw state images.

    Returns:
        A dictionary mapping each state name to its corresponding single-channel image
        as a `np.float64` array.

    Raises:
        FileNotFoundError: If any of the expected 36 state images are missing.
        ValueError: If an image file is found but cannot be read by `cv2.imread`.
    """
    m: Dict[str, np.ndarray] = {}
    for var in RAW_36_STATES:
        img_path = None
        for ext in (".png", ".tif", ".tiff", ".PNG", ".TIF", ".TIFF"):
            candidate = os.path.join(sample_folder, var + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break

        if img_path is None:
            raise FileNotFoundError(f"Missing state image '{var}' in {sample_folder}")

        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Failed to read image at {img_path}")

        m[var] = img[..., 2].astype(np.float64)

    return m


def compute_mueller_elements(m: Dict[str, np.ndarray]) -> List[np.ndarray]:
    """
    Compute the 16 elements of the Mueller matrix from 36 polarization images.

    Args:
        m: Dictionary mapping state names (e.g., `"HH"`, `"VV"`) to single-channel
            `np.float64` images.

    Returns:
        A list of 16 `np.float64` arrays in row-major order:
        `[m11, m12, ..., m44]`.
    """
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

    return [
        m11, m12, m13, m14,
        m21, m22, m23, m24,
        m31, m32, m33, m34,
        m41, m42, m43, m44,
    ]


def compute_mmt_scalar_parameters(mueller_norm_avg: np.ndarray) -> Dict[str, float]:
    """
    Compute slice-averaged Mueller Matrix Transformation (MMT) scalar parameters
    from a 4x4 normalized mean Mueller matrix.

    Args:
        mueller_norm_avg: A `4x4` `np.ndarray` representing the spatially-averaged,
            normalized Mueller matrix (where `M[0, 0] == 1.0`).

    Returns:
        A dictionary of rounded scalar parameters:
        - `'A_anisotropy'`: Normalized anisotropy degree `A` in `[0, 1]`.
        - `'b_depolarization_factor'`: Linear depolarization retention factor `b`.
        - `'t_magnitude_anisotropy'`: Magnitude of linear anisotropy `t`.
        - `'G_degree_anisotropy'`: Degree of isotropy/anisotropy indicator `G` in `[0, 1]`.
        - `'Delta_depolarization_power'`: Diagonal depolarization power approximation in `[0, 1]`.
    """
    m22 = mueller_norm_avg[1, 1]
    m23 = mueller_norm_avg[1, 2]
    m32 = mueller_norm_avg[2, 1]
    m33 = mueller_norm_avg[2, 2]
    m44 = mueller_norm_avg[3, 3]

    b = (m22 + m33) / 2.0
    t = np.sqrt((m22 - m33) ** 2 + (m23 + m32) ** 2) / 2.0

    denom_a = (m22 + m33) ** 2 + (m22 - m33) ** 2 + (m23 + m32) ** 2
    if denom_a > 1e-8:
        num_a = 2.0 * (m22 + m33) * np.sqrt((m22 - m33) ** 2 + (m22 + m33) ** 2)
        A = float(np.clip(num_a / denom_a, 0.0, 1.0))
    else:
        A = 0.0

    denom_g = 2.0 * ((m23 ** 2 + m22 ** 2 + m33 ** 2 + m32 ** 2) ** 2)
    if denom_g > 1e-8:
        term_g = 1.0 - (2.0 * ((m22 * m33 - m23 * m32) ** 2) / denom_g)
        G = float(np.sqrt(max(0.0, term_g)))
    else:
        G = 0.0

    delta = float(1.0 - (abs(m22) + abs(m33) + abs(m44)) / 3.0)
    delta = float(np.clip(delta, 0.0, 1.0))

    return {
        "A_anisotropy": round(float(A), 4),
        "b_depolarization_factor": round(float(b), 4),
        "t_magnitude_anisotropy": round(float(t), 4),
        "G_degree_anisotropy": round(float(G), 4),
        "Delta_depolarization_power": round(float(delta), 4),
    }


def compute_mmt_maps(M_norm: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Vectorized Mueller Matrix Transformation (MMT) maps.

    Computes spatial maps of MMT scalar parameters directly from a normalized
    Mueller matrix volume (He et al., 2013; Sun et al., 2014).

    Args:
        M_norm: Array of shape `(..., 4, 4)` normalized by `m11`
            (`M_norm[..., 0, 0] == 1.0`).

    Returns:
        Dictionary with arrays of shape `(...)`:
        - `'Delta'`: MMT diagonal depolarization power approximation in `[0, 1]`.
        - `'b'`: Linear depolarization retention factor `(m22 + m33) / 2`.
        - `'t'`: Magnitude of linear anisotropy `0.5 * sqrt((m22 - m33)^2 + (m23 + m32)^2)`.
        - `'A'`: Normalized anisotropy degree `A` in `[0, 1]`.
        - `'G'`: Degree of isotropy/anisotropy indicator `G` in `[0, 1]`.
    """
    m22 = M_norm[..., 1, 1].astype(np.float64)
    m23 = M_norm[..., 1, 2].astype(np.float64)
    m32 = M_norm[..., 2, 1].astype(np.float64)
    m33 = M_norm[..., 2, 2].astype(np.float64)
    m44 = M_norm[..., 3, 3].astype(np.float64)

    b = 0.5 * (m22 + m33)
    t = 0.5 * np.sqrt((m22 - m33) ** 2 + (m23 + m32) ** 2)
    denom_a = (m22 + m33) ** 2 + (m22 - m33) ** 2 + (m23 + m32) ** 2
    num_a = 2.0 * (m22 + m33) * np.sqrt((m22 - m33) ** 2 + (m22 + m33) ** 2)
    A = np.where(denom_a > 1e-8, num_a / np.maximum(denom_a, 1e-8), 0.0)
    A = np.clip(A, 0.0, 1.0)

    denom_g = 2.0 * ((m23 ** 2 + m22 ** 2 + m33 ** 2 + m32 ** 2) ** 2)
    term_g = 1.0 - np.where(
        denom_g > 1e-8,
        2.0 * ((m22 * m33 - m23 * m32) ** 2) / np.maximum(denom_g, 1e-8),
        1.0,
    )
    G = np.sqrt(np.clip(term_g, 0.0, 1.0))

    Delta = np.clip(1.0 - (np.abs(m22) + np.abs(m33) + np.abs(m44)) / 3.0, 0.0, 1.0)
    return {
        "Delta": Delta.astype(np.float32),
        "b": np.clip(b, -1.0, 1.0).astype(np.float32),
        "t": np.clip(t, 0.0, 1.5).astype(np.float32),
        "A": A.astype(np.float32),
        "G": G.astype(np.float32),
    }


def lu_chipman_decompose_maps(M_norm: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Vectorized Lu-Chipman polar decomposition.

    Computes `M = M_Delta * M_R * M_D` safely over `(..., 4, 4)` normalized matrices
    (J. Opt. Soc. Am. A, 1996). Pixels whose raw diattenuation magnitude `||D|| >= 1.0`
    are radially rescaled to `0.999` and flagged in `'unphysical_mask'` to prevent NaNs.

    Args:
        M_norm: Array of shape `(..., 4, 4)` normalized by `m11`.

    Returns:
        Dictionary with arrays of shape `(...)`:
        - `'Delta_LC'`: Lu-Chipman depolarization power in `[0, 1]`.
        - `'R_LC'`: Total retardance in `[0, pi]` (radians).
        - `'D_LC'`: Diattenuation magnitude in `[0, 1]`.
        - `'unphysical_mask'`: Boolean mask where `||D|| >= 0.999`.
    """
    lead_shape = M_norm.shape[:-2]
    M_flat = M_norm.reshape(-1, 4, 4).astype(np.float64)
    N = M_flat.shape[0]

    D_vec_raw = M_flat[:, 0, 1:4]
    D_mag = np.linalg.norm(D_vec_raw, axis=-1)
    unphys_mask = D_mag >= 0.999
    scale_D = np.where(unphys_mask, 0.999 / np.maximum(D_mag, 1e-8), 1.0)
    D_vec = D_vec_raw * scale_D[:, None]
    D_sq = np.clip(np.sum(D_vec ** 2, axis=-1), 0.0, 0.9999 ** 2)
    m_D_scalar = np.sqrt(1.0 - D_sq)

    I3 = np.eye(3, dtype=np.float64)[None, :, :]
    outer_D = D_vec[:, :, None] * D_vec[:, None, :]
    denom = np.where(D_sq > 1e-12, D_sq, 1.0)
    coeff = np.where(D_sq > 1e-12, (1.0 - m_D_scalar) / denom, 0.5)
    m_D = m_D_scalar[:, None, None] * I3 + coeff[:, None, None] * outer_D

    P_vec = M_flat[:, 1:4, 0]
    m_sub = M_flat[:, 1:4, 1:4]
    P_outer_D = P_vec[:, :, None] * D_vec[:, None, :]
    inv_mD_sq = 1.0 / np.maximum(1.0 - D_sq, 1e-6)
    m_prime = inv_mD_sq[:, None, None] * np.matmul(m_sub - P_outer_D, m_D)

    U, S, Vt = np.linalg.svd(m_prime)
    UVt = np.matmul(U, Vt)
    det_UVt = np.linalg.det(UVt)
    signs = np.ones((N, 3), dtype=np.float64)
    signs[:, 2] = np.where(det_UVt < 0.0, -1.0, 1.0)
    U_signed = U * signs[:, None, :]
    m_R = np.matmul(U_signed, Vt)
    tr_mR = np.trace(m_R, axis1=-2, axis2=-1)
    R_LC = np.arccos(np.clip((tr_mR - 1.0) / 2.0, -1.0, 1.0))

    tr_mDelta = np.sum(S * signs, axis=-1)
    Delta_LC = np.clip(1.0 - np.abs(tr_mDelta) / 3.0, 0.0, 1.0)
    D_LC = np.clip(D_mag, 0.0, 1.0)

    return {
        "Delta_LC": Delta_LC.reshape(lead_shape).astype(np.float32),
        "R_LC": R_LC.reshape(lead_shape).astype(np.float32),
        "D_LC": D_LC.reshape(lead_shape).astype(np.float32),
        "unphysical_mask": unphys_mask.reshape(lead_shape),
    }

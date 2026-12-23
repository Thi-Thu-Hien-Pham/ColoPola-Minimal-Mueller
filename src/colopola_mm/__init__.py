"""
ColoPola Minimal Mueller Matrix Polarimetric Deep Learning Package.

Provides self-contained Mueller matrix inversion, physical polarimetric
decomposition (Lu-Chipman and MMT), channel-adaptation and vision architectures
(CNN, Vision Transformer, State-Space Mamba, and DPU-native DPUPolarNet),
edge preprocessing/power utilities for AMD Kria KV260, training utilities, and
statistical evaluation routines.
"""

__version__ = "2.0.0"

from .edge import (
    INA260PowerMonitor,
    PolarNeonPreprocessor,
    find_ina260_hwmon,
    load_all_36_raw_bgr_frames,
    load_red_channel_frames,
    run_from_raw_frames_dict,
    run_naive_36_fullres_f64,
    run_naive_36_raw_input,
    run_opt_4_downfirst_f32,
    run_opt_8_downfirst_f32,
    run_opt_8_fullres_f32,
)
from .evaluation import (
    bh_fdr,
    delong_roc_variance,
    delong_test,
    exact_mcnemar,
    holm_bonferroni,
    t_ci_95,
    wilson_ci,
)
from .models import (
    DPUPolarNet,
    DPUPolarNetConfig,
    DPUResBlock,
    ModelOutput,
    MuellerChannelAdapter,
    MuellerMambaClassifier,
    MuellerMambaClassifierConfig,
    PretrainedModelCache,
    adapt_conv_in_channels,
    build_backbone,
)
from .physics import (
    ALL_MM_ELEMENTS,
    MM_INDEX,
    RAW_36_STATES,
    angle_perturbed_8state_to_224,
    compute_mmt_maps,
    compute_mmt_scalar_parameters,
    compute_mueller_elements,
    invert_8state_to_224,
    load_sample_polarimetric_images,
    lu_chipman_decompose_maps,
    stokes_linear,
)

__all__ = [
    "__version__",
    "ALL_MM_ELEMENTS",
    "MM_INDEX",
    "RAW_36_STATES",
    "angle_perturbed_8state_to_224",
    "compute_mmt_maps",
    "compute_mmt_scalar_parameters",
    "compute_mueller_elements",
    "invert_8state_to_224",
    "load_sample_polarimetric_images",
    "lu_chipman_decompose_maps",
    "stokes_linear",
    "ModelOutput",
    "MuellerChannelAdapter",
    "DPUResBlock",
    "DPUPolarNetConfig",
    "DPUPolarNet",
    "MuellerMambaClassifier",
    "MuellerMambaClassifierConfig",
    "PretrainedModelCache",
    "adapt_conv_in_channels",
    "build_backbone",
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
    "bh_fdr",
    "delong_roc_variance",
    "delong_test",
    "exact_mcnemar",
    "holm_bonferroni",
    "t_ci_95",
    "wilson_ci",
]

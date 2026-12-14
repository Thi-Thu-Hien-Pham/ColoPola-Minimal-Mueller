"""
ColoPola Minimal Mueller Matrix Polarimetric Deep Learning Package.

Provides self-contained Mueller matrix inversion, physical polarimetric
decomposition (Lu-Chipman and MMT), channel-adaptation and vision architectures
(CNN, Vision Transformer, State-Space Mamba), training utilities, and
statistical evaluation routines.
"""

__version__ = "1.0.0"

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
from .models import (
    ModelOutput,
    MuellerChannelAdapter,
    MuellerMambaClassifier,
    MuellerMambaClassifierConfig,
    PretrainedModelCache,
    adapt_conv_in_channels,
    build_backbone,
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
    "MuellerMambaClassifier",
    "MuellerMambaClassifierConfig",
    "PretrainedModelCache",
    "adapt_conv_in_channels",
    "build_backbone",
    "bh_fdr",
    "delong_roc_variance",
    "delong_test",
    "exact_mcnemar",
    "holm_bonferroni",
    "t_ci_95",
    "wilson_ci",
]

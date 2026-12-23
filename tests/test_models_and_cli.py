"""Unit tests for polarimetric adapters, SS2D mixer, Stokes 8-state physics, and script CLIs."""

import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

from colopola_mm.models import (
    ExactSS2DMixer,
    MuellerChannelAdapter,
    MuellerMambaClassifier,
    MuellerMambaClassifierConfig,
    adapt_conv_in_channels,
)
from colopola_mm.physics import (
    angle_perturbed_8state_to_224,
    invert_8state_to_224,
    per_slice_minmax_scale,
    stokes_linear,
)


def test_mueller_channel_adapter_modes():
    x = torch.tensor([[[[0.2, -0.4]], [[0.6, 0.8]]]], dtype=torch.float32)  # (1, 2, 1, 2)

    cyc = MuellerChannelAdapter("cyclic_3")(x)
    assert cyc.shape == (1, 3, 1, 2)
    assert torch.allclose(cyc[:, 2], x[:, 0])

    zp = MuellerChannelAdapter("zero_pad")(x)
    assert zp.shape == (1, 3, 1, 2)
    assert torch.allclose(zp[:, 2], torch.zeros(1, 1, 2))

    op = MuellerChannelAdapter("ones_pad")(x)
    assert op.shape == (1, 3, 1, 2)
    assert torch.allclose(op[:, 2], torch.ones(1, 1, 2))

    ident = MuellerChannelAdapter("identity")(x)
    assert torch.allclose(ident, x)


def test_adapt_conv_in_channels_preserves_weight_sum():
    conv3 = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=True)
    conv2 = adapt_conv_in_channels(conv3, in_channels=2, preserve_variance=True)
    assert conv2.in_channels == 2
    assert conv2.weight.shape == (16, 2, 3, 3)

    conv15 = adapt_conv_in_channels(conv3, in_channels=15, preserve_variance=True)
    assert conv15.weight.shape == (16, 15, 3, 3)
    assert torch.allclose(conv15.weight.sum(dim=1), conv3.weight.sum(dim=1), atol=1e-5)


def test_exact_ss2d_and_mamba_classifier_forward():
    mixer = ExactSS2DMixer(channels=16, ckpt=False)
    x = torch.randn(2, 16, 8, 8)
    y = mixer(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    cfg = MuellerMambaClassifierConfig(in_channels=2, num_classes=2, stage_dims=(8, 16, 32, 64))
    clf = MuellerMambaClassifier(cfg)
    imgs = torch.randn(2, 2, 64, 64)
    labels = torch.tensor([0, 1], dtype=torch.long)
    out = clf(imgs, labels=labels)
    assert out.logits.shape == (2, 2)
    assert out.loss is not None and torch.isfinite(out.loss)


def test_stokes_and_8state_inversion():
    s_h = stokes_linear(0.0)
    assert np.allclose(s_h, [1.0, 1.0, 0.0, 0.0])

    rng = np.random.default_rng(7)
    frames = {k: rng.uniform(20.0, 220.0, size=(32, 32)) for k in ("HH", "HV", "VH", "VV", "PP", "PM", "MP", "MM")}
    out = invert_8state_to_224(
        frames["HH"], frames["HV"], frames["VH"], frames["VV"],
        frames["PP"], frames["PM"], frames["MP"], frames["MM"],
    )
    assert out.shape == (2, 224, 224)
    assert np.isfinite(out).all()
    assert out.min() >= -1.0001 and out.max() <= 1.0001

    full36 = {k: rng.uniform(20.0, 220.0, size=(32, 32)) for k in (
        "HH", "HL", "HM", "HP", "HR", "HV",
        "LH", "LL", "LM", "LP", "LR", "LV",
        "MH", "ML", "MM", "MP", "MR", "MV",
        "PH", "PL", "PM", "PP", "PR", "PV",
        "RH", "RL", "RM", "RP", "RR", "RV",
        "VH", "VL", "VM", "VP", "VR", "VV",
    )}
    pert = angle_perturbed_8state_to_224(full36, delta_deg=1.0)
    assert pert.shape == (2, 224, 224)
    assert np.isfinite(pert).all()

    arr = rng.uniform(-2.0, 5.0, size=(3, 2, 16, 16)).astype(np.float32)
    scaled = per_slice_minmax_scale(arr)
    assert np.allclose(scaled.min(axis=(2, 3)), -1.0, atol=1e-5)
    assert np.allclose(scaled.max(axis=(2, 3)), 1.0, atol=1e-5)


@pytest.mark.parametrize(
    "script_name",
    [
        "01_compute_mueller_matrices.py",
        "02_prepare_and_audit_data.py",
        "03_train_unified_5seed_benchmark.py",
        "04_train_ablation_controls.py",
        "05_train_groupkfold.py",
        "06_eval_native_robustness.py",
        "07_eval_statistical_tests.py",
        "08_eval_validation_and_error_audit.py",
        "09_train_and_export_edge_models.py",
        "10_requantize_onnx_int8.py",
    ],
)
def test_script_cli_help(script_name: str):
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / script_name
    res = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"{script_name} --help failed:\n{res.stderr}"

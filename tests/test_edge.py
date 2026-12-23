"""Unit tests for DPUPolarNet, edge preprocessing, power telemetry, results integrity, and repo hygiene."""

import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from colopola_mm.edge import (
    INA260PowerMonitor,
    RAW_36_STATES,
    run_from_raw_frames_dict,
)
from colopola_mm.models import DPUPolarNet, DPUPolarNetConfig

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_dpu_polar_net_architecture_and_forward():
    cfg = DPUPolarNetConfig(in_channels=3, num_classes=2)
    model = DPUPolarNet(cfg)
    assert sum(p.numel() for p in model.parameters()) == 773_730

    x = torch.randn(2, 3, 224, 224)
    logits = model.forward_logits(x)
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()

    labels = torch.tensor([0, 1], dtype=torch.long)
    out = model(x, labels=labels)
    assert out.logits.shape == (2, 2)
    assert out.loss is not None and torch.isfinite(out.loss)


@pytest.mark.parametrize(
    "mode,norm_mode,expected_shape",
    [
        ("naive_36_fullres_f64", "minmax", (1, 3, 224, 224)),
        ("naive_36_raw_input", "minmax", (1, 36, 224, 224)),
        ("opt_8_fullres_f32", "minmax", (1, 3, 224, 224)),
        ("opt_8_downfirst_f32", "minmax", (1, 3, 224, 224)),
        ("opt_8_downfirst_f32", "physical", (1, 3, 224, 224)),
        ("opt_4_downfirst_f32", "minmax", (1, 3, 224, 224)),
    ],
)
def test_edge_preprocessing_pipelines(mode: str, norm_mode: str, expected_shape: tuple):
    rng = np.random.default_rng(42)
    raw_bgr = {
        st: rng.integers(10, 240, size=(64, 64, 3), dtype=np.uint8)
        for st in RAW_36_STATES
    }
    tensor, meta = run_from_raw_frames_dict(raw_bgr, mode=mode, norm_mode=norm_mode)
    assert tensor.shape == expected_shape
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()
    assert tensor.min() >= -1.0001 and tensor.max() <= 1.0001
    assert "t_total_ms" in meta and meta["t_total_ms"] >= 0.0


def test_ina260_power_monitor_graceful_fallback():
    with INA260PowerMonitor(interval_s=0.01) as pm:
        _ = sum(range(1000))
    assert "elapsed_s" in pm.stats and pm.stats["elapsed_s"] >= 0.0
    assert "available" in pm.stats


def test_edge_benchmark_results_integrity():
    res_dir = REPO_ROOT / "edge" / "results"
    expected_files = [
        "kv260_cpu_e2e_bench.csv",
        "kv260_cpu_model_bench.csv",
        "kv260_cpu_preproc_bench.csv",
        "kv260_dpu_e2e_bench.csv",
        "kv260_dpu_ft_e2e_bench.csv",
        "kv260_dpu_ft_model_bench.csv",
        "kv260_dpu_model_bench.csv",
        "kv260_neon_e2e_bench.csv",
        "kv260_neon_preproc_bench.csv",
        "kv260_neon_verification.json",
        "kv260_system_info.json",
        "pc_3seed_summary.csv",
        "pc_3seed_training_runs.csv",
        "pc_model_summary.csv",
        "pc_model_summary_pertensor_naive.csv",
        "selected_10_raw_folders.json",
        "vai_fast_finetune_sim_summary.csv",
    ]
    for fn in expected_files:
        p = res_dir / fn
        assert p.exists(), f"Missing benchmark log: {p}"
        if fn.endswith(".csv"):
            assert len(pd.read_csv(p)) > 0
        else:
            assert json.loads(p.read_text(encoding="utf-8"))

    dpu_m = pd.read_csv(res_dir / "kv260_dpu_model_bench.csv").set_index("model_key")
    assert abs(100.0 * dpu_m.loc["resnet18_m22m33", "acc"] - 99.1304) < 0.01
    assert abs(100.0 * dpu_m.loc["dpu_polar_net_m22", "acc"] - 98.2609) < 0.01
    assert abs(100.0 * dpu_m.loc["mobilenetv2_m22m33", "acc"] - 57.3913) < 0.01

    dpu_e = pd.read_csv(res_dir / "kv260_dpu_e2e_bench.csv")
    r18 = dpu_e[(dpu_e.model_key == "resnet18_m22m33") & (dpu_e.execution_mode == "ps_neon_plus_pl_dpu_pipelined")].iloc[0]
    dp4 = dpu_e[(dpu_e.model_key == "dpu_polar_net_m22") & (dpu_e.execution_mode == "ps_neon_plus_pl_dpu_pipelined")].iloc[0]
    assert abs(r18.sustained_fps - 55.75) < 0.05 and abs(r18.energy_mj_per_sample - 124.79) < 0.05
    assert abs(dp4.sustained_fps - 91.66) < 0.05 and abs(dp4.energy_mj_per_sample - 66.07) < 0.05


@pytest.mark.parametrize(
    "script_name",
    [
        "benchmark_kv260_cpu.py",
        "benchmark_kv260_neon.py",
        "benchmark_kv260_dpu.py",
    ],
)
def test_kv260_benchmark_scripts_help(script_name: str):
    if script_name in ("benchmark_kv260_cpu.py", "benchmark_kv260_neon.py"):
        pytest.importorskip("onnxruntime")
    script_path = REPO_ROOT / "edge" / "kv260" / script_name
    res = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"{script_name} --help failed:\n{res.stderr}"


def test_no_personal_paths_or_private_ips():
    forbidden = ("hai49", "192.168.", "C:\\Users\\", "/mnt/c/", "from ag_models")
    text_exts = {".py", ".cpp", ".h", ".sh", ".md", ".toml", ".txt", ".json", ".csv"}
    offenders = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in ("__pycache__", ".pytest_cache", ".git") for part in path.parts):
            continue
        if path.name == "test_edge.py":
            continue
        if path.suffix.lower() not in text_exts and path.name != "Makefile":
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        for tok in forbidden:
            if tok in content:
                offenders.append((str(path.relative_to(REPO_ROOT)), tok))
    assert not offenders, f"Forbidden personal paths/IPs/imports found: {offenders}"

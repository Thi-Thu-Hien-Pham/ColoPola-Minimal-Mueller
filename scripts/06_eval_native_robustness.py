"""
Native-Resolution (900x900) 8-State Linear Re-Inversion & Semi-Empirical Noise/Angle Robustness.

Reconstructs [m22, m33] directly from native full-resolution raw linear frames in `--raw-dir`,
resizes to 224x224 with INTER_AREA, verifies bit-exact parity against cached Mueller maps,
and evaluates 5-seed DenseNet-121 [m22, m33] models under:
  (a) Gaussian sensor/shot noise (0%, 1%, 2%, 5%, 10% of full scale)
  (b) Polarizer/analyzer angular misalignment (0, +-0.5, +-1.0, +-2.0 deg)

Updates `ablation_controls_summary.json` (or writes `native_robustness_summary.json` if absent)
in `--output-dir`.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from colopola_mm.models import MuellerChannelAdapter, PretrainedModelCache  # noqa: E402
from colopola_mm.physics import (  # noqa: E402
    LIN_8_STATES,
    MM_INDEX,
    RAW_36_STATES,
    angle_perturbed_8state_to_224,
    invert_8state_to_224,
)
from colopola_mm.training import SEEDS, eval_m22_m33_checkpoints, train_and_eval_run  # noqa: E402


def load_native_sample(args):
    idx, rel_path, raw_dir = args
    rel_os = rel_path.replace("/", os.sep)
    frames = {}
    for st in RAW_36_STATES:
        p = None
        for ext in (".png", ".tif", ".tiff", ".PNG", ".TIF", ".TIFF"):
            cand = os.path.join(raw_dir, rel_os, st + ext)
            if os.path.exists(cand):
                p = cand
                break
        if p is None:
            raise FileNotFoundError(f"Missing {st} in {rel_path}")
        img = cv2.imread(p)
        if img is None:
            raise ValueError(f"Failed reading {p}")
        frames[st] = img[..., 2].astype(np.float64)
    return idx, frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate native-resolution 8-state parity and perturbations.")
    parser.add_argument("--raw-dir", type=str, default="data/raw", help="Raw 36-state full-resolution dataset directory")
    parser.add_argument("--cache-dir", type=str, default="cache/cache_224", help="Preprocessed .npy cache directory")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for output JSON summaries")
    parser.add_argument("--workers", type=int, default=8, help="Worker threads for loading native frames")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(args.cache_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    n_tr, n_va, _ = meta["n_train"], meta["n_valid"], meta["n_test"]
    labels_np = np.array(meta["labels"], dtype=np.int64)
    data_mm = np.load(os.path.join(args.cache_dir, "data_mm_uint8.npy"))
    m22_m33 = (data_mm[:, [MM_INDEX["m22"], MM_INDEX["m33"]]].astype(np.float32) / 255.0 - 0.5) / 0.5

    pretrained_cache = PretrainedModelCache(model_names=("DenseNet-121",)).state_dicts

    adapter = MuellerChannelAdapter(mode="cyclic_3", target_channels=3)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    X_tr = adapter(torch.from_numpy(m22_m33[:n_tr]).float()).to(device=device, dtype=amp_dt)
    y_tr = torch.from_numpy(labels_np[:n_tr]).to(device=device, dtype=torch.long)
    X_va = adapter(torch.from_numpy(m22_m33[n_tr : n_tr + n_va]).float()).to(device=device, dtype=amp_dt)
    y_va = torch.from_numpy(labels_np[n_tr : n_tr + n_va]).to(device=device, dtype=torch.long)
    y_va_np = labels_np[n_tr : n_tr + n_va]
    X_te = adapter(torch.from_numpy(m22_m33[n_tr + n_va :]).float()).to(device=device, dtype=torch.float32)
    y_te_np = labels_np[n_tr + n_va :]

    print("Training 5-seed DenseNet-121 [m22, m33]...", flush=True)
    weights_by_seed = {}
    for sd in SEEDS:
        rec, _, w = train_and_eval_run(
            "DenseNet-121", True, "Linear_Depol_Pair [m22, m33]", "Native_Robustness", 3, 2, sd,
            X_tr, y_tr, X_va, y_va, y_va_np, X_te, y_te_np, pretrained_cache, device,
        )
        weights_by_seed[sd] = w
        print(f"  seed {sd}: test_acc={rec['test_acc']*100:.2f}%", flush=True)

    print("Loading native full-resolution frames for test slices...", flush=True)
    te_paths = meta["ordered_paths"][n_tr + n_va :]
    native_test = [None] * len(te_paths)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        tasks = [(i, p, args.raw_dir) for i, p in enumerate(te_paths)]
        for idx, frames in ex.map(load_native_sample, tasks):
            native_test[idx] = frames
    print(f"Loaded {len(native_test)} native test slices in {time.time()-t0:.1f}s.", flush=True)

    x_clean_8 = np.stack([
        invert_8state_to_224(f["HH"], f["HV"], f["VH"], f["VV"], f["PP"], f["PM"], f["MP"], f["MM"])
        for f in native_test
    ], axis=0)
    diff_clean = float(np.max(np.abs(x_clean_8 - m22_m33[n_tr + n_va :])))
    print(f"[Native Parity] Max abs diff vs cached data_mm [m22, m33]: {diff_clean:.6e}", flush=True)

    rng = np.random.default_rng(2026)
    noise_results = []
    for sigma_rel in [0.0, 0.01, 0.02, 0.05, 0.10]:
        if sigma_rel == 0.0:
            x_cur = x_clean_8
        else:
            sigma = sigma_rel * 255.0
            imgs = []
            for f in native_test:
                noisy = {}
                for st in LIN_8_STATES:
                    arr = f[st]
                    n_arr = arr + rng.normal(0.0, sigma, size=arr.shape)
                    noisy[st] = np.clip(n_arr, 0.0, 255.0)
                imgs.append(invert_8state_to_224(
                    noisy["HH"], noisy["HV"], noisy["VH"], noisy["VV"],
                    noisy["PP"], noisy["PM"], noisy["MP"], noisy["MM"],
                ))
            x_cur = np.stack(imgs, axis=0)
        res = eval_m22_m33_checkpoints(weights_by_seed, x_cur, y_te_np, pretrained_cache, device)
        res["sigma_rel_pct"] = round(100.0 * sigma_rel, 1)
        noise_results.append(res)
        print(
            f"  [Native Noise sigma={res['sigma_rel_pct']:4.1f}%] Acc={res['acc_mean']*100:.2f}% +- "
            f"{res['acc_sd']*100:.2f}%, AUC={res['auc_mean']:.4f}",
            flush=True,
        )

    angle_results = []
    for deg in [0.0, 0.5, 1.0, 2.0, -0.5, -1.0, -2.0]:
        x_cur = np.stack([angle_perturbed_8state_to_224(f, deg) for f in native_test], axis=0)
        res = eval_m22_m33_checkpoints(weights_by_seed, x_cur, y_te_np, pretrained_cache, device)
        res["delta_theta_deg"] = deg
        angle_results.append(res)
        print(
            f"  [Native Angle dtheta={deg:+4.1f} deg] Acc={res['acc_mean']*100:.2f}% +- "
            f"{res['acc_sd']*100:.2f}%, AUC={res['auc_mean']:.4f}",
            flush=True,
        )

    ctrl_summary_path = os.path.join(args.output_dir, "ablation_controls_summary.json")
    if os.path.exists(ctrl_summary_path):
        with open(ctrl_summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        out_path = ctrl_summary_path
    else:
        summary = {}
        out_path = os.path.join(args.output_dir, "native_robustness_summary.json")

    summary["native_max_abs_diff_vs_data_mm"] = diff_clean
    summary["native_noise_robustness"] = noise_results
    summary["native_angle_robustness"] = angle_results
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved native robustness results to {out_path} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

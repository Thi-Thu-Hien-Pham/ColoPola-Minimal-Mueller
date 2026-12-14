"""
Controlled Ablation Experiments on Official ColoPola Splits.

Executes 45 supplementary training runs + noise/angle perturbation evaluations:
1. Preprocessing Parity Ablation (DenseNet-121, 10 runs):
   - Unstretched_Phys [m22, m33]: raw physical float32 M_ij/M_11 (no per-slice min-max stretching)
   - Stretched_LuChipman [Delta, R, D]: per-slice per-channel min-max stretched to [-1, +1]
2. Same-Architecture Pretrained vs. Scratch Ablation (30 runs):
   - DenseNet-121 (weights=None) & MambaOut-T (pretrained=False) on:
     Linear_Depol_Pair [m22, m33], Full_15_Mueller [m12..m44], ColoPola_Raw_36_States
3. Foreground Tissue Masking Control (DenseNet-121, 5 runs):
   - Masked_FG [m22, m33]: sets low-transmission border pixels (M11 < 5% of slice max) to 0.0
4. Direct 8-State/16-State Linear Re-Inversion & Semi-Empirical Noise/Angle Perturbations:
   - Evaluates 5-seed DenseNet-121 [m22, m33] under shot noise (0-10%) and polarizer angle errors (0 to +-2.0 deg).

Writes checkpoints to `--ckpt-dir` and outputs (`ablation_controls_all_runs.csv`,
`ablation_controls_predictions.json`, `ablation_controls_summary.json`) to `--output-dir`.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from colopola_mm.evaluation import delong_test, exact_mcnemar, wilson_ci  # noqa: E402
from colopola_mm.models import MuellerChannelAdapter, PretrainedModelCache  # noqa: E402
from colopola_mm.physics import (  # noqa: E402
    MM_INDEX,
    per_slice_minmax_scale,
    reconstruct_m22_m33_stretched_from_8_states,
    simulate_angle_misalignment_8_states,
    verify_8state_analytical_parity,
)
from colopola_mm.training import SEEDS, eval_m22_m33_checkpoints, train_and_eval_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled ablation and perturbation experiments.")
    parser.add_argument("--cache-dir", type=str, default="cache/cache_224", help="Preprocessed .npy cache directory")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for output CSV/JSON files")
    parser.add_argument("--ckpt-dir", type=str, default="outputs/checkpoints", help="Directory for reference checkpoints")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ablation controls on {device} (BF16 train, FP32 eval)", flush=True)

    with open(os.path.join(args.cache_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    n_tr, n_va, n_te = meta["n_train"], meta["n_valid"], meta["n_test"]
    splits_idx = {
        "train": np.arange(0, n_tr),
        "valid": np.arange(n_tr, n_tr + n_va),
        "test": np.arange(n_tr + n_va, n_tr + n_va + n_te),
    }
    labels_np = np.array(meta["labels"], dtype=np.int64)

    data_mm = np.load(os.path.join(args.cache_dir, "data_mm_uint8.npy"))
    raw36 = np.load(os.path.join(args.cache_dir, "raw36_uint8.npy"))
    phys15 = np.load(os.path.join(args.cache_dir, "phys15_f16.npy"))
    lc3 = np.load(os.path.join(args.cache_dir, "lc3_f32.npy"))

    max_8state_diff = verify_8state_analytical_parity(raw36, phys15, meta["raw_states"])
    print(f"[Parity] Max abs diff between 8-state linear vs 36-state [m22,m33]: {max_8state_diff:.6e}", flush=True)

    lc3_stretched = per_slice_minmax_scale(lc3)

    rs = meta["raw_states"]
    r64 = raw36.astype(np.float64)
    m11_raw = r64[:, rs.index("HH")] + r64[:, rs.index("HV")] + r64[:, rs.index("VH")] + r64[:, rs.index("VV")]
    m11_max = m11_raw.max(axis=(1, 2), keepdims=True)
    fg_mask = m11_raw >= (0.05 * m11_max)
    masked_fg_pct = 100.0 * float((~fg_mask).mean())
    print(f"[FG Mask] Mean masked background border pixels (M11 < 5% peak): {masked_fg_pct:.2f}%", flush=True)

    m22_m33_scaled = (data_mm[:, [MM_INDEX["m22"], MM_INDEX["m33"]]].astype(np.float32) / 255.0 - 0.5) / 0.5
    m22_m33_fg_masked = m22_m33_scaled.copy()
    for c in range(2):
        m22_m33_fg_masked[:, c] = np.where(fg_mask, m22_m33_fg_masked[:, c], 0.0)

    pretrained_cache = PretrainedModelCache(model_names=("DenseNet-121", "MambaOut-T")).state_dicts

    def to_gpu_splits(arr_f32: np.ndarray, adapter_mode: str) -> dict:
        adapter = MuellerChannelAdapter(mode=adapter_mode, target_channels=3)
        amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        def mk(idx, dt):
            t = adapter(torch.from_numpy(arr_f32[idx]).float())
            return t.to(device=device, dtype=dt)

        return {
            "X_tr": mk(splits_idx["train"], amp_dtype),
            "y_tr": torch.from_numpy(labels_np[splits_idx["train"]]).to(device=device, dtype=torch.long),
            "X_va": mk(splits_idx["valid"], amp_dtype),
            "y_va": torch.from_numpy(labels_np[splits_idx["valid"]]).to(device=device, dtype=torch.long),
            "y_va_np": labels_np[splits_idx["valid"]],
            "X_te": mk(splits_idx["test"], torch.float32),
            "y_te_np": labels_np[splits_idx["test"]],
        }

    mm15_scaled = (data_mm.astype(np.float32) / 255.0 - 0.5) / 0.5
    raw36_scaled = (raw36.astype(np.float32) / 255.0 - 0.5) / 0.5
    phys_m22_m33 = phys15[:, [MM_INDEX["m22"], MM_INDEX["m33"]]].astype(np.float32)

    datasets = {
        "data_mm_m22_m33": to_gpu_splits(m22_m33_scaled, "cyclic_3"),
        "data_mm_full15": to_gpu_splits(mm15_scaled, "identity"),
        "raw36": to_gpu_splits(raw36_scaled, "identity"),
        "unstretched_phys_m22_m33": to_gpu_splits(phys_m22_m33, "cyclic_3"),
        "stretched_lc3": to_gpu_splits(lc3_stretched, "identity"),
        "masked_fg_m22_m33": to_gpu_splits(m22_m33_fg_masked, "cyclic_3"),
    }

    all_records = []
    all_preds = {}

    tasks = [
        ("Preproc_Parity", "DenseNet-121", True, "Unstretched_Phys [m22, m33]", "unstretched_phys_m22_m33", 2, 3),
        ("Preproc_Parity", "DenseNet-121", True, "Stretched_LuChipman [Delta, R, D]", "stretched_lc3", 3, 3),
        ("FG_Masking", "DenseNet-121", True, "Masked_FG [m22, m33]", "masked_fg_m22_m33", 2, 3),
        ("Scratch_Control", "DenseNet-121", False, "Linear_Depol_Pair [m22, m33]", "data_mm_m22_m33", 2, 3),
        ("Scratch_Control", "DenseNet-121", False, "Full_15_Mueller [m12..m44]", "data_mm_full15", 15, 15),
        ("Scratch_Control", "DenseNet-121", False, "ColoPola_Raw_36_States", "raw36", 36, 36),
        ("Scratch_Control", "MambaOut-T", False, "Linear_Depol_Pair [m22, m33]", "data_mm_m22_m33", 2, 3),
        ("Scratch_Control", "MambaOut-T", False, "Full_15_Mueller [m12..m44]", "data_mm_full15", 15, 15),
        ("Scratch_Control", "MambaOut-T", False, "ColoPola_Raw_36_States", "raw36", 36, 36),
    ]

    run_idx = 0
    total_runs = len(tasks) * len(SEEDS)
    for cgroup, mname, pre, sname, dkey, raw_c, eff_c in tasks:
        gd = datasets[dkey]
        accs = []
        for sd in SEEDS:
            run_idx += 1
            rec, pp, _ = train_and_eval_run(
                mname, pre, sname, cgroup, eff_c, raw_c, sd,
                gd["X_tr"], gd["y_tr"], gd["X_va"], gd["y_va"], gd["y_va_np"],
                gd["X_te"], gd["y_te_np"], pretrained_cache, device,
            )
            all_records.append(rec)
            all_preds[f"{cgroup}||{mname}||pre={pre}||{sname}||{sd}"] = pp
            accs.append(rec["test_acc"])
        print(
            f"[{run_idx:2d}/{total_runs}] {cgroup:15s} | {mname:12s} | pre={str(pre):5s} | {sname:34s} | "
            f"Acc={100*np.mean(accs):.2f}% +- {100*np.std(accs, ddof=1):.2f}%",
            flush=True,
        )

    print("\nTraining 5-seed DenseNet-121 [m22, m33] & seed-42 Raw 36 reference checkpoints...", flush=True)
    m22_m33_weights = {}
    for sd in SEEDS:
        ckpt_p = os.path.join(args.ckpt_dir, f"densenet121_m22_m33_seed{sd}.pt") if sd == 42 else None
        gd = datasets["data_mm_m22_m33"]
        rec_ref, _, w = train_and_eval_run(
            "DenseNet-121", True, "Ref_Linear_Depol_Pair [m22, m33]", "Ref_8State", 3, 2, sd,
            gd["X_tr"], gd["y_tr"], gd["X_va"], gd["y_va"], gd["y_va_np"],
            gd["X_te"], gd["y_te_np"], pretrained_cache, device, save_ckpt_path=ckpt_p,
        )
        m22_m33_weights[sd] = w
    print(f"  Ref [m22, m33] seed 42 acc={rec_ref['test_acc']*100:.2f}%", flush=True)

    gd36 = datasets["raw36"]
    rec_raw42, _, _ = train_and_eval_run(
        "DenseNet-121", True, "Ref_Raw36", "Ref_Raw36", 36, 36, 42,
        gd36["X_tr"], gd36["y_tr"], gd36["X_va"], gd36["y_va"], gd36["y_va_np"],
        gd36["X_te"], gd36["y_te_np"], pretrained_cache, device,
        save_ckpt_path=os.path.join(args.ckpt_dir, "densenet121_raw36_seed42.pt"),
    )
    print(f"  Ref Raw 36 seed 42 acc={rec_raw42['test_acc']*100:.2f}%", flush=True)

    te_idx = splits_idx["test"]
    y_te_np = labels_np[te_idx]
    r_te = raw36[te_idx].astype(np.float64)
    idx_8 = {s: rs.index(s) for s in ["HH", "HV", "VH", "VV", "PP", "PM", "MP", "MM"]}

    noise_levels = [0.0, 0.01, 0.02, 0.05, 0.10]
    noise_results = []
    rng = np.random.default_rng(2026)
    for sigma_rel in noise_levels:
        if sigma_rel == 0.0:
            x_2ch = reconstruct_m22_m33_stretched_from_8_states(
                r_te[:, idx_8["HH"]], r_te[:, idx_8["HV"]], r_te[:, idx_8["VH"]], r_te[:, idx_8["VV"]],
                r_te[:, idx_8["PP"]], r_te[:, idx_8["PM"]], r_te[:, idx_8["MP"]], r_te[:, idx_8["MM"]],
            )
        else:
            def add_pg_noise(img):
                lam = np.clip(img, 0.0, 255.0)
                sigma = sigma_rel * 255.0
                noisy = lam + rng.normal(0.0, sigma * 0.5, size=lam.shape) + (
                    rng.poisson(np.clip(lam * (1.0 / max(sigma_rel, 1e-4)), 0.0, 1e6)) * max(sigma_rel, 1e-4) - lam
                ) * (sigma_rel * 5.0)
                return np.clip(noisy, 0.0, 255.0)

            x_2ch = reconstruct_m22_m33_stretched_from_8_states(
                add_pg_noise(r_te[:, idx_8["HH"]]), add_pg_noise(r_te[:, idx_8["HV"]]),
                add_pg_noise(r_te[:, idx_8["VH"]]), add_pg_noise(r_te[:, idx_8["VV"]]),
                add_pg_noise(r_te[:, idx_8["PP"]]), add_pg_noise(r_te[:, idx_8["PM"]]),
                add_pg_noise(r_te[:, idx_8["MP"]]), add_pg_noise(r_te[:, idx_8["MM"]]),
            )
        res = eval_m22_m33_checkpoints(m22_m33_weights, x_2ch, y_te_np, pretrained_cache, device)
        res["sigma_rel_pct"] = round(100.0 * sigma_rel, 1)
        noise_results.append(res)
        print(
            f"  [Noise sigma={res['sigma_rel_pct']:4.1f}%] Acc={res['acc_mean']*100:.2f}% +- {res['acc_sd']*100:.2f}%, "
            f"AUC={res['auc_mean']:.4f}",
            flush=True,
        )

    angle_levels = [0.0, 0.5, 1.0, 2.0, -0.5, -1.0, -2.0]
    angle_results = []
    for deg in angle_levels:
        x_2ch = simulate_angle_misalignment_8_states(raw36, rs, te_idx, deg)
        res = eval_m22_m33_checkpoints(m22_m33_weights, x_2ch, y_te_np, pretrained_cache, device)
        res["delta_theta_deg"] = deg
        angle_results.append(res)
        print(
            f"  [Angle dtheta={deg:+4.1f} deg] Acc={res['acc_mean']*100:.2f}% +- {res['acc_sd']*100:.2f}%, "
            f"AUC={res['auc_mean']:.4f}",
            flush=True,
        )

    df_ctrl = pd.DataFrame(all_records)
    df_ctrl.to_csv(os.path.join(args.output_dir, "ablation_controls_all_runs.csv"), index=False)
    with open(os.path.join(args.output_dir, "ablation_controls_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(all_preds, f, indent=2)

    summary_rows = []
    for (cg, mn, pre, sn), grp in df_ctrl.groupby(
        ["control_group", "model_name", "pretrained", "strategy_name"], sort=False
    ):
        acc_v = grp["test_acc"].values
        f1_v = grp["test_f1"].values
        auc_v = grp["test_auc"].values
        rec_v = grp["test_rec"].values
        spec_v = grp["test_spec"].values
        pooled_c, pooled_n = 0, 0
        for sd in SEEDS:
            pl = all_preds[f"{cg}||{mn}||pre={pre}||{sn}||{sd}"]
            pooled_c += int(np.sum(np.array(pl["targets"]) == np.array(pl["preds"])))
            pooled_n += len(pl["targets"])
        w_lo, w_hi = wilson_ci(pooled_c, pooled_n)
        summary_rows.append({
            "control_group": cg,
            "model_name": mn,
            "pretrained": bool(pre),
            "strategy_name": sn,
            "val_f1_mean": float(grp["val_best_f1"].mean()),
            "val_loss_mean": float(grp["val_best_loss"].mean()),
            "test_acc_mean": float(acc_v.mean()),
            "test_acc_sd": float(acc_v.std(ddof=1)),
            "test_sens_mean": float(rec_v.mean()),
            "test_spec_mean": float(spec_v.mean()),
            "test_f1_mean": float(f1_v.mean()),
            "test_f1_sd": float(f1_v.std(ddof=1)),
            "test_auc_mean": float(auc_v.mean()),
            "test_auc_sd": float(auc_v.std(ddof=1)),
            "wilson_ci95": [w_lo, w_hi],
            "mean_errors": float((grp["fp"] + grp["fn"]).mean()),
            "mean_fp": float(grp["fp"].mean()),
            "mean_fn": float(grp["fn"].mean()),
        })

    comparisons = []
    unified_csv = os.path.join(args.output_dir, "unified_5seed_all_runs.csv")
    unified_preds_path = os.path.join(args.output_dir, "unified_5seed_predictions.json")
    if os.path.exists(unified_csv) and os.path.exists(unified_preds_path):
        df_base = pd.read_csv(unified_csv)
        with open(unified_preds_path, "r", encoding="utf-8") as f:
            base_preds = json.load(f)

        def compare_ctrl_vs_base(cg, mn, pre, sn, base_mn, base_sn):
            sub_a = df_ctrl[
                (df_ctrl["control_group"] == cg)
                & (df_ctrl["model_name"] == mn)
                & (df_ctrl["pretrained"] == pre)
                & (df_ctrl["strategy_name"] == sn)
            ].sort_values("seed")
            sub_b = df_base[
                (df_base["model_name"] == base_mn) & (df_base["strategy_name"] == base_sn)
            ].sort_values("seed")
            t_p = (
                1.0
                if np.allclose(sub_a["test_acc"].values, sub_b["test_acc"].values)
                else float(stats.ttest_rel(sub_a["test_acc"].values, sub_b["test_acc"].values).pvalue)
            )
            t_all, pa_all, pb_all, pra_all, prb_all = [], [], [], [], []
            for sd in SEEDS:
                pa = all_preds[f"{cg}||{mn}||pre={pre}||{sn}||{sd}"]
                pb = base_preds[f"{base_mn}||{base_sn}||{sd}"]
                t_all.extend(pa["targets"])
                pa_all.extend(pa["preds"])
                pb_all.extend(pb["preds"])
                pra_all.extend(pa["probs"])
                prb_all.extend(pb["probs"])
            mcn = exact_mcnemar(np.array(t_all), np.array(pa_all), np.array(pb_all))
            _, _, dl_p = delong_test(np.array(t_all), np.array(pra_all), np.array(prb_all))
            return {
                "ctrl": f"{mn}(pre={pre})::{sn}",
                "baseline_ref": f"{base_mn}::{base_sn}",
                "ctrl_acc_pct": round(float(sub_a["test_acc"].mean() * 100), 2),
                "baseline_acc_pct": round(float(sub_b["test_acc"].mean() * 100), 2),
                "paired_t_p": t_p,
                "mcnemar": mcn,
                "delong_p": dl_p,
            }

        comparisons = [
            compare_ctrl_vs_base("Preproc_Parity", "DenseNet-121", True, "Unstretched_Phys [m22, m33]", "DenseNet-121", "Linear_Depol_Pair [m22, m33]"),
            compare_ctrl_vs_base("Preproc_Parity", "DenseNet-121", True, "Unstretched_Phys [m22, m33]", "DenseNet-121", "LuChipman_Triplet [Delta, R, D]"),
            compare_ctrl_vs_base("Preproc_Parity", "DenseNet-121", True, "Stretched_LuChipman [Delta, R, D]", "DenseNet-121", "Linear_Depol_Pair [m22, m33]"),
            compare_ctrl_vs_base("Preproc_Parity", "DenseNet-121", True, "Stretched_LuChipman [Delta, R, D]", "DenseNet-121", "LuChipman_Triplet [Delta, R, D]"),
            compare_ctrl_vs_base("FG_Masking", "DenseNet-121", True, "Masked_FG [m22, m33]", "DenseNet-121", "Linear_Depol_Pair [m22, m33]"),
            compare_ctrl_vs_base("FG_Masking", "DenseNet-121", True, "Masked_FG [m22, m33]", "DenseNet-121", "ColoPola_Raw_36_States"),
            compare_ctrl_vs_base("Scratch_Control", "DenseNet-121", False, "Linear_Depol_Pair [m22, m33]", "DenseNet-121", "Linear_Depol_Pair [m22, m33]"),
            compare_ctrl_vs_base("Scratch_Control", "DenseNet-121", False, "Full_15_Mueller [m12..m44]", "DenseNet-121", "Full_15_Mueller [m12..m44]"),
            compare_ctrl_vs_base("Scratch_Control", "DenseNet-121", False, "ColoPola_Raw_36_States", "DenseNet-121", "ColoPola_Raw_36_States"),
            compare_ctrl_vs_base("Scratch_Control", "MambaOut-T", False, "Linear_Depol_Pair [m22, m33]", "MambaOut-T", "Linear_Depol_Pair [m22, m33]"),
            compare_ctrl_vs_base("Scratch_Control", "MambaOut-T", False, "Full_15_Mueller [m12..m44]", "MambaOut-T", "Full_15_Mueller [m12..m44]"),
            compare_ctrl_vs_base("Scratch_Control", "MambaOut-T", False, "ColoPola_Raw_36_States", "MambaOut-T", "ColoPola_Raw_36_States"),
        ]
    else:
        print(
            "Note: unified_5seed_all_runs.csv not found in --output-dir; skipping baseline statistical comparisons.",
            flush=True,
        )

    out_summary = {
        "total_supplementary_gpu_runs": len(all_records),
        "elapsed_seconds": round(time.time() - t_start, 1),
        "fg_masked_border_pixels_pct": round(masked_fg_pct, 2),
        "eight_state_max_abs_diff": max_8state_diff,
        "summary_table": summary_rows,
        "statistical_comparisons": comparisons,
        "noise_robustness": noise_results,
        "angle_robustness": angle_results,
    }
    with open(os.path.join(args.output_dir, "ablation_controls_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)

    print(f"\nCompleted {len(all_records)} supplementary runs in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()

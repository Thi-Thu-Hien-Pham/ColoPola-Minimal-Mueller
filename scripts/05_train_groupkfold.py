"""
Specimen-Prefix Disjoint 5-Fold Nested StratifiedGroupKFold Control.

Evaluates whether the diagnostic hierarchy holds when all slices sharing a root
specimen prefix (`basename.split('.')[0]`) are strictly isolated across train,
validation, and held-out test folds.

Runs 5 strategies x 5 prefix-disjoint folds = 25 DenseNet-121 runs:
  1. Linear_Depol_Pair [m22, m33] (cyclic_3, 2 -> eff 3 ch)
  2. Cand_ZeroPadding [m22, m33, 0.0] (zero_pad, 2 -> eff 3 ch)
  3. Depolarization_Triplet [m22, m33, m44] (identity, 3 ch)
  4. ColoPola_Raw_36_States (identity, 36 ch)
  5. Full_15_Mueller [m12..m44] (identity, 15 ch)

Writes `groupkfold_all_folds.csv`, `groupkfold_predictions.json`, and
`groupkfold_summary.json` to `--output-dir`.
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
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from colopola_mm.evaluation import delong_test, exact_mcnemar, wilson_ci  # noqa: E402
from colopola_mm.models import MuellerChannelAdapter, PretrainedModelCache  # noqa: E402
from colopola_mm.physics import MM_INDEX  # noqa: E402
from colopola_mm.training import SEEDS, train_and_eval_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run specimen-prefix disjoint 5-fold StratifiedGroupKFold control.")
    parser.add_argument("--cache-dir", type=str, default="cache/cache_224", help="Preprocessed .npy cache directory")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for output CSV/JSON files")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running specimen-prefix disjoint 5-fold StratifiedGroupKFold on {device}", flush=True)

    with open(os.path.join(args.cache_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    paths = meta["ordered_paths"]
    labels_np = np.array(meta["labels"], dtype=np.int64)
    groups_np = np.array([os.path.basename(p).split(".")[0] for p in paths])
    n_total = len(paths)
    n_unique_groups = len(set(groups_np))
    print(f"Loaded N={n_total} slices across {n_unique_groups} unique specimen root prefixes.", flush=True)

    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for fold_id, (tr_val_idx, te_idx) in enumerate(outer_cv.split(np.zeros(n_total), labels_np, groups_np)):
        inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + fold_id)
        inner_splits = list(
            inner_cv.split(np.zeros(len(tr_val_idx)), labels_np[tr_val_idx], groups_np[tr_val_idx])
        )
        tr_rel, va_rel = inner_splits[0]
        tr_idx = tr_val_idx[tr_rel]
        va_idx = tr_val_idx[va_rel]

        g_tr = set(groups_np[tr_idx])
        g_va = set(groups_np[va_idx])
        g_te = set(groups_np[te_idx])
        assert len(g_tr & g_va) == 0, f"Fold {fold_id}: train/val prefix overlap!"
        assert len(g_tr & g_te) == 0, f"Fold {fold_id}: train/test prefix overlap!"
        assert len(g_va & g_te) == 0, f"Fold {fold_id}: val/test prefix overlap!"
        assert len(tr_idx) + len(va_idx) + len(te_idx) == n_total

        folds.append({
            "fold": fold_id,
            "seed": SEEDS[fold_id],
            "train_idx": tr_idx,
            "valid_idx": va_idx,
            "test_idx": te_idx,
            "n_train": int(len(tr_idx)),
            "n_valid": int(len(va_idx)),
            "n_test": int(len(te_idx)),
            "g_train": len(g_tr),
            "g_valid": len(g_va),
            "g_test": len(g_te),
        })
        print(
            f"  Fold {fold_id} (seed={SEEDS[fold_id]}): "
            f"tr={len(tr_idx)} ({len(g_tr)} grps), va={len(va_idx)} ({len(g_va)} grps), "
            f"te={len(te_idx)} ({len(g_te)} grps, norm={(labels_np[te_idx]==0).sum()}, canc={(labels_np[te_idx]==1).sum()})",
            flush=True,
        )

    data_mm = np.load(os.path.join(args.cache_dir, "data_mm_uint8.npy"))
    raw36 = np.load(os.path.join(args.cache_dir, "raw36_uint8.npy"))
    mm15_scaled = (data_mm.astype(np.float32) / 255.0 - 0.5) / 0.5
    raw36_scaled = (raw36.astype(np.float32) / 255.0 - 0.5) / 0.5
    m22_m33_scaled = mm15_scaled[:, [MM_INDEX["m22"], MM_INDEX["m33"]]]
    m22_m33_m44_scaled = mm15_scaled[:, [MM_INDEX["m22"], MM_INDEX["m33"], MM_INDEX["m44"]]]

    pretrained_cache = PretrainedModelCache(model_names=("DenseNet-121",)).state_dicts

    strategies = [
        ("Linear_Depol_Pair [m22, m33]", m22_m33_scaled, "cyclic_3", 2, 3),
        ("Cand_ZeroPadding [m22, m33, 0.0]", m22_m33_scaled, "zero_pad", 2, 3),
        ("Depolarization_Triplet [m22, m33, m44]", m22_m33_m44_scaled, "identity", 3, 3),
        ("ColoPola_Raw_36_States", raw36_scaled, "identity", 36, 36),
        ("Full_15_Mueller [m12..m44]", mm15_scaled, "identity", 15, 15),
    ]

    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    all_records = []
    oof_preds = {}

    run_i = 0
    total_runs = len(strategies) * len(folds)
    for s_name, arr_f32, adapter_mode, raw_c, eff_c in strategies:
        adapter = MuellerChannelAdapter(mode=adapter_mode, target_channels=3)
        x_full = adapter(torch.from_numpy(arr_f32).float())

        oof_targets = []
        oof_pred = []
        oof_prob = []
        fold_accs = []

        for fd in folds:
            run_i += 1
            tr_i, va_i, te_i = fd["train_idx"], fd["valid_idx"], fd["test_idx"]
            X_tr = x_full[tr_i].to(device=device, dtype=amp_dt)
            y_tr = torch.from_numpy(labels_np[tr_i]).to(device=device, dtype=torch.long)
            X_va = x_full[va_i].to(device=device, dtype=amp_dt)
            y_va = torch.from_numpy(labels_np[va_i]).to(device=device, dtype=torch.long)
            y_va_np = labels_np[va_i]
            X_te = x_full[te_i].to(device=device, dtype=torch.float32)
            y_te_np = labels_np[te_i]

            rec, pp, _ = train_and_eval_run(
                "DenseNet-121", True, s_name, f"GroupCV_Fold{fd['fold']}",
                eff_c, raw_c, fd["seed"],
                X_tr, y_tr, X_va, y_va, y_va_np, X_te, y_te_np,
                pretrained_cache, device,
            )
            rec["fold"] = fd["fold"]
            rec["n_test_fold"] = fd["n_test"]
            all_records.append(rec)
            oof_targets.extend(pp["targets"])
            oof_pred.extend(pp["preds"])
            oof_prob.extend(pp["probs"])
            fold_accs.append(rec["test_acc"])

        oof_preds[s_name] = {
            "targets": oof_targets,
            "preds": oof_pred,
            "probs": oof_prob,
        }
        print(
            f"[{run_i:2d}/{total_runs}] {s_name:40s} | 5-Fold Acc = "
            f"{100*np.mean(fold_accs):.2f}% +- {100*np.std(fold_accs, ddof=1):.2f}%",
            flush=True,
        )

    df_out = pd.DataFrame(all_records)
    df_out.to_csv(os.path.join(args.output_dir, "groupkfold_all_folds.csv"), index=False)
    with open(os.path.join(args.output_dir, "groupkfold_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(oof_preds, f, indent=2)

    summary_rows = []
    for s_name, _, _, raw_c, eff_c in strategies:
        grp = df_out[df_out["strategy_name"] == s_name].sort_values("fold")
        pl = oof_preds[s_name]
        t_arr = np.array(pl["targets"])
        p_arr = np.array(pl["preds"])
        assert len(t_arr) == n_total
        pooled_c = int(np.sum(t_arr == p_arr))
        w_lo, w_hi = wilson_ci(pooled_c, n_total)
        summary_rows.append({
            "strategy_name": s_name,
            "raw_channels": raw_c,
            "eff_channels": eff_c,
            "acc_mean": float(grp["test_acc"].mean()),
            "acc_sd": float(grp["test_acc"].std(ddof=1)),
            "sens_mean": float(grp["test_rec"].mean()),
            "sens_sd": float(grp["test_rec"].std(ddof=1)),
            "spec_mean": float(grp["test_spec"].mean()),
            "spec_sd": float(grp["test_spec"].std(ddof=1)),
            "f1_mean": float(grp["test_f1"].mean()),
            "f1_sd": float(grp["test_f1"].std(ddof=1)),
            "auc_mean": float(grp["test_auc"].mean()),
            "auc_sd": float(grp["test_auc"].std(ddof=1)),
            "oof_pooled_acc": float(pooled_c / n_total),
            "oof_total_errors": int(n_total - pooled_c),
            "oof_total_fp": int(grp["fp"].sum()),
            "oof_total_fn": int(grp["fn"].sum()),
            "oof_wilson_ci95": [w_lo, w_hi],
        })

    pairs = [
        ("Linear_Depol_Pair [m22, m33]", "ColoPola_Raw_36_States"),
        ("Cand_ZeroPadding [m22, m33, 0.0]", "ColoPola_Raw_36_States"),
        ("Depolarization_Triplet [m22, m33, m44]", "ColoPola_Raw_36_States"),
        ("Linear_Depol_Pair [m22, m33]", "Full_15_Mueller [m12..m44]"),
        ("Cand_ZeroPadding [m22, m33, 0.0]", "Full_15_Mueller [m12..m44]"),
        ("Depolarization_Triplet [m22, m33, m44]", "Full_15_Mueller [m12..m44]"),
    ]
    pairwise = []
    for sa, sb in pairs:
        ga = df_out[df_out["strategy_name"] == sa].sort_values("fold")
        gb = df_out[df_out["strategy_name"] == sb].sort_values("fold")
        t_p = (
            1.0
            if np.allclose(ga["test_acc"].values, gb["test_acc"].values)
            else float(stats.ttest_rel(ga["test_acc"].values, gb["test_acc"].values).pvalue)
        )
        pa, pb = oof_preds[sa], oof_preds[sb]
        mcn = exact_mcnemar(np.array(pa["targets"]), np.array(pa["preds"]), np.array(pb["preds"]))
        _, _, dl_p = delong_test(np.array(pa["targets"]), np.array(pa["probs"]), np.array(pb["probs"]))
        pairwise.append({
            "strategy_a": sa,
            "strategy_b": sb,
            "acc_a_pct": round(float(ga["test_acc"].mean() * 100), 2),
            "acc_b_pct": round(float(gb["test_acc"].mean() * 100), 2),
            "paired_t_p": t_p,
            "mcnemar": mcn,
            "delong_p": dl_p,
        })
        print(
            f"  {sa:38s} ({ga['test_acc'].mean()*100:.2f}%) vs {sb:26s} ({gb['test_acc'].mean()*100:.2f}%) | "
            f"McNemar p={mcn['p_mcnemar']:.4g} ({mcn['a_correct_b_wrong']}/{mcn['b_correct_a_wrong']}), "
            f"t_p={t_p:.4g}, DeLong_p={dl_p:.4g}",
            flush=True,
        )

    out_summary = {
        "n_total_slices": n_total,
        "n_unique_prefixes": n_unique_groups,
        "n_folds": 5,
        "total_gpu_runs": len(all_records),
        "elapsed_seconds": round(time.time() - t0, 1),
        "folds_meta": [{k: v for k, v in fd.items() if not k.endswith("_idx")} for fd in folds],
        "summary_table": summary_rows,
        "pairwise_tests": pairwise,
    }
    with open(os.path.join(args.output_dir, "groupkfold_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    print(f"Completed 25 GroupKFold runs in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

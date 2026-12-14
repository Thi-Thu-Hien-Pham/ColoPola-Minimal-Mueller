"""
Statistical Significance & Confidence Interval Analyzer for 5-Seed ColoPola Benchmark.

Reads from `--output-dir`:
- `unified_5seed_all_runs.csv`
- `unified_5seed_predictions.json`

Computes:
1. Per-model/strategy 5-seed mean +- SD and 95% Student-t confidence intervals (df=4).
2. Pooled 575-prediction (5 seeds x 115 test slices) exact Wilson 95% CI on Accuracy.
3. Paired two-sided t-test across 5 seeds, exact two-sided McNemar test on pooled
   per-sample discordant pairs, and exact DeLong test for ROC-AUC.
4. Writes comprehensive report to `unified_statistical_tests.json` in `--output-dir`.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from colopola_mm.evaluation import delong_test, exact_mcnemar, t_ci_95, wilson_ci  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute 5-seed CIs and paired hypothesis tests.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory containing benchmark outputs")
    args = parser.parse_args()

    df_all = pd.read_csv(os.path.join(args.output_dir, "unified_5seed_all_runs.csv"))
    with open(os.path.join(args.output_dir, "unified_5seed_predictions.json"), "r", encoding="utf-8") as f:
        preds_store = json.load(f)

    ci_summary = []
    for (m_name, s_name), grp in df_all.groupby(["model_name", "strategy_name"], sort=False):
        acc_vals = grp["test_acc"].values
        f1_vals = grp["test_f1"].values
        auc_vals = grp["test_auc"].values
        acc_lo, acc_hi = t_ci_95(acc_vals)
        f1_lo, f1_hi = t_ci_95(f1_vals)
        auc_lo, auc_hi = t_ci_95(auc_vals)

        seeds = sorted(grp["seed"].astype(int).tolist())
        pooled_correct = 0
        pooled_n = 0
        for sd in seeds:
            key = f"{m_name}||{s_name}||{sd}"
            pl = preds_store[key]
            t_arr = np.array(pl["targets"])
            p_arr = np.array(pl["preds"])
            pooled_correct += int(np.sum(t_arr == p_arr))
            pooled_n += len(t_arr)
        w_lo, w_hi = wilson_ci(pooled_correct, pooled_n)

        ci_summary.append({
            "model_name": m_name,
            "strategy_name": s_name,
            "n_seeds": len(seeds),
            "acc_mean": float(acc_vals.mean()),
            "acc_sd": float(acc_vals.std(ddof=1)),
            "acc_t_ci95": [acc_lo, acc_hi],
            "acc_wilson_ci95_pooled": [w_lo, w_hi],
            "pooled_errors": pooled_n - pooled_correct,
            "pooled_n": pooled_n,
            "f1_mean": float(f1_vals.mean()),
            "f1_sd": float(f1_vals.std(ddof=1)),
            "f1_t_ci95": [f1_lo, f1_hi],
            "auc_mean": float(auc_vals.mean()),
            "auc_sd": float(auc_vals.std(ddof=1)),
            "auc_t_ci95": [auc_lo, auc_hi],
        })

    comparisons = [
        ("DenseNet-121", "Linear_Depol_Pair [m22, m33]", "ColoPola_Raw_36_States"),
        ("DenseNet-121", "Depolarization_Triplet [m22, m33, m44]", "ColoPola_Raw_36_States"),
        ("DenseNet-121", "Depol_Retard_Triplet [m22, m33, m34]", "ColoPola_Raw_36_States"),
        ("DenseNet-121", "Synergistic_Triplet [m22, m13, m34]", "ColoPola_Raw_36_States"),
        ("DenseNet-121", "Single_m22", "ColoPola_Raw_36_States"),
        ("DenseNet-121", "Linear_Depol_Pair [m22, m33]", "Full_15_Mueller [m12..m44]"),
        ("DenseNet-121", "Depolarization_Triplet [m22, m33, m44]", "Full_15_Mueller [m12..m44]"),
        ("DenseNet-121", "Depol_Retard_Triplet [m22, m33, m34]", "Full_15_Mueller [m12..m44]"),
        ("DenseNet-121", "Depol_Retard_Triplet [m22, m33, m34]", "LuChipman_Triplet [Delta, R, D]"),
        ("DenseNet-121", "Depol_Retard_Triplet [m22, m33, m34]", "MMT_Triplet [Delta, b, t]"),
        ("DenseNet-121", "Depol_Retard_Triplet [m22, m33, m34]", "Single_m22"),
        ("DenseNet-121", "Linear_Depol_Pair [m22, m33]", "Single_m22"),
        ("DenseNet-121", "Cand_Retardance_m43 [m22, m33, m43]", "Cand_ZeroPadding [m22, m33, 0.0]"),
        ("DenseNet-121", "Depol_Retard_Triplet [m22, m33, m34]", "Cand_ZeroPadding [m22, m33, 0.0]"),
        ("Swin-T", "Single_m22", "ColoPola_Raw_36_States"),
        ("Swin-T", "Linear_Depol_Pair [m22, m33]", "ColoPola_Raw_36_States"),
        ("Swin-T", "Depol_Retard_Triplet [m22, m33, m34]", "Full_15_Mueller [m12..m44]"),
        ("DeiT-T", "Single_m22", "ColoPola_Raw_36_States"),
        ("DeiT-T", "Depol_Retard_Triplet [m22, m33, m34]", "ColoPola_Raw_36_States"),
        ("DeiT-T", "Depolarization_Triplet [m22, m33, m44]", "ColoPola_Raw_36_States"),
        ("DeiT-T", "Depolarization_Triplet [m22, m33, m44]", "Full_15_Mueller [m12..m44]"),
        ("MambaOut-T", "Single_m22", "ColoPola_Raw_36_States"),
        ("MambaOut-T", "Linear_Depol_Pair [m22, m33]", "ColoPola_Raw_36_States"),
        ("MambaOut-T", "Depolarization_Triplet [m22, m33, m44]", "ColoPola_Raw_36_States"),
        ("MambaOut-T", "Synergistic_Triplet [m22, m13, m34]", "ColoPola_Raw_36_States"),
        ("MambaOut-T", "Depol_Retard_Triplet [m22, m33, m34]", "ColoPola_Raw_36_States"),
        ("MambaOut-T", "Depolarization_Triplet [m22, m33, m44]", "Full_15_Mueller [m12..m44]"),
        ("MambaOut-T", "Depol_Retard_Triplet [m22, m33, m34]", "Full_15_Mueller [m12..m44]"),
        ("VisionMamba-SS2D", "Depol_Retard_Triplet [m22, m33, m34]", "ColoPola_Raw_36_States"),
        ("VisionMamba-SS2D", "Depol_Retard_Triplet [m22, m33, m34]", "Full_15_Mueller [m12..m44]"),
    ]

    pairwise_results = []
    for m_name, s_a, s_b in comparisons:
        sub_a = df_all[(df_all["model_name"] == m_name) & (df_all["strategy_name"] == s_a)].sort_values("seed")
        sub_b = df_all[(df_all["model_name"] == m_name) & (df_all["strategy_name"] == s_b)].sort_values("seed")
        if sub_a.empty or sub_b.empty:
            continue
        seeds = sub_a["seed"].astype(int).tolist()

        acc_diff = sub_a["test_acc"].values - sub_b["test_acc"].values
        f1_diff = sub_a["test_f1"].values - sub_b["test_f1"].values
        auc_diff = sub_a["test_auc"].values - sub_b["test_auc"].values

        t_acc_p = 1.0 if np.allclose(acc_diff, 0.0) else float(stats.ttest_rel(sub_a["test_acc"].values, sub_b["test_acc"].values).pvalue)
        t_f1_p = 1.0 if np.allclose(f1_diff, 0.0) else float(stats.ttest_rel(sub_a["test_f1"].values, sub_b["test_f1"].values).pvalue)
        t_auc_p = 1.0 if np.allclose(auc_diff, 0.0) else float(stats.ttest_rel(sub_a["test_auc"].values, sub_b["test_auc"].values).pvalue)

        t_all, pa_all, pb_all, pra_all, prb_all = [], [], [], [], []
        for sd in seeds:
            pa = preds_store[f"{m_name}||{s_a}||{sd}"]
            pb = preds_store[f"{m_name}||{s_b}||{sd}"]
            t_all.extend(pa["targets"])
            pa_all.extend(pa["preds"])
            pb_all.extend(pb["preds"])
            pra_all.extend(pa["probs"])
            prb_all.extend(pb["probs"])

        mcn = exact_mcnemar(np.array(t_all), np.array(pa_all), np.array(pb_all))
        auc1, auc2, dl_p = delong_test(np.array(t_all), np.array(pra_all), np.array(prb_all))

        row = {
            "model_name": m_name,
            "strategy_a": s_a,
            "strategy_b": s_b,
            "acc_a_mean": float(sub_a["test_acc"].mean()),
            "acc_b_mean": float(sub_b["test_acc"].mean()),
            "acc_diff_mean": float(acc_diff.mean()),
            "paired_t_p_acc": t_acc_p,
            "paired_t_p_f1": t_f1_p,
            "paired_t_p_auc": t_auc_p,
            "pooled_mcnemar": mcn,
            "pooled_delong": {"auc_a": auc1, "auc_b": auc2, "p_delong": dl_p},
        }
        pairwise_results.append(row)
        print(
            f"[{m_name:12s}] {s_a} ({row['acc_a_mean']*100:.2f}%) vs {s_b} ({row['acc_b_mean']*100:.2f}%): "
            f"dAcc={row['acc_diff_mean']*100:+.2f}pp, t_p={t_acc_p:.4f}, McNemar_p={mcn['p_mcnemar']:.4f} "
            f"({mcn['a_correct_b_wrong']}/{mcn['b_correct_a_wrong']}), DeLong_p={dl_p:.4f}",
            flush=True,
        )

    out_path = os.path.join(args.output_dir, "unified_statistical_tests.json")
    out = {"ci_summary": ci_summary, "pairwise_tests": pairwise_results}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved statistical tests to {out_path}!")


if __name__ == "__main__":
    main()

"""
Statistical Multiplicity, Validation-Ranking Concordance, and Slice-Level Error Audit.

Reads from `--output-dir` and `--cache-dir`:
- `unified_5seed_all_runs.csv`
- `unified_5seed_predictions.json`
- `unified_statistical_tests.json`
- `meta.json`, `phys15_f16.npy`, `raw36_uint8.npy`, `lc3_f32.npy`

Writes `validation_and_error_audit.json` to `--output-dir`.
"""

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from colopola_mm.evaluation import bh_fdr, holm_bonferroni  # noqa: E402
from colopola_mm.training import SEEDS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute validation ranking concordance, Holm-Bonferroni/BH-FDR corrections, and slice error audit."
    )
    parser.add_argument("--cache-dir", type=str, default="cache/cache_224", help="Preprocessed .npy cache directory")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory containing benchmark outputs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    df_all = pd.read_csv(os.path.join(args.output_dir, "unified_5seed_all_runs.csv"))
    with open(os.path.join(args.output_dir, "unified_5seed_predictions.json"), "r", encoding="utf-8") as f:
        preds_store = json.load(f)
    with open(os.path.join(args.output_dir, "unified_statistical_tests.json"), "r", encoding="utf-8") as f:
        stat_tests = json.load(f)
    with open(os.path.join(args.cache_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    dn = df_all[df_all["model_name"] == "DenseNet-121"].copy()
    val_rows = []
    for s_name, grp in dn.groupby("strategy_name", sort=False):
        val_rows.append({
            "strategy_name": s_name,
            "input_group": grp["input_group"].iloc[0],
            "val_f1_mean": float(grp["val_best_f1"].mean()),
            "val_f1_sd": float(grp["val_best_f1"].std(ddof=1)),
            "val_loss_mean": float(grp["val_best_loss"].mean()),
            "val_loss_sd": float(grp["val_best_loss"].std(ddof=1)),
            "test_acc_mean": float(grp["test_acc"].mean()),
            "test_acc_sd": float(grp["test_acc"].std(ddof=1)),
            "test_f1_mean": float(grp["test_f1"].mean()),
            "test_auc_mean": float(grp["test_auc"].mean()),
        })
    val_df = pd.DataFrame(val_rows).sort_values(
        ["val_f1_mean", "val_loss_mean"], ascending=[False, True]
    ).reset_index(drop=True)
    val_df["val_rank"] = np.arange(1, len(val_df) + 1)
    val_df["test_rank"] = val_df["test_acc_mean"].rank(ascending=False, method="min").astype(int)

    rho_loss, p_loss = stats.spearmanr(-val_df["val_loss_mean"], val_df["test_acc_mean"])
    rho_f1, p_f1 = stats.spearmanr(val_df["val_f1_mean"], val_df["test_acc_mean"])

    pw_list = stat_tests["pairwise_tests"]
    fam_a_pairs = [
        ("DenseNet-121", "Linear_Depol_Pair [m22, m33]", "ColoPola_Raw_36_States"),
        ("DenseNet-121", "Depolarization_Triplet [m22, m33, m44]", "ColoPola_Raw_36_States"),
        ("DenseNet-121", "Depol_Retard_Triplet [m22, m33, m34]", "ColoPola_Raw_36_States"),
        ("DenseNet-121", "Synergistic_Triplet [m22, m13, m34]", "ColoPola_Raw_36_States"),
        ("DenseNet-121", "Single_m22", "ColoPola_Raw_36_States"),
        ("DenseNet-121", "Linear_Depol_Pair [m22, m33]", "Full_15_Mueller [m12..m44]"),
        ("DenseNet-121", "Depolarization_Triplet [m22, m33, m44]", "Full_15_Mueller [m12..m44]"),
        ("DenseNet-121", "Depol_Retard_Triplet [m22, m33, m34]", "Full_15_Mueller [m12..m44]"),
    ]
    fam_b_pairs = [
        ("DenseNet-121", "Linear_Depol_Pair [m22, m33]", "ColoPola_Raw_36_States"),
        ("DenseNet-121", "Linear_Depol_Pair [m22, m33]", "Full_15_Mueller [m12..m44]"),
        ("MambaOut-T", "Depolarization_Triplet [m22, m33, m44]", "ColoPola_Raw_36_States"),
        ("MambaOut-T", "Depolarization_Triplet [m22, m33, m44]", "Full_15_Mueller [m12..m44]"),
        ("DeiT-T", "Depolarization_Triplet [m22, m33, m44]", "ColoPola_Raw_36_States"),
        ("DeiT-T", "Depolarization_Triplet [m22, m33, m44]", "Full_15_Mueller [m12..m44]"),
        ("Swin-T", "Single_m22", "ColoPola_Raw_36_States"),
    ]

    pw_lookup = {(r["model_name"], r["strategy_a"], r["strategy_b"]): r for r in pw_list}

    def adjust_family(pairs: List[tuple]) -> List[dict]:
        rows = []
        p_mc, p_t, p_dl = [], [], []
        for key in pairs:
            r = pw_lookup[key]
            p_mc.append(r["pooled_mcnemar"]["p_mcnemar"])
            p_t.append(r["paired_t_p_acc"])
            p_dl.append(r["pooled_delong"]["p_delong"])
            rows.append({
                "model_name": key[0],
                "strategy_a": key[1],
                "strategy_b": key[2],
                "acc_a_pct": round(r["acc_a_mean"] * 100, 2),
                "acc_b_pct": round(r["acc_b_mean"] * 100, 2),
                "p_mcnemar_raw": r["pooled_mcnemar"]["p_mcnemar"],
                "p_t_raw": r["paired_t_p_acc"],
                "p_delong_raw": r["pooled_delong"]["p_delong"],
            })
        hb_mc, fdr_mc = holm_bonferroni(p_mc), bh_fdr(p_mc)
        hb_t, fdr_t = holm_bonferroni(p_t), bh_fdr(p_t)
        hb_dl, fdr_dl = holm_bonferroni(p_dl), bh_fdr(p_dl)
        for i, row in enumerate(rows):
            row["p_mcnemar_holm"] = hb_mc[i]
            row["p_mcnemar_fdr"] = fdr_mc[i]
            row["p_t_holm"] = hb_t[i]
            row["p_t_fdr"] = fdr_t[i]
            row["p_delong_holm"] = hb_dl[i]
            row["p_delong_fdr"] = fdr_dl[i]
        return rows

    family_a_adj = adjust_family(fam_a_pairs)
    family_b_adj = adjust_family(fam_b_pairs)

    n_tr, n_va, n_te = meta["n_train"], meta["n_valid"], meta["n_test"]
    tr_paths = meta["ordered_paths"][:n_tr]
    va_paths = meta["ordered_paths"][n_tr : n_tr + n_va]
    te_paths = meta["ordered_paths"][n_tr + n_va :]

    def root_prefix(p: str) -> str:
        return os.path.basename(p).split(".")[0]

    tr_pref = set(root_prefix(p) for p in tr_paths)
    va_pref = set(root_prefix(p) for p in va_paths)
    te_pref = set(root_prefix(p) for p in te_paths)
    trva_pref = tr_pref | va_pref
    te_shared = [p for p in te_paths if root_prefix(p) in trva_pref]

    split_audit = {
        "n_train": n_tr,
        "n_valid": n_va,
        "n_test": n_te,
        "train_unique_prefixes": len(tr_pref),
        "valid_unique_prefixes": len(va_pref),
        "test_unique_prefixes": len(te_pref),
        "test_slices_sharing_prefix_with_train_or_val": len(te_shared),
        "test_slices_sharing_prefix_pct": round(100.0 * len(te_shared) / n_te, 2),
        "test_unique_prefixes_overlapping_train_or_val": len(te_pref & trva_pref),
    }

    phys15 = np.load(os.path.join(args.cache_dir, "phys15_f16.npy"), mmap_mode="r")
    raw36 = np.load(os.path.join(args.cache_dir, "raw36_uint8.npy"), mmap_mode="r")
    lc3 = np.load(os.path.join(args.cache_dir, "lc3_f32.npy"), mmap_mode="r")

    test_phys: Dict[str, dict] = {}
    mm_elems = meta["mm_elements"]
    m22_idx = mm_elems.index("m22")
    m33_idx = mm_elems.index("m33")
    raw_states = meta["raw_states"]
    hh_i, hv_i, vh_i, vv_i = (raw_states.index(s) for s in ("HH", "HV", "VH", "VV"))

    for local_i, rel_path in enumerate(te_paths):
        global_i = n_tr + n_va + local_i
        m22_arr = phys15[global_i, m22_idx].astype(np.float32)
        m33_arr = phys15[global_i, m33_idx].astype(np.float32)
        r_lc = ((lc3[global_i, 1] + 1.0) * 0.5) * np.pi
        d_lc = (lc3[global_i, 2] + 1.0) * 0.5
        m11_raw = (
            raw36[global_i, hh_i].astype(np.float64)
            + raw36[global_i, hv_i].astype(np.float64)
            + raw36[global_i, vh_i].astype(np.float64)
            + raw36[global_i, vv_i].astype(np.float64)
        )
        low_m11 = float((m11_raw < 0.05 * m11_raw.max()).mean()) if m11_raw.max() > 0 else 0.0
        m12_arr = phys15[global_i, mm_elems.index("m12")].astype(np.float32)
        m13_arr = phys15[global_i, mm_elems.index("m13")].astype(np.float32)
        m14_arr = phys15[global_i, mm_elems.index("m14")].astype(np.float32)
        d_mag = np.sqrt(m12_arr ** 2 + m13_arr ** 2 + m14_arr ** 2)
        test_phys[rel_path] = {
            "true_class": "Adenocarcinoma" if "cancer" in rel_path.lower() else "Normal",
            "m22_mean": round(float(m22_arr.mean()), 4),
            "m22_sd": round(float(m22_arr.std()), 4),
            "m33_mean": round(float(m33_arr.mean()), 4),
            "m33_sd": round(float(m33_arr.std()), 4),
            "R_LC_mean_rad": round(float(r_lc.mean()), 4),
            "D_LC_mean": round(float(d_lc.mean()), 4),
            "d_gt1_frac_pct": round(100.0 * float((d_mag > 1.0).mean()), 2),
            "low_m11_border_pct": round(100.0 * low_m11, 2),
        }

    error_audit = {}
    for strat in [
        "Linear_Depol_Pair [m22, m33]",
        "Depolarization_Triplet [m22, m33, m44]",
        "Cand_ZeroPadding [m22, m33, 0.0]",
        "ColoPola_Raw_36_States",
        "Full_15_Mueller [m12..m44]",
    ]:
        slice_errs = {}
        for sd in SEEDS:
            rec = preds_store[f"DenseNet-121||{strat}||{sd}"]
            for idx, (t, p) in enumerate(zip(rec["targets"], rec["preds"])):
                if t != p:
                    sp = te_paths[idx]
                    if sp not in slice_errs:
                        slice_errs[sp] = {
                            "slice_id": sp,
                            "err_seeds": [],
                            "error_type": "FN" if t == 1 else "FP",
                            **test_phys[sp],
                        }
                    slice_errs[sp]["err_seeds"].append(sd)
        ordered = sorted(slice_errs.values(), key=lambda x: (-len(x["err_seeds"]), x["slice_id"]))
        for item in ordered:
            item["err_count_of_5"] = len(item["err_seeds"])
        error_audit[strat] = {
            "total_pooled_errors": sum(x["err_count_of_5"] for x in ordered),
            "unique_misclassified_slices": len(ordered),
            "slices": ordered,
        }

    out = {
        "validation_concordance": {
            "n_densenet_strategies": len(val_df),
            "spearman_neg_val_loss_vs_test_acc": {"rho": float(rho_loss), "p_value": float(p_loss)},
            "spearman_val_f1_vs_test_acc": {"rho": float(rho_f1), "p_value": float(p_f1)},
            "top_15_by_val_f1_and_loss": val_df.head(15).to_dict(orient="records"),
            "all_37_strategies": val_df.to_dict(orient="records"),
        },
        "multiple_testing_correction": {
            "family_a_densenet121": family_a_adj,
            "family_b_cross_arch": family_b_adj,
        },
        "split_prefix_audit": split_audit,
        "slice_error_audit": error_audit,
    }

    out_path = os.path.join(args.output_dir, "validation_and_error_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("=== Validation Concordance (N=37 DenseNet-121 strategies) ===")
    print(f"  Spearman(-val_loss, test_acc): rho={rho_loss:.4f}, p={p_loss:.4e}")
    print(f"  Spearman(val_f1, test_acc):    rho={rho_f1:.4f}, p={p_f1:.4e}")
    print(f"Saved audit report to {out_path}")


if __name__ == "__main__":
    main()

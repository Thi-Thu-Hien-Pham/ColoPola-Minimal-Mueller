"""
Parallel Physical Data Audit & 224x224 Tensor Cache Builder for ColoPola.

Loads:
1. Official normalized Mueller element PNGs (15 elements: m12..m44) from `--mm-dir`
2. Raw 36 polarization state images (633 nm red channel) from `--raw-dir`
Computes:
3. Physical normalized Mueller matrices M_ij / m11 (clipped [-1, 1])
4. Lu-Chipman polar decomposition maps [Delta_LC, R_LC, D_LC]
5. Mueller Matrix Transformation (MMT) maps [Delta, b, t, A, G]
Saves .npy caches and `meta.json` under `--cache-dir`, and writes
`dataset_physical_audit.json` under `--output-dir`.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from colopola_mm.physics import (  # noqa: E402
    ALL_MM_ELEMENTS,
    RAW_36_STATES,
    compute_mmt_maps,
    compute_mueller_elements,
    lu_chipman_decompose_maps,
)


def load_splits(splits_dir: str) -> Dict[str, List[str]]:
    splits: Dict[str, List[str]] = {}
    for sp in ("train", "valid", "test"):
        split_file = os.path.join(splits_dir, f"{sp}.txt")
        with open(split_file, "r", encoding="utf-8") as f:
            splits[sp] = [line.strip().replace("\\", "/") for line in f if line.strip()]
    return splits


def process_one_sample(args):
    idx, rel_path, mm_dir, raw_dir = args
    rel_os = rel_path.replace("/", os.sep)

    mm_arr = np.empty((15, 224, 224), dtype=np.uint8)
    for j, elem in enumerate(ALL_MM_ELEMENTS):
        p = os.path.join(mm_dir, rel_os, f"{elem}.png")
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Missing {p}")
        if img.shape != (224, 224):
            img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        mm_arr[j] = img

    raw_arr = np.empty((36, 224, 224), dtype=np.uint8)
    raw_f64 = {}
    for j, state in enumerate(RAW_36_STATES):
        img_p = None
        for ext in (".png", ".tif", ".tiff", ".PNG", ".TIF", ".TIFF"):
            cand = os.path.join(raw_dir, rel_os, state + ext)
            if os.path.exists(cand):
                img_p = cand
                break
        if img_p is None:
            raise FileNotFoundError(f"Missing raw state {state} in {rel_path}")
        img = cv2.imread(img_p)
        if img is None:
            raise ValueError(f"Failed reading {img_p}")
        red = img[..., 2]
        if red.shape != (224, 224):
            red = cv2.resize(red, (224, 224), interpolation=cv2.INTER_AREA)
        raw_arr[j] = red
        raw_f64[state] = red.astype(np.float64)

    M_raw_list = compute_mueller_elements(raw_f64)
    m11 = M_raw_list[0]
    m11_pos = m11[m11 > 1.0]
    m11_fill = float(np.mean(m11_pos)) if m11_pos.size > 0 else 1.0
    m11_safe = np.where(m11 <= 1.0, m11_fill, m11)

    M_norm_hw44 = np.empty((224, 224, 4, 4), dtype=np.float32)
    elem_means = {}
    elem_stds = {}
    for k in range(16):
        r, c = divmod(k, 4)
        if k == 0:
            norm_k = np.ones((224, 224), dtype=np.float32)
        else:
            norm_k = np.clip(M_raw_list[k] / m11_safe, -1.0, 1.0).astype(np.float32)
        M_norm_hw44[:, :, r, c] = norm_k
        name = f"m{r+1}{c+1}"
        elem_means[name] = float(norm_k.mean())
        elem_stds[name] = float(norm_k.std())

    lc = lu_chipman_decompose_maps(M_norm_hw44)
    mmt = compute_mmt_maps(M_norm_hw44)

    lc_scaled = np.stack([
        2.0 * np.clip(lc["Delta_LC"], 0.0, 1.0) - 1.0,
        2.0 * np.clip(lc["R_LC"] / np.pi, 0.0, 1.0) - 1.0,
        2.0 * np.clip(lc["D_LC"], 0.0, 1.0) - 1.0,
    ], axis=0).astype(np.float32)

    mmt_scaled = np.stack([
        2.0 * np.clip(mmt["Delta"], 0.0, 1.0) - 1.0,
        np.clip(mmt["b"], -1.0, 1.0),
        np.clip(2.0 * np.clip(mmt["t"], 0.0, 1.0) - 1.0, -1.0, 1.0),
    ], axis=0).astype(np.float32)

    m_phys_15 = M_norm_hw44.reshape(224, 224, 16)[:, :, 1:].transpose(2, 0, 1).astype(np.float16)

    stats = {
        "rel_path": rel_path,
        "label": 1 if "cancer" in rel_path.lower() else 0,
        "unphys_D_frac": float(lc["unphysical_mask"].mean()),
        "low_m11_frac": float((m11 <= 1.0).mean()),
        "Delta_LC_mean": float(lc["Delta_LC"].mean()),
        "R_LC_mean": float(lc["R_LC"].mean()),
        "D_LC_mean": float(lc["D_LC"].mean()),
        "Delta_MMT_mean": float(mmt["Delta"].mean()),
        "b_MMT_mean": float(mmt["b"].mean()),
        "t_MMT_mean": float(mmt["t"].mean()),
        "elem_means": elem_means,
        "elem_stds": elem_stds,
    }
    return idx, mm_arr, raw_arr, m_phys_15, lc_scaled, mmt_scaled, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 224x224 tensor caches and physical dataset audit.")
    parser.add_argument("--raw-dir", type=str, default="data/raw", help="Raw 36-state dataset directory")
    parser.add_argument("--mm-dir", type=str, default="data/mueller", help="Normalized Mueller PNG directory")
    parser.add_argument("--splits-dir", type=str, default="splits", help="Directory with train/valid/test.txt")
    parser.add_argument("--cache-dir", type=str, default="cache/cache_224", help="Output .npy cache directory")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output audit JSON directory")
    parser.add_argument("--workers", type=int, default=12, help="Number of worker threads")
    args = parser.parse_args()

    t0 = time.time()
    splits = load_splits(args.splits_dir)
    ordered_paths = splits["train"] + splits["valid"] + splits["test"]
    n_total = len(ordered_paths)
    print(
        f"Loaded splits: train={len(splits['train'])}, valid={len(splits['valid'])}, "
        f"test={len(splits['test'])}, total={n_total}",
        flush=True,
    )

    mm_cache = np.empty((n_total, 15, 224, 224), dtype=np.uint8)
    raw_cache = np.empty((n_total, 36, 224, 224), dtype=np.uint8)
    phys_cache = np.empty((n_total, 15, 224, 224), dtype=np.float16)
    lc_cache = np.empty((n_total, 3, 224, 224), dtype=np.float32)
    mmt_cache = np.empty((n_total, 3, 224, 224), dtype=np.float32)
    all_stats = [None] * n_total

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [
            ex.submit(process_one_sample, (i, p, args.mm_dir, args.raw_dir))
            for i, p in enumerate(ordered_paths)
        ]
        for fut in as_completed(futures):
            idx, mm_arr, raw_arr, m_phys_15, lc_scaled, mmt_scaled, stats = fut.result()
            mm_cache[idx] = mm_arr
            raw_cache[idx] = raw_arr
            phys_cache[idx] = m_phys_15
            lc_cache[idx] = lc_scaled
            mmt_cache[idx] = mmt_scaled
            all_stats[idx] = stats
            done += 1
            if done % 100 == 0 or done == n_total:
                print(f"  Processed {done}/{n_total} samples ({time.time()-t0:.1f}s)", flush=True)

    os.makedirs(args.cache_dir, exist_ok=True)
    np.save(os.path.join(args.cache_dir, "data_mm_uint8.npy"), mm_cache)
    np.save(os.path.join(args.cache_dir, "raw36_uint8.npy"), raw_cache)
    np.save(os.path.join(args.cache_dir, "phys15_f16.npy"), phys_cache)
    np.save(os.path.join(args.cache_dir, "lc3_f32.npy"), lc_cache)
    np.save(os.path.join(args.cache_dir, "mmt3_f32.npy"), mmt_cache)

    meta = {
        "n_train": len(splits["train"]),
        "n_valid": len(splits["valid"]),
        "n_test": len(splits["test"]),
        "ordered_paths": ordered_paths,
        "labels": [s["label"] for s in all_stats],
        "mm_elements": ALL_MM_ELEMENTS,
        "raw_states": RAW_36_STATES,
    }
    with open(os.path.join(args.cache_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    unphys_fracs = np.array([s["unphys_D_frac"] for s in all_stats])
    low_m11_fracs = np.array([s["low_m11_frac"] for s in all_stats])

    def summarize_class(cls_label: int):
        sub = [s for s in all_stats if s["label"] == cls_label]
        summary = {"count": len(sub), "elements": {}, "derived": {}}
        for elem in ["m11"] + ALL_MM_ELEMENTS:
            vals = [s["elem_means"][elem] for s in sub]
            spats = [s["elem_stds"][elem] for s in sub]
            summary["elements"][elem] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "median": float(np.median(vals)),
                "spatial_std_mean": float(np.mean(spats)),
            }
        for key in (
            "Delta_LC_mean", "R_LC_mean", "D_LC_mean",
            "Delta_MMT_mean", "b_MMT_mean", "t_MMT_mean", "unphys_D_frac",
        ):
            vals = [s[key] for s in sub]
            summary["derived"][key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "median": float(np.median(vals)),
            }
        return summary

    def pick_median_sample(cls_label: int, summary: dict):
        candidates = [
            s for s in all_stats
            if s["label"] == cls_label and s["unphys_D_frac"] < 0.02 and s["low_m11_frac"] < 0.05
        ]
        if not candidates:
            candidates = [s for s in all_stats if s["label"] == cls_label]
        keys = ["m22", "m33", "m44", "m34", "m43"]
        best = None
        best_dist = 1e9
        for s in candidates:
            d = sum(
                ((s["elem_means"][k] - summary["elements"][k]["median"]) / max(summary["elements"][k]["std"], 1e-4)) ** 2
                for k in keys
            )
            if d < best_dist:
                best_dist = d
                best = s
        return best

    norm_sum = summarize_class(0)
    canc_sum = summarize_class(1)
    rep_norm = pick_median_sample(0, norm_sum)
    rep_canc = pick_median_sample(1, canc_sum)
    by_path = {s["rel_path"]: s for s in all_stats}

    audit = {
        "n_total": n_total,
        "unphys_D_frac_overall_mean": float(unphys_fracs.mean()),
        "unphys_D_frac_overall_median": float(np.median(unphys_fracs)),
        "samples_over_10pct_unphys": int((unphys_fracs > 0.10).sum()),
        "low_m11_frac_overall_mean": float(low_m11_fracs.mean()),
        "normal_summary": norm_sum,
        "cancer_summary": canc_sum,
        "representative_normal": rep_norm,
        "representative_cancer": rep_canc,
        "NCL0101": by_path.get("normal/NCL0101"),
        "CLC11001": by_path.get("cancer/CLC11001"),
    }
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "dataset_physical_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("\n=== DATASET PHYSICAL AUDIT SUMMARY ===", flush=True)
    print(
        f"Unphysical ||D|| >= 1 pixel fraction: mean={audit['unphys_D_frac_overall_mean']*100:.2f}%, "
        f"median={audit['unphys_D_frac_overall_median']*100:.2f}%, "
        f">10% samples={audit['samples_over_10pct_unphys']}/{n_total}",
        flush=True,
    )
    print(f"Total time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

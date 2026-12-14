"""
Compute 4x4 normalized Mueller matrices and MMT scalar summaries from 36 raw polarization images.

Preprocessing-only utility (no plotting or figure generation):
- Reads 36 raw 633 nm polarization states (`HH`..`VV`) from `--data-dir/{cancer,normal}/<sample>`
- Saves normalized 8-bit element images (`m11.png`..`m44.png`) and `<sample>_4by4.csv`
- Writes `colopola_mueller_matrix_summary.csv` to `--save-dir`
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from colopola_mm.physics import (  # noqa: E402
    compute_mmt_scalar_parameters,
    compute_mueller_elements,
    load_sample_polarimetric_images,
)


def process_single_sample(
    folder_path: str,
    folder_name: str,
    save_path: str,
    save_individual: bool = True,
):
    """Compute and save 16 normalized Mueller element PNGs, 4x4 CSV, and MMT scalar metrics."""
    sample_out_dir = os.path.join(save_path, folder_name)
    os.makedirs(sample_out_dir, exist_ok=True)

    raw_states = load_sample_polarimetric_images(folder_path)
    mueller = compute_mueller_elements(raw_states)
    m11_raw = mueller[0]

    m11_mean = np.mean(m11_raw[m11_raw > 0]) if np.any(m11_raw > 0) else 1.0
    m11_safe = np.where(m11_raw == 0, m11_mean, m11_raw)

    average = [1.0]
    scaled_mueller_elements = [np.ones_like(m11_raw, dtype=np.float64) * 255.0]

    for x in range(1, 16):
        norm_elem = mueller[x] / m11_safe
        min_val = np.min(norm_elem)
        max_val = np.max(norm_elem)
        if max_val - min_val > 1e-8:
            scaled = 255.0 * (norm_elem - min_val) / (max_val - min_val)
        else:
            scaled = np.zeros_like(norm_elem)

        height_mueller, width_mueller = scaled.shape
        total_intensity = scaled[scaled > 0].sum()
        avg_val = round(float(total_intensity / (height_mueller * width_mueller * 255.0)), 4)
        average.append(avg_val)
        scaled_mueller_elements.append(scaled)

    avg_matrix = np.array(average).reshape(4, 4)

    csv_filename = f"{folder_name}_4by4.csv"
    np.savetxt(os.path.join(sample_out_dir, csv_filename), avg_matrix, delimiter=",", fmt="%.4f")
    np.savetxt(os.path.join(save_path, csv_filename), avg_matrix, delimiter=",", fmt="%.4f")

    if save_individual:
        elem_names = [f"m{r}{c}" for r in range(1, 5) for c in range(1, 5)]
        for idx, name in enumerate(elem_names):
            elem_img = scaled_mueller_elements[idx].astype(np.uint8)
            cv2.imwrite(os.path.join(sample_out_dir, f"{name}.png"), elem_img)

    mmt = compute_mmt_scalar_parameters(avg_matrix)
    mmt["sample_id"] = folder_name
    return avg_matrix, mmt


def _worker(args):
    folder_path, folder_name, save_path = args
    try:
        avg_mat, mmt = process_single_sample(folder_path, folder_name, save_path)
        return True, folder_name, avg_mat, mmt, None
    except Exception as exc:
        return False, folder_name, None, None, str(exc)


def process_dataset(data_dir: str, save_dir: str, num_workers: int = 8):
    os.makedirs(save_dir, exist_ok=True)
    sample_types = ["cancer", "normal"]
    all_tasks = []

    for cls_name in sample_types:
        folder_path = os.path.join(data_dir, cls_name)
        class_save_path = os.path.join(save_dir, cls_name)
        os.makedirs(class_save_path, exist_ok=True)

        if not os.path.exists(folder_path):
            print(f"Warning: Folder {folder_path} does not exist.")
            continue

        folder_list = sorted(
            d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))
        )
        for folder in folder_list:
            src = os.path.join(folder_path, folder)
            all_tasks.append((src, folder, class_save_path, cls_name))

    print(f"Total samples to process: {len(all_tasks)} across classes {sample_types}")
    success_count = 0
    fail_count = 0
    records = []
    start_time = time.time()
    task_args = [(t[0], t[1], t[2]) for t in all_tasks]

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        future_to_info = {
            executor.submit(_worker, t_arg): all_tasks[i] for i, t_arg in enumerate(task_args)
        }
        with tqdm(total=len(all_tasks), desc="Computing Mueller Matrices", unit="sample") as pbar:
            for future in as_completed(future_to_info):
                _, _, _, category = future_to_info[future]
                ok, fname, avg_mat, mmt, err = future.result()
                if ok:
                    success_count += 1
                    rec = {"sample_id": fname, "class": category}
                    for r in range(1, 5):
                        for c in range(1, 5):
                            rec[f"m{r}{c}"] = avg_mat[r - 1, c - 1]
                    rec.update(mmt)
                    records.append(rec)
                else:
                    fail_count += 1
                    print(f"\n[ERROR] Failed sample {fname}: {err}")
                pbar.update(1)

    elapsed = time.time() - start_time
    print(
        f"\nFinished in {elapsed:.2f}s! Processed: {success_count}/{len(all_tasks)} (Failed: {fail_count})"
    )

    if records:
        summary_path = os.path.join(save_dir, "colopola_mueller_matrix_summary.csv")
        fieldnames = list(records[0].keys())
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        print(f"Saved dataset summary metrics to: {summary_path}")

    return success_count, fail_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute normalized 4x4 Mueller matrices from 36 polarimetric images."
    )
    parser.add_argument("--data-dir", type=str, default="data/raw", help="Raw 36-state dataset root")
    parser.add_argument("--save-dir", type=str, default="data/mueller", help="Output Mueller matrix directory")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel worker processes")
    parser.add_argument("--single-sample", type=str, default=None, help="Process a single sample ID (e.g. CLC11001)")
    args = parser.parse_args()

    if args.single_sample:
        found = False
        for cls_name in ("cancer", "normal"):
            candidate = os.path.join(args.data_dir, cls_name, args.single_sample)
            if os.path.exists(candidate):
                dest = os.path.join(args.save_dir, cls_name)
                process_single_sample(candidate, args.single_sample, dest)
                print(f"Processed single sample: {args.single_sample} -> {dest}")
                found = True
                break
        if not found:
            raise FileNotFoundError(
                f"Sample '{args.single_sample}' not found under {args.data_dir}/cancer or {args.data_dir}/normal"
            )
    else:
        process_dataset(data_dir=args.data_dir, save_dir=args.save_dir, num_workers=args.workers)


if __name__ == "__main__":
    main()

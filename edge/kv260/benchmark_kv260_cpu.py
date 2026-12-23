"""
Live Hardware Benchmark on AMD Xilinx Kria KV260 (ARM Cortex-A53 + INA260 Power Sensor).

Runs:
1. Idle board power baseline (5s INA260 sampling)
2. Preprocessing pipeline ablation across 10 raw 36-image ColoPola folders
   (both Disk-PNG decode mode and Camera-RAM in-memory frame mode)
3. Full 115-sample test-set ONNX inference across all 8 models x {FP32, INT8}
   (4 threads, plus 1-thread scaling on top 3 models)
4. Sequential vs. 2-stage pipelined streaming benchmark over 50 samples
"""

import argparse
import csv
import gc
import glob
import json
import os
import platform
import queue
import sys
import threading
import time
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

try:
    from colopola_mm.edge import (
        INA260PowerMonitor,
        load_all_36_raw_bgr_frames,
        run_from_raw_frames_dict,
        run_naive_36_fullres_f64,
        run_naive_36_raw_input,
        run_opt_4_downfirst_f32,
        run_opt_8_downfirst_f32,
        run_opt_8_fullres_f32,
    )
except ImportError:
    from kv260_power import INA260PowerMonitor  # noqa: E402
    from polarimetric_pipeline import (  # noqa: E402
        load_all_36_raw_bgr_frames,
        run_from_raw_frames_dict,
        run_naive_36_fullres_f64,
        run_naive_36_raw_input,
        run_opt_4_downfirst_f32,
        run_opt_8_downfirst_f32,
        run_opt_8_fullres_f32,
    )


def compute_binary_metrics_np(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    preds = (probs >= 0.5).astype(np.int64)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    n = max(len(y_true), 1)
    acc = (tp + tn) / n
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    spec = tn / max(tn + fp, 1)
    f1 = (2.0 * prec * rec) / max(prec + rec, 1e-12)

    # Exact ROC-AUC via rank sum (Mann-Whitney U, ties averaged)
    order = np.argsort(probs)
    sorted_p = probs[order]
    ranks = np.empty(len(probs), dtype=np.float64)
    i = 0
    while i < len(sorted_p):
        j = i + 1
        while j < len(sorted_p) and sorted_p[j] == sorted_p[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        auc = 0.0
    else:
        pos_rank_sum = float(np.sum(ranks[y_true == 1]))
        auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    return {
        "acc": round(float(acc), 6),
        "rec": round(float(rec), 6),
        "prec": round(float(prec), 6),
        "spec": round(float(spec), 6),
        "f1": round(float(f1), 6),
        "auc": round(float(auc), 6),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def write_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def benchmark_idle(results_dir: str) -> dict:
    print("\n[1/4] Measuring KV260 idle board power (5s)...", flush=True)
    with INA260PowerMonitor(interval_s=0.02) as pm:
        time.sleep(5.0)
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "providers": ort.get_available_providers(),
        "idle_power": pm.stats,
    }
    with open(os.path.join(results_dir, "kv260_system_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"  Idle power: {pm.stats}", flush=True)
    return info


def benchmark_preprocessing(raw_samples_dir: str, results_dir: str) -> None:
    print("\n[2/4] Benchmarking 36-image -> Mueller preprocessing on raw folders...", flush=True)
    sample_dirs = sorted(
        d for d in glob.glob(os.path.join(raw_samples_dir, "*", "*")) if os.path.isdir(d)
    )
    if not sample_dirs:
        print(f"  WARNING: No raw folders found under {raw_samples_dir}, skipping preproc bench.")
        return
    print(f"  Found {len(sample_dirs)} raw 36-image folders.", flush=True)

    disk_specs = [
        ("naive_36_fullres_f64", run_naive_36_fullres_f64),
        ("naive_36_raw_input", run_naive_36_raw_input),
        ("opt_8_fullres_f32_minmax", lambda d: run_opt_8_fullres_f32(d, "minmax")),
        ("opt_8_downfirst_f32_minmax", lambda d: run_opt_8_downfirst_f32(d, "minmax")),
        ("opt_8_downfirst_f32_phys", lambda d: run_opt_8_downfirst_f32(d, "physical")),
        ("opt_4_downfirst_f32_minmax", lambda d: run_opt_4_downfirst_f32(d, "minmax")),
    ]

    rows = []
    # Disk-PNG mode (2 passes over all folders for stable timing & energy measurement)
    for mode_name, fn in disk_specs:
        _ = fn(sample_dirs[0])  # warmup
        io_list, comp_list, tot_list = [], [], []
        n_frames = 0
        with INA260PowerMonitor(interval_s=0.02) as pm:
            for sdir in sample_dirs:
                _, tinfo = fn(sdir)
                io_list.append(tinfo["t_io_ms"])
                comp_list.append(tinfo["t_compute_ms"])
                tot_list.append(tinfo["t_total_ms"])
                n_frames = int(tinfo["n_frames_loaded"])
        mean_tot = float(np.mean(tot_list))
        mean_w = pm.stats["mean_w"]
        energy_mj = round(mean_w * mean_tot, 2) if mean_w is not None else None
        rows.append({
            "io_source": "disk_png",
            "pipeline_mode": mode_name,
            "n_frames_loaded": n_frames,
            "n_samples": len(sample_dirs),
            "t_io_ms_mean": round(float(np.mean(io_list)), 3),
            "t_compute_ms_mean": round(float(np.mean(comp_list)), 3),
            "t_total_ms_mean": round(mean_tot, 3),
            "t_total_ms_std": round(float(np.std(tot_list)), 3),
            "fps": round(1000.0 / max(mean_tot, 1e-6), 2),
            "mean_w": mean_w,
            "peak_w": pm.stats["peak_w"],
            "energy_mj_per_sample": energy_mj,
        })
        print(
            f"  [disk_png   | {mode_name:28s}] total={mean_tot:7.2f} ms (io={np.mean(io_list):6.2f}, comp={np.mean(comp_list):6.2f}) | {mean_w} W | {energy_mj} mJ",
            flush=True,
        )

    # Camera-RAM in-memory mode (preload first 4 folders to fit easily in 3.8 GiB RAM, repeat 10 passes = 40 runs)
    ram_dirs = sample_dirs[:4]
    ram_cache = [load_all_36_raw_bgr_frames(d) for d in ram_dirs]
    ram_modes = [
        ("naive_36_fullres_f64", "naive_36_fullres_f64", "minmax"),
        ("naive_36_raw_input", "naive_36_raw_input", "minmax"),
        ("opt_8_fullres_f32_minmax", "opt_8_fullres_f32", "minmax"),
        ("opt_8_downfirst_f32_minmax", "opt_8_downfirst_f32", "minmax"),
        ("opt_8_downfirst_f32_phys", "opt_8_downfirst_f32", "physical"),
        ("opt_4_downfirst_f32_minmax", "opt_4_downfirst_f32", "minmax"),
    ]
    for label, mode_arg, norm_arg in ram_modes:
        _ = run_from_raw_frames_dict(ram_cache[0], mode_arg, norm_arg)
        tot_list = []
        n_frames = 0
        with INA260PowerMonitor(interval_s=0.02) as pm:
            for _ in range(10):
                for frames in ram_cache:
                    _, tinfo = run_from_raw_frames_dict(frames, mode_arg, norm_arg)
                    tot_list.append(tinfo["t_total_ms"])
                    n_frames = int(tinfo["n_frames_loaded"])
        mean_tot = float(np.mean(tot_list))
        mean_w = pm.stats["mean_w"]
        energy_mj = round(mean_w * mean_tot, 2) if mean_w is not None else None
        rows.append({
            "io_source": "camera_ram",
            "pipeline_mode": label,
            "n_frames_loaded": n_frames,
            "n_samples": len(tot_list),
            "t_io_ms_mean": 0.0,
            "t_compute_ms_mean": round(mean_tot, 3),
            "t_total_ms_mean": round(mean_tot, 3),
            "t_total_ms_std": round(float(np.std(tot_list)), 3),
            "fps": round(1000.0 / max(mean_tot, 1e-6), 2),
            "mean_w": mean_w,
            "peak_w": pm.stats["peak_w"],
            "energy_mj_per_sample": energy_mj,
        })
        print(
            f"  [camera_ram | {label:28s}] total={mean_tot:7.2f} ms | {mean_w} W | {energy_mj} mJ",
            flush=True,
        )

    del ram_cache
    gc.collect()
    write_csv(os.path.join(results_dir, "kv260_cpu_preproc_bench.csv"), rows)


def run_single_onnx_eval(
    onnx_path: str,
    x_test: np.ndarray,
    y_test: np.ndarray,
    threads: int,
) -> Tuple[dict, dict]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    dummy = np.ascontiguousarray(x_test[:1], dtype=np.float32)
    for _ in range(5):
        _ = sess.run(None, {in_name: dummy})

    logits_list = []
    lat_ms = []
    with INA260PowerMonitor(interval_s=0.02) as pm:
        for i in range(len(x_test)):
            inp = np.ascontiguousarray(x_test[i : i + 1], dtype=np.float32)
            t0 = time.perf_counter()
            out = sess.run(None, {in_name: inp})[0]
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            logits_list.append(out)

    logits = np.concatenate(logits_list, axis=0)
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = (e / np.sum(e, axis=1, keepdims=True))[:, 1]
    metrics = compute_binary_metrics_np(y_test, probs)

    arr_lat = np.array(lat_ms, dtype=np.float64)
    mean_lat = float(arr_lat.mean())
    mean_w = pm.stats["mean_w"]
    perf = {
        "latency_ms_mean": round(mean_lat, 3),
        "latency_ms_std": round(float(arr_lat.std()), 3),
        "latency_ms_p95": round(float(np.percentile(arr_lat, 95)), 3),
        "fps": round(1000.0 / max(mean_lat, 1e-6), 2),
        "mean_w": mean_w,
        "peak_w": pm.stats["peak_w"],
        "energy_mj_per_sample": round(mean_w * mean_lat, 2) if mean_w is not None else None,
        "onnx_mb": round(os.path.getsize(onnx_path) / (1024.0 * 1024.0), 3),
    }
    del sess
    gc.collect()
    return metrics, perf


def benchmark_models(onnx_dir: str, test_dir: str, results_dir: str) -> None:
    print("\n[3/4] Benchmarking all 8 models x {FP32, INT8} across all 115 test samples...", flush=True)
    y_test = np.load(os.path.join(test_dir, "test_labels.npy"))
    m22m33_test = np.load(os.path.join(test_dir, "m22m33_minmax_test.npy"))
    m22_test = np.load(os.path.join(test_dir, "m22_minmax_test.npy"))
    m22m33_phys_test = np.load(os.path.join(test_dir, "m22m33_phys_test.npy"))
    raw36_u8 = np.load(os.path.join(test_dir, "raw36_test_u8.npy"))
    raw36_test = ((raw36_u8.astype(np.float32) / 255.0) - 0.5) * 2.0
    del raw36_u8
    gc.collect()

    ds_map = {
        "densenet121_raw36": raw36_test,
        "densenet121_m22m33": m22m33_test,
        "densenet121_m22": m22_test,
        "densenet121_m22m33_phys": m22m33_phys_test,
        "resnet18_m22m33": m22m33_test,
        "mobilenetv2_m22m33": m22m33_test,
        "dpu_polar_net_m22m33": m22m33_test,
        "dpu_polar_net_m22": m22_test,
    }

    rows = []
    for model_key, x_arr in ds_map.items():
        for prec in ("fp32", "int8"):
            opath = os.path.join(onnx_dir, f"{model_key}_{prec}.onnx")
            if not os.path.exists(opath):
                print(f"  Missing {opath}, skipping.", flush=True)
                continue
            thread_list = [4, 1] if model_key in ("densenet121_m22m33", "resnet18_m22m33", "dpu_polar_net_m22m33") else [4]
            for thr in thread_list:
                m, p = run_single_onnx_eval(opath, x_arr, y_test, threads=thr)
                row = {
                    "model_key": model_key,
                    "precision": prec,
                    "threads": thr,
                    "n_test": len(y_test),
                    **p,
                    **m,
                }
                rows.append(row)
                print(
                    f"  [{model_key:23s} | {prec:4s} | t={thr}] lat={p['latency_ms_mean']:7.2f} ms ({p['fps']:5.2f} FPS) | acc={m['acc']:.4f} auc={m['auc']:.4f} | {p['mean_w']} W | {p['energy_mj_per_sample']} mJ",
                    flush=True,
                )

    write_csv(os.path.join(results_dir, "kv260_cpu_model_bench.csv"), rows)


def benchmark_e2e_pipeline(raw_samples_dir: str, onnx_dir: str, results_dir: str) -> None:
    print("\n[4/4] Benchmarking sequential vs 2-stage pipelined streaming (50 samples from camera RAM)...", flush=True)
    sample_dirs = sorted(
        d for d in glob.glob(os.path.join(raw_samples_dir, "*", "*")) if os.path.isdir(d)
    )[:4]
    if not sample_dirs:
        return
    ram_frames = [load_all_36_raw_bgr_frames(d) for d in sample_dirs]
    n_stream = 50

    configs = [
        ("densenet121_m22m33_int8", "opt_8_downfirst_f32", "minmax"),
        ("resnet18_m22m33_int8", "opt_8_downfirst_f32", "minmax"),
        ("mobilenetv2_m22m33_int8", "opt_8_downfirst_f32", "minmax"),
        ("dpu_polar_net_m22m33_int8", "opt_8_downfirst_f32", "minmax"),
        ("dpu_polar_net_m22_int8", "opt_4_downfirst_f32", "minmax"),
    ]

    rows = []
    for onnx_stem, preproc_mode, norm_mode in configs:
        opath = os.path.join(onnx_dir, f"{onnx_stem}.onnx")
        if not os.path.exists(opath):
            continue
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(opath, sess_options=so, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        # Warmup
        x0, _ = run_from_raw_frames_dict(ram_frames[0], preproc_mode, norm_mode)
        for _ in range(3):
            _ = sess.run(None, {in_name: x0})

        # Sequential
        t0 = time.perf_counter()
        with INA260PowerMonitor(interval_s=0.02) as pm_seq:
            for i in range(n_stream):
                x_in, _ = run_from_raw_frames_dict(ram_frames[i % len(ram_frames)], preproc_mode, norm_mode)
                _ = sess.run(None, {in_name: x_in})
        dt_seq = time.perf_counter() - t0
        seq_ms = (dt_seq * 1000.0) / n_stream
        seq_fps = n_stream / dt_seq
        seq_w = pm_seq.stats["mean_w"]
        rows.append({
            "execution_mode": "sequential",
            "model_onnx": onnx_stem,
            "preproc_mode": preproc_mode,
            "n_stream": n_stream,
            "sustained_ms_per_sample": round(seq_ms, 3),
            "sustained_fps": round(seq_fps, 2),
            "mean_w": seq_w,
            "peak_w": pm_seq.stats["peak_w"],
            "energy_mj_per_sample": round(seq_w * seq_ms, 2) if seq_w is not None else None,
        })

        # 2-stage Producer-Consumer Pipeline
        q: "queue.Queue[object]" = queue.Queue(maxsize=4)
        sentinel = object()

        def producer() -> None:
            for i in range(n_stream):
                x_in, _ = run_from_raw_frames_dict(ram_frames[i % len(ram_frames)], preproc_mode, norm_mode)
                q.put(x_in)
            q.put(sentinel)

        t0 = time.perf_counter()
        with INA260PowerMonitor(interval_s=0.02) as pm_pipe:
            prod_t = threading.Thread(target=producer, daemon=True)
            prod_t.start()
            while True:
                item = q.get()
                if item is sentinel:
                    break
                _ = sess.run(None, {in_name: item})
            prod_t.join()
        dt_pipe = time.perf_counter() - t0
        pipe_ms = (dt_pipe * 1000.0) / n_stream
        pipe_fps = n_stream / dt_pipe
        pipe_w = pm_pipe.stats["mean_w"]
        rows.append({
            "execution_mode": "pipelined_2stage",
            "model_onnx": onnx_stem,
            "preproc_mode": preproc_mode,
            "n_stream": n_stream,
            "sustained_ms_per_sample": round(pipe_ms, 3),
            "sustained_fps": round(pipe_fps, 2),
            "mean_w": pipe_w,
            "peak_w": pm_pipe.stats["peak_w"],
            "energy_mj_per_sample": round(pipe_w * pipe_ms, 2) if pipe_w is not None else None,
        })

        print(
            f"  [{onnx_stem:26s}] seq={seq_ms:6.2f} ms ({seq_fps:5.2f} FPS, {seq_w} W) -> pipe={pipe_ms:6.2f} ms ({pipe_fps:5.2f} FPS, {pipe_w} W)",
            flush=True,
        )
        del sess
        gc.collect()

    write_csv(os.path.join(results_dir, "kv260_cpu_e2e_bench.csv"), rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="KV260 ARM Cortex-A53 CPU ONNX Runtime & Preprocessing Benchmark")
    parser.add_argument("--root-dir", default=ROOT_DIR, help="Directory containing onnx/, test_data/, raw_samples/")
    args = parser.parse_args()
    base = args.root_dir
    results_dir = os.path.join(base, "results")
    onnx_dir = os.path.join(base, "onnx")
    test_dir = os.path.join(base, "test_data")
    raw_dir = os.path.join(base, "raw_samples")
    os.makedirs(results_dir, exist_ok=True)

    benchmark_idle(results_dir)
    benchmark_preprocessing(raw_dir, results_dir)
    benchmark_models(onnx_dir, test_dir, results_dir)
    benchmark_e2e_pipeline(raw_dir, onnx_dir, results_dir)
    print("\nKV260 CPU benchmark suite finished!", flush=True)


if __name__ == "__main__":
    main()

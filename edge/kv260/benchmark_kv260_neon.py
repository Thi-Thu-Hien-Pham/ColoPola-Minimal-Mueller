"""
Live KV260 Verification & Hardware Benchmark for C++17 + ARM NEON (`libpolar_neon.so`).

1. Verifies numerical parity & ONNX classification agreement across all 10 raw 36-PNG folders.
2. Benchmarks NEON preprocessing speed & INA260 power across threads (1, 2, 4),
   states (8, 4), norm modes (minmax, physical), and output layouts (NCHW f32, NHWC i8).
3. Benchmarks sequential (4T NEON -> 4T ORT) vs. 2-stage pipelined (2T NEON + 2T ORT)
   end-to-end Camera-RAM streaming across 100 samples per model.
"""

import argparse
import csv
import gc
import glob
import json
import os
import queue
import sys
import threading
import time
from typing import Dict, List

import numpy as np
import onnxruntime as ort

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

try:
    from colopola_mm.edge import (
        INA260PowerMonitor,
        PolarNeonPreprocessor,
        load_all_36_raw_bgr_frames,
        run_from_raw_frames_dict,
    )
except ImportError:
    from kv260_power import INA260PowerMonitor  # noqa: E402
    from polar_neon_wrapper import PolarNeonPreprocessor  # noqa: E402
    from polarimetric_pipeline import (  # noqa: E402
        load_all_36_raw_bgr_frames,
        run_from_raw_frames_dict,
    )


def write_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def verify_numerical_and_predictions(
    neon: PolarNeonPreprocessor,
    raw_dir: str,
    onnx_dir: str,
    results_dir: str,
) -> dict:
    print("\n[1/3] Verifying C++/NEON numerical parity & ONNX predictions on 10 raw folders...", flush=True)
    sample_dirs = sorted(d for d in glob.glob(os.path.join(raw_dir, "*", "*")) if os.path.isdir(d))
    assert len(sample_dirs) > 0, f"No raw folders under {raw_dir}"

    model_specs = [
        ("densenet121_m22m33_fp32.onnx", 8, "opt_8_downfirst_f32", "minmax"),
        ("densenet121_m22m33_int8.onnx", 8, "opt_8_downfirst_f32", "minmax"),
        ("resnet18_m22m33_int8.onnx", 8, "opt_8_downfirst_f32", "minmax"),
        ("dpu_polar_net_m22m33_int8.onnx", 8, "opt_8_downfirst_f32", "minmax"),
        ("dpu_polar_net_m22_fp32.onnx", 4, "opt_4_downfirst_f32", "minmax"),
    ]

    sessions = {}
    for fname, _, _, _ in model_specs:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sessions[fname] = ort.InferenceSession(os.path.join(onnx_dir, fname), sess_options=so, providers=["CPUExecutionProvider"])

    corrs_8_mm, corrs_8_ph, corrs_4_mm = [], [], []
    max_abs_8_mm, max_abs_4_mm, max_lsb_i8 = [], [], []
    preds_py = {fname: [] for fname, _, _, _ in model_specs}
    preds_neon = {fname: [] for fname, _, _, _ in model_specs}
    gt_labels = []
    folder_names = []

    for sdir in sample_dirs:
        label = 1 if os.path.basename(os.path.dirname(sdir)).lower() == "cancer" else 0
        gt_labels.append(label)
        folder_names.append(f"{os.path.basename(os.path.dirname(sdir))}/{os.path.basename(sdir)}")
        frames = load_all_36_raw_bgr_frames(sdir)

        py_8_mm, _ = run_from_raw_frames_dict(frames, "opt_8_downfirst_f32", "minmax")
        ne_8_mm, _ = neon.run_nchw_f32(frames, n_states=8, norm_mode="minmax", num_threads=4, copy_out=True)
        corrs_8_mm.append(float(np.corrcoef(py_8_mm.ravel(), ne_8_mm.ravel())[0, 1]))
        max_abs_8_mm.append(float(np.max(np.abs(py_8_mm - ne_8_mm))))

        py_8_ph, _ = run_from_raw_frames_dict(frames, "opt_8_downfirst_f32", "physical")
        ne_8_ph, _ = neon.run_nchw_f32(frames, n_states=8, norm_mode="physical", num_threads=4, copy_out=True)
        corrs_8_ph.append(float(np.corrcoef(py_8_ph.ravel(), ne_8_ph.ravel())[0, 1]))

        py_4_mm, _ = run_from_raw_frames_dict(frames, "opt_4_downfirst_f32", "minmax")
        ne_4_mm, _ = neon.run_nchw_f32(frames, n_states=4, norm_mode="minmax", num_threads=4, copy_out=True)
        corrs_4_mm.append(float(np.corrcoef(py_4_mm.ravel(), ne_4_mm.ravel())[0, 1]))
        max_abs_4_mm.append(float(np.max(np.abs(py_4_mm - ne_4_mm))))

        # Verify NHWC int8 quantization parity vs NEON NCHW f32
        in_scale = 64.0
        ne_i8, _ = neon.run_nhwc_i8(frames, n_states=8, norm_mode="minmax", num_threads=4, in_scale=in_scale, copy_out=True)
        ref_i8 = np.clip(np.round(np.transpose(ne_8_mm[0], (1, 2, 0)) * in_scale), -128, 127).astype(np.int8)
        max_lsb_i8.append(int(np.max(np.abs(ne_i8[0].astype(np.int16) - ref_i8.astype(np.int16)))))

        for fname, n_st, _, _ in model_specs:
            sess = sessions[fname]
            in_name = sess.get_inputs()[0].name
            x_py = py_8_mm if n_st == 8 else py_4_mm
            x_ne = ne_8_mm if n_st == 8 else ne_4_mm
            p_py = int(np.argmax(sess.run(None, {in_name: x_py})[0], axis=-1)[0])
            p_ne = int(np.argmax(sess.run(None, {in_name: x_ne})[0], axis=-1)[0])
            preds_py[fname].append(p_py)
            preds_neon[fname].append(p_ne)

    model_checks = {}
    for fname, _, _, _ in model_specs:
        y_gt = np.array(gt_labels)
        y_py = np.array(preds_py[fname])
        y_ne = np.array(preds_neon[fname])
        agree = int(np.sum(y_py == y_ne))
        acc_py = float(np.mean(y_py == y_gt))
        acc_ne = float(np.mean(y_ne == y_gt))
        model_checks[fname] = {
            "agreement_vs_python": f"{agree}/{len(y_gt)}",
            "python_raw10_acc": round(acc_py, 4),
            "neon_raw10_acc": round(acc_ne, 4),
        }
        print(f"  {fname:32s}: agree={agree}/{len(y_gt)} | py_acc={acc_py:.4f} | neon_acc={acc_ne:.4f}", flush=True)

    report = {
        "n_folders": len(sample_dirs),
        "folders": folder_names,
        "corr_8_minmax_min": round(min(corrs_8_mm), 6),
        "corr_8_minmax_mean": round(float(np.mean(corrs_8_mm)), 6),
        "corr_8_phys_min": round(min(corrs_8_ph), 6),
        "corr_8_phys_mean": round(float(np.mean(corrs_8_ph)), 6),
        "corr_4_minmax_min": round(min(corrs_4_mm), 6),
        "corr_4_minmax_mean": round(float(np.mean(corrs_4_mm)), 6),
        "max_abs_diff_8_mm_mean": round(float(np.mean(max_abs_8_mm)), 6),
        "max_abs_diff_4_mm_mean": round(float(np.mean(max_abs_4_mm)), 6),
        "max_lsb_diff_nhwc_i8": max(max_lsb_i8),
        "model_checks": model_checks,
    }
    print(
        f"  Correlations: 8-minmax={report['corr_8_minmax_mean']:.6f} (min={report['corr_8_minmax_min']:.6f}), "
        f"8-phys={report['corr_8_phys_mean']:.6f}, 4-minmax={report['corr_4_minmax_mean']:.6f} | max_i8_lsb={report['max_lsb_diff_nhwc_i8']}",
        flush=True,
    )
    with open(os.path.join(results_dir, "kv260_neon_verification.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    sessions.clear()
    gc.collect()
    return report


def benchmark_neon_preproc(
    neon: PolarNeonPreprocessor,
    ram_frames: List[Dict[str, np.ndarray]],
    results_dir: str,
) -> None:
    print("\n[2/3] Benchmarking C++/NEON Camera-RAM preprocessing (100 passes per config)...", flush=True)
    configs = [
        ("neon_8_minmax_nchw_f32", 8, "minmax", "nchw_f32", 1),
        ("neon_8_minmax_nchw_f32", 8, "minmax", "nchw_f32", 2),
        ("neon_8_minmax_nchw_f32", 8, "minmax", "nchw_f32", 4),
        ("neon_8_phys_nchw_f32", 8, "physical", "nchw_f32", 4),
        ("neon_4_minmax_nchw_f32", 4, "minmax", "nchw_f32", 1),
        ("neon_4_minmax_nchw_f32", 4, "minmax", "nchw_f32", 2),
        ("neon_4_minmax_nchw_f32", 4, "minmax", "nchw_f32", 4),
        ("neon_8_minmax_nhwc_i8", 8, "minmax", "nhwc_i8", 4),
        ("neon_4_minmax_nhwc_i8", 4, "minmax", "nhwc_i8", 4),
    ]

    rows = []
    n_passes = 25  # 25 x 4 folders = 100 timed samples
    for label, n_st, nmode, layout, thr in configs:
        # Warmup
        for _ in range(4):
            if layout == "nchw_f32":
                neon.run_nchw_f32(ram_frames[0], n_states=n_st, norm_mode=nmode, num_threads=thr)
            else:
                neon.run_nhwc_i8(ram_frames[0], n_states=n_st, norm_mode=nmode, num_threads=thr, in_scale=64.0)

        lat_list = []
        with INA260PowerMonitor(interval_s=0.02) as pm:
            for _ in range(n_passes):
                for frames in ram_frames:
                    if layout == "nchw_f32":
                        _, tinfo = neon.run_nchw_f32(frames, n_states=n_st, norm_mode=nmode, num_threads=thr)
                    else:
                        _, tinfo = neon.run_nhwc_i8(frames, n_states=n_st, norm_mode=nmode, num_threads=thr, in_scale=64.0)
                    lat_list.append(tinfo["t_total_ms"])

        arr = np.array(lat_list, dtype=np.float64)
        mean_ms = float(arr.mean())
        mean_w = pm.stats["mean_w"]
        energy_mj = round(mean_w * mean_ms, 2) if mean_w is not None else None
        rows.append({
            "pipeline_mode": label,
            "n_states": n_st,
            "norm_mode": nmode,
            "output_layout": layout,
            "threads": thr,
            "n_samples": len(lat_list),
            "t_total_ms_mean": round(mean_ms, 3),
            "t_total_ms_std": round(float(arr.std()), 3),
            "t_total_ms_p95": round(float(np.percentile(arr, 95)), 3),
            "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
            "mean_w": mean_w,
            "peak_w": pm.stats["peak_w"],
            "energy_mj_per_sample": energy_mj,
        })
        print(
            f"  [{label:23s} | t={thr}] {mean_ms:6.2f} +- {arr.std():4.2f} ms ({1000.0/mean_ms:6.2f} FPS) | {mean_w} W | {energy_mj} mJ",
            flush=True,
        )

    write_csv(os.path.join(results_dir, "kv260_neon_preproc_bench.csv"), rows)


def benchmark_neon_e2e(
    neon: PolarNeonPreprocessor,
    ram_frames: List[Dict[str, np.ndarray]],
    onnx_dir: str,
    results_dir: str,
) -> None:
    print("\n[3/3] Benchmarking NEON + ONNX end-to-end Camera-RAM streaming (100 samples/config)...", flush=True)
    n_stream = 100
    specs = [
        ("densenet121_m22m33_int8", 8, "minmax"),
        ("resnet18_m22m33_int8", 8, "minmax"),
        ("mobilenetv2_m22m33_int8", 8, "minmax"),
        ("dpu_polar_net_m22m33_int8", 8, "minmax"),
        ("dpu_polar_net_m22_fp32", 4, "minmax"),
        ("dpu_polar_net_m22_int8", 4, "minmax"),
    ]

    rows = []
    for onnx_stem, n_st, nmode in specs:
        opath = os.path.join(onnx_dir, f"{onnx_stem}.onnx")
        if not os.path.exists(opath):
            continue

        # 1. Sequential: 4T NEON -> 4T ORT
        so4 = ort.SessionOptions()
        so4.intra_op_num_threads = 4
        so4.inter_op_num_threads = 1
        sess4 = ort.InferenceSession(opath, sess_options=so4, providers=["CPUExecutionProvider"])
        in_name = sess4.get_inputs()[0].name
        x0, _ = neon.run_nchw_f32(ram_frames[0], n_states=n_st, norm_mode=nmode, num_threads=4)
        for _ in range(3):
            _ = sess4.run(None, {in_name: x0})

        t0 = time.perf_counter()
        with INA260PowerMonitor(interval_s=0.02) as pm_seq:
            for i in range(n_stream):
                x_in, _ = neon.run_nchw_f32(ram_frames[i % len(ram_frames)], n_states=n_st, norm_mode=nmode, num_threads=4, copy_out=False)
                _ = sess4.run(None, {in_name: x_in})
        dt_seq = time.perf_counter() - t0
        seq_ms = (dt_seq * 1000.0) / n_stream
        seq_fps = n_stream / dt_seq
        seq_w = pm_seq.stats["mean_w"]
        rows.append({
            "execution_mode": "neon_sequential_4t",
            "model_onnx": onnx_stem,
            "n_states": n_st,
            "n_stream": n_stream,
            "sustained_ms_per_sample": round(seq_ms, 3),
            "sustained_fps": round(seq_fps, 2),
            "mean_w": seq_w,
            "peak_w": pm_seq.stats["peak_w"],
            "energy_mj_per_sample": round(seq_w * seq_ms, 2) if seq_w is not None else None,
        })
        del sess4

        # 2. 2-Stage Pipelined: 2T NEON producer + 2T ORT consumer (avoids 4T+4T core contention)
        so2 = ort.SessionOptions()
        so2.intra_op_num_threads = 2
        so2.inter_op_num_threads = 1
        sess2 = ort.InferenceSession(opath, sess_options=so2, providers=["CPUExecutionProvider"])
        for _ in range(3):
            _ = sess2.run(None, {in_name: x0})

        q: "queue.Queue[object]" = queue.Queue(maxsize=4)
        sentinel = object()

        def producer() -> None:
            for i in range(n_stream):
                x_in, _ = neon.run_nchw_f32(
                    ram_frames[i % len(ram_frames)],
                    n_states=n_st,
                    norm_mode=nmode,
                    num_threads=2,
                    copy_out=True,
                )
                q.put(x_in)
            q.put(sentinel)

        t0 = time.perf_counter()
        with INA260PowerMonitor(interval_s=0.02) as pm_pipe:
            pt = threading.Thread(target=producer, daemon=True)
            pt.start()
            while True:
                item = q.get()
                if item is sentinel:
                    break
                _ = sess2.run(None, {in_name: item})
            pt.join()
        dt_pipe = time.perf_counter() - t0
        pipe_ms = (dt_pipe * 1000.0) / n_stream
        pipe_fps = n_stream / dt_pipe
        pipe_w = pm_pipe.stats["mean_w"]
        rows.append({
            "execution_mode": "neon_pipelined_2t_2t",
            "model_onnx": onnx_stem,
            "n_states": n_st,
            "n_stream": n_stream,
            "sustained_ms_per_sample": round(pipe_ms, 3),
            "sustained_fps": round(pipe_fps, 2),
            "mean_w": pipe_w,
            "peak_w": pm_pipe.stats["peak_w"],
            "energy_mj_per_sample": round(pipe_w * pipe_ms, 2) if pipe_w is not None else None,
        })
        del sess2
        gc.collect()

        print(
            f"  [{onnx_stem:26s} | {n_st}-st] seq={seq_ms:6.2f} ms ({seq_fps:5.2f} FPS, {seq_w} W) -> pipe_2t2t={pipe_ms:6.2f} ms ({pipe_fps:5.2f} FPS, {pipe_w} W)",
            flush=True,
        )

    write_csv(os.path.join(results_dir, "kv260_neon_e2e_bench.csv"), rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="KV260 C++17 ARM NEON Preprocessing & E2E Benchmark")
    parser.add_argument("--root-dir", default=ROOT_DIR, help="Directory containing onnx/, raw_samples/, libpolar_neon.so")
    parser.add_argument("--so-path", default=None, help="Explicit path to compiled libpolar_neon.so")
    args = parser.parse_args()
    base = args.root_dir
    raw_dir = os.path.join(base, "raw_samples")
    onnx_dir = os.path.join(base, "onnx")
    results_dir = os.path.join(base, "results")
    os.makedirs(results_dir, exist_ok=True)

    neon = PolarNeonPreprocessor(so_path=args.so_path or os.path.join(base, "libpolar_neon.so"))
    verify_numerical_and_predictions(neon, raw_dir, onnx_dir, results_dir)

    sample_dirs = sorted(d for d in glob.glob(os.path.join(raw_dir, "*", "*")) if os.path.isdir(d))[:4]
    ram_frames = [load_all_36_raw_bgr_frames(d) for d in sample_dirs]
    benchmark_neon_preproc(neon, ram_frames, results_dir)
    benchmark_neon_e2e(neon, ram_frames, onnx_dir, results_dir)
    print("\nKV260 C++/NEON benchmark suite finished!", flush=True)


if __name__ == "__main__":
    main()

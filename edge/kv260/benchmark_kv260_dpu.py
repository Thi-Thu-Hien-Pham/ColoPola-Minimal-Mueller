"""
Stage-2 FPGA DPU (DPUCZDX8G_ISA1_B3136) Benchmark on Kria KV260.

Execute inside `colopola-dpu-runner:2022.1` (or `xilinx/smartcam:2022.1` with numpy/cv2)
after activating the DPU overlay on the KV260 host:
    sudo xmutil unloadapp
    sudo xmutil loadapp kv260-smartcam
    docker run --rm --privileged -v /dev:/dev -v /sys:/sys -v ~/colopola_edge:/workspace \
        colopola-dpu-runner:2022.1 python3 /workspace/benchmark_kv260_dpu.py
"""

import argparse
import csv
import gc
import glob
import os
import queue
import sys
import threading
import time
from typing import Dict, List, Tuple

import numpy as np
try:
    import vart
    import xir
except ImportError:
    vart = None
    xir = None

ROOT_DIR = "/workspace"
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
    from polarimetric_pipeline import load_all_36_raw_bgr_frames, run_from_raw_frames_dict  # noqa: E402
    from polar_neon_wrapper import PolarNeonPreprocessor  # noqa: E402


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

    order = np.argsort(probs)
    sorted_p = probs[order]
    ranks = np.empty(len(probs), dtype=np.float64)
    i = 0
    while i < len(sorted_p):
        j = i + 1
        while j < len(sorted_p) and sorted_p[j] == sorted_p[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    auc = 0.0 if (n_pos == 0 or n_neg == 0) else (float(np.sum(ranks[y_true == 1])) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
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
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def create_dpu_runner(xmodel_path: str):
    graph = xir.Graph.deserialize(xmodel_path)
    subgraphs = graph.get_root_subgraph().toposort_child_subgraph()
    dpu_subs = [s for s in subgraphs if s.has_attr("device") and s.get_attr("device") == "DPU"]
    if not dpu_subs:
        raise RuntimeError(f"No DPU subgraph found in {xmodel_path}")
    runner = vart.Runner.create_runner(dpu_subs[0], "run")
    in_t = runner.get_input_tensors()[0]
    out_t = runner.get_output_tensors()[0]
    in_fix = in_t.get_attr("fix_point")
    out_fix = out_t.get_attr("fix_point")
    return graph, runner, tuple(in_t.dims), tuple(out_t.dims), float(2 ** in_fix), float(2 ** (-out_fix)), len(dpu_subs)


def run_dpu_sample(runner, in_buf: np.ndarray, out_buf: np.ndarray) -> None:
    jid = runner.execute_async([in_buf], [out_buf])
    runner.wait(jid)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="", help="Optional xmodel folder/file suffix, e.g. _ft")
    parser.add_argument("--out-prefix", default="kv260_dpu", help="Output CSV filename prefix")
    args = parser.parse_args()
    if vart is None or xir is None:
        raise RuntimeError("Vitis AI runtime (vart, xir) not available. Run inside colopola-dpu-runner:2022.1 on the KV260.")

    xmodel_root = os.path.join(ROOT_DIR, "xmodels")
    test_dir = os.path.join(ROOT_DIR, "test_data")
    raw_dir = os.path.join(ROOT_DIR, "raw_samples")
    results_dir = os.path.join(ROOT_DIR, "results")

    y_test = np.load(os.path.join(test_dir, "test_labels.npy"))
    ds_map = {
        "densenet121_m22m33": ("m22m33_minmax_test.npy", "opt_8_downfirst_f32", "minmax"),
        "densenet121_m22": ("m22_minmax_test.npy", "opt_4_downfirst_f32", "minmax"),
        "densenet121_m22m33_phys": ("m22m33_phys_test.npy", "opt_8_downfirst_f32", "physical"),
        "resnet18_m22m33": ("m22m33_minmax_test.npy", "opt_8_downfirst_f32", "minmax"),
        "mobilenetv2_m22m33": ("m22m33_minmax_test.npy", "opt_8_downfirst_f32", "minmax"),
        "dpu_polar_net_m22m33": ("m22m33_minmax_test.npy", "opt_8_downfirst_f32", "minmax"),
        "dpu_polar_net_m22": ("m22_minmax_test.npy", "opt_4_downfirst_f32", "minmax"),
    }

    model_rows = []
    e2e_rows = []
    sample_dirs = sorted(d for d in glob.glob(os.path.join(raw_dir, "*", "*")) if os.path.isdir(d))[:4]
    ram_frames = [load_all_36_raw_bgr_frames(d) for d in sample_dirs] if sample_dirs else []
    neon_prep = None
    neon_so = os.path.join(ROOT_DIR, "libpolar_neon.so")
    if os.path.exists(neon_so):
        neon_prep = PolarNeonPreprocessor(so_path=neon_so)
        print(f"Loaded C++/NEON preprocessor: {neon_so}")

    for model_key, (npy_name, preproc_mode, norm_mode) in ds_map.items():
        full_key = f"{model_key}{args.suffix}"
        xmodel_path = os.path.join(xmodel_root, full_key, f"{full_key}.xmodel")
        if not os.path.exists(xmodel_path):
            print(f"[SKIP] Missing {xmodel_path}")
            continue

        x_nchw = np.load(os.path.join(test_dir, npy_name)).astype(np.float32)
        x_nhwc = np.ascontiguousarray(np.transpose(x_nchw, (0, 2, 3, 1)))

        graph, runner, in_dims, out_dims, in_scale, out_scale, n_dpu_subs = create_dpu_runner(xmodel_path)
        in_buf = np.empty(in_dims, dtype=np.int8)
        out_buf = np.empty(out_dims, dtype=np.int8)

        # Quantize test inputs once to int8
        x_int8 = np.clip(np.round(x_nhwc * in_scale), -128, 127).astype(np.int8)

        # Warmup
        np.copyto(in_buf[0], x_int8[0])
        for _ in range(10):
            run_dpu_sample(runner, in_buf, out_buf)

        lat_ms = []
        logits_all = []
        with INA260PowerMonitor(interval_s=0.02) as pm:
            for i in range(len(x_int8)):
                np.copyto(in_buf[0], x_int8[i])
                t0 = time.perf_counter()
                run_dpu_sample(runner, in_buf, out_buf)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                logits_all.append(out_buf[0].astype(np.float32) * out_scale)

        logits = np.stack(logits_all, axis=0)
        e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = (e / np.sum(e, axis=1, keepdims=True))[:, 1]
        m = compute_binary_metrics_np(y_test, probs)

        mean_lat = float(np.mean(lat_ms))
        mean_w = pm.stats["mean_w"]
        model_rows.append({
            "model_key": model_key,
            "n_dpu_subgraphs": n_dpu_subs,
            "n_test": len(y_test),
            "latency_ms_mean": round(mean_lat, 3),
            "latency_ms_std": round(float(np.std(lat_ms)), 3),
            "latency_ms_p95": round(float(np.percentile(lat_ms, 95)), 3),
            "fps": round(1000.0 / max(mean_lat, 1e-6), 2),
            "mean_w": mean_w,
            "peak_w": pm.stats["peak_w"],
            "energy_mj_per_sample": round(mean_w * mean_lat, 2) if mean_w is not None else None,
            "xmodel_mb": round(os.path.getsize(xmodel_path) / (1024.0 * 1024.0), 3),
            **m,
        })
        print(
            f"[DPU | {model_key:22s}] lat={mean_lat:6.2f} ms ({1000.0/mean_lat:6.1f} FPS) | acc={m['acc']:.4f} auc={m['auc']:.4f} | {mean_w} W"
        )

        # End-to-end PS(ARM preprocessing) -> PL(FPGA DPU) 2-stage async benchmark
        if ram_frames:
            n_stream = 50
            q: "queue.Queue[object]" = queue.Queue(maxsize=4)
            sentinel = object()

            def producer() -> None:
                for i in range(n_stream):
                    t_nchw, _ = run_from_raw_frames_dict(ram_frames[i % len(ram_frames)], preproc_mode, norm_mode)
                    t_nhwc = np.transpose(t_nchw[0], (1, 2, 0))
                    q.put(np.clip(np.round(t_nhwc * in_scale), -128, 127).astype(np.int8))
                q.put(sentinel)

            t0 = time.perf_counter()
            with INA260PowerMonitor(interval_s=0.02) as pm_e2e:
                pt = threading.Thread(target=producer, daemon=True)
                pt.start()
                while True:
                    item = q.get()
                    if item is sentinel:
                        break
                    np.copyto(in_buf[0], item)
                    run_dpu_sample(runner, in_buf, out_buf)
                pt.join()
            dt = time.perf_counter() - t0
            ms_per = (dt * 1000.0) / n_stream
            w_e2e = pm_e2e.stats["mean_w"]
            e2e_rows.append({
                "execution_mode": "ps_arm_plus_pl_dpu_pipelined",
                "model_key": model_key,
                "preproc_mode": preproc_mode,
                "n_stream": n_stream,
                "sustained_ms_per_sample": round(ms_per, 3),
                "sustained_fps": round(n_stream / dt, 2),
                "mean_w": w_e2e,
                "peak_w": pm_e2e.stats["peak_w"],
                "energy_mj_per_sample": round(w_e2e * ms_per, 2) if w_e2e is not None else None,
            })

            if neon_prep is not None:
                n_states = 4 if "opt_4" in preproc_mode else 8
                qn: "queue.Queue[object]" = queue.Queue(maxsize=4)

                def neon_producer() -> None:
                    for i in range(n_stream):
                        t_nhwc_i8, _ = neon_prep.run_nhwc_i8(
                            ram_frames[i % len(ram_frames)],
                            n_states=n_states,
                            norm_mode=norm_mode,
                            num_threads=4,
                            in_scale=in_scale,
                            copy_out=True,
                        )
                        qn.put(t_nhwc_i8[0])
                    qn.put(sentinel)

                t0_n = time.perf_counter()
                with INA260PowerMonitor(interval_s=0.02) as pm_neon:
                    pt_n = threading.Thread(target=neon_producer, daemon=True)
                    pt_n.start()
                    while True:
                        item = qn.get()
                        if item is sentinel:
                            break
                        np.copyto(in_buf[0], item)
                        run_dpu_sample(runner, in_buf, out_buf)
                    pt_n.join()
                dt_n = time.perf_counter() - t0_n
                ms_n = (dt_n * 1000.0) / n_stream
                w_n = pm_neon.stats["mean_w"]
                e2e_rows.append({
                    "execution_mode": "ps_neon_plus_pl_dpu_pipelined",
                    "model_key": model_key,
                    "preproc_mode": f"neon_{n_states}_{norm_mode}_nhwc_i8",
                    "n_stream": n_stream,
                    "sustained_ms_per_sample": round(ms_n, 3),
                    "sustained_fps": round(n_stream / dt_n, 2),
                    "mean_w": w_n,
                    "peak_w": pm_neon.stats["peak_w"],
                    "energy_mj_per_sample": round(w_n * ms_n, 2) if w_n is not None else None,
                })
            print(
                f"  [E2E | {model_key:22s}] py_pipe={ms_per:6.2f} ms ({n_stream/dt:5.2f} FPS) | "
                + (f"neon_pipe={ms_n:6.2f} ms ({n_stream/dt_n:5.2f} FPS, {w_n} W)" if neon_prep is not None else "no neon"),
                flush=True,
            )

        del runner
        del graph
        gc.collect()

    write_csv(os.path.join(results_dir, f"{args.out_prefix}_model_bench.csv"), model_rows)
    write_csv(os.path.join(results_dir, f"{args.out_prefix}_e2e_bench.csv"), e2e_rows)
    print("DPU benchmark finished!")


if __name__ == "__main__":
    main()

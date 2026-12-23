"""Validation-selected static INT8 requantization for exported ONNX models.

Compares per-channel vs. per-tensor and MinMax vs. Percentile calibration strictly
on the 92-sample validation split before reporting metrics on the 115-sample test split.
"""

import argparse
import json
import os
import shutil
import time
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch

from colopola_mm.models import MuellerChannelAdapter

ALL_MM_ELEMENTS = [
    "m12", "m13", "m14",
    "m21", "m22", "m23", "m24",
    "m31", "m32", "m33", "m34",
    "m41", "m42", "m43", "m44",
]
MM_IDX = {e: i for i, e in enumerate(ALL_MM_ELEMENTS)}


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "acc": float(accuracy_score(y_true, preds)),
        "rec": float(recall_score(y_true, preds, zero_division=0)),
        "prec": float(precision_score(y_true, preds, zero_division=0)),
        "spec": float(tn / max(tn + fp, 1)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "auc": float(roc_auc_score(y_true, probs)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Requantize exported FP32 ONNX models to Static INT8 via validation selection.")
    parser.add_argument("--cache-dir", required=True, help="Directory containing cache_224 numpy files and meta.json")
    parser.add_argument("--onnx-dir", default="outputs/edge/artifacts/onnx", help="Directory containing *_fp32.onnx models")
    parser.add_argument("--output-dir", default="outputs/edge", help="Edge output root containing artifacts/ and results/")
    args = parser.parse_args()

    try:
        import onnxruntime as ort
        from onnxruntime.quantization import (
            CalibrationDataReader,
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quantize_static,
        )
        from onnxruntime.quantization.shape_inference import quant_pre_process
    except ImportError as exc:
        raise ImportError(
            "ONNX requantization requires optional edge dependencies. "
            "Install with: pip install -e '.[edge]'"
        ) from exc

    class NumpyCalibReader(CalibrationDataReader):
        def __init__(self, arr: np.ndarray, input_name: str = "input"):
            self.arr = np.ascontiguousarray(arr, dtype=np.float32)
            self.input_name = input_name
            self.idx = 0

        def get_next(self) -> Optional[Dict[str, np.ndarray]]:
            if self.idx >= len(self.arr):
                return None
            sample = self.arr[self.idx : self.idx + 1]
            self.idx += 1
            return {self.input_name: sample}

        def rewind(self) -> None:
            self.idx = 0

    def eval_onnx(onnx_path: str, x_np: np.ndarray, y_np: np.ndarray) -> Tuple[dict, float]:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        dummy = np.ascontiguousarray(x_np[:1], dtype=np.float32)
        for _ in range(3):
            _ = sess.run(None, {in_name: dummy})
        logits_list, lat_ms = [], []
        for i in range(len(x_np)):
            inp = np.ascontiguousarray(x_np[i : i + 1], dtype=np.float32)
            t0 = time.perf_counter()
            out = sess.run(None, {in_name: inp})[0]
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            logits_list.append(out)
        logits = np.concatenate(logits_list, axis=0)
        e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = (e / np.sum(e, axis=1, keepdims=True))[:, 1]
        return compute_metrics(y_np, probs), float(np.mean(lat_ms))

    calib_dir = os.path.join(args.output_dir, "artifacts", "calib_data")
    test_dir = os.path.join(args.output_dir, "artifacts", "test_data")
    res_dir = os.path.join(args.output_dir, "results")
    summary_csv = os.path.join(res_dir, "pc_model_summary.csv")
    backup_csv = os.path.join(res_dir, "pc_model_summary_pertensor_naive.csv")
    if os.path.exists(summary_csv) and not os.path.exists(backup_csv):
        shutil.copy2(summary_csv, backup_csv)

    orig_df = pd.read_csv(summary_csv)
    meta_by_model = {r["model_key"]: r.to_dict() for _, r in orig_df[orig_df["precision"] == "fp32"].iterrows()}

    with open(os.path.join(args.cache_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    n_tr, n_va = meta["n_train"], meta["n_valid"]
    labels = np.array(meta["labels"], dtype=np.int64)
    idx_va = np.arange(n_tr, n_tr + n_va)
    y_va = labels[idx_va]
    y_te = np.load(os.path.join(test_dir, "test_labels.npy")).astype(np.int64)

    data_mm = np.load(os.path.join(args.cache_dir, "data_mm_uint8.npy"))
    raw36 = np.load(os.path.join(args.cache_dir, "raw36_uint8.npy"))
    phys15 = np.load(os.path.join(args.cache_dir, "phys15_f16.npy"))

    def prep_mm(arr_uint8: np.ndarray, ch_idx: list) -> np.ndarray:
        sub = arr_uint8[:, ch_idx].astype(np.float32)
        t = torch.from_numpy((sub / 255.0 - 0.5) * 2.0)
        return MuellerChannelAdapter(mode="cyclic_3", target_channels=3)(t).numpy().astype(np.float32)

    raw36_f32 = ((raw36.astype(np.float32) / 255.0) - 0.5) * 2.0
    m22m33_va = prep_mm(data_mm[idx_va], [MM_IDX["m22"], MM_IDX["m33"]])
    m22_va = prep_mm(data_mm[idx_va], [MM_IDX["m22"]])
    m22m33_phys_va = MuellerChannelAdapter(mode="cyclic_3", target_channels=3)(
        torch.from_numpy(phys15[idx_va][:, [MM_IDX["m22"], MM_IDX["m33"]]].astype(np.float32))
    ).numpy().astype(np.float32)

    val_map = {"raw36": raw36_f32[idx_va], "m22m33_minmax": m22m33_va, "m22_minmax": m22_va, "m22m33_phys": m22m33_phys_va}
    calib_map = {
        "raw36": raw36_f32[:128],
        "m22m33_minmax": np.load(os.path.join(calib_dir, "m22m33_minmax_calib.npy")).astype(np.float32),
        "m22_minmax": np.load(os.path.join(calib_dir, "m22_minmax_calib.npy")).astype(np.float32),
        "m22m33_phys": np.load(os.path.join(calib_dir, "m22m33_phys_calib.npy")).astype(np.float32),
    }
    test_map = {
        "raw36": ((np.load(os.path.join(test_dir, "raw36_test_u8.npy")).astype(np.float32) / 255.0) - 0.5) * 2.0,
        "m22m33_minmax": np.load(os.path.join(test_dir, "m22m33_minmax_test.npy")).astype(np.float32),
        "m22_minmax": np.load(os.path.join(test_dir, "m22_minmax_test.npy")).astype(np.float32),
        "m22m33_phys": np.load(os.path.join(test_dir, "m22m33_phys_test.npy")).astype(np.float32),
    }

    model_keys = [
        ("densenet121_raw36", "raw36"),
        ("densenet121_m22m33", "m22m33_minmax"),
        ("densenet121_m22", "m22_minmax"),
        ("densenet121_m22m33_phys", "m22m33_phys"),
        ("resnet18_m22m33", "m22m33_minmax"),
        ("mobilenetv2_m22m33", "m22m33_minmax"),
        ("dpu_polar_net_m22m33", "m22m33_minmax"),
        ("dpu_polar_net_m22", "m22_minmax"),
    ]
    candidates = [
        ("PC_All_MinMax", True, None, CalibrationMethod.MinMax),
        ("PC_All_Percentile", True, None, CalibrationMethod.Percentile),
        ("PT_All_MinMax", False, None, CalibrationMethod.MinMax),
        ("PC_Conv_Percentile", True, ["Conv", "Gemm", "MatMul"], CalibrationMethod.Percentile),
    ]

    rows = []
    for model_key, ds_key in model_keys:
        fp32_path = os.path.join(args.onnx_dir, f"{model_key}_fp32.onnx")
        prep_path = os.path.join(args.onnx_dir, f"{model_key}_prep.onnx")
        int8_path = os.path.join(args.onnx_dir, f"{model_key}_int8.onnx")
        quant_pre_process(fp32_path, prep_path, skip_symbolic_shape=False)

        best_score, best_tmp, best_name = (-1.0, -1.0), None, None
        for idx_c, (c_name, per_ch, op_types, m_enum) in enumerate(candidates):
            tmp_out = os.path.join(args.onnx_dir, f"{model_key}_int8_{idx_c}.onnx")
            kwargs = dict(
                model_input=prep_path,
                model_output=tmp_out,
                calibration_data_reader=NumpyCalibReader(calib_map[ds_key]),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=m_enum,
                per_channel=per_ch,
                reduce_range=False,
            )
            if op_types is not None:
                kwargs["op_types_to_quantize"] = op_types
            quantize_static(**kwargs)
            val_m, _ = eval_onnx(tmp_out, val_map[ds_key], y_va)
            score = (val_m["f1"], val_m["auc"])
            print(f"  [{model_key:23s} | {c_name:18s}] val_f1={val_m['f1']:.4f} val_acc={val_m['acc']:.4f} val_auc={val_m['auc']:.4f}", flush=True)
            if score > best_score:
                best_score, best_tmp, best_name = score, tmp_out, c_name

        shutil.move(best_tmp, int8_path)
        for idx_c in range(len(candidates)):
            leftover = os.path.join(args.onnx_dir, f"{model_key}_int8_{idx_c}.onnx")
            if os.path.exists(leftover):
                os.remove(leftover)
        if os.path.exists(prep_path):
            os.remove(prep_path)

        base_meta = dict(meta_by_model[model_key])
        base_meta["calib_method"] = None
        rows.append(base_meta)

        int8_m, int8_lat = eval_onnx(int8_path, test_map[ds_key], y_te)
        int8_row = dict(base_meta)
        int8_row.update({
            "precision": "int8",
            "calib_method": best_name,
            "onnx_mb": round(os.path.getsize(int8_path) / (1024.0 * 1024.0), 3),
            "pc_cpu_lat_ms": round(int8_lat, 3),
            "max_pt_diff": None,
            **int8_m,
        })
        rows.append(int8_row)
        print(f"=> [{model_key:23s}] selected={best_name} | INT8 test_acc={int8_m['acc']:.4f} test_auc={int8_m['auc']:.4f} ({int8_lat:.2f} ms)", flush=True)

    pd.DataFrame(rows).to_csv(summary_csv, index=False)
    print(f"\nUpdated {summary_csv} cleanly!", flush=True)


if __name__ == "__main__":
    main()

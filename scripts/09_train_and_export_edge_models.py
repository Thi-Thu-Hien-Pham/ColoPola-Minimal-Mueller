"""Train, knowledge-distill, export (FP32 ONNX), and statically INT8-quantize edge models.

Trains DenseNet-121, ResNet-18, MobileNetV2, and DPU-native DPUPolarNet on the
ColoPola 365/92/115 split using `colopola_mm`, saves seed-42 checkpoints and
calibration/test bundles, and exports ONNX FP32/INT8 artifacts for AMD Kria KV260.
"""

import argparse
import copy
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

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
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models

from colopola_mm.edge.pipeline import run_opt_8_downfirst_f32
from colopola_mm.models import DPUPolarNet, MuellerChannelAdapter, adapt_conv_in_channels

ALL_MM_ELEMENTS = [
    "m12", "m13", "m14",
    "m21", "m22", "m23", "m24",
    "m31", "m32", "m33", "m34",
    "m41", "m42", "m43", "m44",
]
MM_IDX = {e: i for i, e in enumerate(ALL_MM_ELEMENTS)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LogitsWrapper(nn.Module):
    """Wraps a model exposing `forward_logits` for clean ONNX tracing."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model.forward_logits(x)


def build_edge_backbone(arch: str, in_channels: int, num_classes: int = 2) -> nn.Module:
    if arch == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.classifier.in_features, num_classes))
        if in_channels != 3:
            m.features.conv0 = adapt_conv_in_channels(m.features.conv0, in_channels, preserve_variance=True)
        return m
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.fc.in_features, num_classes))
        if in_channels != 3:
            m.conv1 = adapt_conv_in_channels(m.conv1, in_channels, preserve_variance=True)
        return m
    if arch == "mobilenetv2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.classifier[1].in_features, num_classes))
        if in_channels != 3:
            m.features[0][0] = adapt_conv_in_channels(m.features[0][0], in_channels, preserve_variance=True)
        return m
    if arch == "dpu_polar_net":
        return DPUPolarNet(in_channels=in_channels, num_classes=num_classes, dropout=0.2)
    raise ValueError(f"Unknown arch: {arch}")


def augment_dihedral(xb: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    b = xb.shape[0]
    dev = xb.device
    h = torch.rand((b, 1, 1, 1), generator=gen, device=dev) > 0.5
    v = torch.rand((b, 1, 1, 1), generator=gen, device=dev) > 0.5
    t = torch.rand((b, 1, 1, 1), generator=gen, device=dev) > 0.5
    xb = torch.where(h, torch.flip(xb, dims=[3]), xb)
    xb = torch.where(v, torch.flip(xb, dims=[2]), xb)
    xb = torch.where(t, xb.transpose(2, 3), xb)
    return xb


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


def extract_logits(model: nn.Module, xb: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "forward_logits"):
        return model.forward_logits(xb)
    out = model(xb)
    return out.logits if hasattr(out, "logits") else out


def train_one(
    name: str,
    arch: str,
    in_channels: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va_np: np.ndarray,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    seed: int,
    device: torch.device,
    teacher_model: Optional[nn.Module] = None,
    kd_alpha: float = 0.5,
    kd_temp: float = 3.0,
    dry_run: bool = False,
) -> Tuple[nn.Module, dict]:
    set_seed(seed)
    is_scratch = arch == "dpu_polar_net"
    epochs = 1 if dry_run else (60 if is_scratch else 20)
    lr = 5e-4 if is_scratch else 2e-4
    batch_size = 32

    model = build_edge_backbone(arch, in_channels=in_channels, num_classes=2).to(device)
    if teacher_model is not None:
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n_tr = x_tr.shape[0]

    best_f1 = -1.0
    best_loss = float("inf")
    best_state = None
    best_epoch = -1

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            xb = augment_dihedral(x_tr[idx], gen)
            yb = y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = extract_logits(model, xb)
            ce_loss = criterion(logits, yb)
            if teacher_model is not None:
                with torch.no_grad():
                    t_logits = extract_logits(teacher_model, xb)
                kd_loss = F.kl_div(
                    F.log_softmax(logits / kd_temp, dim=-1),
                    F.softmax(t_logits / kd_temp, dim=-1),
                    reduction="batchmean",
                ) * (kd_temp * kd_temp)
                loss = (1.0 - kd_alpha) * ce_loss + kd_alpha * kd_loss
            else:
                loss = ce_loss
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_logits = []
        with torch.no_grad():
            for i in range(0, x_va.shape[0], batch_size):
                val_logits.append(extract_logits(model, x_va[i : i + batch_size]))
        v_logits = torch.cat(val_logits, dim=0)
        v_loss = float(criterion(v_logits, torch.from_numpy(y_va_np).to(device=device, dtype=torch.long)).item())
        v_preds = v_logits.argmax(dim=-1).cpu().numpy()
        v_f1 = float(f1_score(y_va_np, v_preds, zero_division=0))
        if (v_f1 > best_f1) or (abs(v_f1 - best_f1) < 1e-6 and v_loss < best_loss):
            best_f1 = v_f1
            best_loss = v_loss
            best_epoch = ep + 1
            best_state = copy.deepcopy(model.state_dict())

    train_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        te_logits = torch.cat(
            [extract_logits(model, x_te[i : i + batch_size]) for i in range(0, x_te.shape[0], batch_size)],
            dim=0,
        )
        te_probs = F.softmax(te_logits, dim=-1)[:, 1].cpu().numpy()

    m = compute_metrics(y_te_np, te_probs)
    m.update({
        "model_key": name,
        "arch": arch,
        "in_channels": in_channels,
        "seed": seed,
        "best_epoch": best_epoch,
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "train_s": round(train_s, 2),
    })
    return model, m


def _export_and_quantize_onnx(
    cpu_model: nn.Module,
    name: str,
    arch: str,
    ds_key: str,
    in_c: int,
    params_m: float,
    arr: np.ndarray,
    calib_idx: np.ndarray,
    idx_te: np.ndarray,
    y_te_np: np.ndarray,
    onnx_dir: str,
) -> List[dict]:
    try:
        import onnx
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
            "ONNX export/quantization requires optional edge dependencies. "
            "Install with: pip install -e '.[edge]'"
        ) from exc

    class NumpyCalibReader(CalibrationDataReader):
        def __init__(self, data: np.ndarray, input_name: str = "input"):
            self.arr = np.ascontiguousarray(data, dtype=np.float32)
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

    def eval_onnx_model(onnx_path: str, x_test_np: np.ndarray, y_true: np.ndarray) -> Tuple[dict, float]:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        dummy = np.ascontiguousarray(x_test_np[:1], dtype=np.float32)
        for _ in range(5):
            _ = sess.run(None, {in_name: dummy})
        logits_list, lat_ms = [], []
        for i in range(len(x_test_np)):
            inp = np.ascontiguousarray(x_test_np[i : i + 1], dtype=np.float32)
            t0 = time.perf_counter()
            out = sess.run(None, {in_name: inp})[0]
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            logits_list.append(out)
        logits = np.concatenate(logits_list, axis=0)
        e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = (e / np.sum(e, axis=1, keepdims=True))[:, 1]
        return compute_metrics(y_true, probs), float(np.mean(lat_ms))

    export_mod = LogitsWrapper(cpu_model) if hasattr(cpu_model, "forward_logits") else cpu_model
    export_mod.eval()
    dummy_in = torch.randn(1, in_c, 224, 224, dtype=torch.float32)
    fp32_onnx = os.path.join(onnx_dir, f"{name}_fp32.onnx")
    torch.onnx.export(
        export_mod,
        dummy_in,
        fp32_onnx,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )
    onnx.checker.check_model(fp32_onnx)

    with torch.no_grad():
        pt_out = export_mod(torch.from_numpy(arr[idx_te[:8]])).numpy()
    sess_chk = ort.InferenceSession(fp32_onnx, providers=["CPUExecutionProvider"])
    ort_out = np.concatenate([sess_chk.run(None, {"input": arr[idx_te[j : j + 1]]})[0] for j in range(8)], axis=0)
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    assert max_diff < 1e-4, f"ONNX parity mismatch for {name}: {max_diff}"

    prep_onnx = os.path.join(onnx_dir, f"{name}_prep.onnx")
    int8_onnx = os.path.join(onnx_dir, f"{name}_int8.onnx")
    quant_pre_process(fp32_onnx, prep_onnx, skip_symbolic_shape=False)
    quantize_static(
        model_input=prep_onnx,
        model_output=int8_onnx,
        calibration_data_reader=NumpyCalibReader(arr[calib_idx], input_name="input"),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=False,
    )
    if os.path.exists(prep_onnx):
        os.remove(prep_onnx)

    fp32_m, fp32_lat = eval_onnx_model(fp32_onnx, arr[idx_te], y_te_np)
    int8_m, int8_lat = eval_onnx_model(int8_onnx, arr[idx_te], y_te_np)
    rows = []
    for prec_label, om, lat_ms, opath in (
        ("fp32", fp32_m, fp32_lat, fp32_onnx),
        ("int8", int8_m, int8_lat, int8_onnx),
    ):
        rows.append({
            "model_key": name,
            "arch": arch,
            "dataset_key": ds_key,
            "in_channels": in_c,
            "precision": prec_label,
            "params_M": params_m,
            "onnx_mb": round(os.path.getsize(opath) / (1024.0 * 1024.0), 3),
            "pc_cpu_lat_ms": round(lat_ms, 3),
            "max_pt_diff": round(max_diff, 7) if prec_label == "fp32" else None,
            **om,
        })
    print(
        f"  [ONNX] parity={max_diff:.2e} | FP32 acc={fp32_m['acc']:.4f} auc={fp32_m['auc']:.4f} ({fp32_lat:.2f} ms) "
        f"| INT8 acc={int8_m['acc']:.4f} auc={int8_m['auc']:.4f} ({int8_lat:.2f} ms)",
        flush=True,
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, distill, export ONNX, and statically quantize ColoPola edge models.")
    parser.add_argument("--cache-dir", required=True, help="Directory containing cache_224 numpy files and meta.json")
    parser.add_argument("--raw-dir", default=None, help="Optional directory containing raw 36-state folders for live verification")
    parser.add_argument("--output-dir", default="outputs/edge", help="Output directory for artifacts/ and results/")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456], help="Random seeds for workstation training")
    parser.add_argument("--skip-onnx", action="store_true", help="Train checkpoints only without exporting ONNX")
    parser.add_argument("--dry-run", action="store_true", help="Run 1-epoch smoke test per model/seed")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    with open(os.path.join(args.cache_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    n_tr, n_va, n_te = meta["n_train"], meta["n_valid"], meta["n_test"]
    labels = np.array(meta["labels"], dtype=np.int64)
    ordered_paths = meta["ordered_paths"]

    idx_tr = np.arange(0, n_tr)
    idx_va = np.arange(n_tr, n_tr + n_va)
    idx_te = np.arange(n_tr + n_va, n_tr + n_va + n_te)

    y_tr_np, y_va_np, y_te_np = labels[idx_tr], labels[idx_va], labels[idx_te]
    data_mm = np.load(os.path.join(args.cache_dir, "data_mm_uint8.npy"))
    raw36 = np.load(os.path.join(args.cache_dir, "raw36_uint8.npy"))
    phys15 = np.load(os.path.join(args.cache_dir, "phys15_f16.npy"))

    def prep_mm(arr_uint8: np.ndarray, ch_idx: List[int], adapter_mode: str) -> np.ndarray:
        sub = arr_uint8[:, ch_idx].astype(np.float32)
        t = torch.from_numpy((sub / 255.0 - 0.5) * 2.0)
        return MuellerChannelAdapter(mode=adapter_mode, target_channels=3)(t).numpy().astype(np.float32)

    m22m33_minmax = prep_mm(data_mm, [MM_IDX["m22"], MM_IDX["m33"]], "cyclic_3")
    m22_minmax = prep_mm(data_mm, [MM_IDX["m22"]], "cyclic_3")
    m22m33_phys_raw = phys15[:, [MM_IDX["m22"], MM_IDX["m33"]]].astype(np.float32)
    m22m33_phys = MuellerChannelAdapter(mode="cyclic_3", target_channels=3)(torch.from_numpy(m22m33_phys_raw)).numpy().astype(np.float32)
    raw36_f32 = ((raw36.astype(np.float32) / 255.0) - 0.5) * 2.0

    if args.raw_dir and os.path.isdir(args.raw_dir):
        print("\nVerifying down-first pipeline vs cached test distributions (3 samples)...", flush=True)
        for k in (idx_te[0], idx_te[1], idx_te[-1]):
            sdir = os.path.join(args.raw_dir, ordered_paths[k].replace("/", os.sep))
            if os.path.isdir(sdir):
                live_mm, _ = run_opt_8_downfirst_f32(sdir, norm_mode="minmax")
                live_ph, _ = run_opt_8_downfirst_f32(sdir, norm_mode="physical")
                c_mm = float(np.corrcoef(live_mm[0].ravel(), m22m33_minmax[k].ravel())[0, 1])
                c_ph = float(np.corrcoef(live_ph[0].ravel(), m22m33_phys[k].ravel())[0, 1])
                print(f"  {ordered_paths[k]}: corr(live_minmax, cache)={c_mm:.4f} | corr(live_phys, cache)={c_ph:.4f}", flush=True)

    datasets = {
        "raw36": raw36_f32,
        "m22m33_minmax": m22m33_minmax,
        "m22_minmax": m22_minmax,
        "m22m33_phys": m22m33_phys,
    }

    set_seed(42)
    pos_tr = idx_tr[y_tr_np == 1]
    neg_tr = idx_tr[y_tr_np == 0]
    calib_idx = np.concatenate([
        np.random.choice(pos_tr, size=min(64, len(pos_tr)), replace=False),
        np.random.choice(neg_tr, size=min(64, len(neg_tr)), replace=False),
    ])
    np.random.shuffle(calib_idx)

    calib_dir = os.path.join(args.output_dir, "artifacts", "calib_data")
    test_dir = os.path.join(args.output_dir, "artifacts", "test_data")
    ckpt_dir = os.path.join(args.output_dir, "artifacts", "checkpoints")
    onnx_dir = os.path.join(args.output_dir, "artifacts", "onnx")
    res_dir = os.path.join(args.output_dir, "results")
    for d in (calib_dir, test_dir, ckpt_dir, onnx_dir, res_dir):
        os.makedirs(d, exist_ok=True)

    np.save(os.path.join(calib_dir, "m22m33_minmax_calib.npy"), m22m33_minmax[calib_idx])
    np.save(os.path.join(calib_dir, "m22_minmax_calib.npy"), m22_minmax[calib_idx])
    np.save(os.path.join(calib_dir, "m22m33_phys_calib.npy"), m22m33_phys[calib_idx])
    np.save(os.path.join(test_dir, "m22m33_minmax_test.npy"), m22m33_minmax[idx_te])
    np.save(os.path.join(test_dir, "m22_minmax_test.npy"), m22_minmax[idx_te])
    np.save(os.path.join(test_dir, "m22m33_phys_test.npy"), m22m33_phys[idx_te])
    np.save(os.path.join(test_dir, "raw36_test_u8.npy"), raw36[idx_te])
    np.save(os.path.join(test_dir, "test_labels.npy"), y_te_np)
    with open(os.path.join(test_dir, "test_paths.json"), "w", encoding="utf-8") as f:
        json.dump([ordered_paths[i] for i in idx_te], f, indent=2)

    specs = [
        ("densenet121_raw36", "densenet121", 36, "raw36", None),
        ("densenet121_m22m33", "densenet121", 3, "m22m33_minmax", None),
        ("densenet121_m22", "densenet121", 3, "m22_minmax", None),
        ("densenet121_m22m33_phys", "densenet121", 3, "m22m33_phys", None),
        ("resnet18_m22m33", "resnet18", 3, "m22m33_minmax", None),
        ("mobilenetv2_m22m33", "mobilenetv2", 3, "m22m33_minmax", None),
        ("dpu_polar_net_m22m33", "dpu_polar_net", 3, "m22m33_minmax", "densenet121_m22m33"),
        ("dpu_polar_net_m22", "dpu_polar_net", 3, "m22_minmax", "densenet121_m22"),
    ]

    seed_rows, onnx_rows = [], []
    seed42_teachers: Dict[str, nn.Module] = {}
    y_tr_t = torch.from_numpy(y_tr_np).to(device=device, dtype=torch.long)

    for name, arch, in_c, ds_key, teacher_key in specs:
        arr = datasets[ds_key]
        x_tr_t = torch.from_numpy(arr[idx_tr]).to(device=device, dtype=torch.float32)
        x_va_t = torch.from_numpy(arr[idx_va]).to(device=device, dtype=torch.float32)
        x_te_t = torch.from_numpy(arr[idx_te]).to(device=device, dtype=torch.float32)
        teacher = seed42_teachers.get(teacher_key) if teacher_key else None

        print(f"\n=== Training {name} ({arch}, in_c={in_c}, ds={ds_key}, teacher={teacher_key}) ===", flush=True)
        for seed in args.seeds:
            model, rec = train_one(
                name=name,
                arch=arch,
                in_channels=in_c,
                x_tr=x_tr_t,
                y_tr=y_tr_t,
                x_va=x_va_t,
                y_va_np=y_va_np,
                x_te=x_te_t,
                y_te_np=y_te_np,
                seed=seed,
                device=device,
                teacher_model=teacher,
                dry_run=args.dry_run,
            )
            rec["dataset_key"] = ds_key
            seed_rows.append(rec)
            print(
                f"  seed={seed:4d} | ep={rec['best_epoch']:2d} | acc={rec['acc']:.4f} rec={rec['rec']:.4f} "
                f"spec={rec['spec']:.4f} f1={rec['f1']:.4f} auc={rec['auc']:.4f} | {rec['train_s']:.1f}s",
                flush=True,
            )

            if seed == args.seeds[0]:
                cpu_model = copy.deepcopy(model).cpu().eval()
                if teacher_key is None and name in ("densenet121_m22m33", "densenet121_m22"):
                    seed42_teachers[name] = copy.deepcopy(model).eval()
                torch.save(cpu_model.state_dict(), os.path.join(ckpt_dir, f"{name}.pth"))
                if not args.skip_onnx:
                    onnx_rows.extend(_export_and_quantize_onnx(
                        cpu_model=cpu_model,
                        name=name,
                        arch=arch,
                        ds_key=ds_key,
                        in_c=in_c,
                        params_m=rec["params_M"],
                        arr=arr,
                        calib_idx=calib_idx,
                        idx_te=idx_te,
                        y_te_np=y_te_np,
                        onnx_dir=onnx_dir,
                    ))

    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(os.path.join(res_dir, "pc_3seed_training_runs.csv"), index=False)
    if onnx_rows:
        pd.DataFrame(onnx_rows).to_csv(os.path.join(res_dir, "pc_model_summary.csv"), index=False)

    agg = (
        df_seeds.groupby(["model_key", "arch", "dataset_key", "in_channels", "params_M"], as_index=False)
        .agg(
            acc_mean=("acc", "mean"), acc_std=("acc", "std"),
            rec_mean=("rec", "mean"), rec_std=("rec", "std"),
            spec_mean=("spec", "mean"), spec_std=("spec", "std"),
            f1_mean=("f1", "mean"), f1_std=("f1", "std"),
            auc_mean=("auc", "mean"), auc_std=("auc", "std"),
        )
    )
    agg.to_csv(os.path.join(res_dir, "pc_3seed_summary.csv"), index=False)
    print(f"\nSaved checkpoints, calibration/test bundles, and summaries under {args.output_dir}.", flush=True)


if __name__ == "__main__":
    main()

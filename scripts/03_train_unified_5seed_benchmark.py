"""
Unified 5-Seed Polarimetric Benchmark Suite (GPU-Resident & Fused AdamW).

Executes the shared evaluation protocol across:
1. All 15 individual Mueller matrix elements on DenseNet-121 (5 seeds)
2. Controlled comparison on DenseNet-121 including theory triplets,
   Depolarization-Retardance [m22, m33, m34], Lu-Chipman [Delta_LC, R_LC, D_LC],
   MMT [Delta, b, t], Full 15 Mueller, and Raw 36 States (5 seeds)
3. All 13 third-channel candidates for [m22, m33] on DenseNet-121 with
   exact numerical zero-padding = 0.0 (5 seeds)
4. Cross-architecture benchmark across 4 ImageNet-pretrained backbones
   (DenseNet-121, Swin-T, DeiT-T, MambaOut-T) + 1 scratch-trained
   2D SSM (VisionMamba-SS2D) across 8 shared strategies (5 seeds)
5. Classical ML baselines: Random Forest & RBF-SVM on 30D spatial summary features (5 seeds)
6. Synchronized FP32 Batch-Size-1 GPU Latency Profiler (25 warmup + 100 timed passes)

Saves all per-run records, per-sample predictions, and aggregated evaluation CSVs.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from colopola_mm.models import MuellerChannelAdapter, PretrainedModelCache  # noqa: E402
from colopola_mm.physics import ALL_MM_ELEMENTS, MM_INDEX  # noqa: E402
from colopola_mm.training import SEEDS, augment_dihedral_per_sample, set_seed  # noqa: E402


def get_strategy_registry() -> Dict[str, dict]:
    """Define every unique input strategy across single-element, combination, third-channel, and cross-arch evaluations."""
    specs: Dict[str, dict] = {}

    for elem in ALL_MM_ELEMENTS:
        specs[f"Single_{elem}"] = {
            "source": "data_mm",
            "channel_idx": [MM_INDEX[elem]],
            "raw_channels": 1,
            "eff_channels": 3,
            "adapter": "cyclic_3",
            "group": "Single_MM",
        }

    combos = [
        ("Linear_Depol_Pair [m22, m33]", ["m22", "m33"], 2, 3, "cyclic_3"),
        ("Depol_Retard_Triplet [m22, m33, m34]", ["m22", "m33", "m34"], 3, 3, "identity"),
        ("Synergistic_Triplet [m22, m13, m34]", ["m22", "m13", "m34"], 3, 3, "identity"),
        ("Depolarization_Triplet [m22, m33, m44]", ["m22", "m33", "m44"], 3, 3, "identity"),
        ("Diattenuation_Triplet [m12, m21, m13]", ["m12", "m21", "m13"], 3, 3, "identity"),
        ("Retardance_Triplet [m34, m43, m24]", ["m34", "m43", "m24"], 3, 3, "identity"),
        ("Full_15_Mueller [m12..m44]", ALL_MM_ELEMENTS, 15, 15, "identity"),
    ]
    for name, elems, raw_c, eff_c, adapter in combos:
        specs[name] = {
            "source": "data_mm",
            "channel_idx": [MM_INDEX[e] for e in elems],
            "raw_channels": raw_c,
            "eff_channels": eff_c,
            "adapter": adapter,
            "group": "Combo_MM",
        }

    specs["LuChipman_Triplet [Delta, R, D]"] = {
        "source": "lc3",
        "channel_idx": [0, 1, 2],
        "raw_channels": 3,
        "eff_channels": 3,
        "adapter": "identity",
        "group": "Physics_LC",
    }
    specs["MMT_Triplet [Delta, b, t]"] = {
        "source": "mmt3",
        "channel_idx": [0, 1, 2],
        "raw_channels": 3,
        "eff_channels": 3,
        "adapter": "identity",
        "group": "Physics_MMT",
    }
    specs["ColoPola_Raw_36_States"] = {
        "source": "raw36",
        "channel_idx": list(range(36)),
        "raw_channels": 36,
        "eff_channels": 36,
        "adapter": "identity",
        "group": "Raw_Polarized_36",
    }

    extra_3rd = [
        ("Cand_Replicated_m33 [m22, m33, m33]", ["m22", "m33", "m33"], 3, 3, "identity"),
        ("Cand_Retardance_m43 [m22, m33, m43]", ["m22", "m33", "m43"], 3, 3, "identity"),
        ("Cand_Retardance_m24 [m22, m33, m24]", ["m22", "m33", "m24"], 3, 3, "identity"),
        ("Cand_CrossTalk_m23 [m22, m33, m23]", ["m22", "m33", "m23"], 3, 3, "identity"),
        ("Cand_Diattenuation_m13 [m22, m33, m13]", ["m22", "m33", "m13"], 3, 3, "identity"),
        ("Cand_Diattenuation_m12 [m22, m33, m12]", ["m22", "m33", "m12"], 3, 3, "identity"),
        ("Cand_Polarizance_m21 [m22, m33, m21]", ["m22", "m33", "m21"], 3, 3, "identity"),
        ("Cand_ZeroPadding [m22, m33, 0.0]", ["m22", "m33"], 2, 3, "zero_pad"),
        ("Cand_Ones_m11 [m22, m33, +1.0]", ["m22", "m33"], 2, 3, "ones_pad"),
        ("Cand_Native_2Ch_Stem [m22, m33]", ["m22", "m33"], 2, 2, "identity"),
    ]
    for name, elems, raw_c, eff_c, adapter in extra_3rd:
        specs[name] = {
            "source": "data_mm",
            "channel_idx": [MM_INDEX[e] for e in elems],
            "raw_channels": raw_c,
            "eff_channels": eff_c,
            "adapter": adapter,
            "group": "Third_Channel_Cand",
        }
    return specs


def prepare_gpu_splits(
    spec: dict,
    caches: dict,
    splits_idx: dict,
    labels_np: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    verify: bool = False,
) -> dict:
    """Build normalized train/valid/test tensors on target device once per strategy."""
    source_arr, scale_uint8 = caches[spec["source"]]
    ch_idx = spec["channel_idx"]
    adapter = MuellerChannelAdapter(mode=spec["adapter"], target_channels=3)

    def make_split(indices: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        sub = source_arr[indices][:, ch_idx].copy()
        t = torch.from_numpy(sub).float()
        if scale_uint8:
            t = (t / 255.0 - 0.5) / 0.5
        t = adapter(t)
        return t.to(device=device, dtype=dtype, non_blocking=False)

    train_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    X_tr = make_split(splits_idx["train"], train_dtype)
    X_va = make_split(splits_idx["valid"], train_dtype)
    X_te = make_split(splits_idx["test"], torch.float32)

    if verify:
        assert torch.isfinite(X_tr).all() and torch.isfinite(X_te).all(), "Non-finite tensor!"
        if spec["adapter"] == "zero_pad":
            assert torch.allclose(X_te[:, 2], torch.zeros_like(X_te[:, 2])), "Zero-pad != 0.0!"
        if spec["adapter"] == "ones_pad":
            assert torch.allclose(X_te[:, 2], torch.ones_like(X_te[:, 2])), "Ones-pad != +1.0!"

    y_tr = torch.from_numpy(labels_np[splits_idx["train"]]).to(device=device, dtype=torch.long)
    y_va = torch.from_numpy(labels_np[splits_idx["valid"]]).to(device=device, dtype=torch.long)
    y_te_np = labels_np[splits_idx["test"]]
    return {
        "X_tr": X_tr, "y_tr": y_tr,
        "X_va": X_va, "y_va": y_va, "y_va_np": labels_np[splits_idx["valid"]],
        "X_te": X_te, "y_te_np": y_te_np,
    }


def evaluate_gpu_run(
    model_name: str,
    strategy_name: str,
    spec: dict,
    seed: int,
    gpu_data: dict,
    model_cache: PretrainedModelCache,
    device: torch.device,
    use_bf16: bool = True,
    dry_run_epochs: Optional[int] = None,
) -> Tuple[dict, dict]:
    """Train & evaluate a single (model_name, strategy_name, seed) using GPU-resident tensors."""
    set_seed(seed)

    is_scratch = model_name == "VisionMamba-SS2D"
    epochs = dry_run_epochs if dry_run_epochs is not None else 20
    lr = 5e-4 if is_scratch else 2e-4
    batch_size = 32

    model = model_cache.build_model(model_name, eff_channels=spec["eff_channels"], num_classes=2).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss()
    use_fused = device.type == "cuda"
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3, fused=use_fused)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)

    amp_enabled = use_bf16 and (device.type == "cuda")
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32

    X_tr, y_tr = gpu_data["X_tr"], gpu_data["y_tr"]
    X_va, y_va = gpu_data["X_va"], gpu_data["y_va"]
    y_va_np = gpu_data["y_va_np"]
    X_te, y_te_np = gpu_data["X_te"], gpu_data["y_te_np"]

    n_tr = X_tr.shape[0]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    best_weights = None

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            xb = augment_dihedral_per_sample(X_tr[idx], gen)
            yb = y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(xb)
                logits = out.logits if hasattr(out, "logits") else out
                loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_logits_list = []
        with torch.no_grad():
            for i in range(0, X_va.shape[0], batch_size):
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model(X_va[i : i + batch_size])
                    val_logits_list.append((out.logits if hasattr(out, "logits") else out).float())
        val_logits = torch.cat(val_logits_list, dim=0)
        val_loss = float(criterion(val_logits, y_va).item())
        val_preds = torch.argmax(val_logits, dim=1).cpu().numpy()
        val_f1 = float(f1_score(y_va_np, val_preds, zero_division=0))

        improved = (val_f1 > best_val_f1 + 1e-6) or (
            abs(val_f1 - best_val_f1) <= 1e-6 and val_loss < best_val_loss
        )
        if improved or best_weights is None:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - t0

    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    model.eval()
    te_logits_list = []
    with torch.no_grad():
        for i in range(0, X_te.shape[0], batch_size):
            out = model(X_te[i : i + batch_size])
            te_logits_list.append((out.logits if hasattr(out, "logits") else out).float())
    te_logits = torch.cat(te_logits_list, dim=0)
    test_probs = torch.softmax(te_logits, dim=1)[:, 1].cpu().numpy()
    test_preds = torch.argmax(te_logits, dim=1).cpu().numpy()

    acc = float(accuracy_score(y_te_np, test_preds))
    prec = float(precision_score(y_te_np, test_preds, zero_division=0))
    rec = float(recall_score(y_te_np, test_preds, zero_division=0))
    f1 = float(f1_score(y_te_np, test_preds, zero_division=0))
    auc = float(roc_auc_score(y_te_np, test_probs))
    tn, fp, fn, tp = confusion_matrix(y_te_np, test_preds, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    family = (
        "CNN" if model_name == "DenseNet-121" else (
            "Transformer" if model_name in ("Swin-T", "DeiT-T") else "Mamba / SSM"
        )
    )
    record = {
        "model_family": family,
        "model_name": model_name,
        "pretrained": not is_scratch,
        "strategy_name": strategy_name,
        "input_group": spec["group"],
        "raw_channels": spec["raw_channels"],
        "eff_channels": spec["eff_channels"],
        "params_M": round(n_params / 1e6, 2),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "val_best_f1": round(best_val_f1, 4),
        "val_best_loss": round(best_val_loss, 5),
        "test_acc": round(acc, 6),
        "test_prec": round(prec, 6),
        "test_rec": round(rec, 6),
        "test_spec": round(specificity, 6),
        "test_f1": round(f1, 6),
        "test_auc": round(auc, 6),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "train_seconds": round(train_seconds, 2),
    }
    pred_payload = {
        "preds": [int(v) for v in test_preds.tolist()],
        "probs": [round(float(v), 6) for v in test_probs.tolist()],
        "targets": [int(v) for v in y_te_np.tolist()],
    }
    del model
    return record, pred_payload


def profile_batch1_latency(model_cache: PretrainedModelCache, device: torch.device, output_dir: str) -> pd.DataFrame:
    """Measure synchronized FP32 batch-size-1 inference latency across architectures & channel counts."""
    print("\nProfiling synchronized FP32 batch-size-1 latency...", flush=True)
    configs = []
    for m_name in ("DenseNet-121", "Swin-T", "DeiT-T", "MambaOut-T", "VisionMamba-SS2D"):
        ch_list = [2, 3, 15, 36] if m_name == "DenseNet-121" else [3, 15, 36]
        for ch in ch_list:
            configs.append((m_name, ch))

    rows = []
    for m_name, ch in configs:
        model = model_cache.build_model(m_name, eff_channels=ch).to(device).eval()
        x = torch.randn(1, ch, 224, 224, device=device, dtype=torch.float32)
        with torch.no_grad():
            for _ in range(25):
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms = []
            for _ in range(100):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms)
        rows.append({
            "model_name": m_name,
            "eff_channels": ch,
            "latency_ms_mean": round(float(arr.mean()), 3),
            "latency_ms_std": round(float(arr.std()), 3),
            "latency_ms_median": round(float(np.median(arr)), 3),
        })
        print(f"  [{m_name:17s} | C={ch:2d}] {arr.mean():.3f} +- {arr.std():.3f} ms/sample", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df_lat = pd.DataFrame(rows)
    df_lat.to_csv(os.path.join(output_dir, "unified_latency_batch1.csv"), index=False)
    return df_lat


def run_classical_ml_baselines(mm_cache: np.ndarray, labels: np.ndarray, splits_idx: dict, output_dir: str) -> pd.DataFrame:
    """Evaluate classical ML baselines (Random Forest & RBF-SVM) on 30D spatial mean+std of 15 Mueller elements."""
    print("\nEvaluating Classical ML baselines (Random Forest & RBF-SVM on 30D spatial stats)...", flush=True)
    norm_maps = (mm_cache.astype(np.float32) / 255.0 - 0.5) / 0.5
    feats = np.concatenate(
        [norm_maps.mean(axis=(2, 3)), norm_maps.std(axis=(2, 3))],
        axis=1,
    )

    X_train = np.concatenate([feats[splits_idx["train"]], feats[splits_idx["valid"]]], axis=0)
    y_train = np.concatenate([labels[splits_idx["train"]], labels[splits_idx["valid"]]], axis=0)
    X_test = feats[splits_idx["test"]]
    y_test = labels[splits_idx["test"]]

    rows = []
    for seed in SEEDS:
        for clf_name, clf in (
            ("RandomForest-500 (30D Stats)", RandomForestClassifier(n_estimators=500, random_state=seed)),
            ("RBF-SVM (30D Stats)", make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=seed))),
        ):
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            probs = clf.predict_proba(X_test)[:, 1]
            tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
            rows.append({
                "model_name": clf_name,
                "seed": seed,
                "test_acc": round(float(accuracy_score(y_test, preds)), 6),
                "test_prec": round(float(precision_score(y_test, preds, zero_division=0)), 6),
                "test_rec": round(float(recall_score(y_test, preds, zero_division=0)), 6),
                "test_spec": round(float(tn / (tn + fp)), 6),
                "test_f1": round(float(f1_score(y_test, preds, zero_division=0)), 6),
                "test_auc": round(float(roc_auc_score(y_test, probs)), 6),
                "fp": int(fp),
                "fn": int(fn),
            })
    df_ml = pd.DataFrame(rows)
    df_ml.to_csv(os.path.join(output_dir, "unified_classical_ml_5seed.csv"), index=False)
    for m_name, grp in df_ml.groupby("model_name"):
        print(
            f"  [{m_name}] Acc={grp['test_acc'].mean()*100:.2f}+-{grp['test_acc'].std(ddof=1)*100:.2f}%, "
            f"F1={grp['test_f1'].mean():.4f}+-{grp['test_f1'].std(ddof=1):.4f}",
            flush=True,
        )
    return df_ml


def aggregate_evaluation_summaries(df_all: pd.DataFrame, df_lat: pd.DataFrame, output_dir: str) -> None:
    """Aggregate 5-seed runs into grouped evaluation summary CSVs."""
    lat_map = {
        (r["model_name"], int(r["eff_channels"])): (r["latency_ms_mean"], r["latency_ms_std"])
        for _, r in df_lat.iterrows()
    }

    def agg_group(sub: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
        rows = []
        for keys, grp in sub.groupby(group_cols, sort=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = dict(zip(group_cols, keys))
            first = grp.iloc[0]
            row["model_family"] = first["model_family"]
            row["pretrained"] = bool(first["pretrained"])
            row["raw_channels"] = int(first["raw_channels"])
            row["eff_channels"] = int(first["eff_channels"])
            row["params_M"] = float(first["params_M"])
            row["n_seeds"] = len(grp)
            for col in ("test_acc", "test_rec", "test_prec", "test_spec", "test_f1", "test_auc", "fp", "fn", "train_seconds"):
                vals = grp[col].astype(float).values
                row[f"{col}_mean"] = float(np.mean(vals))
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row["err_mean"] = float(row["fp_mean"] + row["fn_mean"])
            l_mean, l_std = lat_map.get((first["model_name"], int(first["eff_channels"])), (np.nan, np.nan))
            row["latency_ms_mean"] = l_mean
            row["latency_ms_std"] = l_std
            rows.append(row)
        return pd.DataFrame(rows)

    dn = df_all[df_all["model_name"] == "DenseNet-121"]

    s_single = agg_group(dn[dn["input_group"] == "Single_MM"], ["strategy_name"]).sort_values(
        by=["test_acc_mean", "test_auc_mean"], ascending=[False, False]
    )
    s_single.to_csv(os.path.join(output_dir, "summary_single_elements_5seed.csv"), index=False)

    combo_strats = [
        "Linear_Depol_Pair [m22, m33]",
        "Depol_Retard_Triplet [m22, m33, m34]",
        "Synergistic_Triplet [m22, m13, m34]",
        "Single_m22",
        "Depolarization_Triplet [m22, m33, m44]",
        "LuChipman_Triplet [Delta, R, D]",
        "MMT_Triplet [Delta, b, t]",
        "Single_m21",
        "ColoPola_Raw_36_States",
        "Full_15_Mueller [m12..m44]",
        "Diattenuation_Triplet [m12, m21, m13]",
        "Retardance_Triplet [m34, m43, m24]",
    ]
    s_combo = agg_group(dn[dn["strategy_name"].isin(combo_strats)], ["strategy_name"]).sort_values(
        by=["test_acc_mean", "test_auc_mean"], ascending=[False, False]
    )
    s_combo.to_csv(os.path.join(output_dir, "summary_element_combinations_5seed.csv"), index=False)

    third_strats = [
        "Linear_Depol_Pair [m22, m33]",
        "Cand_Replicated_m33 [m22, m33, m33]",
        "Depolarization_Triplet [m22, m33, m44]",
        "Depol_Retard_Triplet [m22, m33, m34]",
        "Cand_Retardance_m43 [m22, m33, m43]",
        "Cand_Retardance_m24 [m22, m33, m24]",
        "Cand_CrossTalk_m23 [m22, m33, m23]",
        "Cand_Diattenuation_m13 [m22, m33, m13]",
        "Cand_Diattenuation_m12 [m22, m33, m12]",
        "Cand_Polarizance_m21 [m22, m33, m21]",
        "Cand_ZeroPadding [m22, m33, 0.0]",
        "Cand_Ones_m11 [m22, m33, +1.0]",
        "Cand_Native_2Ch_Stem [m22, m33]",
    ]
    s_third = agg_group(dn[dn["strategy_name"].isin(third_strats)], ["strategy_name"]).sort_values(
        by=["test_acc_mean", "test_auc_mean"], ascending=[False, False]
    )
    s_third.to_csv(os.path.join(output_dir, "summary_third_channel_5seed.csv"), index=False)

    cross_strats = [
        "Linear_Depol_Pair [m22, m33]",
        "Depol_Retard_Triplet [m22, m33, m34]",
        "Synergistic_Triplet [m22, m13, m34]",
        "Depolarization_Triplet [m22, m33, m44]",
        "Full_15_Mueller [m12..m44]",
        "ColoPola_Raw_36_States",
        "Single_m22",
        "Single_m14",
    ]
    cross_raw = df_all[df_all["strategy_name"].isin(cross_strats)].copy()
    s_cross = agg_group(cross_raw, ["model_name", "strategy_name"])
    model_order = {"DenseNet-121": 0, "Swin-T": 1, "DeiT-T": 2, "MambaOut-T": 3, "VisionMamba-SS2D": 4}
    strat_order = {s: i for i, s in enumerate(cross_strats)}
    s_cross["_mo"] = s_cross["model_name"].map(model_order)
    s_cross["_so"] = s_cross["strategy_name"].map(strat_order)
    s_cross = s_cross.sort_values(by=["_mo", "_so"]).drop(columns=["_mo", "_so"])
    s_cross.to_csv(os.path.join(output_dir, "summary_cross_arch_5seed.csv"), index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified 5-seed polarimetric benchmark.")
    parser.add_argument("--cache-dir", type=str, default="cache/cache_224", help="Preprocessed .npy cache directory")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory to save run CSVs and predictions")
    parser.add_argument("--dry-run", action="store_true", help="Run 1-epoch verification across all 5 models + sanity checks")
    parser.add_argument("--resume", action="store_true", help="Resume from saved runs in unified_5seed_all_runs.csv")
    parser.add_argument("--no-bf16", action="store_true", help="Disable BF16 mixed precision")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = not args.no_bf16
    print(f"Using device: {device} | BF16={'ON' if use_bf16 else 'OFF'} | batch_size=32 | epochs=20", flush=True)

    with open(os.path.join(args.cache_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    n_tr, n_va, n_te = meta["n_train"], meta["n_valid"], meta["n_test"]
    splits_idx = {
        "train": np.arange(0, n_tr),
        "valid": np.arange(n_tr, n_tr + n_va),
        "test": np.arange(n_tr + n_va, n_tr + n_va + n_te),
    }
    labels = np.array(meta["labels"], dtype=np.int64)

    t_load = time.time()
    mm_cache = np.load(os.path.join(args.cache_dir, "data_mm_uint8.npy"))
    raw_cache = np.load(os.path.join(args.cache_dir, "raw36_uint8.npy"))
    lc_cache = np.load(os.path.join(args.cache_dir, "lc3_f32.npy"))
    mmt_cache = np.load(os.path.join(args.cache_dir, "mmt3_f32.npy"))
    caches = {
        "data_mm": (mm_cache, True),
        "raw36": (raw_cache, True),
        "lc3": (lc_cache, False),
        "mmt3": (mmt_cache, False),
    }
    print(f"Loaded {len(labels)} preprocessed tensors into RAM in {time.time()-t_load:.2f}s", flush=True)

    model_cache = PretrainedModelCache()
    specs = get_strategy_registry()

    cross_arch_strats = {
        "Linear_Depol_Pair [m22, m33]",
        "Depol_Retard_Triplet [m22, m33, m34]",
        "Synergistic_Triplet [m22, m13, m34]",
        "Depolarization_Triplet [m22, m33, m44]",
        "Full_15_Mueller [m12..m44]",
        "ColoPola_Raw_36_States",
        "Single_m22",
        "Single_m14",
    }

    if args.dry_run:
        dry_jobs = [
            ("DenseNet-121", "LuChipman_Triplet [Delta, R, D]", 42),
            ("DenseNet-121", "Cand_ZeroPadding [m22, m33, 0.0]", 42),
            ("DenseNet-121", "Cand_Ones_m11 [m22, m33, +1.0]", 42),
            ("DenseNet-121", "ColoPola_Raw_36_States", 42),
            ("Swin-T", "Depol_Retard_Triplet [m22, m33, m34]", 42),
            ("DeiT-T", "Depol_Retard_Triplet [m22, m33, m34]", 42),
            ("MambaOut-T", "Depol_Retard_Triplet [m22, m33, m34]", 42),
            ("VisionMamba-SS2D", "Depol_Retard_Triplet [m22, m33, m34]", 42),
        ]
        print("\n=== DRY-RUN VERIFICATION (1 epoch per job, bs=32) ===", flush=True)
        for m_name, s_name, seed in dry_jobs:
            gpu_data = prepare_gpu_splits(specs[s_name], caches, splits_idx, labels, device, use_bf16, verify=True)
            rec, _ = evaluate_gpu_run(
                m_name, s_name, specs[s_name], seed, gpu_data, model_cache, device, use_bf16=use_bf16, dry_run_epochs=1
            )
            del gpu_data
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                f"  [OK] {m_name:17s} | {s_name:36s} | acc={rec['test_acc']*100:.2f}% | "
                f"auc={rec['test_auc']:.4f} | time={rec['train_seconds']:.2f}s",
                flush=True,
            )
        print("Dry run PASSED all checks!", flush=True)
        return

    strategy_models: List[Tuple[str, List[str]]] = []
    for s_name in specs:
        m_list = ["DenseNet-121"]
        if s_name in cross_arch_strats:
            m_list.extend(["Swin-T", "DeiT-T", "MambaOut-T", "VisionMamba-SS2D"])
        strategy_models.append((s_name, m_list))

    total_jobs = sum(len(ms) * len(SEEDS) for _, ms in strategy_models)
    out_csv = os.path.join(args.output_dir, "unified_5seed_all_runs.csv")
    out_preds = os.path.join(args.output_dir, "unified_5seed_predictions.json")

    records: List[dict] = []
    preds_store: Dict[str, dict] = {}
    completed_keys = set()

    if args.resume and os.path.exists(out_csv) and os.path.exists(out_preds):
        df_prev = pd.read_csv(out_csv)
        records = df_prev.to_dict("records")
        with open(out_preds, "r", encoding="utf-8") as f:
            preds_store = json.load(f)
        for r in records:
            completed_keys.add((r["model_name"], r["strategy_name"], int(r["seed"])))
        print(f"Resuming: found {len(completed_keys)} completed runs out of {total_jobs}.", flush=True)

    df_lat = profile_batch1_latency(model_cache, device, args.output_dir)
    run_classical_ml_baselines(mm_cache, labels, splits_idx, args.output_dir)

    print(
        f"\nStarting unified 5-seed benchmark: {total_jobs} total jobs ({total_jobs - len(completed_keys)} remaining)...",
        flush=True,
    )
    t_all = time.time()

    for s_name, m_list in strategy_models:
        pending = [
            (m_name, seed) for m_name in m_list for seed in SEEDS
            if (m_name, s_name, seed) not in completed_keys
        ]
        if not pending:
            continue

        gpu_data = prepare_gpu_splits(specs[s_name], caches, splits_idx, labels, device, use_bf16, verify=True)
        for m_name, seed in pending:
            rec, payload = evaluate_gpu_run(
                m_name, s_name, specs[s_name], seed, gpu_data, model_cache, device, use_bf16=use_bf16
            )
            records.append(rec)
            preds_store[f"{m_name}||{s_name}||{seed}"] = payload
            completed_keys.add((m_name, s_name, seed))

            print(
                f"[{len(completed_keys):3d}/{total_jobs}] {m_name:16s} | {s_name:38s} | seed={seed:4d} | "
                f"Acc={rec['test_acc']*100:6.2f}% | F1={rec['test_f1']:.4f} | AUC={rec['test_auc']:.4f} | "
                f"{rec['train_seconds']:5.1f}s",
                flush=True,
            )

            if len(completed_keys) % 5 == 0 or len(completed_keys) == total_jobs:
                pd.DataFrame(records).to_csv(out_csv, index=False)
                with open(out_preds, "w", encoding="utf-8") as f:
                    json.dump(preds_store, f)

        del gpu_data
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df_all = pd.DataFrame(records)
    df_all.to_csv(out_csv, index=False)
    with open(out_preds, "w", encoding="utf-8") as f:
        json.dump(preds_store, f)

    aggregate_evaluation_summaries(df_all, df_lat, args.output_dir)
    print(f"\nCompleted all {len(records)} runs in {(time.time()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

"""
Unified GPU-resident training and FP32 evaluation routines.

Implements the shared 5-seed protocol:
- Optimizer: Fused AdamW (lr=2e-4 for pretrained backbones, 5e-4 for scratch VisionMamba-SS2D, weight_decay=1e-3)
- Scheduler: CosineAnnealingLR (20 epochs, eta_min=1e-6)
- Augmentation: Per-sample random D4 dihedral flips & 90-degree rotations on GPU
- Precision: BF16 mixed precision training on CUDA, strict FP32 test evaluation
"""

import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ..models import MuellerChannelAdapter, build_backbone

SEEDS: List[int] = [42, 123, 456, 789, 2024]


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_dihedral_per_sample(xb: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Apply independent uniform random D4 dihedral flips/90-deg rotations per sample."""
    B = xb.shape[0]
    dev = xb.device
    h_mask = torch.rand((B, 1, 1, 1), generator=gen, device=dev) > 0.5
    v_mask = torch.rand((B, 1, 1, 1), generator=gen, device=dev) > 0.5
    t_mask = torch.rand((B, 1, 1, 1), generator=gen, device=dev) > 0.5
    xb = torch.where(h_mask, torch.flip(xb, dims=[3]), xb)
    xb = torch.where(v_mask, torch.flip(xb, dims=[2]), xb)
    xb = torch.where(t_mask, xb.transpose(2, 3), xb)
    return xb


def train_and_eval_run(
    model_name: str,
    pretrained: bool,
    strategy_name: str,
    control_group: str,
    eff_channels: int,
    raw_channels: int,
    seed: int,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    y_va_np: np.ndarray,
    X_te: torch.Tensor,
    y_te_np: np.ndarray,
    pretrained_cache: Optional[Dict[str, dict]],
    device: torch.device,
    save_ckpt_path: Optional[str] = None,
    epochs: int = 20,
    lr: float = 2e-4,
    batch_size: int = 32,
    use_bf16: bool = True,
) -> Tuple[dict, dict, dict]:
    """Train a single model-strategy-seed run and evaluate the best validation checkpoint in FP32."""
    set_seed(seed)
    model = build_backbone(model_name, pretrained, eff_channels, pretrained_cache).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3, fused=(device.type == "cuda"))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    amp_enabled = use_bf16 and (device.type == "cuda")
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32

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

    if save_ckpt_path is not None:
        os.makedirs(os.path.dirname(save_ckpt_path), exist_ok=True)
        torch.save(best_weights, save_ckpt_path)

    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    model.eval()
    test_probs_list = []
    with torch.no_grad():
        for i in range(0, X_te.shape[0], batch_size):
            out = model(X_te[i : i + batch_size])
            logits = out.logits if hasattr(out, "logits") else out
            probs = torch.softmax(logits.float(), dim=1)[:, 1]
            test_probs_list.append(probs.cpu().numpy())

    probs_np = np.concatenate(test_probs_list, axis=0)
    preds_np = (probs_np >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_te_np, preds_np, labels=[0, 1]).ravel()

    record = {
        "control_group": control_group,
        "model_name": model_name,
        "pretrained": pretrained,
        "strategy_name": strategy_name,
        "raw_channels": raw_channels,
        "eff_channels": eff_channels,
        "params_M": round(n_params / 1e6, 2),
        "seed": seed,
        "best_epoch": best_epoch,
        "val_best_f1": round(best_val_f1, 4),
        "val_best_loss": round(best_val_loss, 5),
        "test_acc": round(float(accuracy_score(y_te_np, preds_np)), 6),
        "test_prec": round(float(precision_score(y_te_np, preds_np, zero_division=0)), 6),
        "test_rec": round(float(recall_score(y_te_np, preds_np, zero_division=0)), 6),
        "test_spec": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 6),
        "test_f1": round(float(f1_score(y_te_np, preds_np, zero_division=0)), 6),
        "test_auc": round(float(roc_auc_score(y_te_np, probs_np)), 6),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "train_seconds": round(train_seconds, 2),
    }
    pred_payload = {
        "targets": y_te_np.tolist(),
        "preds": preds_np.tolist(),
        "probs": [round(float(x), 6) for x in probs_np],
    }
    return record, pred_payload, best_weights


def eval_m22_m33_checkpoints(
    weights_by_seed: Dict[int, dict],
    X_te_2ch: np.ndarray,
    y_te_np: np.ndarray,
    pretrained_cache: Optional[Dict[str, dict]],
    device: torch.device,
) -> dict:
    """Evaluate 5-seed DenseNet-121 [m22, m33] checkpoints on perturbed 2-channel test arrays."""
    adapter = MuellerChannelAdapter(mode="cyclic_3", target_channels=3)
    X_t = adapter(torch.from_numpy(X_te_2ch).float()).to(device)
    accs, aucs, f1s = [], [], []
    for sd in SEEDS:
        model = build_backbone("DenseNet-121", True, 3, pretrained_cache).to(device)
        model.load_state_dict({k: v.to(device) for k, v in weights_by_seed[sd].items()})
        model.eval()
        probs_list = []
        with torch.no_grad():
            for i in range(0, X_t.shape[0], 32):
                logits = model(X_t[i : i + 32])
                probs_list.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
        probs = np.concatenate(probs_list, axis=0)
        preds = (probs >= 0.5).astype(np.int64)
        accs.append(float(accuracy_score(y_te_np, preds)))
        f1s.append(float(f1_score(y_te_np, preds, zero_division=0)))
        aucs.append(float(roc_auc_score(y_te_np, probs)))
    return {
        "acc_mean": float(np.mean(accs)),
        "acc_sd": float(np.std(accs, ddof=1)),
        "f1_mean": float(np.mean(f1s)),
        "f1_sd": float(np.std(f1s, ddof=1)),
        "auc_mean": float(np.mean(aucs)),
        "auc_sd": float(np.std(aucs, ddof=1)),
        "per_seed_acc": accs,
    }

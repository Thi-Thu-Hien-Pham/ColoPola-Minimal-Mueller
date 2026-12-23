"""
Vitis AI 2.5 PyTorch INT8 Quantization (vai_q_pytorch / pytorch_nndct) for ColoPola Models.

Designed to run inside `xilinx/vitis-ai-pytorch-cpu:2.5` (Python 3.7 / PyTorch 1.10+ inside
the `vitis-ai-pytorch` conda environment) with `/workspace` mounted to the repository root.
"""

import argparse
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from pytorch_nndct.apis import torch_quantizer


class DPUResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.relu_out = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu_out(out)


class DPUPolarNetStandalone(nn.Module):
    """Exact mirror of colopola_mm.models.DPUPolarNet for dependency-free Vitis AI tracing."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        stage_channels: Tuple[int, ...] = (32, 64, 96, 160),
        blocks_per_stage: Tuple[int, ...] = (1, 1, 2, 1),
        dropout: float = 0.2,
    ):
        super().__init__()
        c0 = stage_channels[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        stages = []
        in_c = c0
        for stage_idx, (out_c, num_blocks) in enumerate(zip(stage_channels, blocks_per_stage)):
            for block_idx in range(num_blocks):
                stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
                stages.append(DPUResBlock(in_channels=in_c, out_channels=out_c, stride=stride))
                in_c = out_c
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(stage_channels[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


MODEL_SPECS = {
    "densenet121_m22m33": ("densenet121", "m22m33_minmax"),
    "densenet121_m22": ("densenet121", "m22_minmax"),
    "densenet121_m22m33_phys": ("densenet121", "m22m33_phys"),
    "resnet18_m22m33": ("resnet18", "m22m33_minmax"),
    "mobilenetv2_m22m33": ("mobilenetv2", "m22m33_minmax"),
    "dpu_polar_net_m22m33": ("dpu_polar_net", "m22m33_minmax"),
    "dpu_polar_net_m22": ("dpu_polar_net", "m22_minmax"),
}


def build_model_for_vai(model_key: str, ckpt_path: str) -> nn.Module:
    arch, _ = MODEL_SPECS[model_key]
    if arch == "densenet121":
        m = models.densenet121(pretrained=False)
        m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.classifier.in_features, 2))
    elif arch == "resnet18":
        m = models.resnet18(pretrained=False)
        m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.fc.in_features, 2))
    elif arch == "mobilenetv2":
        m = models.mobilenet_v2(pretrained=False)
        m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.classifier[1].in_features, 2))
    elif arch == "dpu_polar_net":
        m = DPUPolarNetStandalone(in_channels=3, num_classes=2)
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    state = torch.load(ckpt_path, map_location="cpu")
    m.load_state_dict(state, strict=True)
    m.eval()
    return m


def run_calib_pass(mod: nn.Module, x_arr: np.ndarray, bs: int = 16) -> None:
    mod.eval()
    with torch.no_grad():
        for i in range(0, len(x_arr), bs):
            xb = torch.from_numpy(x_arr[i : i + bs])
            _ = mod(xb)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS.keys()))
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--fast_finetune", action="store_true")
    parser.add_argument("--out_suffix", default="")
    args = parser.parse_args()

    _, ds_key = MODEL_SPECS[args.model]
    ckpt_path = os.path.join(args.workspace, "artifacts", "checkpoints", f"{args.model}.pth")
    calib_path = os.path.join(args.workspace, "artifacts", "calib_data", f"{ds_key}_calib.npy")
    test_path = os.path.join(args.workspace, "artifacts", "test_data", f"{ds_key}_test.npy")
    labels_path = os.path.join(args.workspace, "artifacts", "test_data", "test_labels.npy")
    out_name = f"{args.model}{args.out_suffix}"
    quant_out = os.path.join(args.workspace, "artifacts", "quantized_vai", out_name)
    os.makedirs(quant_out, exist_ok=True)

    device = torch.device("cpu")
    calib_x = np.load(calib_path).astype(np.float32)
    test_x = np.load(test_path).astype(np.float32)
    test_y = np.load(labels_path).astype(np.int64)
    dummy_in = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    # 1. Calibration pass (+ optional fast_finetune)
    model_c = build_model_for_vai(args.model, ckpt_path).to(device)
    quantizer_c = torch_quantizer(
        quant_mode="calib",
        module=model_c,
        input_args=(dummy_in,),
        output_dir=quant_out,
        device=device,
    )
    q_mod_c = quantizer_c.quant_model
    q_mod_c.eval()
    if args.fast_finetune:
        print(f"[{out_name}] Running Vitis AI fast_finetune (AdaQuant/AdaRound) on {len(calib_x)} calib samples...")
        quantizer_c.fast_finetune(run_calib_pass, (q_mod_c, calib_x, 16))
    run_calib_pass(q_mod_c, calib_x, 16)
    quantizer_c.export_quant_config()

    # 2. Test evaluation & XMODEL export
    model_t = build_model_for_vai(args.model, ckpt_path).to(device)
    quantizer_t = torch_quantizer(
        quant_mode="test",
        module=model_t,
        input_args=(dummy_in,),
        output_dir=quant_out,
        device=device,
    )
    if args.fast_finetune:
        quantizer_t.load_ft_param()
    q_mod_t = quantizer_t.quant_model
    q_mod_t.eval()
    preds = []
    with torch.no_grad():
        for i in range(len(test_x)):
            xb = torch.from_numpy(test_x[i : i + 1])
            logits = q_mod_t(xb)
            preds.append(int(logits.argmax(dim=-1).item()))
    preds_arr = np.array(preds, dtype=np.int64)
    tp = int(np.sum((preds_arr == 1) & (test_y == 1)))
    tn = int(np.sum((preds_arr == 0) & (test_y == 0)))
    fp = int(np.sum((preds_arr == 1) & (test_y == 0)))
    fn = int(np.sum((preds_arr == 0) & (test_y == 1)))
    acc = float(np.mean(preds_arr == test_y))
    print(
        f"[{out_name}] Vitis AI INT8 simulated test accuracy: {acc:.4f} ({tp+tn}/{len(test_y)}) "
        f"| tp={tp} tn={tn} fp={fp} fn={fn}"
    )

    quantizer_t.export_xmodel(deploy_check=False, output_dir=quant_out)
    print(f"[{out_name}] Exported quantized xmodel to {quant_out}")


if __name__ == "__main__":
    main()

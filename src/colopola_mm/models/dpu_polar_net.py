"""Compact DPUCZDX8G-native residual CNN (DPUPolarNet) for edge polarimetric inference."""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import ModelOutput


class DPUResBlock(nn.Module):
    """Residual block restricted strictly to Xilinx DPUCZDX8G-native ops.

    Uses 3x3 Conv2d, BatchNorm2d, ReLU, optional 1x1 projection shortcut, and Add.
    """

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


@dataclass
class DPUPolarNetConfig:
    """Configuration for DPUPolarNet (773,730 parameters at defaults)."""

    model_type: str = "dpu_polar_net"
    in_channels: int = 3
    num_classes: int = 2
    stage_channels: Tuple[int, ...] = (32, 64, 96, 160)
    blocks_per_stage: Tuple[int, ...] = (1, 1, 2, 1)
    dropout: float = 0.2


class DPUPolarNet(nn.Module):
    """Compact DPUCZDX8G-native residual CNN for edge Mueller-matrix classification."""

    config_class = DPUPolarNetConfig

    def __init__(self, config: Optional[DPUPolarNetConfig] = None, **kwargs):
        super().__init__()
        if config is None:
            config = DPUPolarNetConfig(**kwargs)
        self.config: DPUPolarNetConfig = config

        c0 = config.stage_channels[0]
        self.stem = nn.Sequential(
            nn.Conv2d(config.in_channels, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        stages = []
        in_c = c0
        for stage_idx, (out_c, num_blocks) in enumerate(zip(config.stage_channels, config.blocks_per_stage)):
            for block_idx in range(num_blocks):
                stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
                stages.append(DPUResBlock(in_channels=in_c, out_channels=out_c, stride=stride))
                in_c = out_c
        self.stages = nn.Sequential(*stages)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(config.dropout)
        self.fc = nn.Linear(config.stage_channels[-1], config.num_classes)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Pure tensor forward pass returning classification logits (ideal for ONNX / Vitis AI)."""
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)

    def forward(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        **kwargs,
    ) -> Union[ModelOutput, Tuple[torch.Tensor, ...]]:
        logits = self.forward_logits(x)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        if not return_dict:
            return (logits, loss) if loss is not None else (logits,)

        return ModelOutput(logits=logits, loss=loss)

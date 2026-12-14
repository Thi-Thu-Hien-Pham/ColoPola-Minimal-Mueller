"""Polarimetric channel adaptation utilities for arbitrary Mueller tensor channel counts."""

import torch
import torch.nn as nn


def adapt_conv_in_channels(
    conv: nn.Conv2d,
    in_channels: int,
    preserve_variance: bool = True,
) -> nn.Conv2d:
    """
    Adapt a pretrained 2D stem convolution layer to accept an arbitrary number of
    polarimetric input channels via cyclic RGB weight replication.

    When `in_channels != 3` and `preserve_variance=True`, replicated weights are
    rescaled by `3.0 / in_channels` so activation variance matches 3-channel RGB pretraining.
    """
    if conv.in_channels == in_channels:
        return conv
    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
        padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        orig_w = conv.weight.data
        src_c = orig_w.shape[1]
        rep = torch.cat(
            [orig_w[:, i % src_c : (i % src_c) + 1] for i in range(in_channels)],
            dim=1,
        )
        if preserve_variance and in_channels != src_c:
            rep = rep * (float(src_c) / float(in_channels))
        new_conv.weight.copy_(rep)
        if conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(conv.bias.data)
    return new_conv


class MuellerChannelAdapter(nn.Module):
    """
    Maps arbitrary normalized Mueller tensor inputs `(B, C, H, W)` in `[-1, 1]`
    to standard 3-channel inputs expected by ImageNet-pretrained backbones.

    Modes:
    - `'cyclic_3'`: Cyclically repeat channels up to `target_channels` (default 3).
    - `'zero_pad'`: Pad missing channels with exact `0.0` (numerical zero in `[-1, 1]`).
    - `'ones_pad'`: Pad missing channels with `+1.0` (normalized `m11 = 1.0`).
    - `'identity'`: Return input unchanged.
    """

    def __init__(self, mode: str = "cyclic_3", target_channels: int = 3):
        super().__init__()
        valid = {"cyclic_3", "zero_pad", "ones_pad", "identity"}
        if mode not in valid:
            raise ValueError(f"Unsupported MuellerChannelAdapter mode '{mode}'; expected one of {valid}")
        self.mode = mode
        self.target_channels = target_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "identity" or x.shape[1] == self.target_channels:
            return x
        c = x.shape[1]
        if c > self.target_channels:
            return x
        if self.mode == "cyclic_3":
            idx = [i % c for i in range(self.target_channels)]
            return x[:, idx, :, :]
        pad_c = self.target_channels - c
        fill_val = 0.0 if self.mode == "zero_pad" else 1.0
        pad = torch.full(
            (x.shape[0], pad_c, x.shape[2], x.shape[3]),
            fill_value=fill_val,
            dtype=x.dtype,
            device=x.device,
        )
        return torch.cat([x, pad], dim=1)

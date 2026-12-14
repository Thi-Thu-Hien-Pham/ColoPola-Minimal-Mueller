"""
Exact 4-directional 2D selective state-space scan (SS2D) module.

`linear_scan` solves the first-order linear recurrence `h_t = a_t * h_{t-1} + u_t`
along the last axis in `ceil(log2 L)` parallel steps via Hillis-Steele prefix scan.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def linear_scan(a: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Exact `h_t = a_t h_{t-1} + u_t` (`h_{-1} = 0`) along the last dim."""
    h, A = u, a
    L = u.shape[-1]
    s = 1
    while s < L:
        h = torch.cat([h[..., :s], h[..., s:] + A[..., s:] * h[..., :-s]], dim=-1)
        A = torch.cat([A[..., :s], A[..., s:] * A[..., :-s]], dim=-1)
        s *= 2
    return h


def _scan_dir(
    x: torch.Tensor,
    dt: torch.Tensor,
    Bg: torch.Tensor,
    Cg: torch.Tensor,
    A: torch.Tensor,
) -> torch.Tensor:
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, dt, Bg, Cg = x.float(), dt.float(), Bg.float(), Cg.float()
        a = torch.exp(-dt * A.float().unsqueeze(0))
        u = dt * Bg * x
        h = linear_scan(a, u)
        return h * Cg


class ExactSS2DMixer(nn.Module):
    """4-direction (row fwd/bwd, column fwd/bwd) input-selective 2D SSM mixer."""

    def __init__(self, channels: int, ckpt: bool = True):
        super().__init__()
        self.c = channels
        self.ckpt = ckpt
        self.norm = nn.GroupNorm(1, channels)
        self.in_proj = nn.Conv2d(channels, channels * 2, 1, bias=False)
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        r = max(8, channels // 4)
        self.sel_down = nn.Conv2d(channels, r, 1, bias=False)
        self.sel_up = nn.Conv2d(r, 3 * 4 * channels, 1)
        A_init = torch.arange(1, 17, dtype=torch.float32).repeat(math.ceil(channels / 16))[:channels]
        self.A_log = nn.Parameter(torch.log(A_init).unsqueeze(1).repeat(4, 1, 1))
        self.dt_bias = nn.Parameter(torch.full((4, channels, 1), math.log(math.expm1(0.05))))
        self.D = nn.Parameter(torch.ones(channels, 1, 1))
        self.out_norm = nn.GroupNorm(1, channels)
        self.out_proj = nn.Conv2d(channels, channels, 1, bias=False)

    def _directions(self, x: torch.Tensor):
        b, c, h, w = x.shape
        row = x.flatten(2)
        col = x.transpose(2, 3).reshape(b, c, w * h)
        return [row, row.flip(-1), col, col.flip(-1)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        z_in = self.in_proj(self.norm(x))
        xs, gate = z_in.chunk(2, dim=1)
        xs = F.silu(self.dw(xs))
        sel = self.sel_up(self.sel_down(xs))
        sel = sel.view(b, 3, 4, c, h, w)
        dts = F.softplus(sel[:, 0] + self.dt_bias.view(1, 4, c, 1, 1))
        Bs, Cs = sel[:, 1], sel[:, 2]
        A = torch.exp(self.A_log)

        def run(xs_, dts_, Bs_, Cs_):
            xd = self._directions(xs_)
            outs = []
            for k in range(4):
                dt_k = self._directions(dts_[:, k])[k]
                B_k = self._directions(Bs_[:, k])[k]
                C_k = self._directions(Cs_[:, k])[k]
                y = _scan_dir(xd[k], dt_k, B_k, C_k, A[k])
                if k == 1:
                    y = y.flip(-1)
                if k == 2:
                    y = y.view(b, c, w, h).transpose(2, 3).reshape(b, c, h * w)
                if k == 3:
                    y = y.flip(-1).view(b, c, w, h).transpose(2, 3).reshape(b, c, h * w)
                outs.append(y)
            return sum(outs) * 0.25

        if self.ckpt and self.training and torch.is_grad_enabled():
            y = checkpoint(run, xs, dts, Bs, Cs, use_reentrant=False)
        else:
            y = run(xs, dts, Bs, Cs)
        y = y.view(b, c, h, w).to(xs.dtype) + xs * self.D
        y = self.out_norm(y) * F.silu(gate)
        return x + self.out_proj(y)

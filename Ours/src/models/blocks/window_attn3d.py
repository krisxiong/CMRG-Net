"""Localized 3D window attention with relative position bias."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WindowAttn3D(nn.Module):
    """Apply a single 3D window-attention block at the bottleneck."""

    def __init__(self, dim: int, heads: int = 4, dim_head: int = 24, window_size: tuple[int, int, int] = (2, 4, 4)):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.window_size = tuple(window_size)
        inner_dim = heads * dim_head
        self.norm = nn.GroupNorm(1, dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.proj = nn.Linear(inner_dim, dim)
        self.scale = dim_head**-0.5

        wd, wh, ww = self.window_size
        num_relative_positions = (2 * wd - 1) * (2 * wh - 1) * (2 * ww - 1)
        self.relative_position_bias_table = nn.Parameter(torch.zeros(num_relative_positions, heads))
        coords = torch.stack(torch.meshgrid(torch.arange(wd), torch.arange(wh), torch.arange(ww), indexing="ij"))
        coords_flatten = coords.view(3, -1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords[0] += wd - 1
        relative_coords[1] += wh - 1
        relative_coords[2] += ww - 1
        relative_coords[0] *= (2 * wh - 1) * (2 * ww - 1)
        relative_coords[1] *= (2 * ww - 1)
        self.register_buffer("relative_position_index", relative_coords.sum(0), persistent=False)

    def _window_partition(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int, int, int, int]]:
        b, c, d, h, w = x.shape
        wd, wh, ww = self.window_size
        pad_d = (wd - d % wd) % wd
        pad_h = (wh - h % wh) % wh
        pad_w = (ww - w % ww) % ww
        x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))
        dp, hp, wp = d + pad_d, h + pad_h, w + pad_w
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        windows = x.view(b, dp // wd, wd, hp // wh, wh, wp // ww, ww, c)
        windows = windows.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, wd * wh * ww, c)
        return windows, (d, h, w, dp, hp, wp)

    def _window_reverse(self, windows: torch.Tensor, shape_info: tuple[int, int, int, int, int, int], batch_size: int) -> torch.Tensor:
        d, h, w, dp, hp, wp = shape_info
        wd, wh, ww = self.window_size
        x = windows.view(batch_size, dp // wd, hp // wh, wp // ww, wd, wh, ww, self.dim)
        x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(batch_size, dp, hp, wp, self.dim)
        x = x[:, :d, :h, :w, :].permute(0, 4, 1, 2, 3).contiguous()
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        windows, shape_info = self._window_partition(x)
        qkv = self.to_qkv(windows).chunk(3, dim=-1)
        q, k, v = [item.view(item.shape[0], item.shape[1], self.heads, self.dim_head).transpose(1, 2) for item in qkv]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        relative_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        relative_bias = relative_bias.view(self.relative_position_index.shape[0], self.relative_position_index.shape[1], self.heads)
        relative_bias = relative_bias.permute(2, 0, 1).unsqueeze(0)
        attn = attn + relative_bias
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(windows.shape[0], windows.shape[1], self.heads * self.dim_head)
        out = self.proj(out)
        out = self._window_reverse(out, shape_info, batch_size=x.shape[0])
        return residual + out

#!/usr/bin/env python3

"""
Minimal VideoMAEv2 ViT encoder, for loading the checkpoint VideoREPA uses
as its frozen teacher (vit_b_k710_dl_from_giant.pth).

Adapted from OpenGVLab/VideoMAEv2 models/modeling_finetune.py (MIT License,
Copyright (c) 2023 OpenGVLab) and VideoREPA's copy of it
(finetune/models/cogvideox_t2v_align/models/ssl/VideoMAEv2.py). Parameter
names match the released checkpoints. Inference only: drop path, dropout,
cosine attention, gradient checkpointing, and the classification head
(fc_norm, head) are left out. The forward pass returns the output of the
last block with no final norm, exactly what VideoREPA aligns CogVideoX to.

Position embeddings are the fixed sinusoidal table of the 16 x 224 x 224
pretraining shape (8 x 14 x 14 tokens). For another token grid the table is
resized the way VideoREPA does it: bicubic over (rows, cols) per temporal
slice, then trilinear over time (VisionTransformer.interpolate_pos_embed).
"""

from functools import partial
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    """Multi-head self-attention with VideoMAE's q/v-only bias."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)

        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None

        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        bias = None

        if self.q_bias is not None:
            bias = torch.cat(
                (self.q_bias, torch.zeros_like(self.v_bias), self.v_bias)
            )

        qkv = F.linear(x, self.qkv.weight, bias)
        q, k, v = qkv.reshape(batch, tokens, 3, self.num_heads, -1).permute(
            2, 0, 3, 1, 4
        )

        # Same as softmax(q * head_dim**-0.5 @ k^T) @ v in the original.
        x = F.scaled_dot_product_attention(q, k, v)

        return self.proj(x.transpose(1, 2).reshape(batch, tokens, dim))


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        qkv_bias: bool,
        norm_layer,
        init_values: float = 0.0,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads, qkv_bias)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

        if init_values > 0:
            self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
            self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))
        else:
            self.gamma_1, self.gamma_2 = None, None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gamma_1 is None:
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

        x = x + self.gamma_1 * self.attn(self.norm1(x))
        return x + self.gamma_2 * self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    """(batch, 3, frames, H, W) -> (batch, tokens, dim), tokens ordered (t, h, w)."""

    def __init__(self, patch_size: int, tubelet_size: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv3d(
            3,
            embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


def sinusoid_table(num_positions: int, dim: int) -> torch.Tensor:
    """VideoMAE's 1D sin-cos table over flattened tokens, (1, positions, dim)."""
    positions = np.arange(num_positions)[:, None]
    exponents = 2 * (np.arange(dim) // 2) / dim
    table = positions / np.power(10000, exponents)[None, :]
    table[:, 0::2] = np.sin(table[:, 0::2])
    table[:, 1::2] = np.cos(table[:, 1::2])

    return torch.tensor(table, dtype=torch.float32).unsqueeze(0)


class VisionTransformer(nn.Module):
    """VideoMAEv2 ViT encoder (no head)."""

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        patch_size: int = 16,
        tubelet_size: int = 2,
        img_size: int = 224,
        all_frames: int = 16,
        init_values: float = 0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        # Token grid of the pretraining shape, which the table is built for.
        self.base_grid = (
            all_frames // tubelet_size,
            img_size // patch_size,
            img_size // patch_size,
        )

        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.patch_embed = PatchEmbed(patch_size, tubelet_size, embed_dim)
        self.blocks = nn.ModuleList(
            [
                Block(embed_dim, num_heads, mlp_ratio, qkv_bias, norm_layer, init_values)
                for _ in range(depth)
            ]
        )

        # Not a parameter: the released checkpoints do not store it.
        self.register_buffer(
            "pos_embed",
            sinusoid_table(int(np.prod(self.base_grid)), embed_dim),
            persistent=False,
        )
        self._pos_cache: Dict[Tuple[int, int, int], torch.Tensor] = {}

    def interpolate_pos_embed(self, grid: Tuple[int, int, int]) -> torch.Tensor:
        """
        Position embeddings for a (frames / tubelet, rows, cols) token grid,
        resized as in VideoREPA: bicubic over space per temporal slice, then
        trilinear (here linear) over time. Computed in float32 and cached.
        """
        if grid == self.base_grid:
            return self.pos_embed

        if grid not in self._pos_cache:
            base_t, base_h, base_w = self.base_grid
            frames, rows, cols = grid
            dim = self.embed_dim

            # (1, T*H*W, C) -> (T, C, H, W), resize space.
            table = self.pos_embed.float().reshape(base_t, base_h, base_w, dim)
            table = F.interpolate(
                table.permute(0, 3, 1, 2),
                size=(rows, cols),
                mode="bicubic",
                align_corners=False,
            )

            # (T, C, rows, cols) -> (1, C, T, rows, cols), resize time.
            table = F.interpolate(
                table.permute(1, 0, 2, 3).unsqueeze(0),
                size=(frames, rows, cols),
                mode="trilinear",
                align_corners=False,
            )

            self._pos_cache[grid] = table[0].permute(1, 2, 3, 0).reshape(1, -1, dim)

        return self._pos_cache[grid]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, 3, frames, H, W) -> last block output (batch, tokens, dim)."""
        _, _, frames, height, width = x.shape
        grid = (
            frames // self.tubelet_size,
            height // self.patch_size,
            width // self.patch_size,
        )

        x = self.patch_embed(x)
        x = x + self.interpolate_pos_embed(grid).to(device=x.device, dtype=x.dtype)

        for block in self.blocks:
            x = block(x)

        return x


ARCHS = {
    # Same hyperparameters as vit_small/base_patch16_224 in VideoMAEv2.
    "vit_small": dict(embed_dim=384, depth=12, num_heads=6),
    "vit_base": dict(embed_dim=768, depth=12, num_heads=12),
}


def build_encoder(arch: str) -> VisionTransformer:
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {sorted(ARCHS)}, got {arch!r}.")

    return VisionTransformer(**ARCHS[arch])

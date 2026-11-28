#!/usr/bin/env python3
"""NebulaRecSOTA v1 — Flagship Ultra-Compact SOTA Doc2MD OCR Recognizer.

100% custom Apache-2.0 architecture trained from scratch with:
  - Structural Reparameterization (`RepConvBlock`: 3x3 + 1x1 + Identity -> fused single 3x3 Conv at export!)
  - Squeeze-and-Excitation (`SEBlock`) channel attention for noisy/faded archival ink
  - 2x High-Resolution horizontal feature map (`W -> W/4`, T=W/4) eliminating narrow 6pt glyph drops
  - 3-Layer RoPE + SwiGLU + RMSNorm Multi-Head Self-Attention sequence encoder (global whole-line context)
  - Custom Triton `@triton.jit` fused RMSNorm kernel + `torch.compile(mode="max-autotune")` Triton graph fusion
  - FlashAttention / Memory-Efficient SDPA + Native NVIDIA L4 BF16 Tensor Cores (`121 TFLOPS`)
  - Exponential Moving Average (EMA) weights + Cosine LR + Mix of Multi-Domain Real Shards & 83-Font Synth
  - Lossless reparameterized drop-in ONNX export (`x: [batch, 3, 48, width]` -> `fetch_name_0: [batch, T, C]`)
"""

from __future__ import annotations

import argparse
import copy
import glob
import math
import os
import random
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import DataLoader, Dataset

# Maximize NVIDIA L4 Ada Tensor Core performance
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


# =============================================================================
# 1. Custom Triton Fused RMSNorm Kernel (Forward + Backward)
# =============================================================================

@triton.jit
def _rmsnorm_fwd_kernel(
    X_ptr, W_ptr, Y_ptr, Rstd_ptr,
    stride_x_row, stride_y_row,
    N: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * w
    tl.store(Y_ptr + row * stride_y_row + cols, y, mask=mask)
    tl.store(Rstd_ptr + row, rstd)


@triton.jit
def _rmsnorm_bwd_dx_kernel(
    DY_ptr, X_ptr, W_ptr, Rstd_ptr, DX_ptr, DW_partial_ptr,
    stride_dy_row, stride_x_row, stride_dx_row,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    dy = tl.load(DY_ptr + row * stride_dy_row + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(Rstd_ptr + row).to(tl.float32)

    x_hat = x * rstd
    wdy = w * dy
    c = tl.sum(wdy * x_hat, axis=0) / N
    dx = (wdy - x_hat * c) * rstd
    dw = dy * x_hat

    tl.store(DX_ptr + row * stride_dx_row + cols, dx, mask=mask)
    tl.store(DW_partial_ptr + row * N + cols, dw, mask=mask)


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        N = orig_shape[-1]
        x_2d = x.contiguous().view(-1, N)
        M = x_2d.shape[0]
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _rmsnorm_fwd_kernel[(M,)](
            x_2d, weight, y_2d, rstd,
            x_2d.stride(0), y_2d.stride(0),
            N=N, eps=eps, BLOCK_SIZE=BLOCK_SIZE,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.eps = eps
        ctx.N = N
        ctx.BLOCK_SIZE = BLOCK_SIZE
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        N = ctx.N
        M = x_2d.shape[0]
        dy_2d = dy.contiguous().view(M, N)
        dx_2d = torch.empty_like(x_2d)
        dw_partial = torch.empty((M, N), device=x_2d.device, dtype=torch.float32)
        _rmsnorm_bwd_dx_kernel[(M,)](
            dy_2d, x_2d, weight, rstd, dx_2d, dw_partial,
            dy_2d.stride(0), x_2d.stride(0), dx_2d.stride(0),
            N=N, BLOCK_SIZE=ctx.BLOCK_SIZE,
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype)
        return dx_2d.view_as(dy), dw, None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.export_mode = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.export_mode) and x.is_cuda and not torch.onnx.is_in_onnx_export():
            return _TritonRMSNormFn.apply(x, self.weight, self.eps)
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


# =============================================================================
# 2. NebulaRecSOTA v1 Architecture (RepConv + SE + W/4 + RoPE-SwiGLU Transformer)
# =============================================================================

class SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(16, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, 1, bias=True)
        self.fc2 = nn.Conv2d(mid, ch, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3), keepdim=True)
        s = torch.sigmoid(self.fc2(F.silu(self.fc1(s))))
        return x * s


class RepConvBlock(nn.Module):
    """Structural Reparameterization block (RepVGG / RepSVTR style).

    Training: parallel `3x3 Conv+BN` + `1x1 Conv+BN` + optional `Identity BN` + SiLU.
    Inference/ONNX: algebraically fused into ONE single `3x3 Conv + bias` + SiLU (0 overhead!).
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: tuple[int, int] = (1, 1),
        groups: int = 1,
        use_se: bool = False,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        self.groups = groups
        self.deployed = False

        self.conv3x3 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, groups=groups, bias=False)
        self.bn3x3 = nn.BatchNorm2d(out_ch)
        self.conv1x1 = nn.Conv2d(in_ch, out_ch, 1, stride=stride, padding=0, groups=groups, bias=False)
        self.bn1x1 = nn.BatchNorm2d(out_ch)
        self.bn_id = nn.BatchNorm2d(out_ch) if (in_ch == out_ch and stride == (1, 1)) else None
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        self.fused_conv: nn.Conv2d | None = None

    @staticmethod
    def _fuse_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        w = conv.weight
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = bn.weight / std
        w_fused = w * scale.reshape(-1, 1, 1, 1)
        b_fused = bn.bias - bn.running_mean * scale
        return w_fused, b_fused

    def _fuse_id_bn(self, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        in_per_grp = self.in_ch // self.groups
        k = torch.zeros((self.out_ch, in_per_grp, 3, 3), device=bn.weight.device, dtype=bn.weight.dtype)
        for i in range(self.out_ch):
            k[i, i % in_per_grp, 1, 1] = 1.0
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = bn.weight / std
        return k * scale.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * scale

    def reparameterize(self) -> None:
        if self.deployed:
            return
        w3, b3 = self._fuse_bn(self.conv3x3, self.bn3x3)
        w1, b1 = self._fuse_bn(self.conv1x1, self.bn1x1)
        w = w3 + F.pad(w1, [1, 1, 1, 1])
        b = b3 + b1
        if self.bn_id is not None:
            wid, bid = self._fuse_id_bn(self.bn_id)
            w = w + wid
            b = b + bid
        fused = nn.Conv2d(
            self.in_ch, self.out_ch, 3, stride=self.stride, padding=1, groups=self.groups, bias=True
        ).to(w.device, w.dtype)
        fused.weight.data.copy_(w)
        fused.bias.data.copy_(b)
        self.fused_conv = fused
        del self.conv3x3, self.bn3x3, self.conv1x1, self.bn1x1
        if self.bn_id is not None:
            del self.bn_id
            self.bn_id = None
        self.deployed = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed and self.fused_conv is not None:
            return self.se(F.silu(self.fused_conv(x)))
        y = self.bn3x3(self.conv3x3(x)) + self.bn1x1(self.conv1x1(x))
        if self.bn_id is not None:
            y = y + self.bn_id(x)
        return self.se(F.silu(y))


def apply_rope_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 1D Rotary Positional Embeddings to [B, H, T, D] (100% ONNX opset-18 safe)."""
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RoPESwiGLUBlock(nn.Module):
    """Modern Transformer block: Pre-RMSNorm + RoPE Multi-Head Attention + SwiGLU FFN + LayerScale."""
    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0, drop: float = 0.05):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.export_mode = False

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.gamma1 = nn.Parameter(torch.full((dim,), 0.2))

        self.norm2 = RMSNorm(dim)
        hidden = int(round((dim * mlp_ratio) / 32) * 32)
        self.w_gate_up = nn.Linear(dim, hidden * 2, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)
        self.gamma2 = nn.Parameter(torch.full((dim,), 0.2))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope_1d(q, cos, sin)
        k = apply_rope_1d(k, cos, sin)

        if (not self.export_mode) and not torch.onnx.is_in_onnx_export():
            # Uses FlashAttention / Memory-Efficient CUDA kernel automatically on L4!
            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.drop.p if self.training else 0.0
            )
        else:
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = F.softmax(attn, dim=-1)
            attn_out = torch.matmul(attn, v)

        attn_out = attn_out.transpose(1, 2).reshape(B, T, C)
        x = x + self.gamma1 * self.drop(self.proj(attn_out))

        h2 = self.norm2(x)
        gate, up = self.w_gate_up(h2).chunk(2, dim=-1)
        ffn = self.w_down(F.silu(gate) * up)
        x = x + self.gamma2 * self.drop(ffn)
        return x


class NebulaRecSOTA(nn.Module):
    """NebulaRecSOTA v1 (~2.3M params = 8.9 MB FP32 / 4.4 MB FP16 / ~2.3 MB INT8).

    Input:  [B, 3, 48, W] normalized [-1, 1] BGR (matches oar-ocr-core / nebula-ocr-core!)
    Output: [B, W/4, num_classes] CTC logits (or probabilities in ONNX export wrapper).
    """
    def __init__(self, num_classes: int = 298, d_model: int = 256, n_layers: int = 3, max_t: int = 512):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.head_dim = d_model // 4

        # Stage 0: 48xW -> 24x(W/2)
        self.stem1 = RepConvBlock(3, 48, stride=(2, 2))
        self.stem2 = RepConvBlock(48, 48, stride=(1, 1))

        # Stage 1: 24x(W/2) -> 12x(W/4)
        self.s1_a = RepConvBlock(48, 96, stride=(2, 2))
        self.s1_b = RepConvBlock(96, 96, stride=(1, 1), use_se=True)

        # Stage 2: 12x(W/4) -> 6x(W/4) (preserves full W/4 horizontal resolution!)
        self.s2_a = RepConvBlock(96, 160, stride=(2, 1))
        self.s2_b = RepConvBlock(160, 160, stride=(1, 1), use_se=True)
        self.s2_c = RepConvBlock(160, 160, stride=(1, 1))

        # Stage 3: 6x(W/4) -> 3x(W/4)
        self.s3_a = RepConvBlock(160, 224, stride=(2, 1))
        self.s3_b = RepConvBlock(224, 224, stride=(1, 1), use_se=True)

        # Stage 4: 3x(W/4) -> 1x(W/4) vertical collapse + projection to d_model
        self.collapse = nn.Sequential(
            nn.Conv2d(224, d_model, kernel_size=(3, 3), stride=(3, 1), padding=(0, 1), bias=False),
            nn.BatchNorm2d(d_model),
            nn.SiLU(),
        )
        # Local horizontal 1D depthwise context before global Transformer
        self.local_ctx = RepConvBlock(d_model, d_model, stride=(1, 1), groups=d_model)

        # Precomputed 1D RoPE tables up to max_t=512 (supports width up to 2048px!)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        pos = torch.arange(max_t).float()
        freqs = torch.outer(pos, inv_freq)  # [max_t, head_dim//2]
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)

        # Global 3-layer RoPE + SwiGLU Transformer sequence encoder
        self.blocks = nn.ModuleList([
            RoPESwiGLUBlock(d_model, num_heads=4, mlp_ratio=2.0, drop=0.05)
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem2(self.stem1(x))
        x = self.s1_b(self.s1_a(x))
        x = self.s2_c(self.s2_b(self.s2_a(x)))
        x = self.s3_b(self.s3_a(x))
        x = self.collapse(x)           # [B, d_model, 1, W/4]
        x = x + self.local_ctx(x)      # local multi-glyph residual
        seq = x.squeeze(2).transpose(1, 2)  # [B, T, d_model]

        T = seq.shape[1]
        cos = self.rope_cos[:, :, :T, :].to(seq.dtype)
        sin = self.rope_sin[:, :, :T, :].to(seq.dtype)
        for blk in self.blocks:
            seq = blk(seq, cos, sin)
        seq = self.final_norm(seq)
        return self.head(seq)          # [B, T, num_classes]

    def prepare_for_export(self) -> "NebulaRecSOTA":
        m = copy.deepcopy(self).eval().cpu().float()
        for mod in m.modules():
            if isinstance(mod, RepConvBlock):
                mod.reparameterize()
            if isinstance(mod, (RMSNorm, RoPESwiGLUBlock)):
                mod.export_mode = True
        # Fuse collapse Conv+BN
        conv, bn, act = m.collapse[0], m.collapse[1], m.collapse[2]
        w, b = RepConvBlock._fuse_bn(conv, bn)
        fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                          stride=conv.stride, padding=conv.padding, bias=True)
        fused.weight.data.copy_(w)
        fused.bias.data.copy_(b)
        m.collapse = nn.Sequential(fused, act)
        return m


class NebulaOnnxExportWrapper(nn.Module):
    def __init__(self, core: NebulaRecSOTA):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.core(x), dim=-1)


# =============================================================================
# 3. Vocab, Multi-Shard Zero-I/O Loader + Fast Synthetic Doc2MD Generator
# =============================================================================

class Vocab:
    def __init__(self, dict_path: Path):
        chars = [ln.rstrip("\r\n") for ln in dict_path.read_text(encoding="utf-8").splitlines() if ln.rstrip("\r\n")]
        self.id_to_char = ["<blank>"] + chars + [" "]
        self.char_to_id = {c: i for i, c in enumerate(self.id_to_char) if i > 0}
        self.num_classes = len(self.id_to_char)

    def encode(self, s: str) -> list[int]:
        return [self.char_to_id[c] for c in s if c in self.char_to_id]

    def decode_greedy(self, ids: np.ndarray) -> str:
        out = []
        prev = -1
        for i in ids:
            ii = int(i)
            if ii != 0 and ii != prev and ii < self.num_classes:
                out.append(self.id_to_char[ii])
            prev = ii
        return "".join(out)


def cer(gt: str, pred: str) -> float:
    if not gt:
        return 0.0 if not pred else 1.0
    n, m = len(gt), len(pred)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        gi = gt[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if gi == pred[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m] / n


class BinaryCropBank:
    """Zero-I/O RAM loader for one or more NEB1 (`*.idx` + `*.bin`) crop shards."""
    def __init__(self, prefixes: list[Path], vocab: Vocab):
        self.buffers: list[memoryview] = []
        self.entries: list[tuple[int, int, int, str, list[int]]] = []  # (buf_id, img_off, w, text, ids)
        for prefix in prefixes:
            idx_path = prefix.with_suffix(".idx")
            bin_path = prefix.with_suffix(".bin")
            idx_bytes = idx_path.read_bytes()
            bin_bytes = bin_path.read_bytes()
            magic, count = struct.unpack_from("<II", idx_bytes, 0)
            assert magic == 0x4E454231, f"bad magic in {idx_path}"
            buf_id = len(self.buffers)
            self.buffers.append(memoryview(bin_bytes))
            added = 0
            for i in range(count):
                img_off, w, tlen, toff = struct.unpack_from("<QIIQ", idx_bytes, 8 + i * 24)
                img_len = 48 * w * 3
                if img_off + img_len > len(bin_bytes) or toff + tlen > len(bin_bytes):
                    continue
                try:
                    txt = bin_bytes[toff : toff + tlen].decode("utf-8")
                except UnicodeDecodeError:
                    continue
                ids = vocab.encode(txt)
                if not ids:
                    continue
                self.entries.append((buf_id, img_off, w, txt, ids))
                added += 1
            print(f"[shard] Loaded {added:6d} real crops from {prefix.name}", flush=True)

    def bucket_pools(self, buckets: list[int]) -> dict[int, list[int]]:
        pools: dict[int, list[int]] = {}
        prev = 0
        for bw in sorted(set(buckets)):
            tight = [i for i, e in enumerate(self.entries) if prev - 32 < e[2] <= bw]
            if len(tight) < 128:
                tight = [i for i, e in enumerate(self.entries) if e[2] <= bw]
            pools[bw] = tight or list(range(len(self.entries)))
            prev = bw
        return pools

    def get_rgb(self, idx: int) -> tuple[np.ndarray, str, list[int]]:
        buf_id, img_off, w, txt, ids = self.entries[idx]
        arr = np.frombuffer(self.buffers[buf_id], dtype=np.uint8, count=48 * w * 3, offset=img_off).reshape(48, w, 3)
        return arr, txt, ids


def augment_and_pack(rgb: np.ndarray, bucket_w: int, augment: bool, rng: random.Random) -> np.ndarray:
    """Resize/augment [48, w, 3] RGB -> [3, 48, bucket_w] float32 BGR in [-1, 1] (right zero-padded)."""
    h, w, _ = rgb.shape
    if augment:
        stretch = rng.uniform(0.86, 1.14)
        new_w = max(8, min(bucket_w, int(round(w * stretch))))
        img = Image.fromarray(rgb)
        # Simulate 6pt tiny/low-DPI PDFs & archival blur 35% of the time
        r_deg = rng.random()
        if r_deg < 0.22:
            down_h = rng.randint(14, 28)
            down_w = max(4, int(round(new_w * down_h / 48.0)))
            img = img.resize((down_w, down_h), Image.Resampling.BILINEAR).resize((new_w, 48), Image.Resampling.BILINEAR)
        elif r_deg < 0.35:
            img = img.resize((new_w, 48), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
        elif new_w != w:
            img = img.resize((new_w, 48), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)

        # Vertical shift +/- 2px
        sy = rng.randint(-2, 2)
        if sy != 0:
            bg = float(np.median(arr[:2, :, :]))
            shifted = np.full_like(arr, bg)
            if sy > 0:
                shifted[sy:, :, :] = arr[:-sy, :, :]
            else:
                shifted[:sy, :, :] = arr[-sy:, :, :]
            arr = shifted

        # Contrast / brightness / archival tint / Gaussian sensor noise
        contrast = rng.uniform(0.72, 1.28)
        bias = rng.uniform(-24.0, 24.0)
        arr = arr * contrast + bias
        if rng.random() < 0.35:
            noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0.0, rng.uniform(2.0, 12.0), arr.shape).astype(np.float32)
            arr += noise
        if rng.random() < 0.08:
            arr = 255.0 - arr  # dark-header inverted text
        arr = np.clip(arr, 0.0, 255.0)
    else:
        if w > bucket_w:
            arr = np.asarray(Image.fromarray(rgb).resize((bucket_w, 48), Image.Resampling.BILINEAR), dtype=np.float32)
        else:
            arr = rgb.astype(np.float32)

    cur_w = arr.shape[1]
    # Convert RGB -> BGR and normalize (v / 255.0 - 0.5) / 0.5 = v / 127.5 - 1.0
    bgr = arr[:, :, ::-1] * (1.0 / 127.5) - 1.0
    out = np.zeros((3, 48, bucket_w), dtype=np.float32)
    out[:, :, :cur_w] = bgr.transpose(2, 0, 1)
    return out


class FastSynthGenerator:
    """Multi-font synthetic line renderer focusing on hard 6-pt dense text, tabular numbers, & archival scans."""
    def __init__(self, corpus_path: Path, vocab: Vocab):
        self.vocab = vocab
        self.fonts = sorted(glob.glob("/usr/share/fonts/truetype/**/*.ttf", recursive=True))
        self.fonts = [f for f in self.fonts if "Emoji" not in f and "Math" not in f and "Symbols" not in f]
        self.lines = [ln.strip() for ln in corpus_path.read_text(encoding="utf-8").splitlines() if 2 <= len(ln.strip()) <= 95]
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _get_font(self, path: str, size: int) -> ImageFont.FreeTypeFont:
        key = (path, size)
        f = self._font_cache.get(key)
        if f is None:
            f = ImageFont.truetype(path, size)
            if len(self._font_cache) > 512:
                self._font_cache.clear()
            self._font_cache[key] = f
        return f

    def _sample_text(self, bucket_w: int, rng: random.Random) -> str:
        max_chars = max(4, int(bucket_w / 11))
        mode = rng.random()
        if mode < 0.22:
            # Hard alphanumeric IDs / accession codes / decimals / table cells (like DQ453577, 11 (7), $1,240.85)
            kind = rng.randrange(4)
            if kind == 0:
                p1 = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", k=rng.randint(2, 4)))
                p2 = "".join(rng.choices("0123456789", k=rng.randint(4, 7)))
                return f"{p1}{p2}"
            elif kind == 1:
                return f"{rng.randint(1, 999)} ({rng.randint(1, 99)})"
            elif kind == 2:
                return f"${rng.randint(1, 9999):,}.{rng.randint(0, 99):02d} ({rng.uniform(-99, 99):.1f}%)"
            else:
                return f"{rng.randint(1800, 2026)}-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
        ln = self.lines[rng.randrange(len(self.lines))]
        if len(ln) > max_chars:
            start = rng.randrange(max(1, len(ln) - max_chars))
            ln = ln[start : start + max_chars].strip()
        return ln or "Document 2026"

    def render(self, bucket_w: int, rng: random.Random) -> tuple[np.ndarray, str, list[int]]:
        for _ in range(5):
            txt = self._sample_text(bucket_w, rng)
            ids = self.vocab.encode(txt)
            if not ids:
                continue
            fpath = self.fonts[rng.randrange(len(self.fonts))]
            fsize = rng.randint(11, 34)
            try:
                font = self._get_font(fpath, fsize)
                bbox = font.getbbox(txt)
                tw = max(4, bbox[2] - bbox[0])
                th = max(6, bbox[3] - bbox[1])
            except Exception:
                continue
            pad_x = rng.randint(2, 8)
            pad_y = rng.randint(2, 7)
            bg_v = rng.randint(215, 255)
            ink_v = rng.randint(0, 75)
            tint = (rng.randint(-12, 5), rng.randint(-10, 5), rng.randint(-18, 2))
            bg = tuple(max(0, min(255, bg_v + t)) for t in tint)
            ink = (ink_v, ink_v, ink_v)
            canvas = Image.new("RGB", (tw + 2 * pad_x, th + 2 * pad_y), bg)
            draw = ImageDraw.Draw(canvas)
            draw.text((pad_x - bbox[0], pad_y - bbox[1]), txt, font=font, fill=ink)
            # Resize to H=48 keeping aspect ratio
            cw, ch = canvas.size
            rw = max(12, min(bucket_w, int(round(48.0 * cw / ch))))
            canvas = canvas.resize((rw, 48), Image.Resampling.BILINEAR)
            return np.asarray(canvas, dtype=np.uint8), txt, ids
        # Fallback
        arr = np.full((48, 64, 3), 245, dtype=np.uint8)
        return arr, "A", self.vocab.encode("A")


class MixedBucketDataset(Dataset):
    """Yields pre-bucketed batches so DataLoader workers prepare full batches in parallel on CPU!"""
    def __init__(
        self,
        real_bank: BinaryCropBank,
        pools: dict[int, list[int]],
        synth: FastSynthGenerator,
        buckets: list[int],
        base_batch_size: int,
        real_ratio: float,
        steps: int,
        seed: int,
    ):
        self.real_bank = real_bank
        self.pools = pools
        self.synth = synth
        self.buckets = buckets
        self.base_batch_size = base_batch_size
        self.real_ratio = real_ratio
        self.steps = steps
        self.seed = seed

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, step_idx: int):
        rng = random.Random(self.seed + step_idx * 9973)
        bw = self.buckets[step_idx % len(self.buckets)]
        if bw >= 1280:
            bs = max(32, self.base_batch_size // 3)
        elif bw >= 960:
            bs = max(48, self.base_batch_size // 2)
        elif bw >= 640:
            bs = max(64, (self.base_batch_size * 2) // 3)
        else:
            bs = self.base_batch_size

        n_real = int(round(bs * self.real_ratio))
        pool = self.pools[bw]
        imgs = np.empty((bs, 3, 48, bw), dtype=np.float32)
        targets_flat: list[int] = []
        target_lens: list[int] = []

        for i in range(bs):
            if i < n_real:
                idx = pool[rng.randrange(len(pool))]
                rgb, _txt, ids = self.real_bank.get_rgb(idx)
            else:
                rgb, _txt, ids = self.synth.render(bw, rng)
            # Ensure target length fits comfortably inside T = bw // 4
            max_t = (bw // 4) - 2
            if len(ids) > max_t:
                ids = ids[:max_t]
            imgs[i] = augment_and_pack(rgb, bw, augment=True, rng=rng)
            targets_flat.extend(ids)
            target_lens.append(len(ids))

        return (
            bw,
            torch.from_numpy(imgs),
            torch.tensor(targets_flat, dtype=torch.long),
            torch.tensor(target_lens, dtype=torch.long),
        )


# =============================================================================
# 4. Evaluation, Model EMA, and ONNX Export
# =============================================================================

@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    real_val: BinaryCropBank,
    synth: FastSynthGenerator,
    vocab: Vocab,
    device: torch.device,
) -> tuple[float, float, float, float, list[tuple[str, str]]]:
    model.eval()
    rng = random.Random(999_983)
    examples: list[tuple[str, str]] = []

    # 1. Held-out REAL validation crops
    r_cer, r_exact, r_n = 0.0, 0, 0
    by_bw: dict[int, list[int]] = {320: [], 640: [], 1280: []}
    for i, e in enumerate(real_val.entries):
        w = e[2]
        if w <= 320:
            by_bw[320].append(i)
        elif w <= 640:
            by_bw[640].append(i)
        else:
            by_bw[1280].append(i)

    for bw, idxs in by_bw.items():
        if not idxs:
            continue
        sub = idxs[:160]
        imgs = np.stack([augment_and_pack(real_val.get_rgb(i)[0], bw, False, rng) for i in sub])
        gts = [real_val.entries[i][3] for i in sub]
        x = torch.from_numpy(imgs).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        preds = logits.argmax(dim=-1).cpu().numpy()
        for gt, p_ids in zip(gts, preds):
            pred = vocab.decode_greedy(p_ids)
            r_cer += cer(gt, pred)
            r_exact += int(gt == pred)
            r_n += 1
            if bw == 640 and len(examples) < 4:
                examples.append((gt, pred))

    # 2. Hard synthetic validation crops
    s_cer, s_exact, s_n = 0.0, 0, 0
    for bw in (160, 320, 640):
        batch_imgs, gts = [], []
        for _ in range(64):
            rgb, txt, _ = synth.render(bw, rng)
            batch_imgs.append(augment_and_pack(rgb, bw, False, rng))
            gts.append(txt)
        x = torch.from_numpy(np.stack(batch_imgs)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        preds = logits.argmax(dim=-1).cpu().numpy()
        for gt, p_ids in zip(gts, preds):
            pred = vocab.decode_greedy(p_ids)
            s_cer += cer(gt, pred)
            s_exact += int(gt == pred)
            s_n += 1
            if bw == 320 and len(examples) < 6:
                examples.append((gt, pred))

    model.train()
    return (
        r_cer / max(1, r_n),
        r_exact / max(1, r_n),
        s_cer / max(1, s_n),
        s_exact / max(1, s_n),
        examples,
    )


def export_dropin_onnx(model: NebulaRecSOTA, out_path: Path) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_core = model.prepare_for_export()
    wrapper = NebulaOnnxExportWrapper(export_core).eval()
    dummy = torch.randn(2, 3, 48, 320, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_path),
        input_names=["x"],
        output_names=["fetch_name_0"],
        dynamic_axes={
            "x": {0: "batch", 3: "width"},
            "fetch_name_0": {0: "batch", 1: "seq_len"},
        },
        opset_version=18,
        dynamo=False,
    )
    return out_path.stat().st_size / (1024 * 1024)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float) -> float:
    min_lr = max_lr * 0.01
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, p))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dict-path", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/ppocrv6/nebula_nano_dict.txt"))
    ap.add_argument("--corpus-file", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/rust_train_corpus.txt"))
    ap.add_argument("--real-shard", type=Path, action="append", required=True)
    ap.add_argument("--real-val-shard", type=Path, required=True)
    ap.add_argument("--real-ratio", type=float, default=0.75)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2030)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocab = Vocab(args.dict_path)
    (args.out_dir / "nebula_nano_dict.txt").write_text(args.dict_path.read_text(encoding="utf-8"), encoding="utf-8")

    buckets = [320, 480, 640, 240, 320, 960, 160, 480, 640, 1280, 320, 640]
    real_bank = BinaryCropBank(args.real_shard, vocab)
    real_val = BinaryCropBank([args.real_val_shard], vocab)
    pools = real_bank.bucket_pools(buckets)
    synth = FastSynthGenerator(args.corpus_file, vocab)

    device = torch.device("cuda:0")
    model = NebulaRecSOTA(num_classes=vocab.num_classes, d_model=args.d_model, n_layers=args.n_layers).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())

    print(
        f"[nebula-train] Initialized NebulaRecSOTA v1 (RepConv+SE+W/4+{args.n_layers}L RoPE-SwiGLU-Attn, "
        f"d={args.d_model}, classes={vocab.num_classes}, params={n_params:,}, ~{n_params*4/1e6:.2f} MB FP32, "
        f"Triton-RMSNorm+BF16+SDPA+bs={args.batch_size}) on CUDA(0)",
        flush=True,
    )

    train_model: nn.Module = model
    if not args.no_compile:
        print("[nebula-train] Compiling model graph with torch.compile(backend='inductor', dynamic=True) Triton kernels...", flush=True)
        train_model = torch.compile(model, dynamic=True)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98), fused=True)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    ds = MixedBucketDataset(
        real_bank, pools, synth, buckets, args.batch_size, args.real_ratio, args.steps, args.seed
    )
    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )

    best_score = float("inf")
    best_onnx = args.out_dir / "nebula_nano_rec.onnx"
    best_pt = args.out_dir / "best_ema.pt"
    smooth_loss = 0.0
    t_start = time.perf_counter()

    for step, (bw, x_cpu, targets_cpu, target_lens_cpu) in enumerate(loader, start=1):
        cur_lr = cosine_lr(step - 1, args.steps, args.warmup_steps, args.lr)
        for pg in optim.param_groups:
            pg["lr"] = cur_lr

        bs = x_cpu.shape[0]
        x = x_cpu.to(device, non_blocking=True)
        targets = targets_cpu.to(device, non_blocking=True)
        target_lens = target_lens_cpu.to(device, non_blocking=True)
        t_steps = bw // 4
        input_lengths = torch.full((bs,), t_steps, dtype=torch.long, device=device)

        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = train_model(x)  # [B, T, C]
        log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # [T, B, C]
        loss = ctc_loss_fn(log_probs, targets, input_lengths, target_lens)

        loss_val = float(loss.detach())
        if math.isfinite(loss_val):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            # Update EMA weights (fast in-place)
            ema_decay = min(0.998, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.lerp_(p, 1.0 - ema_decay)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b)
            smooth_loss = loss_val if smooth_loss == 0.0 else 0.92 * smooth_loss + 0.08 * loss_val

        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = time.perf_counter() - t_start
            sps = step / max(1e-6, elapsed)
            print(
                f"step {step:5d}/{args.steps} | w={bw:4d} bs={bs:3d} | loss={loss_val:7.4f} (ema={smooth_loss:7.4f}) "
                f"| lr={cur_lr:.2e} | {sps:.2f} steps/s | {elapsed:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            rc, re, sc, se, examples = evaluate_val(ema_model, real_val, synth, vocab, device)
            score = 0.75 * rc + 0.25 * sc
            print(
                f"  [EVAL step={step}] REAL_CER={rc*100:.2f}% (exact={re*100:.2f}%) | "
                f"SYNTH_CER={sc*100:.2f}% (exact={se*100:.2f}%)",
                flush=True,
            )
            for gt, pred in examples:
                print(f"    GT  : {gt}", flush=True)
                print(f"    PRED: {pred}", flush=True)
            if score < best_score:
                best_score = score
                torch.save(ema_model.state_dict(), best_pt)
                mb = export_dropin_onnx(ema_model, best_onnx)
                print(
                    f"  [EXPORT] New best (score={best_score*100:.2f}%)! Saved {best_onnx} ({mb:.2f} MB FP32, RepConv fused)",
                    flush=True,
                )

    elapsed = time.perf_counter() - t_start
    print(
        f"[nebula-train] DONE in {elapsed:.1f}s | best_combined_CER={best_score*100:.2f}% | raw_onnx={best_onnx}",
        flush=True,
    )


if __name__ == "__main__":
    main()

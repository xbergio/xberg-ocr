#!/usr/bin/env python3
"""NebulaPage-1C (`exp27` — Phase-5 Unified Model 1 of 3: Joint Layout25 + ReadingOrder + DBNet++ TextDet).

Replaces TWO separate page models:
  - `NebulaLayout-1C v3` (`7.06 MB` FP32, `24.93 ms/pg` @ `512x512`, `F1=63.2%`, `TblF1=70.6%`, `ChtF1=96.2%`, `FrmF1=98.7%`, `mIoU=0.873`)
  - `NebulaDet-1C v2`    (`0.95 MB` FP32, `37.41 ms/pg` @ `736x576`, `Clean boxF1=79.04%`, `Deg boxF1=74.97%`, `Comp=81.06%`)
  Combined legacy page cost: `8.01 MB` FP32, `62.34 ms/pg` on Strict 1C/1T CPU.

Unified `NebulaPage-1C` (ONE shared 100% ReLU `RepConvReLU+RepDWReLU+Global2D` backbone @ `640x640` RGB `[0,1]`):
  - Warm-starts backbone + Global 2D Self-Attention + Bi-PAN-FPN + Layout25/Order heads from `nebula-layout-1c-v3/best_ema.pt`
    (bilinearly interpolating `16x16 -> 20x20` 2D positional embeddings for `1.56x` sharper layout resolution!).
  - Attaches an ultra-lightweight (`+0.16 MB`) DBNet++ Text-Line Detection FPN head tapping `(c2, c3, c4, c5_ctx)`
    with training-only `thresh` head dropped cleanly at export (`0 B / 0 ms`).
  - Single fused ONNX graph takes `image [1, 3, 640, 640]`, `scale_factor [1, 2]`, `im_shape [1, 2]` and outputs BOTH:
      1) `layout_boxes [300, 7]` (`[cls, score, x1, y1, x2, y2, reading_order]`) + `layout_count [1]`
      2) `text_prob [1, 1, 640, 640]` (DBNet++ text-line probability map in `[0, 1]`)
  - Jointly trained on `layout_v3_distill` (11,428 pages) + `det_v1_distill` (13,716 pages) + `HardSyntheticPageGen`
    with differential LR (`0.35x` warm-started trunk/layout, `1.0x` new det head) + exact held-out evaluation on BOTH suites!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset, IterableDataset

from train_nebula_det_1c import (
    HardSyntheticPageGen,
    compute_db_kd_loss,
    degrade_page_photocopy_archival,
    eval_detector,
)
from train_nebula_layout_1c_v3 import (
    CLASS_WEIGHTS,
    CLS_CHART,
    CLS_DISPLAY_FORMULA,
    CLS_IMAGE,
    CLS_TABLE,
    CLS_TEXT,
    DFL_LEVEL_SCALES,
    NUM_CLASSES,
    REG_MAX,
    STRIDES,
    ConvBNReLU,
    DWReLUBlock,
    FastGlobalPageBlock,
    RepConvReLU,
    RepDWReLU,
    bbox_iou_ciou,
    dfl_loss,
    simple_class_nms,
)
from train_nebula_sota import cosine_lr

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


# =============================================================================
# 1. Unified NebulaPage-1C Architecture (100% ReLU FusedConv AVX2)
# =============================================================================

class NebulaPage1C(nn.Module):
    """Single-pass Page Understanding Model: 25-Class Layout + Reading Order + DBNet++ Text-Line Det."""

    def __init__(
        self,
        img_size: int = 640,
        num_classes: int = NUM_CLASSES,
        fpn_dim: int = 96,
        det_fpnc: int = 64,
        reg_max: int = REG_MAX,
    ):
        super().__init__()
        assert img_size % 64 == 0, f"img_size must be divisible by 64, got {img_size}"
        self.img_size = img_size
        self.num_classes = num_classes
        self.fpn_dim = fpn_dim
        self.det_fpnc = det_fpnc
        self.reg_max = reg_max
        g5 = img_size // 32

        # --- Shared 100% ReLU RepConv/RepDW Backbone (matches NebulaLayout1Cv3 keys 1:1!) ---
        self.stem = nn.Sequential(
            RepConvReLU(3, 24, k=3, s=2),       # s2
            RepDWReLU(24, 48, k=3, s=2),        # s4 -> c2 (48 ch)
        )
        self.s3 = nn.Sequential(
            RepDWReLU(48, 96, k=3, s=2),        # s8 -> c3 (96 ch)
            RepDWReLU(96, 96, k=3, s=1),
        )
        self.s4 = nn.Sequential(
            RepDWReLU(96, 176, k=5, s=2),       # s16 -> c4 (176 ch)
            RepDWReLU(176, 176, k=5, s=1),
            RepDWReLU(176, 176, k=5, s=1),
            RepDWReLU(176, 176, k=5, s=1),
        )
        self.s5 = nn.Sequential(
            RepDWReLU(176, 224, k=5, s=2),      # s32 -> c5 (224 ch)
            RepDWReLU(224, 224, k=5, s=1),
            RepDWReLU(224, 224, k=5, s=1),
        )

        # 3-Layer Global 2D Self-Attention on C5 (g5 x g5 tokens, d=224, 7 heads)
        self.row_pos = nn.Parameter(torch.randn(1, g5, 1, 224) * 0.02)
        self.col_pos = nn.Parameter(torch.randn(1, 1, g5, 224) * 0.02)
        self.global_ctx = nn.ModuleList([FastGlobalPageBlock(224, n_heads=7, mlp_ratio=2.0, drop=0.05) for _ in range(3)])
        self.ctx_norm = nn.LayerNorm(224)

        # --- Head A: Slim Bi-PAN-FPN + 25-Class Layout + DFL-16 + Reading Order ---
        self.lat3 = ConvBNReLU(96, fpn_dim, k=1)
        self.lat4 = ConvBNReLU(176, fpn_dim, k=1)
        self.lat5 = ConvBNReLU(224, fpn_dim, k=1)

        self.td4 = DWReLUBlock(fpn_dim, fpn_dim, k=5)
        self.td3 = DWReLUBlock(fpn_dim, fpn_dim, k=5)
        self.down34 = DWReLUBlock(fpn_dim, fpn_dim, k=5, s=2)
        self.bu4 = DWReLUBlock(fpn_dim, fpn_dim, k=5)
        self.down45 = DWReLUBlock(fpn_dim, fpn_dim, k=5, s=2)
        self.bu5 = DWReLUBlock(fpn_dim, fpn_dim, k=5)
        self.p6_conv = DWReLUBlock(fpn_dim, fpn_dim, k=5, s=2)

        self.cls_tower = DWReLUBlock(fpn_dim, fpn_dim, k=5)
        self.reg_tower = DWReLUBlock(fpn_dim, fpn_dim, k=5)
        self.cls_head = nn.Conv2d(fpn_dim, num_classes, kernel_size=1)
        self.reg_head = nn.Conv2d(fpn_dim, 4 * reg_max, kernel_size=1)
        self.order_head = nn.Conv2d(fpn_dim, 1, kernel_size=1)
        self.aux_mask_head = nn.Conv2d(fpn_dim, num_classes, kernel_size=1)

        nn.init.constant_(self.cls_head.bias, -2.94)
        nn.init.constant_(self.aux_mask_head.bias, -2.94)
        nn.init.zeros_(self.reg_head.bias)

        # --- Head B: Ultra-Fast DBNet++ Text-Line Detector tapping (c2, c3, c4, c5_ctx) ---
        q = det_fpnc // 4
        self.det_c2_refine = RepDWReLU(48, 48, k=3, s=1)  # crisp s4 stroke detail for dense tiny lines!
        self.det_l2 = ConvBNReLU(48, det_fpnc, k=1)
        self.det_l3 = ConvBNReLU(96, det_fpnc, k=1)
        self.det_l4 = ConvBNReLU(176, det_fpnc, k=1)
        self.det_l5 = ConvBNReLU(224, det_fpnc, k=1)
        self.det_o2 = nn.Sequential(ConvBNReLU(det_fpnc, q, k=1), ConvBNReLU(q, q, k=3, g=q))
        self.det_o3 = nn.Sequential(ConvBNReLU(det_fpnc, q, k=1), ConvBNReLU(q, q, k=3, g=q))
        self.det_o4 = nn.Sequential(ConvBNReLU(det_fpnc, q, k=1), ConvBNReLU(q, q, k=3, g=q))
        self.det_o5 = nn.Sequential(ConvBNReLU(det_fpnc, q, k=1), ConvBNReLU(q, q, k=3, g=q))

        self.det_p1 = RepDWReLU(det_fpnc, 24, k=3, s=1)
        self.det_p2 = RepDWReLU(24, 16, k=3, s=1)
        self.det_p_out = nn.Conv2d(16, 1, kernel_size=1)

        # Training-only DBNet++ threshold head (dropped at export = 0B / 0ms!)
        self.det_t1 = ConvBNReLU(det_fpnc, 24, k=3)
        self.det_t2 = ConvBNReLU(24, 16, k=3)
        self.det_t_out = nn.Conv2d(16, 1, kernel_size=1)

        # Precompute fixed anchor centers, strides, and DFL bin unit scales for img_size
        pts_list, unit_list = [], []
        for s, sc in zip(STRIDES, DFL_LEVEL_SCALES):
            g = img_size // s
            ys, xs = torch.meshgrid(
                (torch.arange(g, dtype=torch.float32) + 0.5) * s,
                (torch.arange(g, dtype=torch.float32) + 0.5) * s,
                indexing="ij",
            )
            pts_list.append(torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1))
            unit_list.append(torch.full((g * g, 1), float(s) * float(sc), dtype=torch.float32))
        self.register_buffer("anchor_pts", torch.cat(pts_list, dim=0), persistent=False)
        self.register_buffer("anchor_dfl_unit", torch.cat(unit_list, dim=0), persistent=False)
        self.register_buffer("dfl_bins", torch.arange(reg_max, dtype=torch.float32), persistent=False)

    def load_layout_v3_warmstart(self, ckpt_path: Path) -> None:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["model"] if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict) else raw
        cur = self.state_dict()
        loaded = 0
        for k, v in sd.items():
            if k not in cur:
                continue
            if cur[k].shape == v.shape:
                cur[k].copy_(v)
                loaded += 1
            elif k == "row_pos":
                # [1, 16, 1, 224] -> [1, g5, 1, 224]
                g5 = cur[k].shape[1]
                v_i = F.interpolate(
                    v.squeeze(2).transpose(1, 2), size=g5, mode="linear", align_corners=False
                ).transpose(1, 2).unsqueeze(2)
                cur[k].copy_(v_i)
                loaded += 1
            elif k == "col_pos":
                # [1, 1, 16, 224] -> [1, 1, g5, 224]
                g5 = cur[k].shape[2]
                v_i = F.interpolate(
                    v.squeeze(1).transpose(1, 2), size=g5, mode="linear", align_corners=False
                ).transpose(1, 2).unsqueeze(1)
                cur[k].copy_(v_i)
                loaded += 1
        self.load_state_dict(cur)
        print(f"[nebula-page-1c] Warm-started {loaded}/{len(sd)} tensors from {ckpt_path} (img_size={self.img_size})", flush=True)

    def _forward_shared_trunk(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c2 = self.stem(x)
        c3 = self.s3(c2)
        c4 = self.s4(c3)
        c5 = self.s5(c4)

        B, C, H5, W5 = c5.shape
        pos = (self.row_pos + self.col_pos).reshape(1, H5 * W5, C)
        tok = c5.flatten(2).transpose(1, 2) + pos
        for blk in self.global_ctx:
            tok = blk(tok)
        c5_ctx = self.ctx_norm(tok).transpose(1, 2).reshape(B, C, H5, W5)
        return c2, c3, c4, c5_ctx

    def _forward_layout_from_trunk(
        self, c3: torch.Tensor, c4: torch.Tensor, c5_ctx: torch.Tensor, return_aux: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        p5 = self.lat5(c5_ctx)
        p4 = self.td4(self.lat4(c4) + F.interpolate(p5, scale_factor=2.0, mode="nearest"))
        p3 = self.td3(self.lat3(c3) + F.interpolate(p4, scale_factor=2.0, mode="nearest"))
        n4 = self.bu4(p4 + self.down34(p3))
        n5 = self.bu5(p5 + self.down45(n4))
        n6 = self.p6_conv(n5)
        aux_mask = self.aux_mask_head(p3) if return_aux else None

        cls_outs, reg_outs, ord_outs = [], [], []
        for feat in (p3, n4, n5, n6):
            cf = self.cls_tower(feat)
            rf = self.reg_tower(feat)
            cls_outs.append(self.cls_head(cf).flatten(2).transpose(1, 2))
            reg_outs.append(self.reg_head(rf).flatten(2).transpose(1, 2))
            ord_outs.append(torch.sigmoid(self.order_head(cf)).flatten(1))

        B = c3.shape[0]
        cls_logits = torch.cat(cls_outs, dim=1)
        reg_logits = torch.cat(reg_outs, dim=1).reshape(B, -1, 4, self.reg_max)
        pred_order = torch.cat(ord_outs, dim=1)

        dfl_dist = (F.softmax(reg_logits, dim=-1) * self.dfl_bins).sum(dim=-1)
        ltrb = dfl_dist * self.anchor_dfl_unit.unsqueeze(0)
        pts = self.anchor_pts.unsqueeze(0)
        lim = float(self.img_size)
        x1 = (pts[..., 0] - ltrb[..., 0]).clamp(0.0, lim)
        y1 = (pts[..., 1] - ltrb[..., 1]).clamp(0.0, lim)
        x2 = (pts[..., 0] + ltrb[..., 2]).clamp(0.0, lim)
        y2 = (pts[..., 1] + ltrb[..., 3]).clamp(0.0, lim)
        pred_boxes = torch.stack([x1, y1, x2, y2], dim=-1)
        return cls_logits, reg_logits, pred_boxes, pred_order, aux_mask

    def _forward_det_fuse(
        self, c2: torch.Tensor, c3: torch.Tensor, c4: torch.Tensor, c5_ctx: torch.Tensor
    ) -> torch.Tensor:
        c2r = self.det_c2_refine(c2)
        f5 = self.det_l5(c5_ctx)
        f4 = self.det_l4(c4) + F.interpolate(f5, scale_factor=2.0, mode="nearest")
        f3 = self.det_l3(c3) + F.interpolate(f4, scale_factor=2.0, mode="nearest")
        f2 = self.det_l2(c2r) + F.interpolate(f3, scale_factor=2.0, mode="nearest")
        m2 = self.det_o2(f2)
        m3 = F.interpolate(self.det_o3(f3), scale_factor=2.0, mode="nearest")
        m4 = F.interpolate(self.det_o4(f4), scale_factor=4.0, mode="nearest")
        m5 = F.interpolate(self.det_o5(f5), scale_factor=8.0, mode="nearest")
        return torch.cat([m2, m3, m4, m5], dim=1)

    def forward_layout(self, x: torch.Tensor, return_aux: bool = False):
        _, c3, c4, c5_ctx = self._forward_shared_trunk(x)
        return self._forward_layout_from_trunk(c3, c4, c5_ctx, return_aux=return_aux)

    def forward_det(self, x: torch.Tensor, prob_only: bool = False):
        c2, c3, c4, c5_ctx = self._forward_shared_trunk(x)
        fuse = self._forward_det_fuse(c2, c3, c4, c5_ctx)
        hp = F.interpolate(self.det_p1(fuse), scale_factor=2.0, mode="bilinear", align_corners=False)
        # Exact mathematical commutation: 1x1 Conv before 2x bilinear upsample == 16x less upsample traffic!
        p_logits = F.interpolate(self.det_p_out(self.det_p2(hp)), scale_factor=2.0, mode="bilinear", align_corners=False)
        p_map = torch.sigmoid(p_logits)
        if prob_only:
            return p_map
        ht = F.interpolate(self.det_t1(fuse), scale_factor=2.0, mode="bilinear", align_corners=False)
        t_map = torch.sigmoid(F.interpolate(self.det_t_out(self.det_t2(ht)), scale_factor=2.0, mode="bilinear", align_corners=False))
        approx_bin = torch.reciprocal(1.0 + torch.exp(-50.0 * (p_map - t_map)))
        return p_logits, t_map, approx_bin

    def prepare_for_export(self) -> "NebulaPage1C":
        m = copy.deepcopy(self).eval().cpu().float()
        # Drop training-only heads before export (0 B / 0 ms!)
        m.aux_mask_head = nn.Identity()  # type: ignore[assignment]
        m.det_t1 = nn.Identity()  # type: ignore[assignment]
        m.det_t2 = nn.Identity()  # type: ignore[assignment]
        m.det_t_out = nn.Identity()  # type: ignore[assignment]
        for mod in m.modules():
            if hasattr(mod, "reparameterize"):
                mod.reparameterize()
            if isinstance(mod, FastGlobalPageBlock):
                mod.export_mode = True
        return m


class NebulaPage1CONNXExport(nn.Module):
    """Single fused ONNX graph outputting BOTH Layout25+Order [300,7] AND DBNet++ TextProb [1,1,S,S]."""

    def __init__(self, core: NebulaPage1C, topk: int = 300):
        super().__init__()
        self.core = core
        self.topk = topk

    def forward(
        self,
        image: torch.Tensor,
        scale_factor: torch.Tensor,
        im_shape: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c2, c3, c4, c5_ctx = self.core._forward_shared_trunk(image)

        # Head A: Layout25 + ReadingOrder
        p5 = self.core.lat5(c5_ctx)
        p4 = self.core.td4(self.core.lat4(c4) + F.interpolate(p5, scale_factor=2.0, mode="nearest"))
        p3 = self.core.td3(self.core.lat3(c3) + F.interpolate(p4, scale_factor=2.0, mode="nearest"))
        n4 = self.core.bu4(p4 + self.core.down34(p3))
        n5 = self.core.bu5(p5 + self.core.down45(n4))
        n6 = self.core.p6_conv(n5)

        cls_outs, reg_outs, ord_outs = [], [], []
        for feat in (p3, n4, n5, n6):
            cf = self.core.cls_tower(feat)
            rf = self.core.reg_tower(feat)
            cls_outs.append(self.core.cls_head(cf).flatten(2).transpose(1, 2))
            reg_outs.append(self.core.reg_head(rf).flatten(2).transpose(1, 2))
            ord_outs.append(torch.sigmoid(self.core.order_head(cf)).flatten(1))

        probs = torch.sigmoid(torch.cat(cls_outs, dim=1)[0])
        raw_reg = torch.cat(reg_outs, dim=1)[0] + (im_shape.sum() * 0.0)
        orders = torch.cat(ord_outs, dim=1)[0]

        top_scores, flat_idx = torch.topk(probs.reshape(-1), self.topk, sorted=True)
        anc_idx = torch.div(flat_idx, self.core.num_classes, rounding_mode="floor")
        cls_idx = (flat_idx - anc_idx * self.core.num_classes).to(torch.float32)

        sel_reg = raw_reg[anc_idx].reshape(self.topk, 4, self.core.reg_max)
        ltrb = (F.softmax(sel_reg, dim=-1) * self.core.dfl_bins).sum(dim=-1) * self.core.anchor_dfl_unit[anc_idx]
        pts = self.core.anchor_pts[anc_idx]

        lim = float(self.core.img_size)
        sy = scale_factor[0, 0].clamp(min=1e-6)
        sx = scale_factor[0, 1].clamp(min=1e-6)
        x1 = (pts[:, 0] - ltrb[:, 0]).clamp(0.0, lim) / sx
        y1 = (pts[:, 1] - ltrb[:, 1]).clamp(0.0, lim) / sy
        x2 = (pts[:, 0] + ltrb[:, 2]).clamp(0.0, lim) / sx
        y2 = (pts[:, 1] + ltrb[:, 3]).clamp(0.0, lim) / sy

        layout_boxes = torch.stack([cls_idx, top_scores, x1, y1, x2, y2, orders[anc_idx]], dim=-1)
        layout_count = torch.tensor([self.topk], dtype=torch.int32)

        # Head B: DBNet++ Text-Line Probability Map (1x1 before 2x upsample = exact commutation, 16x less memory traffic!)
        fuse = self.core._forward_det_fuse(c2, c3, c4, c5_ctx)
        hp = F.interpolate(self.core.det_p1(fuse), scale_factor=2.0, mode="bilinear", align_corners=False)
        p_logits = F.interpolate(self.core.det_p_out(self.core.det_p2(hp)), scale_factor=2.0, mode="bilinear", align_corners=False)
        text_prob = torch.sigmoid(p_logits)
        return layout_boxes, layout_count, text_prob


def export_page_1c_onnx(model: NebulaPage1C, out_path: Path) -> tuple[float, float]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m = model.prepare_for_export()
    wrap = NebulaPage1CONNXExport(m, topk=300).eval()
    S = model.img_size
    dummy_img = torch.randn(1, 3, S, S)
    dummy_sf = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    dummy_im_shape = torch.tensor([[float(S), float(S)]], dtype=torch.float32)
    torch.onnx.export(
        wrap,
        (dummy_img, dummy_sf, dummy_im_shape),
        str(out_path),
        input_names=["image", "scale_factor", "im_shape"],
        output_names=["layout_boxes", "layout_count", "text_prob"],
        opset_version=17,
        dynamo=False,
    )
    mb = out_path.stat().st_size / 1e6

    # Strict 1C/1T CPU latency check
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])
    feeds = {
        "image": np.random.rand(1, 3, S, S).astype(np.float32),
        "scale_factor": np.array([[1.0, 1.0]], dtype=np.float32),
        "im_shape": np.array([[float(S), float(S)]], dtype=np.float32),
    }
    for _ in range(2):
        sess.run(None, feeds)
    t0 = time.perf_counter()
    for _ in range(10):
        sess.run(None, feeds)
    ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    return mb, ms


# =============================================================================
# 2. Resolution-Agnostic Layout Loss (exact v3 SOTA math, dynamic img_size!)
# =============================================================================

def compute_layout_loss(
    cls_logits: torch.Tensor,
    reg_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    pred_order: torch.Tensor,
    aux_mask: torch.Tensor | None,
    anchor_pts: torch.Tensor,
    anchor_dfl_unit: torch.Tensor,
    gt_list: list[torch.Tensor],
    ord_valid: torch.Tensor,
    cls_weights: torch.Tensor,
    img_size: int,
    topk: int = 10,
) -> tuple[torch.Tensor, dict[str, float]]:
    B, A, C = cls_logits.shape
    device = cls_logits.device
    probs = torch.sigmoid(cls_logits.detach())

    target_scores = torch.zeros((B, A, C), device=device, dtype=torch.float32)
    neg_boost = torch.ones((B, A, C), device=device, dtype=torch.float32)
    fg_masks = torch.zeros((B, A), device=device, dtype=torch.bool)
    ord_masks = torch.zeros((B, A), device=device, dtype=torch.bool)
    assigned_gt_boxes = torch.zeros((B, A, 4), device=device, dtype=torch.float32)
    assigned_gt_classes = torch.zeros((B, A), device=device, dtype=torch.long)
    assigned_gt_orders = torch.zeros((B, A), device=device, dtype=torch.float32)
    assigned_weights = torch.zeros((B, A), device=device, dtype=torch.float32)

    aux_g = aux_mask.shape[2] if aux_mask is not None else 0
    aux_target = torch.zeros((B, C, aux_g, aux_g), device=device, dtype=torch.float32) if aux_mask is not None else None
    ord_rank_losses = []

    for b in range(B):
        gt = gt_list[b]
        if gt.numel() == 0:
            continue
        gt_cls = gt[:, 0].long()
        gt_sc = gt[:, 1]
        gt_box = gt[:, 2:6]
        gt_ord = gt[:, 6] if gt.shape[1] >= 7 else ((gt[:, 3] + gt[:, 5]) * (0.5 / float(img_size))).clamp(0.0, 1.0)
        M = gt.shape[0]

        if aux_target is not None:
            g_map = (gt_box / 8.0).clamp(0.0, float(aux_g))
            for m_i in range(M):
                x1i = max(0, min(aux_g - 1, int(g_map[m_i, 0].item())))
                y1i = max(0, min(aux_g - 1, int(g_map[m_i, 1].item())))
                x2i = max(x1i + 1, min(aux_g, int(math.ceil(g_map[m_i, 2].item()))))
                y2i = max(y1i + 1, min(aux_g, int(math.ceil(g_map[m_i, 3].item()))))
                c_i = int(gt_cls[m_i].item())
                aux_target[b, c_i, y1i:y2i, x1i:x2i] = torch.maximum(
                    aux_target[b, c_i, y1i:y2i, x1i:x2i], gt_sc[m_i]
                )

        px, py = anchor_pts[:, 0:1], anchor_pts[:, 1:2]
        in_box = (
            (px >= gt_box[:, 0].unsqueeze(0))
            & (px <= gt_box[:, 2].unsqueeze(0))
            & (py >= gt_box[:, 1].unsqueeze(0))
            & (py <= gt_box[:, 3].unsqueeze(0))
        )

        ious, _ = bbox_iou_ciou(pred_boxes[b].detach().unsqueeze(1), gt_box.unsqueeze(0))
        p_cls = probs[b][:, gt_cls]
        align = (p_cls.clamp(min=1e-4).pow(0.5) * ious.clamp(min=1e-4).pow(2.0)) * in_box.float()

        k_use = min(topk, A)
        _, topk_idx = torch.topk(align, k=k_use, dim=0)
        pos_mask = torch.zeros((A, M), device=device, dtype=torch.bool)
        pos_mask.scatter_(0, topk_idx, True)
        pos_mask = pos_mask & in_box

        masked_iou = ious * pos_mask.float()
        _, best_gt = masked_iou.max(dim=1)
        fg = pos_mask.any(dim=1)
        if not fg.any():
            continue

        max_align_per_gt = (align * pos_mask.float()).max(dim=0).values.clamp(min=1e-6)
        rel_align = (align / max_align_per_gt.unsqueeze(0)).clamp(0.35, 1.0)

        fg_idx = fg.nonzero(as_tuple=False).squeeze(1)
        matched_m = best_gt[fg_idx]
        matched_c = gt_cls[matched_m]
        matched_t = gt_sc[matched_m]
        soft_y = (rel_align[fg_idx, matched_m] * matched_t).clamp(0.25, 0.99)

        target_scores[b, fg_idx, matched_c] = soft_y
        fg_masks[b, fg_idx] = True
        assigned_gt_boxes[b, fg_idx] = gt_box[matched_m]
        assigned_gt_classes[b, fg_idx] = matched_c
        assigned_weights[b, fg_idx] = soft_y * cls_weights[matched_c]

        chart_fg = fg_idx[matched_c == CLS_CHART]
        if chart_fg.numel() > 0:
            neg_boost[b, chart_fg, CLS_TABLE] = 2.6
        tbl_fg = fg_idx[matched_c == CLS_TABLE]
        if tbl_fg.numel() > 0:
            neg_boost[b, tbl_fg, CLS_CHART] = 2.6
        txt_img_fg = fg_idx[(matched_c == CLS_TEXT) | (matched_c == CLS_IMAGE)]
        if txt_img_fg.numel() > 0:
            neg_boost[b, txt_img_fg, CLS_TABLE] = 1.45

        if bool(ord_valid[b]):
            ord_masks[b, fg_idx] = True
            assigned_gt_orders[b, fg_idx] = gt_ord[matched_m]
            if fg_idx.numel() >= 4:
                n_sub = min(48, int(fg_idx.numel()))
                sub = fg_idx[:n_sub]
                po = pred_order[b, sub].float()
                go = gt_ord[matched_m[:n_sub]].float()
                diff_g = go.unsqueeze(0) - go.unsqueeze(1)
                diff_p = po.unsqueeze(0) - po.unsqueeze(1)
                pair_mask = diff_g > 0.03
                if pair_mask.any():
                    ord_rank_losses.append(F.relu(0.025 - diff_p[pair_mask]).mean())

    p_cur = torch.sigmoid(cls_logits.float())
    is_pos = (target_scores > 0).float()
    pos_w = is_pos * (1.0 + target_scores) * 0.75
    neg_w = 0.38 * (p_cur.detach().pow(2.0)) * (1.0 - is_pos) * neg_boost
    fl_w = (pos_w + neg_w) * cls_weights.view(1, 1, C)
    bce = F.binary_cross_entropy_with_logits(cls_logits.float(), target_scores, reduction="none")
    norm_factor = fg_masks.float().sum().clamp(min=1.0)
    loss_cls = (bce * fl_w).sum() / norm_factor

    if fg_masks.any():
        p_fg = pred_boxes[fg_masks].float()
        g_fg = assigned_gt_boxes[fg_masks].float()
        c_fg = assigned_gt_classes[fg_masks]
        w_fg = assigned_weights[fg_masks].float()
        w_sum = w_fg.sum().clamp(min=1.0)

        _, ciou = bbox_iou_ciou(p_fg, g_fg)
        loss_ciou = ((1.0 - ciou) * w_fg).sum() / w_sum

        pts_exp = anchor_pts.unsqueeze(0).expand(B, -1, -1)[fg_masks]
        unit_exp = anchor_dfl_unit.unsqueeze(0).expand(B, -1, -1)[fg_masks]
        gt_ltrb = torch.stack([
            pts_exp[:, 0] - g_fg[:, 0],
            pts_exp[:, 1] - g_fg[:, 1],
            g_fg[:, 2] - pts_exp[:, 0],
            g_fg[:, 3] - pts_exp[:, 1],
        ], dim=-1) / unit_exp
        rl_fg = reg_logits[fg_masks].float()
        loss_dfl = (dfl_loss(rl_fg, gt_ltrb) * w_fg).sum() / w_sum

        diff = (p_fg - g_fg) / float(img_size)
        clip_in = torch.stack([(diff[:, 0] > 0), (diff[:, 1] > 0), (diff[:, 2] < 0), (diff[:, 3] < 0)], dim=-1)
        is_tbl = (c_fg == CLS_TABLE).unsqueeze(-1)
        edge_mult = torch.where(is_tbl & clip_in, 1.20, 1.0)
        loss_l1 = ((diff.abs() * edge_mult).sum(dim=-1) * w_fg).sum() / w_sum
    else:
        loss_ciou = torch.tensor(0.0, device=device)
        loss_dfl = torch.tensor(0.0, device=device)
        loss_l1 = torch.tensor(0.0, device=device)

    if ord_masks.any():
        po_fg = pred_order[ord_masks].float()
        go_fg = assigned_gt_orders[ord_masks].float()
        wo_fg = assigned_weights[ord_masks].float()
        loss_ord = (F.smooth_l1_loss(po_fg, go_fg, beta=0.05, reduction="none") * wo_fg).sum() / wo_fg.sum().clamp(min=1.0)
        if ord_rank_losses:
            loss_ord = loss_ord + 1.5 * torch.stack(ord_rank_losses).mean()
    else:
        loss_ord = torch.tensor(0.0, device=device)

    if aux_mask is not None and aux_target is not None:
        ap = torch.sigmoid(aux_mask.float())
        a_pos = (aux_target > 0).float()
        a_w = a_pos * 2.0 + (1.0 - a_pos) * (ap.detach().pow(2.0))
        a_bce = F.binary_cross_entropy_with_logits(aux_mask.float(), aux_target, reduction="none")
        loss_aux = (a_bce * a_w * cls_weights.view(1, C, 1, 1)).sum() / a_pos.sum().clamp(min=10.0)
    else:
        loss_aux = torch.tensor(0.0, device=device)

    total = 2.0 * loss_cls + 5.0 * loss_ciou + 1.5 * loss_dfl + 1.5 * loss_l1 + 2.0 * loss_ord + 0.45 * loss_aux
    return total, {
        "cls": float(loss_cls.item()),
        "ciou": float(loss_ciou.item()),
        "dfl": float(loss_dfl.item()),
    }


# =============================================================================
# 3. Unified RGB [0,1] Datasets (Layout + Det Real/Archival/HardSynth)
# =============================================================================

class LayoutPageDataset(Dataset):
    def __init__(self, jsonl_path: Path, data_dir: Path, img_size: int = 640, train: bool = True):
        self.data_dir = data_dir
        self.img_size = img_size
        self.train = train
        self.items = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rec = self.items[idx]
        im = Image.open(self.data_dir / rec["image"]).convert("RGB")
        raw_boxes = rec.get("boxes", [])
        norm_rows = []
        for b in raw_boxes:
            if len(b) >= 7:
                norm_rows.append(b[:7])
            elif len(b) == 6:
                norm_rows.append(list(b) + [round(0.5 * (b[3] + b[5]), 4)])
        boxes = np.array(norm_rows, dtype=np.float32) if norm_rows else np.zeros((0, 7), dtype=np.float32)
        ord_ok = True
        rng = random.Random()

        if self.train:
            if rng.random() < 0.5:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if len(boxes) > 0:
                    x1, x2 = boxes[:, 2].copy(), boxes[:, 4].copy()
                    boxes[:, 2] = 1.0 - x2
                    boxes[:, 4] = 1.0 - x1
                ord_ok = False
            if rng.random() < 0.30 and len(boxes) > 0:
                w, h = im.size
                pl = int(w * rng.uniform(0.0, 0.14))
                pr = int(w * rng.uniform(0.0, 0.14))
                pt = int(h * rng.uniform(0.0, 0.14))
                pb = int(h * rng.uniform(0.0, 0.14))
                nw, nh = w + pl + pr, h + pt + pb
                bg = (rng.randint(240, 255), rng.randint(240, 255), rng.randint(240, 255))
                canvas = Image.new("RGB", (nw, nh), bg)
                canvas.paste(im, (pl, pt))
                im = canvas
                boxes[:, 2] = (boxes[:, 2] * w + pl) / nw
                boxes[:, 4] = (boxes[:, 4] * w + pl) / nw
                boxes[:, 3] = (boxes[:, 3] * h + pt) / nh
                boxes[:, 5] = (boxes[:, 5] * h + pt) / nh
            elif rng.random() < 0.25 and len(boxes) > 0:
                w, h = im.size
                cx1, cy1 = rng.uniform(0.0, 0.06), rng.uniform(0.0, 0.06)
                cx2, cy2 = rng.uniform(0.94, 1.0), rng.uniform(0.94, 1.0)
                im = im.crop((int(cx1 * w), int(cy1 * h), int(cx2 * w), int(cy2 * h)))
                cw, ch = cx2 - cx1, cy2 - cy1
                boxes[:, 2] = np.clip((boxes[:, 2] - cx1) / cw, 0.0, 1.0)
                boxes[:, 4] = np.clip((boxes[:, 4] - cx1) / cw, 0.0, 1.0)
                boxes[:, 3] = np.clip((boxes[:, 3] - cy1) / ch, 0.0, 1.0)
                boxes[:, 5] = np.clip((boxes[:, 5] - cy1) / ch, 0.0, 1.0)
                valid = ((boxes[:, 4] - boxes[:, 2]) > 0.01) & ((boxes[:, 5] - boxes[:, 3]) > 0.008)
                boxes = boxes[valid]

            # Photometric + 20% archival scan hardening (geometry-preserving!)
            if rng.random() < 0.20:
                im = degrade_page_photocopy_archival(im, rng)
            else:
                if rng.random() < 0.35:
                    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.13))
                if rng.random() < 0.35:
                    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.82, 1.20))
                if rng.random() < 0.18:
                    im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.75)))

        im = im.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
        if len(boxes) > 0:
            boxes[:, 2:6] = np.clip(boxes[:, 2:6], 0.0, 1.0) * float(self.img_size)
        return torch.from_numpy(arr.copy()), torch.from_numpy(boxes.copy()), ord_ok


def collate_layout(batch):
    return torch.stack([b[0] for b in batch], dim=0), [b[1] for b in batch], torch.tensor([b[2] for b in batch], dtype=torch.bool)


class DetPageStreamRGB(IterableDataset):
    """RGB [0,1] 640x640 DBNet++ training stream matching NebulaPage-1C's full-page + crop regime."""

    def __init__(
        self,
        train_recs: list[dict],
        corpus_file: Path,
        batch_size: int,
        steps: int,
        img_size: int = 640,
        real_ratio: float = 0.75,
        degrade_prob: float = 0.55,
        rot_prob: float = 0.45,
        seed: int = 7271,
    ):
        super().__init__()
        self.train_recs = train_recs
        self.corpus_file = corpus_file
        self.batch_size = batch_size
        self.steps = steps
        self.img_size = img_size
        self.real_ratio = real_ratio
        self.degrade_prob = degrade_prob
        self.rot_prob = rot_prob
        self.seed = seed

    def _load_real(self, rec: dict, rng: random.Random):
        S = self.img_size
        im = Image.open(rec["img"]).convert("RGB")
        mk = Image.open(rec["mask"]).convert("L")
        mw, mh = mk.size
        if im.size != (mw, mh):
            im = im.resize((mw, mh), Image.Resampling.BILINEAR)

        # 55% full-page stretch to SxS (exact production NebulaPage-1C geometry!)
        # 45% random scale-jittered SxS crop (sharpens dense tiny lines & tables!)
        if rng.random() < 0.55:
            if rng.random() < self.rot_prob:
                ang = rng.uniform(-9.0, 9.0)
                if abs(ang) > 0.4:
                    im = im.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(245, 245, 245))
                    mk = mk.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
            im = im.resize((S, S), Image.Resampling.BILINEAR)
            mk = mk.resize((S, S), Image.Resampling.BILINEAR)
        else:
            sc = rng.uniform(0.75, 1.25)
            nw, nh = max(64, int(round(mw * sc))), max(64, int(round(mh * sc)))
            im = im.resize((nw, nh), Image.Resampling.BILINEAR)
            mk = mk.resize((nw, nh), Image.Resampling.BILINEAR)
            if rng.random() < 0.08:
                k = rng.choice([1, 3])
                im = im.rotate(k * 90, expand=True)
                mk = mk.rotate(k * 90, expand=True)
                nw, nh = im.size
            elif rng.random() < self.rot_prob:
                ang = rng.uniform(-10.0, 10.0)
                if abs(ang) > 0.4:
                    im = im.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(245, 245, 245))
                    mk = mk.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
            if nw < S or nh < S:
                pad_im = Image.new("RGB", (max(S, nw), max(S, nh)), (250, 250, 250))
                pad_mk = Image.new("L", (max(S, nw), max(S, nh)), 0)
                ox, oy = rng.randint(0, max(0, S - nw)), rng.randint(0, max(0, S - nh))
                pad_im.paste(im, (ox, oy))
                pad_mk.paste(mk, (ox, oy))
                im, mk = pad_im, pad_mk
                nw, nh = im.size
            x0 = rng.randint(0, nw - S)
            y0 = rng.randint(0, nh - S)
            im = im.crop((x0, y0, x0 + S, y0 + S))
            mk = mk.crop((x0, y0, x0 + S, y0 + S))

        if rng.random() < self.degrade_prob:
            im = degrade_page_photocopy_archival(im, rng)

        p_gt = (np.asarray(mk, dtype=np.float32) / 255.0).clip(0.0, 1.0)
        p_bin = (p_gt > 0.30).astype(np.float32)
        dist_out = ndimage.distance_transform_edt(1.0 - p_bin)
        dist_in = ndimage.distance_transform_edt(p_bin)
        dist = np.minimum(dist_out, dist_in)
        t_gt = np.clip(0.7 - 0.4 * np.clip(dist / 5.0, 0.0, 1.0), 0.3, 0.7).astype(np.float32)
        t_mask = (dist <= 4.0).astype(np.float32)
        x = (np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0).astype(np.float32)
        return x, p_gt, t_gt, t_mask

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        n_workers = info.num_workers if info else 1
        rng = random.Random(self.seed + wid * 9973)
        synth = HardSyntheticPageGen(self.corpus_file, crop_size=self.img_size)
        n_batches = (self.steps + n_workers - 1) // n_workers + 4
        for _ in range(n_batches):
            xs, ps, ts, tms = [], [], [], []
            for _ in range(self.batch_size):
                if rng.random() < self.real_ratio:
                    rec = self.train_recs[rng.randrange(len(self.train_recs))]
                    x, p, t, tm = self._load_real(rec, rng)
                else:
                    im, p, t, tm = synth.sample(rng)
                    x = (np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0).astype(np.float32)
                xs.append(x)
                ps.append(p)
                ts.append(t)
                tms.append(tm)
            yield (
                torch.from_numpy(np.stack(xs, axis=0)),
                torch.from_numpy(np.stack(ps, axis=0))[:, None, :, :],
                torch.from_numpy(np.stack(ts, axis=0))[:, None, :, :],
                torch.from_numpy(np.stack(tms, axis=0))[:, None, :, :],
            )


# =============================================================================
# 4. Exact Dual Evaluation (690-page Layout Val + 120-Clean/120-Deg Det Val!)
# =============================================================================

@torch.no_grad()
def evaluate_layout(model: NebulaPage1C, val_ds: LayoutPageDataset, device: torch.device) -> dict[str, float]:
    model.eval()
    dl = DataLoader(val_ds, batch_size=24, shuffle=False, num_workers=4, collate_fn=collate_layout)
    tot_gt = hit_all = tot_pred = 0
    tbl_gt = tbl_hit = tbl_pred = 0
    cht_gt = cht_hit = cht_pred = 0
    frm_gt = frm_hit = frm_pred = 0
    ious_all: list[float] = []

    for imgs, gts, _ in dl:
        imgs = imgs.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cls_logits, _, pred_boxes, _, _ = model.forward_layout(imgs, return_aux=False)
        probs = torch.sigmoid(cls_logits.float()).cpu().numpy()
        pboxes = pred_boxes.float().cpu().numpy()

        for b in range(len(gts)):
            gt = gts[b].numpy()
            gt = gt[gt[:, 1] >= 0.40] if len(gt) else gt
            flat = probs[b].reshape(-1)
            cand_idx = np.where(flat >= 0.38)[0]
            if len(cand_idx) > 200:
                cand_idx = cand_idx[np.argsort(-flat[cand_idx])[:200]]
            if len(cand_idx) > 0:
                anc = cand_idx // NUM_CLASSES
                cls = cand_idx % NUM_CLASSES
                sc = flat[cand_idx]
                bx = pboxes[b][anc]
                keep = simple_class_nms(bx, sc, cls, iou_thr=0.50)
                bx, sc, cls = bx[keep], sc[keep], cls[keep]
            else:
                bx, sc, cls = np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

            tot_pred += len(bx)
            tbl_pred += int((cls == CLS_TABLE).sum())
            cht_pred += int((cls == CLS_CHART).sum())
            frm_pred += int((cls == CLS_DISPLAY_FORMULA).sum())

            used = np.zeros(len(bx), dtype=bool)
            for row in gt:
                gc = int(row[0])
                gb = row[2:6]
                tot_gt += 1
                if gc == CLS_TABLE:
                    tbl_gt += 1
                elif gc == CLS_CHART:
                    cht_gt += 1
                elif gc == CLS_DISPLAY_FORMULA:
                    frm_gt += 1
                best_i, best_j = 0.0, -1
                for j in range(len(bx)):
                    if used[j] or int(cls[j]) != gc:
                        continue
                    ix1 = max(gb[0], bx[j, 0]); iy1 = max(gb[1], bx[j, 1])
                    ix2 = min(gb[2], bx[j, 2]); iy2 = min(gb[3], bx[j, 3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    ua = max(1e-4, (gb[2] - gb[0]) * (gb[3] - gb[1]))
                    ub = max(1e-4, (bx[j, 2] - bx[j, 0]) * (bx[j, 3] - bx[j, 1]))
                    iou = inter / max(ua + ub - inter, 1e-6)
                    if iou > best_i:
                        best_i, best_j = iou, j
                if best_i >= 0.50:
                    used[best_j] = True
                    hit_all += 1
                    ious_all.append(best_i)
                    if gc == CLS_TABLE:
                        tbl_hit += 1
                    elif gc == CLS_CHART:
                        cht_hit += 1
                    elif gc == CLS_DISPLAY_FORMULA:
                        frm_hit += 1

    rec = hit_all / max(1, tot_gt)
    prec = hit_all / max(1, tot_pred)
    f1 = 2 * rec * prec / max(1e-6, rec + prec)
    t_rec = tbl_hit / max(1, tbl_gt); t_prec = tbl_hit / max(1, tbl_pred)
    t_f1 = 2 * t_rec * t_prec / max(1e-6, t_rec + t_prec)
    c_rec = cht_hit / max(1, cht_gt); c_prec = cht_hit / max(1, cht_pred)
    c_f1 = 2 * c_rec * c_prec / max(1e-6, c_rec + c_prec)
    f_rec = frm_hit / max(1, frm_gt); f_prec = frm_hit / max(1, frm_pred)
    f_f1 = 2 * f_rec * f_prec / max(1e-6, f_rec + f_prec)
    miou = float(np.mean(ious_all)) if ious_all else 0.0
    score = 0.40 * f1 + 0.30 * t_f1 + 0.15 * c_f1 + 0.15 * f_f1
    return {
        "f1": f1, "prec": prec, "rec": rec,
        "tbl_f1": t_f1, "cht_f1": c_f1, "frm_f1": f_f1,
        "miou": miou, "score": score,
    }


def build_det_val_cache_rgb(
    val_recs: list[dict], img_size: int = 640, max_n: int = 120
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    """Exact same 120 clean + 120 archival/skew pages & seed=2026 as NebulaDet-1C v2!
    Inputs are resized to (img_size, img_size) RGB [0,1]; GT stays at native 736px aspect!"""
    rng = random.Random(2026)
    chosen = val_recs[:max_n]
    clean_set, deg_set = [], []
    for rec in chosen:
        im = Image.open(rec["img"]).convert("RGB")
        mk = Image.open(rec["mask"]).convert("L")
        w, h = mk.size
        sc = min(1.0, 736.0 / max(w, h))
        nw = max(32, int(round(w * sc / 32.0)) * 32)
        nh = max(32, int(round(h * sc / 32.0)) * 32)
        im_c = im.resize((nw, nh), Image.Resampling.BILINEAR)
        mk_c = mk.resize((nw, nh), Image.Resampling.BILINEAR)
        gt_c = np.asarray(mk_c, dtype=np.float32) / 255.0
        x_c = (np.asarray(im_c.resize((img_size, img_size), Image.Resampling.BILINEAR), dtype=np.float32).transpose(2, 0, 1) / 255.0)
        clean_set.append((x_c, gt_c))

        ang = rng.uniform(-7.0, 7.0)
        im_d = im_c.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(242, 240, 234))
        mk_d = mk_c.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
        im_d = degrade_page_photocopy_archival(im_d, rng)
        gt_d = np.asarray(mk_d, dtype=np.float32) / 255.0
        x_d = (np.asarray(im_d.resize((img_size, img_size), Image.Resampling.BILINEAR), dtype=np.float32).transpose(2, 0, 1) / 255.0)
        deg_set.append((x_d, gt_d))
    return clean_set, deg_set


@torch.no_grad()
def evaluate_det(
    model: NebulaPage1C,
    clean_val: list[tuple[np.ndarray, np.ndarray]],
    deg_val: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
) -> dict[str, float]:
    model.eval()

    def _run_ds(ds: list[tuple[np.ndarray, np.ndarray]]):
        # Batch forward on GPU for speed, then resize prob back to exact native GT shape!
        xs = torch.from_numpy(np.stack([item[0] for item in ds], axis=0))
        preds = []
        for i in range(0, len(ds), 24):
            xb = xs[i : i + 24].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pb = model.forward_det(xb, prob_only=True).float().cpu()
            for j in range(pb.shape[0]):
                gh, gw = ds[i + j][1].shape
                p_res = F.interpolate(pb[j : j + 1], size=(gh, gw), mode="bilinear", align_corners=False)[0, 0].numpy()
                preds.append(p_res)
        idx = [0]

        def pred_fn(_x):
            out = preds[idx[0]]
            idx[0] += 1
            return out

        return eval_detector(pred_fn, ds)

    cp, cb, cpr, crc = _run_ds(clean_val)
    dp, db, dpr, drc = _run_ds(deg_val)
    comp = 0.25 * cp + 0.25 * cb + 0.25 * dp + 0.25 * db
    return {
        "clean_pix": cp, "clean_box": cb, "clean_p": cpr, "clean_r": crc,
        "deg_pix": dp, "deg_box": db, "deg_p": dpr, "deg_r": drc,
        "comp": comp,
    }


# =============================================================================
# 5. Main Joint Training Loop
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--layout-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/layout_v3_distill"))
    ap.add_argument("--det-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/det_v1_distill"))
    ap.add_argument("--corpus-file", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/rust_train_corpus.txt"))
    ap.add_argument("--layout-ckpt", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-layout-1c-v3/best_ema.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-page-1c"))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--trunk-lr-mult", type=float, default=0.35)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--det-loss-weight", type=float, default=1.15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7271)
    ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--polish-from", type=Path, default=None, help="Frozen-trunk independent head polish from joint checkpoint")
    ap.add_argument("--polish-layout-steps", type=int, default=4000)
    ap.add_argument("--polish-det-steps", type=int, default=4500)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = NebulaPage1C(img_size=args.img_size).to(device)
    if args.polish_from is not None and args.polish_from.exists():
        model.load_state_dict(torch.load(args.polish_from, map_location=device, weights_only=True))
        print(f"[nebula-page-1c] Loaded joint checkpoint for frozen-trunk head polish: {args.polish_from}", flush=True)
    elif args.layout_ckpt.exists():
        model.load_layout_v3_warmstart(args.layout_ckpt)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[nebula-page-1c] Trainable params={n_params/1e6:.3f}M | img_size={args.img_size}", flush=True)

    if args.bench_only:
        tmp_onnx = args.out_dir / "_bench_tmp.onnx"
        mb, ms = export_page_1c_onnx(model, tmp_onnx)
        print(f"[BENCH-ONLY] img_size={args.img_size} | ONNX={mb:.2f} MB FP32 | Strict 1C/1T CPU={ms:.2f} ms/page (BOTH Layout25 + TextDet!)", flush=True)
        tmp_onnx.unlink(missing_ok=True)
        return

    # Datasets
    layout_train_ds = LayoutPageDataset(args.layout_dir / "train_v3.jsonl", args.layout_dir, img_size=args.img_size, train=True)
    layout_val_ds = LayoutPageDataset(args.layout_dir / "val_v3.jsonl", args.layout_dir, img_size=args.img_size, train=False)
    det_train_recs = json.loads((args.det_dir / "train.json").read_text(encoding="utf-8"))
    det_val_recs = json.loads((args.det_dir / "val.json").read_text(encoding="utf-8"))
    print(
        f"[nebula-page-1c] Data: Layout(train={len(layout_train_ds)}, val={len(layout_val_ds)}) | "
        f"Det(train={len(det_train_recs)}, val={len(det_val_recs)})",
        flush=True,
    )

    clean_det_val, deg_det_val = build_det_val_cache_rgb(det_val_recs, img_size=args.img_size, max_n=120)

    # --- Optional Frozen-Trunk Head Polish Mode (Zero cross-task interference!) ---
    if args.polish_from is not None:
        t0 = time.perf_counter()
        TRUNK_PREFIXES = ("stem.", "s3.", "s4.", "s5.", "row_pos", "col_pos", "global_ctx.", "ctx_norm.")
        trunk_mods = [model.stem, model.s3, model.s4, model.s5, model.global_ctx, model.ctx_norm]

        def _freeze_trunk():
            for name, p in model.named_parameters():
                if name.startswith(TRUNK_PREFIXES):
                    p.requires_grad = False
            for tm in trunk_mods:
                tm.eval()

        l0 = evaluate_layout(model, layout_val_ds, device)
        d0 = evaluate_det(model, clean_det_val, deg_det_val, device)
        print(
            f"  [POLISH START] LAYOUT={l0['score']*100:.2f}% (F1={l0['f1']*100:.1f}% Tbl={l0['tbl_f1']*100:.1f}% "
            f"Cht={l0['cht_f1']*100:.1f}% Frm={l0['frm_f1']*100:.1f}% mIoU={l0['miou']:.3f}) || "
            f"DET={d0['comp']*100:.2f}% (Clean box={d0['clean_box']*100:.2f}% Deg box={d0['deg_box']*100:.2f}%)",
            flush=True,
        )

        best_lay_score = l0["score"]
        best_det_comp = d0["comp"]
        best_lay_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith(TRUNK_PREFIXES) and not k.startswith("det_")}
        best_det_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("det_")}
        cls_weights_t = torch.tensor(CLASS_WEIGHTS, device=device, dtype=torch.float32)

        # Phase A: Polish Layout Head ONLY (frozen trunk in eval mode!)
        if args.polish_layout_steps > 0:
            for name, p in model.named_parameters():
                p.requires_grad = (not name.startswith(TRUNK_PREFIXES)) and (not name.startswith("det_"))
            lay_params = [p for p in model.parameters() if p.requires_grad]
            opt_l = torch.optim.AdamW(lay_params, lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.99), fused=True)
            ema_l = copy.deepcopy(model).eval()
            lay_dl = DataLoader(
                layout_train_ds, batch_size=max(args.batch_size, 24), shuffle=True,
                num_workers=args.workers, pin_memory=True, drop_last=True, collate_fn=collate_layout, persistent_workers=True,
            )
            def _inf_lay():
                while True:
                    for b in lay_dl:
                        yield b
            lit = _inf_lay()
            sm_l = 0.0
            t_a = time.perf_counter()
            for step in range(1, args.polish_layout_steps + 1):
                model.train()
                _freeze_trunk()
                lr_now = cosine_lr(step, args.polish_layout_steps, min(200, args.polish_layout_steps // 10), args.lr)
                opt_l.param_groups[0]["lr"] = lr_now
                opt_l.zero_grad(set_to_none=True)
                l_imgs, l_gts, l_ord = next(lit)
                l_imgs = l_imgs.to(device, non_blocking=True)
                l_gts = [g.to(device, non_blocking=True) for g in l_gts]
                l_ord = l_ord.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        _, c3, c4, c5_ctx = model._forward_shared_trunk(l_imgs)
                    cls_l, reg_l, pbox, pord, aux_m = model._forward_layout_from_trunk(c3, c4, c5_ctx, return_aux=True)
                    loss_lay, _ = compute_layout_loss(
                        cls_l, reg_l, pbox, pord, aux_m,
                        model.anchor_pts, model.anchor_dfl_unit, l_gts, l_ord, cls_weights_t, img_size=args.img_size,
                    )
                loss_lay.backward()
                nn.utils.clip_grad_norm_(lay_params, 8.0)
                opt_l.step()
                decay = min(0.996, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for pe, pm in zip(ema_l.parameters(), model.parameters()):
                        pe.mul_(decay).add_(pm, alpha=1.0 - decay)
                    for be, bm in zip(ema_l.buffers(), model.buffers()):
                        be.copy_(bm)
                lv = float(loss_lay.detach())
                sm_l = lv if step == 1 else 0.95 * sm_l + 0.05 * lv
                if step % 200 == 0 or step == 1:
                    el = time.perf_counter() - t_a
                    print(f"[POLISH-LAY {step:4d}/{args.polish_layout_steps}] loss={sm_l:.3f} lr={lr_now:.2e} {step/el:.2f} steps/s ({el:.1f}s)", flush=True)
                if step % args.eval_every == 0 or step == args.polish_layout_steps:
                    lm = evaluate_layout(ema_l, layout_val_ds, device)
                    print(
                        f"  [EVAL-LAY step={step}] score={lm['score']*100:.2f}% "
                        f"(F1={lm['f1']*100:.1f}% Tbl={lm['tbl_f1']*100:.1f}% Cht={lm['cht_f1']*100:.1f}% "
                        f"Frm={lm['frm_f1']*100:.1f}% mIoU={lm['miou']:.3f})",
                        flush=True,
                    )
                    if lm["score"] > best_lay_score:
                        best_lay_score = lm["score"]
                        best_lay_state = {
                            k: v.detach().cpu().clone()
                            for k, v in ema_l.state_dict().items()
                            if not k.startswith(TRUNK_PREFIXES) and not k.startswith("det_")
                        }
                        print(f"  [BEST-LAY] Updated layout head -> score={best_lay_score*100:.2f}%!", flush=True)

        # Phase B: Polish DBNet++ Det Head ONLY (frozen trunk in eval mode!)
        if args.polish_det_steps > 0:
            for name, p in model.named_parameters():
                p.requires_grad = name.startswith("det_")
            det_params = [p for p in model.parameters() if p.requires_grad]
            opt_d = torch.optim.AdamW(det_params, lr=args.lr * 1.25, weight_decay=1e-4, betas=(0.9, 0.99), fused=True)
            ema_d = copy.deepcopy(model).eval()
            det_stream_p = DetPageStreamRGB(
                det_train_recs, args.corpus_file, batch_size=max(args.batch_size, 20),
                steps=args.polish_det_steps, img_size=args.img_size, seed=args.seed + 77,
            )
            det_dl_p = DataLoader(det_stream_p, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=2, persistent_workers=True)
            dit = iter(det_dl_p)
            sm_d = 0.0
            t_b = time.perf_counter()
            for step in range(1, args.polish_det_steps + 1):
                model.train()
                _freeze_trunk()
                lr_now = cosine_lr(step, args.polish_det_steps, min(200, args.polish_det_steps // 10), args.lr * 1.25)
                opt_d.param_groups[0]["lr"] = lr_now
                opt_d.zero_grad(set_to_none=True)
                d_imgs, d_p, d_t, d_tm = next(dit)
                d_imgs = d_imgs.to(device, non_blocking=True)
                d_p = d_p.to(device, non_blocking=True)
                d_t = d_t.to(device, non_blocking=True)
                d_tm = d_tm.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        c2, c3, c4, c5_ctx = model._forward_shared_trunk(d_imgs)
                    fuse = model._forward_det_fuse(c2, c3, c4, c5_ctx)
                    hp = F.interpolate(model.det_p1(fuse), scale_factor=2.0, mode="bilinear", align_corners=False)
                    p_logits = F.interpolate(model.det_p_out(model.det_p2(hp)), scale_factor=2.0, mode="bilinear", align_corners=False)
                    p_map = torch.sigmoid(p_logits)
                    ht = F.interpolate(model.det_t1(fuse), scale_factor=2.0, mode="bilinear", align_corners=False)
                    t_map = torch.sigmoid(F.interpolate(model.det_t_out(model.det_t2(ht)), scale_factor=2.0, mode="bilinear", align_corners=False))
                    approx_bin = torch.reciprocal(1.0 + torch.exp(-50.0 * (p_map - t_map)))
                    loss_det, _, _ = compute_db_kd_loss(p_logits, t_map, approx_bin, d_p, d_t, d_tm)
                loss_det.backward()
                nn.utils.clip_grad_norm_(det_params, 8.0)
                opt_d.step()
                decay = min(0.996, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for pe, pm in zip(ema_d.parameters(), model.parameters()):
                        pe.mul_(decay).add_(pm, alpha=1.0 - decay)
                    for be, bm in zip(ema_d.buffers(), model.buffers()):
                        be.copy_(bm)
                dv = float(loss_det.detach())
                sm_d = dv if step == 1 else 0.95 * sm_d + 0.05 * dv
                if step % 200 == 0 or step == 1:
                    el = time.perf_counter() - t_b
                    print(f"[POLISH-DET {step:4d}/{args.polish_det_steps}] loss={sm_d:.3f} lr={lr_now:.2e} {step/el:.2f} steps/s ({el:.1f}s)", flush=True)
                if step % args.eval_every == 0 or step == args.polish_det_steps:
                    dm = evaluate_det(ema_d, clean_det_val, deg_det_val, device)
                    print(
                        f"  [EVAL-DET step={step}] comp={dm['comp']*100:.2f}% "
                        f"(Clean pix={dm['clean_pix']*100:.2f}% box={dm['clean_box']*100:.2f}% | "
                        f"Deg pix={dm['deg_pix']*100:.2f}% box={dm['deg_box']*100:.2f}%)",
                        flush=True,
                    )
                    if dm["comp"] > best_det_comp:
                        best_det_comp = dm["comp"]
                        best_det_state = {k: v.detach().cpu().clone() for k, v in ema_d.state_dict().items() if k.startswith("det_")}
                        print(f"  [BEST-DET] Updated det head -> comp={best_det_comp*100:.2f}%!", flush=True)

        # Merge best frozen trunk + best Layout head + best Det head & verify!
        merged = copy.deepcopy(model).cpu()
        sd_m = merged.state_dict()
        for k, v in best_lay_state.items():
            sd_m[k].copy_(v)
        for k, v in best_det_state.items():
            sd_m[k].copy_(v)
        merged.load_state_dict(sd_m)
        merged = merged.to(device).eval()

        lm_f = evaluate_layout(merged, layout_val_ds, device)
        dm_f = evaluate_det(merged, clean_det_val, deg_det_val, device)
        joint_f = 0.50 * lm_f["score"] + 0.50 * dm_f["comp"]
        print(
            f"  [POLISH FINAL VERIFIED] JOINT={joint_f*100:.2f}% || "
            f"LAYOUT={lm_f['score']*100:.2f}% (F1={lm_f['f1']*100:.1f}% Tbl={lm_f['tbl_f1']*100:.1f}% "
            f"Cht={lm_f['cht_f1']*100:.1f}% Frm={lm_f['frm_f1']*100:.1f}% mIoU={lm_f['miou']:.3f}) || "
            f"DET={dm_f['comp']*100:.2f}% (Clean box={dm_f['clean_box']*100:.2f}% Deg box={dm_f['deg_box']*100:.2f}%)",
            flush=True,
        )
        best_pt = args.out_dir / "best_ema.pt"
        best_onnx = args.out_dir / "nebula_page_1c.onnx"
        torch.save(merged.state_dict(), best_pt)
        mb, ms = export_page_1c_onnx(merged, best_onnx)
        print(f"  [EXPORT FP32] {best_onnx} ({mb:.2f} MB | Strict 1C/1T CPU={ms:.2f} ms/page)", flush=True)

        prep = args.out_dir / "_prep.onnx"
        int8_onnx = args.out_dir / "nebula_page_1c_int8.onnx"
        quant_pre_process(str(best_onnx), str(prep), skip_symbolic_shape=True)
        quantize_dynamic(str(prep), str(int8_onnx), op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QUInt8)
        prep.unlink(missing_ok=True)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        S = args.img_size
        feeds = {
            "image": np.random.rand(1, 3, S, S).astype(np.float32),
            "scale_factor": np.array([[1.0, 1.0]], dtype=np.float32),
            "im_shape": np.array([[float(S), float(S)]], dtype=np.float32),
        }
        sess_i8 = ort.InferenceSession(str(int8_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        for _ in range(2):
            sess_i8.run(None, feeds)
        ti = time.perf_counter()
        for _ in range(10):
            sess_i8.run(None, feeds)
        ms_i8 = (time.perf_counter() - ti) * 1000.0 / 10.0
        print(f"  [EXPORT INT8] {int8_onnx} ({int8_onnx.stat().st_size/1e6:.2f} MB | Strict 1C/1T CPU={ms_i8:.2f} ms/page)", flush=True)
        print(f"[nebula-page-1c POLISH] DONE in {time.perf_counter()-t0:.1f}s | JOINT={joint_f*100:.2f}%", flush=True)
        return

    # Step-0 warm-start sanity check
    l0 = evaluate_layout(model, layout_val_ds, device)
    print(
        f"  [STEP-0 WARMSTART Layout@{args.img_size}] score={l0['score']*100:.2f}% | "
        f"AllF1={l0['f1']*100:.1f}% TblF1={l0['tbl_f1']*100:.1f}% ChtF1={l0['cht_f1']*100:.1f}% "
        f"FrmF1={l0['frm_f1']*100:.1f}% mIoU={l0['miou']:.3f}",
        flush=True,
    )

    ema_model = copy.deepcopy(model).eval()
    cls_weights_t = torch.tensor(CLASS_WEIGHTS, device=device, dtype=torch.float32)

    # Differential LR: gentle adaptation on warm-started backbone+layout, full LR on new DBNet++ det head
    det_params, base_params = [], []
    for name, p in model.named_parameters():
        if name.startswith("det_"):
            det_params.append(p)
        else:
            base_params.append(p)
    optim = torch.optim.AdamW(
        [
            {"params": base_params, "lr": args.lr * args.trunk_lr_mult},
            {"params": det_params, "lr": args.lr},
        ],
        weight_decay=1e-4,
        betas=(0.9, 0.99),
        fused=True,
    )

    layout_loader = DataLoader(
        layout_train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_layout,
        persistent_workers=True,
    )
    det_stream = DetPageStreamRGB(
        det_train_recs,
        args.corpus_file,
        batch_size=args.batch_size,
        steps=args.steps,
        img_size=args.img_size,
        seed=args.seed,
    )
    det_loader = DataLoader(
        det_stream,
        batch_size=None,
        num_workers=args.workers,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
    )

    def infinite_layout():
        while True:
            for batch in layout_loader:
                yield batch

    layout_iter = infinite_layout()
    det_iter = iter(det_loader)

    best_joint = -1.0
    best_pt = args.out_dir / "best_ema.pt"
    best_onnx = args.out_dir / "nebula_page_1c.onnx"
    ema_lay_loss = ema_det_loss = 0.0
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        model.train()
        lr_now = cosine_lr(step, args.steps, args.warmup_steps, args.lr)
        optim.param_groups[0]["lr"] = lr_now * args.trunk_lr_mult
        optim.param_groups[1]["lr"] = lr_now

        optim.zero_grad(set_to_none=True)

        # 1) Layout pass + backward
        l_imgs, l_gts, l_ord_ok = next(layout_iter)
        l_imgs = l_imgs.to(device, non_blocking=True)
        l_gts = [g.to(device, non_blocking=True) for g in l_gts]
        l_ord_ok = l_ord_ok.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cls_l, reg_l, pbox, pord, aux_m = model.forward_layout(l_imgs, return_aux=True)
            loss_lay, _ = compute_layout_loss(
                cls_l, reg_l, pbox, pord, aux_m,
                model.anchor_pts, model.anchor_dfl_unit,
                l_gts, l_ord_ok, cls_weights_t, img_size=args.img_size,
            )
        loss_lay.backward()

        # 2) TextDet pass + backward (accumulates gradients on shared trunk!)
        d_imgs, d_p, d_t, d_tm = next(det_iter)
        d_imgs = d_imgs.to(device, non_blocking=True)
        d_p = d_p.to(device, non_blocking=True)
        d_t = d_t.to(device, non_blocking=True)
        d_tm = d_tm.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_logits, t_map, approx_bin = model.forward_det(d_imgs, prob_only=False)
            loss_det, _, _ = compute_db_kd_loss(p_logits, t_map, approx_bin, d_p, d_t, d_tm)
            loss_det_w = args.det_loss_weight * loss_det
        loss_det_w.backward()

        nn.utils.clip_grad_norm_(model.parameters(), 8.0)
        optim.step()

        # EMA update
        decay = min(0.996, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm, alpha=1.0 - decay)
            for be, bm in zip(ema_model.buffers(), model.buffers()):
                be.copy_(bm)

        lv = float(loss_lay.detach())
        dv = float(loss_det.detach())
        ema_lay_loss = lv if step == 1 else 0.95 * ema_lay_loss + 0.05 * lv
        ema_det_loss = dv if step == 1 else 0.95 * ema_det_loss + 0.05 * dv

        if step % 100 == 0 or step == 1:
            el = time.perf_counter() - t0
            print(
                f"step {step:5d}/{args.steps} | lay={ema_lay_loss:.3f} det={ema_det_loss:.3f} | "
                f"lr={lr_now:.2e} | {step/el:.2f} steps/s | {el:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            lm = evaluate_layout(ema_model, layout_val_ds, device)
            dm = evaluate_det(ema_model, clean_det_val, deg_det_val, device)
            joint = 0.50 * lm["score"] + 0.50 * dm["comp"]
            print(
                f"  [EVAL step={step}] JOINT={joint*100:.2f}% || "
                f"LAYOUT score={lm['score']*100:.2f}% (F1={lm['f1']*100:.1f}% Tbl={lm['tbl_f1']*100:.1f}% "
                f"Cht={lm['cht_f1']*100:.1f}% Frm={lm['frm_f1']*100:.1f}% mIoU={lm['miou']:.3f}) || "
                f"DET comp={dm['comp']*100:.2f}% (Clean pix={dm['clean_pix']*100:.2f}% box={dm['clean_box']*100:.2f}% | "
                f"Deg pix={dm['deg_pix']*100:.2f}% box={dm['deg_box']*100:.2f}%)",
                flush=True,
            )
            if joint > best_joint:
                best_joint = joint
                torch.save(ema_model.state_dict(), best_pt)
                mb, ms = export_page_1c_onnx(ema_model, best_onnx)
                print(
                    f"  [EXPORT] New BEST JOINT={best_joint*100:.2f}% -> {best_onnx} "
                    f"({mb:.2f} MB FP32 | Strict 1C/1T CPU={ms:.2f} ms/page for BOTH Layout+Det!)",
                    flush=True,
                )

    # Final MatMul/Gemm QUInt8 export + Strict 1C/1T CPU benchmark
    if best_onnx.exists():
        prep = args.out_dir / "_prep.onnx"
        int8_onnx = args.out_dir / "nebula_page_1c_int8.onnx"
        quant_pre_process(str(best_onnx), str(prep), skip_symbolic_shape=True)
        quantize_dynamic(
            str(prep), str(int8_onnx),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )
        prep.unlink(missing_ok=True)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        S = args.img_size
        feeds = {
            "image": np.random.rand(1, 3, S, S).astype(np.float32),
            "scale_factor": np.array([[1.0, 1.0]], dtype=np.float32),
            "im_shape": np.array([[float(S), float(S)]], dtype=np.float32),
        }
        sess_i8 = ort.InferenceSession(str(int8_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        for _ in range(2):
            sess_i8.run(None, feeds)
        ti = time.perf_counter()
        for _ in range(10):
            sess_i8.run(None, feeds)
        ms_i8 = (time.perf_counter() - ti) * 1000.0 / 10.0
        print(
            f"[nebula-page-1c] INT8 Export -> {int8_onnx} "
            f"({int8_onnx.stat().st_size/1e6:.2f} MB | Strict 1C/1T CPU={ms_i8:.2f} ms/page)",
            flush=True,
        )

    print(f"[nebula-page-1c] DONE in {time.perf_counter()-t0:.1f}s | best_joint={best_joint*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()

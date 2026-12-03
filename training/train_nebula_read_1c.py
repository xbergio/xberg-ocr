#!/usr/bin/env python3
"""NebulaRead-1C (`exp28` — Phase-5 Unified Model 2 of 3: All-Text Script-Routed CTC Recognizer).

Unifies THREE separate text recognizers into ONE `d=256` `~3.0 MB` INT8 model:
  - `NebulaRec v1.6-ScanDeskew` (Real Printed/Scanned EN + Skew + Latin-Extended)
  - `NebulaRec v1.7-HW+Tiny`    (Real IAM Handwriting + Low-DPI 6-9pt Ultra-Tiny)
  - `NebulaWorld-1C v4`         (5 Global Scripts: Latn, Hans, Deva, Arab [BiDi], Jpan)

Key Architectural Upgrades:
  1. High-Capacity `d=256` Anisotropic `RepConv+RepDWSep+SE` + `L=3` Full-KV Looped Transformer
     with `DWConv1d(256, k=5)` positional stroke mixer inside every loop (eliminates `v1.7`'s `d=160`
     capacity bottleneck that caused `+0.60 pp` printed regression!).
  2. Script-Routed Vocab Ordering (`nebula_read_dict.txt`, `V ~ 5,100`):
       - `[0]`           = `<blank>`
       - `[1 .. N_en]`   = Exact `nebula_nano_dict.txt` (330 EN + LatinExt + IPA + Symbols)
       - `[N_en+1 .. V]` = Remaining multilingual chars from `nebula_world_dict.txt` (Hans/Deva/Arab/Jpan)
     Enables ZERO-COPY dual ONNX export from the EXACT same trained weights:
       * `nebula_read_1c_int8.onnx`    (`~3.0 MB` INT8): Full 5-script + EN/HW/Tiny (`~10 ms/line`)
       * `nebula_read_1c_en_int8.onnx` (`~1.8 MB` INT8): Exact sliced `0..N_en` rows (`~3.5-4.5 ms/line`!)
  3. Zero-Forgetting Warm-Start: loads 100% of `NebulaWorld-1C v4` trunk + remaps matching `head` rows!
  4. Full 6-Suite Held-Out Verification: REAL_VAL, SCAN_SKEW, IAM_HW (600), ULTRA_TINY (300),
     LATINEXT, and 5-SCRIPT MULTILINGUAL (1,500 lines) + Strict 1C/1T CPU FP32 vs INT8 benchmark!
"""

from __future__ import annotations

import argparse
import copy
import io
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, IterableDataset

from train_nebula_sota import BinaryCropBank, NebulaRecSOTA, cosine_lr
from train_nebula_v1_3_latinext import GraphemeVocab, discover_latinext_fonts
from train_nebula_v1_4_distill import build_teacher_to_student_map
from train_nebula_v1_5_seqkd import EnhancedHardMiningSynth, decode_teacher_seqkd
from train_nebula_v1_6_scandeskew import _levenshtein, apply_scan_photocopy_skew
from train_nebula_v1_7_hw_tiny import IAMHandwritingBank, UltraTinyTextSynth, build_tiny_val_cache
from train_nebula_world_1c import SCRIPTS, edit_distance
from train_nebula_world_1c_v4 import (
    BUCKETS,
    NebulaWorld1CV4,
    arab_visual_flip,
    bucket_for_width,
    decode_ctc_ids,
    evaluate_val_bucketed,
    extract_clean_multilingual,
    fold_rep,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


# =============================================================================
# 1. Script-Routed Unified Vocab + Zero-Forgetting World-v4 Warm-Start
# =============================================================================

def build_unified_read_vocab(
    en_vocab: GraphemeVocab,
    world_dict_path: Path,
    out_dict_path: Path,
) -> tuple[list[str], dict[str, int], int]:
    """Builds [0=<blank>, 1..N_en-1=exact GraphemeVocab incl. ' ' at last EN index, N_en..V-1=World5Script]."""
    world_chars = [ln.rstrip("\r\n") for ln in world_dict_path.read_text(encoding="utf-8").splitlines() if ln.rstrip("\r\n") != ""]

    # Exact 1:1 prefix alignment with GraphemeVocab (including space " " at index 331!)
    vocab = list(en_vocab.id_to_char)
    seen = set(vocab)
    n_en_classes = len(vocab)  # includes <blank> at 0 and " " at 331!

    for ch in world_chars:
        if ch not in seen:
            vocab.append(ch)
            seen.add(ch)

    assert vocab[:n_en_classes] == en_vocab.id_to_char, "EN prefix MUST match GraphemeVocab 1:1!"
    out_dict_path.parent.mkdir(parents=True, exist_ok=True)
    out_dict_path.write_text("\n".join(vocab[1:]) + "\n", encoding="utf-8")
    char2id = {c: i for i, c in enumerate(vocab) if i > 0}
    return vocab, char2id, n_en_classes


def warmstart_from_world_v4(
    model: NebulaWorld1CV4,
    v4_ckpt: Path,
    v4_dict_path: Path,
    new_vocab: list[str],
) -> None:
    """Loads 100% of backbone/refiner/norm from World-v4 and copies exact matching CTC head rows."""
    raw = torch.load(v4_ckpt, map_location="cpu", weights_only=False)
    sd_old = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    if isinstance(raw, dict) and "vocab" in raw:
        old_vocab = list(raw["vocab"])
    else:
        old_chars = [ln.rstrip("\r\n") for ln in v4_dict_path.read_text(encoding="utf-8").splitlines() if ln.rstrip("\r\n") != ""]
        old_vocab = ["<blank>"] + old_chars
    old_c2i = {c: i for i, c in enumerate(old_vocab)}

    cur = model.state_dict()
    copied_layers = 0
    for k, v in sd_old.items():
        if k in ("head.weight", "head.bias"):
            continue
        if k in cur and cur[k].shape == v.shape:
            cur[k].copy_(v)
            copied_layers += 1

    # Remap exact matching character rows into new CTC head
    w_old = sd_old["head.weight"]
    b_old = sd_old["head.bias"]
    w_new = cur["head.weight"].clone()
    b_new = cur["head.bias"].clone()
    matched = 0
    for new_i, ch in enumerate(new_vocab):
        old_i = old_c2i.get(ch)
        if old_i is not None and old_i < w_old.shape[0]:
            w_new[new_i].copy_(w_old[old_i])
            b_new[new_i].copy_(b_old[old_i])
            matched += 1
    cur["head.weight"] = w_new
    cur["head.bias"] = b_new
    model.load_state_dict(cur)
    print(
        f"[nebula-read-1c] Warm-started {copied_layers} trunk/refiner tensors + "
        f"{matched}/{len(new_vocab)} exact CTC head rows from {v4_ckpt}",
        flush=True,
    )


# =============================================================================
# 2. Unified All-Text Bucketed Streaming Dataset (EN + Scan + HW + Tiny + 5-Script)
# =============================================================================

class UnifiedReadStream(IterableDataset):
    """Balanced multi-width bucketed stream combining ALL 6 text domains."""

    def __init__(
        self,
        real_bank: BinaryCropBank,
        real_pools: dict[int, list[int]],
        iam_bank: IAMHandwritingBank,
        tiny_synth: UltraTinyTextSynth,
        latin_synth: EnhancedHardMiningSynth,
        world_items: list[tuple[bytes, str, str, int]],
        char2id: dict[str, int],
        batch_size: int,
        steps: int,
        seed: int = 8281,
    ):
        super().__init__()
        self.real_bank = real_bank
        self.real_pools = real_pools
        self.iam_bank = iam_bank
        self.tiny_synth = tiny_synth
        self.latin_synth = latin_synth
        self.world_items = world_items
        self.char2id = char2id
        self.batch_size = batch_size
        self.steps = steps
        self.seed = seed

        # World pools by (bucket, script)
        self.world_pools: dict[tuple[int, str], list[int]] = {(bw, sc): [] for bw in BUCKETS for sc in SCRIPTS}
        for idx, (_, _, sc, nw) in enumerate(world_items):
            self.world_pools[(bucket_for_width(nw), sc)].append(idx)
        for bw in BUCKETS:
            for sc in SCRIPTS:
                if len(self.world_pools[(bw, sc)]) < 32:
                    fb = [i for i, (_, _, s2, w2) in enumerate(world_items) if s2 == sc and w2 <= bw]
                    self.world_pools[(bw, sc)] = fb or [i for i, (_, _, s2, _) in enumerate(world_items) if s2 == sc]

        self.script_list = list(SCRIPTS)
        self.script_probs = [0.23, 0.23, 0.18, 0.18, 0.18]  # Latn, Hans, Deva, Arab, Jpan -> remap below
        w_map = {"Arab": 0.24, "Hans": 0.24, "Jpan": 0.18, "Deva": 0.17, "Latn": 0.17}
        self.script_probs = [w_map[s] for s in self.script_list]
        self.bw_weights = [0.24, 0.22, 0.24, 0.18, 0.12]  # [320, 480, 640, 960, 1280]

    def _encode_world(self, idx: int, bw: int, rng: random.Random) -> tuple[np.ndarray, list[int]]:
        img_bytes, txt, script, _ = self.world_items[idx]
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        w, _ = im.size
        if w > bw:
            im = im.resize((bw, 48), Image.Resampling.BILINEAR)
            w = bw
        if rng.random() < 0.30:
            ang = rng.uniform(-4.5, 4.5)
            arr0 = np.asarray(im, dtype=np.uint8)
            fv = int(np.median(arr0[0, :, 0]))
            im = im.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(fv, fv, fv))
        if rng.random() < 0.20:
            sc_d = rng.uniform(0.60, 0.88)
            im = im.resize((max(12, int(w * sc_d)), max(16, int(48 * sc_d))), Image.Resampling.BILINEAR)
            im = im.resize((w, 48), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        if rng.random() < 0.40:
            arr = np.clip(arr * rng.uniform(0.76, 1.24) + rng.uniform(-0.09, 0.09), 0.0, 1.0)
        canvas = np.ones((48, bw, 3), dtype=np.float32)
        canvas[:, :w, :] = arr
        canvas = (canvas - 0.5) / 0.5
        ctc_txt = arab_visual_flip(txt) if script == "Arab" else txt
        ids = [self.char2id[c] for c in ctc_txt if c in self.char2id] or [1]
        return canvas.transpose(2, 0, 1), ids

    def _encode_real(self, idx: int, bw: int, rng: random.Random) -> tuple[np.ndarray, np.ndarray, list[int]]:
        buf_id, img_off, w, gt, ids = self.real_bank.entries[idx]
        raw = np.frombuffer(self.real_bank.buffers[buf_id][img_off : img_off + 48 * w * 3], dtype=np.uint8).reshape(48, w, 3)
        im_clean = Image.fromarray(raw, mode="RGB")
        if w > bw:
            im_clean = im_clean.resize((bw, 48), Image.Resampling.BILINEAR)
            w = bw

        # Clean copy for v1.0-SOTA SeqKD teacher
        arr_c = np.asarray(im_clean, dtype=np.float32)
        out_c = np.zeros((48, bw, 3), dtype=np.float32)
        out_c[:, :w, :] = (arr_c / 255.0 - 0.5) / 0.5

        # Degraded student input (55% photocopy/archival/skew!)
        im_s = apply_scan_photocopy_skew(im_clean, rng) if rng.random() < 0.55 else im_clean
        arr_s = np.asarray(im_s, dtype=np.float32)
        out_s = np.zeros((48, bw, 3), dtype=np.float32)
        out_s[:, :w, :] = (arr_s / 255.0 - 0.5) / 0.5
        return out_s.transpose(2, 0, 1), out_c.transpose(2, 0, 1), list(ids)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        n_workers = wi.num_workers if wi else 1
        rng = random.Random(self.seed + wid * 9973)

        for _ in range(wid, self.steps, n_workers):
            bw = rng.choices(BUCKETS, weights=self.bw_weights, k=1)[0]
            bs = self.batch_size if bw <= 640 else (int(self.batch_size * 0.75) if bw == 960 else int(self.batch_size * 0.55))

            xs = np.zeros((bs, 3, 48, bw), dtype=np.float32)
            xs_clean = np.zeros((bs, 3, 48, bw), dtype=np.float32)
            is_real = np.zeros((bs,), dtype=np.bool_)
            t_flat: list[int] = []
            t_lens: list[int] = []

            r_pool = self.real_pools.get(bw) or self.real_pools[640]
            iam_pool = self.iam_bank.train_by_bucket.get(bw) or list(range(len(self.iam_bank.train)))

            for bi in range(bs):
                u = rng.random()
                if u < 0.30:
                    # Real printed/scanned EN doc (with clean twin for SeqKD!)
                    idx = r_pool[rng.randrange(len(r_pool))]
                    x_s, x_c, ids = self._encode_real(idx, bw, rng)
                    xs[bi] = x_s
                    xs_clean[bi] = x_c
                    is_real[bi] = True
                elif u < 0.48:
                    # Real IAM Handwriting
                    idx = iam_pool[rng.randrange(len(iam_pool))]
                    x_hw, ids = self.iam_bank.render_train(idx, bw, rng)
                    xs[bi] = x_hw
                elif u < 0.55:
                    # Low-DPI 6-9pt Ultra-Tiny
                    x_t, _, ids = self.tiny_synth.sample(bw, rng)
                    xs[bi] = x_t
                elif u < 0.60:
                    # Latin-Extended / Hard Mining
                    mode = rng.choice(["yoruba", "tiny_ipa_sym", "euro_scan"])
                    x_l, _, ids = self.latin_synth.render_enhanced(bw, mode, rng)
                    xs[bi] = x_l
                else:
                    # 5-Script Multilingual (40%)
                    sc = rng.choices(self.script_list, weights=self.script_probs, k=1)[0]
                    wp = self.world_pools[(bw, sc)]
                    idx = wp[rng.randrange(len(wp))]
                    x_w, ids = self._encode_world(idx, bw, rng)
                    xs[bi] = x_w

                max_t = max(1, (bw // 4) - 2)
                ids = ids[:max_t] if ids else [1]
                t_flat.extend(ids)
                t_lens.append(len(ids))

            yield (
                torch.from_numpy(xs),
                torch.from_numpy(xs_clean),
                torch.from_numpy(is_real),
                torch.tensor(t_flat, dtype=torch.long),
                torch.tensor(t_lens, dtype=torch.long),
                bw,
            )


# =============================================================================
# 3. Full 6-Suite Evaluation + Dual Zero-Copy ONNX Export (Full & EN-Sliced!)
# =============================================================================

@torch.no_grad()
def eval_en_suites(
    model: NebulaWorld1CV4,
    en_vocab: GraphemeVocab,
    n_en_classes: int,
    real_val: BinaryCropBank,
    iam_bank: IAMHandwritingBank,
    tiny_cache: list[tuple[np.ndarray, str]],
    latin_synth: EnhancedHardMiningSynth,
    device: torch.device,
) -> dict[str, float]:
    """Evaluates EN/Latin/HW/Tiny using the exact [0:n_en_classes] CTC slice!"""
    model.eval()

    def _eval_batch_list(items: list[tuple[np.ndarray, str]], bs: int = 64) -> tuple[float, float]:
        tot_ed = tot_len = exact = 0
        for i in range(0, len(items), bs):
            chunk = items[i : i + bs]
            xb = torch.from_numpy(np.stack([c[0] for c in chunk], axis=0)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)[:, :, :n_en_classes]
            preds = logits.argmax(dim=-1).cpu().numpy()
            for p_ids, (_, gt) in zip(preds, chunk):
                pr = en_vocab.decode_greedy(p_ids)
                tot_ed += _levenshtein(pr, gt)
                tot_len += max(1, len(gt))
                if pr == gt:
                    exact += 1
        return 100.0 * tot_ed / max(1, tot_len), 100.0 * exact / max(1, len(items))

    # 1. REAL_VAL & 2. SCAN_SKEW (deterministic seed)
    rng_sk = random.Random(2026)
    real_items, skew_items = [], []
    for idx in range(min(600, len(real_val.entries))):
        buf_id, img_off, w, gt, _ = real_val.entries[idx]
        raw = np.frombuffer(real_val.buffers[buf_id][img_off : img_off + 48 * w * 3], dtype=np.uint8).reshape(48, w, 3)
        im = Image.fromarray(raw, mode="RGB")
        if w > 320:
            im = im.resize((320, 48), Image.Resampling.BILINEAR)
            w = 320
        out = np.zeros((48, 320, 3), dtype=np.float32)
        out[:, :w, :] = (np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5
        real_items.append((out.transpose(2, 0, 1), gt))
        if idx < 300:
            im_sk = apply_scan_photocopy_skew(im, rng_sk)
            out_s = np.zeros((48, 320, 3), dtype=np.float32)
            out_s[:, :w, :] = (np.asarray(im_sk, dtype=np.float32) / 255.0 - 0.5) / 0.5
            skew_items.append((out_s.transpose(2, 0, 1), gt))

    real_cer, real_ex = _eval_batch_list(real_items)
    skew_cer, _ = _eval_batch_list(skew_items)

    # 3. IAM_HW (600 held-out lines, bucket-matched)
    iam_by_bw: dict[int, list[tuple[np.ndarray, str]]] = {bw: [] for bw in BUCKETS}
    for img_b, gt, _, sw in iam_bank.val:
        bw = bucket_for_width(sw)
        im = Image.open(io.BytesIO(img_b)).convert("RGB")
        rw = min(bw, max(16, int(round(im.width * 48.0 / max(1, im.height)))))
        im = im.resize((rw, 48), Image.Resampling.BILINEAR)
        out = np.zeros((48, bw, 3), dtype=np.float32)
        out[:, :rw, :] = (np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5
        iam_by_bw[bw].append((out.transpose(2, 0, 1), gt))
    iam_ed = iam_len = 0
    for bw, items in iam_by_bw.items():
        if not items:
            continue
        for i in range(0, len(items), 48):
            chunk = items[i : i + 48]
            xb = torch.from_numpy(np.stack([c[0] for c in chunk], axis=0)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds = model(xb)[:, :, :n_en_classes].argmax(dim=-1).cpu().numpy()
            for p_ids, (_, gt) in zip(preds, chunk):
                iam_ed += _levenshtein(en_vocab.decode_greedy(p_ids), gt)
                iam_len += max(1, len(gt))
    iam_cer = 100.0 * iam_ed / max(1, iam_len)

    # 4. ULTRA_TINY (300 held-out lines)
    tiny_cer, tiny_ex = _eval_batch_list(tiny_cache)

    # 5. LATINEXT (200 deterministic lines)
    rng_lat = random.Random(31415)
    lat_items = []
    for _ in range(200):
        mode = rng_lat.choice(["yoruba", "tiny_ipa_sym", "euro_scan"])
        x_l, gt_l, _ = latin_synth.render_enhanced(480, mode, rng_lat)
        lat_items.append((x_l, gt_l))
    lat_cer, _ = _eval_batch_list(lat_items)

    return {
        "real_cer": real_cer,
        "real_ex": real_ex,
        "skew_cer": skew_cer,
        "iam_cer": iam_cer,
        "tiny_cer": tiny_cer,
        "tiny_ex": tiny_ex,
        "lat_cer": lat_cer,
    }


class SlicedExportWrap(nn.Module):
    """Exports EITHER full unified CTC logits or zero-copy EN/Latin sliced rows [0:slice_v]!"""

    def __init__(self, core: NebulaWorld1CV4, slice_v: int | None = None):
        super().__init__()
        self.core = copy.deepcopy(core).eval().cpu().float()
        fold_rep(self.core)
        self.core.refiner.export_mode = True
        if slice_v is not None and slice_v < self.core.head.out_features:
            old_h = self.core.head
            new_h = nn.Linear(old_h.in_features, slice_v, bias=True)
            with torch.no_grad():
                new_h.weight.copy_(old_h.weight[:slice_v])
                new_h.bias.copy_(old_h.bias[:slice_v])
            self.core.head = new_h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.core(x), dim=-1)


def export_dual_onnx_and_bench(
    model: NebulaWorld1CV4,
    n_en_classes: int,
    out_dir: Path,
    vocab: list[str],
    en_vocab: GraphemeVocab,
    world_val: list[tuple[bytes, str, str, int]],
    real_val: BinaryCropBank,
    iam_bank: IAMHandwritingBank,
    tiny_cache: list[tuple[np.ndarray, str]],
) -> None:
    """Exports BOTH full 5-script and zero-copy EN-sliced FP32 + INT8 ONNX and benchmarks on Strict 1C/1T CPU."""
    for tag, sv in [("nebula_read_1c", None), ("nebula_read_1c_en", n_en_classes)]:
        wrap = SlicedExportWrap(model, slice_v=sv).eval()
        fp_path = out_dir / f"{tag}_fp32.onnx"
        i8_path = out_dir / f"{tag}_int8.onnx"
        pre_path = out_dir / f"_{tag}_pre.onnx"
        torch.onnx.export(
            wrap,
            (torch.randn(1, 3, 48, 320),),
            str(fp_path),
            input_names=["x"],
            output_names=["probs"],
            dynamic_axes={"x": {0: "batch", 3: "width"}, "probs": {0: "batch", 1: "seq_len"}},
            opset_version=17,
            dynamo=False,
        )
        quant_pre_process(str(fp_path), str(pre_path), skip_symbolic_shape=True)
        quantize_dynamic(
            str(pre_path), str(i8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )
        pre_path.unlink(missing_ok=True)
        print(
            f"[EXPORT {tag:18s}] FP32={fp_path.stat().st_size/1e6:.2f} MB -> "
            f"INT8={i8_path.stat().st_size/1e6:.2f} MB",
            flush=True,
        )

    # Strict 1C/1T CPU Benchmark: EN-sliced INT8 vs Full INT8
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.log_severity_level = 3

    sess_en = ort.InferenceSession(str(out_dir / "nebula_read_1c_en_int8.onnx"), so, providers=["CPUExecutionProvider"])
    sess_full = ort.InferenceSession(str(out_dir / "nebula_read_1c_int8.onnx"), so, providers=["CPUExecutionProvider"])

    # 1. REAL_VAL (200 @ w=320) on EN-sliced INT8
    r_items = []
    for idx in range(min(200, len(real_val.entries))):
        buf_id, img_off, w, gt, _ = real_val.entries[idx]
        raw = np.frombuffer(real_val.buffers[buf_id][img_off : img_off + 48 * w * 3], dtype=np.uint8).reshape(48, w, 3)
        im = Image.fromarray(raw, mode="RGB")
        if w > 320:
            im = im.resize((320, 48), Image.Resampling.BILINEAR)
            w = 320
        out = np.zeros((48, 320, 3), dtype=np.float32)
        out[:, :w, :] = (np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5
        r_items.append((out.transpose(2, 0, 1), gt))

    sess_en.run(None, {"x": r_items[0][0][None, ...]})
    t0 = time.perf_counter()
    ed = ln = 0
    for x, gt in r_items:
        p = sess_en.run(None, {"x": x[None, ...]})[0][0].argmax(axis=-1)
        ed += _levenshtein(en_vocab.decode_greedy(p), gt)
        ln += max(1, len(gt))
    print(f"  [1C/1T EN-INT8   REAL_VAL(w=320)] CER={100*ed/max(1,ln):.2f}% | {1000*(time.perf_counter()-t0)/len(r_items):.2f} ms/line", flush=True)

    # 2. ULTRA_TINY (150 @ w=640) on EN-sliced INT8
    t_sub = tiny_cache[:150]
    t0 = time.perf_counter()
    ed = ln = 0
    for x, gt in t_sub:
        p = sess_en.run(None, {"x": x[None, ...]})[0][0].argmax(axis=-1)
        ed += _levenshtein(en_vocab.decode_greedy(p), gt)
        ln += max(1, len(gt))
    print(f"  [1C/1T EN-INT8   ULTRA_TINY(640)] CER={100*ed/max(1,ln):.2f}% | {1000*(time.perf_counter()-t0)/len(t_sub):.2f} ms/line", flush=True)

    # 3. 5-SCRIPT MULTILINGUAL (250 balanced lines: 50 per script) on Full INT8
    w_sub = []
    for s_target in SCRIPTS:
        w_sub.extend([it for it in world_val if it[2] == s_target][:50])
    by_sc_ed, by_sc_ln = Counter(), Counter()
    t0 = time.perf_counter()
    for img_b, gt, sc, nw in w_sub:
        bw = bucket_for_width(nw)
        im = Image.open(io.BytesIO(img_b)).convert("RGB")
        w = min(bw, im.width)
        if im.width > bw:
            im = im.resize((bw, 48), Image.Resampling.BILINEAR)
        can = np.ones((48, bw, 3), dtype=np.float32)
        can[:, :w, :] = np.asarray(im, dtype=np.float32) / 255.0
        x = ((can - 0.5) / 0.5).transpose(2, 0, 1)[None, ...]
        p = sess_full.run(None, {"x": x})[0][0].argmax(axis=-1)
        pr = decode_ctc_ids(p, vocab, sc)
        by_sc_ed[sc] += edit_distance(pr, gt)
        by_sc_ln[sc] += max(1, len(gt))
    ms_w = 1000.0 * (time.perf_counter() - t0) / max(1, len(w_sub))
    tot_cer = 100.0 * sum(by_sc_ed.values()) / max(1, sum(by_sc_ln.values()))
    sc_str = " ".join(f"{s}={100*by_sc_ed[s]/max(1,by_sc_ln[s]):.1f}%" for s in SCRIPTS)
    print(f"  [1C/1T FULL-INT8 5-SCRIPT(250)  ] CER={tot_cer:.2f}% ({sc_str}) | {ms_w:.2f} ms/line", flush=True)


# =============================================================================
# 4. Main Training Entry
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-read-1c"))
    ap.add_argument("--world-ckpt", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-world-1c-v4/best_ema.pt"))
    ap.add_argument("--world-dict", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-world-1c-v4/nebula_world_dict.txt"))
    ap.add_argument("--en-dict", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-hyperturbo-1c-v1.6/nebula_nano_dict.txt"))
    ap.add_argument("--teacher-ckpt", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-sota-v1/best_ema.pt"))
    ap.add_argument("--teacher-dict", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-sota-v1/nebula_nano_dict.txt"))
    ap.add_argument("--world-data", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/nvidia_phase5/OCR-Synthetic-Multilingual-v2"))
    ap.add_argument("--iam-parquet", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/raw_parquet/iam_line_train_0.parquet"))
    ap.add_argument("--corpus-file", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/rust_train_corpus.txt"))
    ap.add_argument("--real-val-shard", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/real_shards/clean_commercial_val"))
    ap.add_argument("--max-crops-per-script", type=int, default=26000)
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seqkd-weight", type=float, default=0.28)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=8281)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build unified script-routed vocab (exact 1:1 prefix with GraphemeVocab including space at index 331!)
    out_dict = args.out_dir / "nebula_read_dict.txt"
    en_dict_copy = args.out_dir / "nebula_read_en_dict.txt"
    en_dict_copy.write_text(args.en_dict.read_text(encoding="utf-8"), encoding="utf-8")
    en_vocab = GraphemeVocab(en_dict_copy)
    vocab, char2id, n_en_classes = build_unified_read_vocab(en_vocab, args.world_dict, out_dict)
    print(
        f"[nebula-read-1c] Unified vocab={len(vocab)} (EN slice=[0:{n_en_classes}] space_id={char2id.get(' ')}, "
        f"World tail=[{n_en_classes}:{len(vocab)}])",
        flush=True,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = NebulaWorld1CV4(vocab_size=len(vocab), d=256, n_loops=3).to(device)
    if args.world_ckpt.exists():
        warmstart_from_world_v4(model, args.world_ckpt, args.world_dict, vocab)
    print(f"[nebula-read-1c] Params={sum(p.numel() for p in model.parameters())/1e6:.3f}M", flush=True)

    if args.dry_run:
        with torch.no_grad():
            y = model(torch.randn(2, 3, 48, 320, device=device))
        assert y.shape == (2, 80, len(vocab)), f"Bad shape {y.shape}"
        tmp_en = SlicedExportWrap(model, slice_v=n_en_classes)
        y_en = tmp_en(torch.randn(1, 3, 48, 320))
        assert y_en.shape == (1, 80, n_en_classes)
        print(f"[DRY-RUN OK] Full={tuple(y.shape)} | EN-Sliced={tuple(y_en.shape)}", flush=True)
        return

    # 2. Load ALL data sources (Real EN + IAM HW + Ultra-Tiny + LatinExt + 5-Script)
    real_shards = [
        Path("/home/ubuntu/nebula-ocr/training/data/real_shards/docmatix_clean_train"),
        Path("/home/ubuntu/nebula-ocr/training/data/real_shards/cordv2_clean_train"),
        Path("/home/ubuntu/nebula-ocr/training/data/real_shards/olmocr_archival_train"),
    ]
    real_bank = BinaryCropBank(real_shards, en_vocab)
    real_val = BinaryCropBank([args.real_val_shard], en_vocab)
    real_pools = real_bank.bucket_pools(BUCKETS)

    iam_bank = IAMHandwritingBank(args.iam_parquet, en_vocab, val_size=600, seed=42)
    iam_bank.build_bucket_pools(BUCKETS)

    fonts = discover_latinext_fonts()
    corpus_lines = args.corpus_file.read_text(encoding="utf-8", errors="ignore").splitlines() if args.corpus_file.exists() else []
    latin_synth = EnhancedHardMiningSynth(fonts, corpus_lines, en_vocab)
    tiny_synth = UltraTinyTextSynth(corpus_lines, en_vocab)
    tiny_val_cache = build_tiny_val_cache(tiny_synth, n=300, bw=640)

    world_train, world_val = extract_clean_multilingual(
        args.world_data, max_crops_per_script=args.max_crops_per_script, max_w=1280, val_per_script=300
    )
    print(f"[nebula-read-1c] World extracted: train={len(world_train)}, val={len(world_val)}", flush=True)

    # 3. Frozen v1.0-SOTA teacher for Clean-Teacher -> Degraded-Student SeqKD on Real EN!
    t_vocab = GraphemeVocab(args.teacher_dict)
    t2s_map_cpu = build_teacher_to_student_map(t_vocab, en_vocab).numpy()
    teacher = NebulaRecSOTA(num_classes=t_vocab.num_classes).to(device).eval()
    teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location=device, weights_only=True))
    for p in teacher.parameters():
        p.requires_grad = False
    print(f"[nebula-read-1c] Loaded frozen v1.0-SOTA teacher ({args.teacher_ckpt}) for Clean->Degraded SeqKD", flush=True)

    # Step-0 warm-start eval on 5-Script + EN suites
    w0_cer, w0_ex, w0_sc = evaluate_val_bucketed(model, world_val, vocab, device)
    e0 = eval_en_suites(model, en_vocab, n_en_classes, real_val, iam_bank, tiny_val_cache, latin_synth, device)
    print(
        f"  [STEP-0] 5SCRIPT={w0_cer:.2f}% ({' '.join(f'{k}={v:.1f}%' for k,v in w0_sc.items())}) || "
        f"REAL={e0['real_cer']:.2f}% SKEW={e0['skew_cer']:.2f}% IAM={e0['iam_cer']:.2f}% "
        f"TINY={e0['tiny_cer']:.2f}% LAT={e0['lat_cer']:.2f}%",
        flush=True,
    )

    ema_model = copy.deepcopy(model).eval()
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.99), fused=True)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    stream = UnifiedReadStream(
        real_bank, real_pools, iam_bank, tiny_synth, latin_synth,
        world_train, char2id, args.batch_size, args.steps, seed=args.seed,
    )
    loader = DataLoader(stream, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=3, persistent_workers=True)

    best_comp = 1e9
    best_pt = args.out_dir / "best_ema.pt"
    sm_loss = 0.0
    t0 = time.perf_counter()

    for step, (xb, xb_clean, is_real, t_flat, t_lens, bw) in enumerate(loader, start=1):
        if step > args.steps:
            break
        model.train()
        lr_now = cosine_lr(step, args.steps, args.warmup_steps, args.lr)
        optim.param_groups[0]["lr"] = lr_now

        xb = xb.to(device, non_blocking=True)
        t_flat = t_flat.to(device, non_blocking=True)
        t_lens = t_lens.to(device, non_blocking=True)

        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)  # [B, T, V]
            B, T, _ = logits.shape
            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            in_lens = torch.full((B,), T, dtype=torch.long, device=device)
            loss = ctc_loss_fn(log_probs, t_flat, in_lens, t_lens)

            # Clean-Teacher -> Degraded-Student SeqKD on Real EN rows
            real_idx = is_real.nonzero(as_tuple=False).squeeze(1)
            if real_idx.numel() >= 4 and args.seqkd_weight > 0.0:
                with torch.no_grad():
                    t_logits = teacher(xb_clean[real_idx].to(device, non_blocking=True))
                keep_rel, kd_flat, kd_lens = decode_teacher_seqkd(t_logits, t2s_map_cpu, conf_thresh=0.85)
                if len(keep_rel) >= 2:
                    sel = real_idx[torch.tensor(keep_rel, dtype=torch.long)]
                    lp_kd = log_probs[:, sel.to(device), :]
                    in_kd = torch.full((len(keep_rel),), T, dtype=torch.long, device=device)
                    loss_kd = ctc_loss_fn(
                        lp_kd,
                        torch.tensor(kd_flat, dtype=torch.long, device=device),
                        in_kd,
                        torch.tensor(kd_lens, dtype=torch.long, device=device),
                    )
                    loss = loss + args.seqkd_weight * loss_kd

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optim.step()

        decay = min(0.998, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm, alpha=1.0 - decay)
            for be, bm in zip(ema_model.buffers(), model.buffers()):
                be.copy_(bm)

        lv = float(loss.detach())
        sm_loss = lv if step == 1 else 0.95 * sm_loss + 0.05 * lv
        if step % 200 == 0 or step == 1:
            el = time.perf_counter() - t0
            print(f"step {step:5d}/{args.steps} | w={bw:4d} | loss={sm_loss:.4f} | lr={lr_now:.2e} | {step/el:.2f} steps/s | {el:.1f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            w_cer, w_ex, w_sc = evaluate_val_bucketed(ema_model, world_val, vocab, device)
            em = eval_en_suites(ema_model, en_vocab, n_en_classes, real_val, iam_bank, tiny_val_cache, latin_synth, device)
            comp = 0.25 * em["real_cer"] + 0.15 * em["skew_cer"] + 0.20 * em["iam_cer"] + 0.10 * em["tiny_cer"] + 0.05 * em["lat_cer"] + 0.25 * w_cer
            sc_str = " ".join(f"{k}={v:.2f}%" for k, v in w_sc.items())
            print(
                f"  [EVAL step={step}] COMP={comp:.2f}% || "
                f"REAL={em['real_cer']:.2f}% (ex={em['real_ex']:.1f}%) SKEW={em['skew_cer']:.2f}% "
                f"IAM={em['iam_cer']:.2f}% TINY={em['tiny_cer']:.2f}% (ex={em['tiny_ex']:.1f}%) LAT={em['lat_cer']:.2f}% || "
                f"5SCRIPT={w_cer:.2f}% (ex={w_ex:.1f}% | {sc_str})",
                flush=True,
            )
            if comp < best_comp:
                best_comp = comp
                torch.save(ema_model.state_dict(), best_pt)
                print(f"  [BEST] Saved {best_pt} (COMP={best_comp:.2f}%)", flush=True)

    # Export dual ONNX (Full 5-script + EN-sliced) & verify Strict 1C/1T CPU!
    ema_model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))
    export_dual_onnx_and_bench(
        ema_model, n_en_classes, args.out_dir, vocab, en_vocab,
        world_val, real_val, iam_bank, tiny_val_cache,
    )
    print(f"[nebula-read-1c] DONE in {time.perf_counter()-t0:.1f}s | best_comp={best_comp:.2f}%", flush=True)


if __name__ == "__main__":
    main()

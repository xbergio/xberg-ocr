#!/usr/bin/env python3
"""NebulaRecHyperTurbo v1.6-ScanDeskew-SeqKD (`exp19` — Phase 5)

Zero-footprint, zero-latency upgrade (`2.72 MB`, `0.00 ms` delta) to `v1.5-SeqKD` targeting
the exact `n=100` OmniParseBench & olmOCR-bench bottlenecks:
  - `synth_copies` (49.1% / 55 tests): photocopy contrast loss, uneven lighting, ink bleed/erosion, JPEG/DPI blur, speckle
  - `rotation_skew` (45.5% / 11 tests): fine-angle line skew +/- 6.5 deg with border-matched fill
  - `old_scans` (22.2% Omni / 32.1% olmOCR): 1900s archival scan noise, broken serif/typewriter strokes

Key Innovation — Clean-Teacher -> Degraded-Student SeqKD:
  - Frozen `v1.0-SOTA` teacher (`1.35%` Real CER) reads the CLEAN crop `x_clean` to generate
    high-confidence (`p >= 0.85`) shift-invariant CTC sequences, while the 2.72 MB student trains
    on the photocopy/skew-degraded crop `x_student` (`55%` degraded, `45%` clean/mild)!
"""

from __future__ import annotations

import argparse
import copy
import io
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, IterableDataset

from train_nebula_sota import BinaryCropBank, NebulaRecSOTA, cosine_lr
from train_nebula_turbo import AuxSemanticDecoder, NebulaRecTurbo, export_turbo_onnx
from train_nebula_v1_3_latinext import (
    GraphemeVocab,
    discover_latinext_fonts,
    evaluate_all,
)
from train_nebula_v1_4_distill import build_teacher_to_student_map
from train_nebula_v1_5_seqkd import EnhancedHardMiningSynth, decode_teacher_seqkd

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


def apply_scan_photocopy_skew(im: Image.Image, rng: random.Random) -> Image.Image:
    """Realistic photocopy, archival scan, and fine-angle skew degradation."""
    w, h = im.size
    arr_border = np.asarray(im, dtype=np.uint8)
    fill_v = int(np.median(np.concatenate([arr_border[0, :, 0], arr_border[-1, :, 0]])))
    fill_rgb = (fill_v, fill_v, fill_v)

    # 1. Fine-angle rotation skew (+/- 6.5 deg) — targets rotation_skew & skewed scans
    if rng.random() < 0.60:
        ang = rng.uniform(-6.5, 6.5)
        if abs(ang) > 0.35:
            im = im.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=fill_rgb)

    # 2. Ink bleed (MinFilter) or faded/broken strokes (MaxFilter)
    p_morph = rng.random()
    if p_morph < 0.16:
        im = im.filter(ImageFilter.MinFilter(size=3))
    elif p_morph < 0.28:
        im = im.filter(ImageFilter.MaxFilter(size=3))

    # 3. Low-DPI photocopy downscale-upscale blur
    if rng.random() < 0.50:
        sc = rng.uniform(0.45, 0.84)
        im = im.resize((max(12, int(w * sc)), max(16, int(h * sc))), Image.Resampling.BILINEAR)
        im = im.resize((w, h), Image.Resampling.BILINEAR)
    elif rng.random() < 0.30:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.30, 0.85)))

    # 4. Uneven photocopy illumination ramp + contrast/brightness shift + paper grain + speckles
    arr = np.asarray(im, dtype=np.float32)
    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    if rng.random() < 0.45:
        if rng.random() < 0.5:
            ramp = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(0.75, 1.0), w, dtype=np.float32)[None, :, None]
        else:
            ramp = np.linspace(rng.uniform(0.78, 1.0), rng.uniform(0.78, 1.0), h, dtype=np.float32)[:, None, None]
        arr = arr * ramp
    if rng.random() < 0.55:
        arr += np_rng.normal(0.0, rng.uniform(3.0, 14.0), size=arr.shape).astype(np.float32)
    if rng.random() < 0.35:
        # Salt-and-pepper scanner dust speckles
        mask = np_rng.random((h, w))
        speck_rate = rng.uniform(0.002, 0.012)
        arr[mask < speck_rate] = rng.uniform(0.0, 55.0)
        arr[mask > 1.0 - speck_rate * 0.6] = rng.uniform(225.0, 255.0)
    im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if rng.random() < 0.55:
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.48, 1.35))
    if rng.random() < 0.50:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.78, 1.22))

    # 5. JPEG photocopy/PDF compression artifacts
    if rng.random() < 0.40:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=rng.randint(18, 48))
        im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return im


class ScanDeskewSeqKDDataset(IterableDataset):
    """Yields (bw, x_student, x_clean_real, targets, target_lens, is_real)."""

    def __init__(
        self,
        real_bank: BinaryCropBank,
        pools: dict[int, list[int]],
        synth: EnhancedHardMiningSynth,
        buckets: list[int],
        batch_size: int,
        steps: int,
        real_ratio: float = 0.76,
        degrade_prob: float = 0.55,
        seed: int = 5163,
    ):
        super().__init__()
        self.real_bank = real_bank
        self.pools = pools
        self.synth = synth
        self.buckets = buckets
        self.batch_size = batch_size
        self.steps = steps
        self.real_ratio = real_ratio
        self.degrade_prob = degrade_prob
        self.seed = seed

    def _read_real_pair(self, idx: int, bw: int, rng: random.Random) -> tuple[np.ndarray, np.ndarray, list[int]]:
        buf_id, img_off, w, _, ids = self.real_bank.entries[idx]
        raw = np.frombuffer(
            self.real_bank.buffers[buf_id][img_off : img_off + 48 * w * 3], dtype=np.uint8
        ).reshape(48, w, 3)

        im_clean = Image.fromarray(raw, mode="RGB")
        if w > bw:
            im_clean = im_clean.resize((bw, 48), Image.Resampling.BILINEAR)
            w = bw
        clean_arr = np.asarray(im_clean, dtype=np.uint8)

        if rng.random() < self.degrade_prob:
            im_aug = apply_scan_photocopy_skew(im_clean, rng)
            if rng.random() < 0.30:
                nw = max(16, min(bw, int(round(w * rng.uniform(0.92, 1.08)))))
                if nw != w:
                    im_aug = im_aug.resize((nw, 48), Image.Resampling.BILINEAR)
                    w_aug = nw
                else:
                    w_aug = w
            else:
                w_aug = w
            aug_arr = np.asarray(im_aug, dtype=np.uint8)
        else:
            w_aug = w
            aug_arr = clean_arr

        x_clean = np.zeros((48, bw, 3), dtype=np.float32)
        x_clean[:, :w, :] = (clean_arr.astype(np.float32) / 255.0 - 0.5) / 0.5

        x_stu = np.zeros((48, bw, 3), dtype=np.float32)
        x_stu[:, :w_aug, :] = (aug_arr.astype(np.float32) / 255.0 - 0.5) / 0.5
        return x_stu.transpose(2, 0, 1), x_clean.transpose(2, 0, 1), ids

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        n_workers = wi.num_workers if wi else 1
        rng = random.Random(self.seed + wid * 9973)

        for step in range(wid, self.steps, n_workers):
            bw = self.buckets[step % len(self.buckets)]
            pool = self.pools[bw]
            xs_stu = np.zeros((self.batch_size, 3, 48, bw), dtype=np.float32)
            xs_cln = np.zeros((self.batch_size, 3, 48, bw), dtype=np.float32)
            is_real = np.zeros((self.batch_size,), dtype=np.bool_)
            t_flat: list[int] = []
            t_lens: list[int] = []
            for bi in range(self.batch_size):
                p = rng.random()
                if p < self.real_ratio:
                    idx = pool[rng.randrange(len(pool))]
                    x_s, x_c, ids = self._read_real_pair(idx, bw, rng)
                    xs_stu[bi] = x_s
                    xs_cln[bi] = x_c
                    is_real[bi] = True
                elif p < self.real_ratio + 0.10:
                    x_s, _, ids = self.synth.render_enhanced(bw, "yoruba", rng)
                    xs_stu[bi] = x_s
                elif p < self.real_ratio + 0.17:
                    x_s, _, ids = self.synth.render_enhanced(bw, "tiny_ipa_sym", rng)
                    xs_stu[bi] = x_s
                else:
                    x_s, _, ids = self.synth.render_enhanced(bw, "euro_scan", rng)
                    xs_stu[bi] = x_s
                t_flat.extend(ids)
                t_lens.append(len(ids))
            yield (
                bw,
                torch.from_numpy(xs_stu),
                torch.from_numpy(xs_cln),
                torch.tensor(t_flat, dtype=torch.long),
                torch.tensor(t_lens, dtype=torch.long),
                torch.from_numpy(is_real),
            )


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


@torch.no_grad()
def eval_scan_skew(model: nn.Module, real_val: BinaryCropBank, vocab: GraphemeVocab, device: torch.device, max_samples: int = 400) -> tuple[float, float]:
    """Deterministic photocopy + skew validation CER on held-out real crops."""
    model.eval()
    rng = random.Random(2026)
    n = min(max_samples, len(real_val.entries))
    tot_ed = tot_len = exact = 0
    bw = 640
    batch_imgs, batch_gts = [], []
    for idx in range(n):
        buf_id, img_off, w, gt_text, _ = real_val.entries[idx]
        raw = np.frombuffer(real_val.buffers[buf_id][img_off : img_off + 48 * w * 3], dtype=np.uint8).reshape(48, w, 3)
        im = Image.fromarray(raw, mode="RGB")
        if w > bw:
            im = im.resize((bw, 48), Image.Resampling.BILINEAR)
            w = bw
        im_deg = apply_scan_photocopy_skew(im, rng)
        arr = np.asarray(im_deg, dtype=np.float32)
        out = np.zeros((48, bw, 3), dtype=np.float32)
        out[:, :w, :] = (arr / 255.0 - 0.5) / 0.5
        batch_imgs.append(out.transpose(2, 0, 1))
        batch_gts.append(gt_text)
        if len(batch_imgs) == 64 or idx == n - 1:
            x = torch.from_numpy(np.stack(batch_imgs)).to(device)
            logits = model(x).argmax(dim=-1).cpu().numpy()
            for row, gt in zip(logits, batch_gts):
                pred = vocab.decode_greedy(row)
                ed = _levenshtein(pred, gt)
                tot_ed += ed
                tot_len += max(1, len(gt))
                if pred == gt:
                    exact += 1
            batch_imgs, batch_gts = [], []
    model.train()
    return tot_ed / max(1, tot_len), exact / max(1, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-hyperturbo-1c-v1.6"))
    ap.add_argument("--student-ckpt", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-hyperturbo-1c-v1.5/best_ema.pt"))
    ap.add_argument("--student-dict", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-hyperturbo-1c-v1.5/nebula_nano_dict.txt"))
    ap.add_argument("--teacher-ckpt", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-sota-v1/best_ema.pt"))
    ap.add_argument("--teacher-dict", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-sota-v1/nebula_nano_dict.txt"))
    ap.add_argument("--corpus-file", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/rust_train_corpus.txt"))
    ap.add_argument(
        "--real-shard",
        type=Path,
        action="append",
        default=[
            Path("/home/ubuntu/nebula-ocr/training/data/real_shards/docmatix_clean_train"),
            Path("/home/ubuntu/nebula-ocr/training/data/real_shards/cordv2_clean_train"),
            Path("/home/ubuntu/nebula-ocr/training/data/real_shards/olmocr_archival_train"),
        ],
    )
    ap.add_argument("--real-val-shard", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/real_shards/clean_commercial_val"))
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=160)
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seqkd-weight", type=float, default=0.35)
    ap.add_argument("--seqkd-conf", type=float, default=0.85)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5163)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_dict = args.out_dir / "nebula_nano_dict.txt"
    out_dict.write_text(args.student_dict.read_text(encoding="utf-8"), encoding="utf-8")

    vocab = GraphemeVocab(out_dict)
    t_vocab = GraphemeVocab(args.teacher_dict)
    t2s_map_cpu = build_teacher_to_student_map(t_vocab, vocab).numpy()
    print(f"[nebula-v1.6-scandeskew] Student vocab={vocab.num_classes}, Teacher vocab={t_vocab.num_classes}", flush=True)

    fonts = discover_latinext_fonts()
    corpus_lines = args.corpus_file.read_text(encoding="utf-8", errors="ignore").splitlines() if args.corpus_file.exists() else []
    synth = EnhancedHardMiningSynth(fonts, corpus_lines, vocab)

    buckets = [320, 480, 640, 240, 320, 640, 480, 320, 960, 480]
    real_bank = BinaryCropBank(args.real_shard, vocab)
    real_val = BinaryCropBank([args.real_val_shard], vocab)
    pools = real_bank.bucket_pools(buckets)

    device = torch.device("cuda:0")
    teacher = NebulaRecSOTA(num_classes=t_vocab.num_classes, d_model=256, n_layers=3).to(device)
    teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location=device, weights_only=True))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    model = NebulaRecTurbo(num_classes=vocab.num_classes, d_model=160, n_layers=2).to(device)
    model.load_state_dict(torch.load(args.student_ckpt, map_location=device, weights_only=True))
    aux_dec = AuxSemanticDecoder(vocab_size=vocab.num_classes, d_model=160, n_heads=4).to(device)
    ema_model = copy.deepcopy(model).eval()

    rc0, re0, ec0, ee0, _ = evaluate_all(ema_model, real_val, synth, vocab, device)
    sc0, se0 = eval_scan_skew(ema_model, real_val, vocab, device)
    print(
        f"  [EVAL step=0] REAL_VAL_CER={rc0*100:.2f}% (ex={re0*100:.1f}%) | "
        f"SCAN_SKEW_CER={sc0*100:.2f}% (ex={se0*100:.1f}%) | LATINEXT_CER={ec0*100:.2f}%",
        flush=True,
    )

    all_params = list(model.parameters()) + list(aux_dec.parameters())
    optim = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98), fused=True)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    ds = ScanDeskewSeqKDDataset(real_bank, pools, synth, buckets, args.batch_size, args.steps, real_ratio=0.76, degrade_prob=0.55, seed=args.seed)
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=4, persistent_workers=True)

    best_score = 0.45 * rc0 + 0.35 * sc0 + 0.20 * ec0
    best_onnx = args.out_dir / "nebula_nano_rec.onnx"
    best_pt = args.out_dir / "best_ema.pt"
    smooth_loss = 0.0
    t_start = time.perf_counter()

    for step, (bw, x_stu_cpu, x_cln_cpu, targets_cpu, target_lens_cpu, is_real_cpu) in enumerate(loader, start=1):
        cur_lr = cosine_lr(step - 1, args.steps, args.warmup_steps, args.lr)
        for pg in optim.param_groups:
            pg["lr"] = cur_lr

        bs = x_stu_cpu.shape[0]
        x_stu = x_stu_cpu.to(device, non_blocking=True)
        x_cln = x_cln_cpu.to(device, non_blocking=True)
        targets = targets_cpu.to(device, non_blocking=True)
        target_lens = target_lens_cpu.to(device, non_blocking=True)
        is_real = is_real_cpu.to(device, non_blocking=True)
        t_steps = bw // 4
        input_lengths = torch.full((bs,), t_steps, dtype=torch.long, device=device)

        target_lists: list[list[int]] = []
        off = 0
        for tl in target_lens_cpu.tolist():
            target_lists.append(targets_cpu[off : off + tl].tolist())
            off += tl

        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feat = model.forward_features(x_stu)
            logits = model.head(feat)
            aux_loss = aux_dec.compute_loss(feat, target_lists)
            with torch.no_grad():
                # Clean-Teacher -> Degraded-Student SeqKD!
                t_logits = teacher(x_cln[is_real]) if is_real.any() else None

        log_probs_full = F.log_softmax(logits.float(), dim=-1)
        ctc_gt = ctc_loss_fn(log_probs_full.transpose(0, 1), targets, input_lengths, target_lens)

        seqkd_loss = torch.tensor(0.0, device=device)
        kd_n = 0
        if t_logits is not None and t_logits.numel() > 0:
            keep_rel, kd_flat, kd_lens = decode_teacher_seqkd(t_logits, t2s_map_cpu, conf_thresh=args.seqkd_conf)
            if keep_rel:
                real_idx = torch.nonzero(is_real, as_tuple=False).squeeze(1)
                sel_idx = real_idx[torch.tensor(keep_rel, dtype=torch.long, device=device)]
                kd_lp = log_probs_full.index_select(0, sel_idx).transpose(0, 1)
                kd_in_lens = torch.full((len(keep_rel),), t_steps, dtype=torch.long, device=device)
                kd_t = torch.tensor(kd_flat, dtype=torch.long, device=device)
                kd_tl = torch.tensor(kd_lens, dtype=torch.long, device=device)
                seqkd_loss = ctc_loss_fn(kd_lp, kd_t, kd_in_lens, kd_tl)
                kd_n = len(keep_rel)

        loss = (1.0 - args.seqkd_weight) * ctc_gt + args.seqkd_weight * seqkd_loss + 0.25 * aux_loss

        loss_val = float(ctc_gt.detach())
        if math.isfinite(float(loss.detach())):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 5.0)
            optim.step()
            ema_decay = min(0.996, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.lerp_(p, 1.0 - ema_decay)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b)
            smooth_loss = loss_val if smooth_loss == 0.0 else 0.92 * smooth_loss + 0.08 * loss_val

        if step == 1 or step % 100 == 0 or step == args.steps:
            elapsed = time.perf_counter() - t_start
            sps = step / max(1e-6, elapsed)
            print(
                f"step {step:5d}/{args.steps} | w={bw:4d} bs={bs:3d} | loss={loss_val:7.4f} (ema={smooth_loss:7.4f}) "
                f"| lr={cur_lr:.2e} | {sps:.2f} steps/s | {elapsed:.1f}s [seqkd={float(seqkd_loss.detach()):.4f} n={kd_n}]",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            rc, re, ec, ee, examples = evaluate_all(ema_model, real_val, synth, vocab, device)
            sc, se = eval_scan_skew(ema_model, real_val, vocab, device)
            score = 0.45 * rc + 0.35 * sc + 0.20 * ec
            print(
                f"  [EVAL step={step}] REAL_VAL_CER={rc*100:.2f}% (ex={re*100:.1f}%) | "
                f"SCAN_SKEW_CER={sc*100:.2f}% (ex={se*100:.1f}%) | LATINEXT_CER={ec*100:.2f}%",
                flush=True,
            )
            if score < best_score:
                best_score = score
                torch.save(ema_model.state_dict(), best_pt)
                mb = export_turbo_onnx(ema_model, best_onnx)
                print(
                    f"  [EXPORT] New best (score={best_score*100:.2f}%)! Saved {best_onnx} ({mb:.2f} MB FP32)",
                    flush=True,
                )

    elapsed = time.perf_counter() - t_start
    print(f"[nebula-v1.6-scandeskew] DONE in {elapsed:.1f}s | best_score={best_score*100:.2f}% | out={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

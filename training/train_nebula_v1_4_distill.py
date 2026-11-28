#!/usr/bin/env python3
"""NebulaRecHyperTurbo v1.4-Distill-SOTA (`exp13`) — Online Logit+CTC Distillation from v1.0-SOTA (1.29% Real CER).

Goal: Combine v1.0-SOTA's 1.29% Real Val CER with v1.3-LatinExt's 0.82% Yoruba/IPA/Afrikaans CER
inside our blazing-fast 0.68M / 2.72 MB / 2.19ms/line Strict 1C/1T CPU HyperTurbo architecture (0.00ms delta!).

Design (100% Clean Commercial Enterprise IP ONLY):
  - Student warm-start: `models/nebula-hyperturbo-1c-v1.3/best_ema.pt` (332 classes, 0.68M, 2.72 MB)
  - Frozen Teacher:     `models/nebula-sota-v1/best_ema.pt` (NebulaRecSOTA 4.3M, 298 classes, 1.29% Real Val CER)
  - Data mix:           76% Real clean commercial crops (DocMatix + CORD-v2 + olmOCR archival, with mild scan aug)
                        + 10% Synthetic Yoruba/Pan-African Latin-Extended
                        + 9%  Synthetic European/Afrikaans Diacritics + Photocopy/Thin-Stroke/Low-DPI scans
                        + 5%  Synthetic Dictionary IPA + Tiny-Text crops
  - Losses:             CTC Loss (all 332 classes)
                        + 0.35 * Frame-Level KL Logit Distillation (T=2.0, on real crops via exact 298->332 class map)
                        + 0.25 * Aux Semantic Decoder CE (discarded at export -> 0ms runtime)
"""

from __future__ import annotations

import argparse
import copy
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
    LatinExtSynthGenerator,
    discover_latinext_fonts,
    evaluate_all,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


class DistillMixedDataset(IterableDataset):
    """Yields (bucket_w, x [B,3,48,W], targets, target_lens, is_real [B]) with mild real-scan aug."""

    def __init__(
        self,
        real_bank: BinaryCropBank,
        pools: dict[int, list[int]],
        synth: LatinExtSynthGenerator,
        buckets: list[int],
        batch_size: int,
        steps: int,
        real_ratio: float = 0.76,
        seed: int = 4099,
    ):
        super().__init__()
        self.real_bank = real_bank
        self.pools = pools
        self.synth = synth
        self.buckets = buckets
        self.batch_size = batch_size
        self.steps = steps
        self.real_ratio = real_ratio
        self.seed = seed

    def _read_real(self, idx: int, bw: int, rng: random.Random) -> tuple[np.ndarray, list[int]]:
        buf_id, img_off, w, _, ids = self.real_bank.entries[idx]
        raw = np.frombuffer(
            self.real_bank.buffers[buf_id][img_off : img_off + 48 * w * 3], dtype=np.uint8
        ).reshape(48, w, 3)

        # Mild real-crop scan augmentation (28% of real samples)
        if w > bw or rng.random() < 0.28:
            im = Image.fromarray(raw, mode="RGB")
            if w > bw:
                im = im.resize((bw, 48), Image.Resampling.BILINEAR)
                w = bw
            elif rng.random() < 0.35:
                # Subtle horizontal stretch/compression (+/-6%)
                nw = max(16, min(bw, int(round(w * rng.uniform(0.94, 1.06)))))
                if nw != w:
                    im = im.resize((nw, 48), Image.Resampling.BILINEAR)
                    w = nw
            if rng.random() < 0.40:
                im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.84, 1.18))
            if rng.random() < 0.40:
                im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.88, 1.12))
            if rng.random() < 0.18:
                im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.20, 0.55)))
            raw = np.asarray(im, dtype=np.uint8)

        out = np.zeros((48, bw, 3), dtype=np.float32)
        out[:, :w, :] = (raw.astype(np.float32) / 255.0 - 0.5) / 0.5
        return out.transpose(2, 0, 1), ids

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        n_workers = wi.num_workers if wi else 1
        rng = random.Random(self.seed + wid * 9973)

        for step in range(wid, self.steps, n_workers):
            bw = self.buckets[step % len(self.buckets)]
            pool = self.pools[bw]
            xs = np.zeros((self.batch_size, 3, 48, bw), dtype=np.float32)
            is_real = np.zeros((self.batch_size,), dtype=np.bool_)
            t_flat: list[int] = []
            t_lens: list[int] = []
            for bi in range(self.batch_size):
                p = rng.random()
                if p < self.real_ratio:
                    idx = pool[rng.randrange(len(pool))]
                    x, ids = self._read_real(idx, bw, rng)
                    is_real[bi] = True
                elif p < self.real_ratio + 0.10:
                    x, _, ids = self.synth.render_sample(bw, "yoruba", rng)
                elif p < self.real_ratio + 0.19:
                    x, _, ids = self.synth.render_sample(bw, "euro_scan", rng)
                else:
                    x, _, ids = self.synth.render_sample(bw, "ipa", rng)
                xs[bi] = x
                t_flat.extend(ids)
                t_lens.append(len(ids))
            yield (
                bw,
                torch.from_numpy(xs),
                torch.tensor(t_flat, dtype=torch.long),
                torch.tensor(t_lens, dtype=torch.long),
                torch.from_numpy(is_real),
            )


def build_teacher_to_student_map(teacher_vocab: GraphemeVocab, student_vocab: GraphemeVocab) -> torch.Tensor:
    idx_map = []
    for tid, ch in enumerate(teacher_vocab.id_to_char):
        if tid == 0:
            idx_map.append(0)
        else:
            sid = student_vocab.char_to_id.get(ch)
            assert sid is not None, f"Teacher token {ch!r} missing from student vocab!"
            idx_map.append(sid)
    return torch.tensor(idx_map, dtype=torch.long)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-hyperturbo-1c-v1.4"))
    ap.add_argument("--student-ckpt", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-hyperturbo-1c-v1.3/best_ema.pt"))
    ap.add_argument("--student-dict", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-hyperturbo-1c-v1.3/nebula_nano_dict.txt"))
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
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=160)
    ap.add_argument("--lr", type=float, default=4.0e-4)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--kl-weight", type=float, default=0.35)
    ap.add_argument("--kl-temp", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=4099)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_dict = args.out_dir / "nebula_nano_dict.txt"
    out_dict.write_text(args.student_dict.read_text(encoding="utf-8"), encoding="utf-8")

    vocab = GraphemeVocab(out_dict)
    t_vocab = GraphemeVocab(args.teacher_dict)
    t2s_map = build_teacher_to_student_map(t_vocab, vocab)
    print(f"[nebula-v1.4] Student vocab={vocab.num_classes}, Teacher vocab={t_vocab.num_classes} (exact 1:1 map)", flush=True)

    fonts = discover_latinext_fonts()
    corpus_lines = args.corpus_file.read_text(encoding="utf-8", errors="ignore").splitlines() if args.corpus_file.exists() else []
    synth = LatinExtSynthGenerator(fonts, corpus_lines, vocab)

    buckets = [320, 480, 640, 240, 320, 640, 480, 320, 960, 480]
    real_bank = BinaryCropBank(args.real_shard, vocab)
    real_val = BinaryCropBank([args.real_val_shard], vocab)
    pools = real_bank.bucket_pools(buckets)

    device = torch.device("cuda:0")
    t2s_map = t2s_map.to(device)

    # Load frozen 1.29% Real Val CER teacher (`v1.0-SOTA`)
    teacher = NebulaRecSOTA(num_classes=t_vocab.num_classes, d_model=256, n_layers=3).to(device)
    teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location=device, weights_only=True))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[nebula-v1.4] Loaded frozen v1.0-SOTA Teacher ({sum(p.numel() for p in teacher.parameters()):,} params)", flush=True)

    # Warm-start student from v1.3-LatinExt (0.82% Latin-Ext CER, 332 classes, 2.72 MB)
    model = NebulaRecTurbo(num_classes=vocab.num_classes, d_model=160, n_layers=2).to(device)
    model.load_state_dict(torch.load(args.student_ckpt, map_location=device, weights_only=True))
    aux_dec = AuxSemanticDecoder(vocab_size=vocab.num_classes, d_model=160, n_heads=4).to(device)
    ema_model = copy.deepcopy(model).eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[nebula-v1.4] Model params={n_params:,} (~{n_params*4/1e6:.2f} MB FP32, 0.00ms delta!)", flush=True)

    rc0, re0, ec0, ee0, _ = evaluate_all(ema_model, real_val, synth, vocab, device)
    print(f"  [EVAL step=0] REAL_VAL_CER={rc0*100:.2f}% (exact={re0*100:.2f}%) | LATINEXT_VAL_CER={ec0*100:.2f}% (exact={ee0*100:.2f}%)", flush=True)

    all_params = list(model.parameters()) + list(aux_dec.parameters())
    optim = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98), fused=True)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    ds = DistillMixedDataset(real_bank, pools, synth, buckets, args.batch_size, args.steps, real_ratio=0.76, seed=args.seed)
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=4, persistent_workers=True)

    best_score = float("inf")
    best_onnx = args.out_dir / "nebula_nano_rec.onnx"
    best_pt = args.out_dir / "best_ema.pt"
    smooth_loss = 0.0
    t_start = time.perf_counter()
    T = float(args.kl_temp)

    for step, (bw, x_cpu, targets_cpu, target_lens_cpu, is_real_cpu) in enumerate(loader, start=1):
        cur_lr = cosine_lr(step - 1, args.steps, args.warmup_steps, args.lr)
        for pg in optim.param_groups:
            pg["lr"] = cur_lr

        bs = x_cpu.shape[0]
        x = x_cpu.to(device, non_blocking=True)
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
            feat = model.forward_features(x)
            logits = model.head(feat)
            aux_loss = aux_dec.compute_loss(feat, target_lists)
            with torch.no_grad():
                t_logits = teacher(x[is_real]) if is_real.any() else None

        log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        ctc_loss = ctc_loss_fn(log_probs, targets, input_lengths, target_lens)

        if t_logits is not None and t_logits.numel() > 0:
            s_sub = logits[is_real].float().index_select(dim=-1, index=t2s_map)
            t_prob = F.softmax(t_logits.float() / T, dim=-1)
            s_logp = F.log_softmax(s_sub / T, dim=-1)
            kl_loss = (F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1).mean()) * (T * T)
        else:
            kl_loss = torch.tensor(0.0, device=device)

        loss = ctc_loss + args.kl_weight * kl_loss + 0.25 * aux_loss

        loss_val = float(ctc_loss.detach())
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
                f"| lr={cur_lr:.2e} | {sps:.2f} steps/s | {elapsed:.1f}s [kl={float(kl_loss.detach()):.4f}]",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            rc, re, ec, ee, examples = evaluate_all(ema_model, real_val, synth, vocab, device)
            # Prioritize driving Real Val CER toward v1.0-SOTA (<= 1.30%) while keeping LatinExt <= 1.2%
            score = 0.72 * rc + 0.28 * ec
            print(
                f"  [EVAL step={step}] REAL_VAL_CER={rc*100:.2f}% (exact={re*100:.2f}%) | "
                f"LATINEXT_VAL_CER={ec*100:.2f}% (exact={ee*100:.2f}%)",
                flush=True,
            )
            for tag, gt, pred in examples:
                print(f"    [{tag:9s}] GT  : {gt}", flush=True)
                print(f"    [{tag:9s}] PRED: {pred}", flush=True)
            if score < best_score:
                best_score = score
                torch.save(ema_model.state_dict(), best_pt)
                mb = export_turbo_onnx(ema_model, best_onnx)
                print(
                    f"  [EXPORT] New best (score={best_score*100:.2f}%)! Saved {best_onnx} ({mb:.2f} MB FP32)",
                    flush=True,
                )

    elapsed = time.perf_counter() - t_start
    print(f"[nebula-v1.4] DONE in {elapsed:.1f}s | best_score={best_score*100:.2f}% | out={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

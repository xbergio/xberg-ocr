#!/usr/bin/env python3
"""NebulaRecHyperTurbo v1.5-SeqKD-SOTA (`exp14`) — Sequence-Level Knowledge Distillation + Double-Diacritic/Tiny-IPA Hard Mining.

Scientific upgrade over `exp13` (`v1.4` frame-level KL):
  - Frame-level KL smears CTC spikes when 3-layer d=256 teacher (`v1.0-SOTA`, 1.35% Real CER) and
    2-layer d=160 student (`v1.3-LatinExt`, 0.68M / 2.72 MB) emit characters 1 frame apart.
  - Sequence-Level Knowledge Distillation (SeqKD, Kim & Rush 2016) uses the frozen `v1.0-SOTA`
    teacher's high-confidence greedy-decoded token sequences (`p_conf >= 0.85`) as shift-invariant
    CTC distillation targets alongside ground truth:
        L = 0.65 * CTC(student, y_gt) + 0.35 * CTC(student_real, y_teacher) + 0.25 * AuxCE
  - Zero CTC peak smearing, 0.00ms runtime latency delta, identical 2.72 MB 332-class ONNX!
  - Enhanced 26% hard-mining synthetic stream (100% Clean Commercial OFL fonts):
      * 12% Double-stacked Yoruba diacritics (`ẹ̀, ẹ́, ọ̀, ọ́, Ẹ̀, Ẹ́, Ọ̀, Ọ́, ṣ, Ṣ, ń, ǹ`) with crisp + light-scan crops
      * 8%  Tiny-text dictionary IPA + Unicode technical symbols (`√`, `→`, `±`, `×`, `≤`, `≥`, `°`, `µ`, `ˈ`, `ə`)
      * 6%  European/Afrikaans degraded scans (`ê`, `ë`, `ä`, `ö`, `ü`, `ß`, `ç`, `ñ`)
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, IterableDataset

from train_nebula_sota import BinaryCropBank, NebulaRecSOTA, cosine_lr
from train_nebula_turbo import AuxSemanticDecoder, NebulaRecTurbo, export_turbo_onnx
from train_nebula_v1_3_latinext import (
    GraphemeVocab,
    LatinExtSynthGenerator,
    discover_latinext_fonts,
    evaluate_all,
)
from train_nebula_v1_4_distill import build_teacher_to_student_map

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


RICH_YORUBA_WORDS = [
    "sílẹ̀", "kẹ̀rẹ̀kẹ̀rẹ̀", "afẹ́fẹ́", "fọkàn", "Fọkàn", "ẹsẹ̀", "rẹ", "àwòrán", "ìwé",
    "padà", "rọgbọ", "ṣe", "Ṣe", "wọ", "dáadáa", "sókè", "fojú", "ìmúniláradá", "agbára",
    "sínú", "èrò", "inú", "dúró", "lórí", "ọkàn", "Ọkàn", "ọ̀rọ̀", "Ọ̀rọ̀", "ọ̀pọ̀lọpọ̀",
    "ẹ̀kọ́", "Ẹ̀kọ́", "ẹ̀dá", "Ẹ̀dá", "ẹ̀sìn", "ọmọ", "Ọmọ", "ọjọ́", "Ọjọ́", "ọ̀sán",
    "ọ̀run", "ọ̀tọ̀", "ẹ̀rọ", "ẹ̀gbẹ́", "ẹ̀jẹ̀", "ẹ̀bùn", "ẹ̀mí", "ẹ̀rín", "ẹ̀sọ́", "ẹ̀wọ̀n",
    "ọ̀fẹ́", "ọ̀gá", "ọ̀kan", "ọ̀na", "ọ̀nà", "ọ̀pẹ́", "ọ̀rẹ́", "ọ̀ṣẹ̀", "ọ̀tún", "ọ̀wọ́",
    "ṣùgbọ́n", "Ṣùgbọ́n", "ṣáájú", "ṣeéṣe", "ṣíṣe", "ṣọ́ra", "ṣubú", "gbọ́dọ̀", "kọ́kọ́",
    "lẹ́yìn", "lẹ́ẹ̀kan", "nígbà", "pẹ̀lú", "Pẹ̀lú", "tẹ̀síwájú", "yẹ̀wò", "bẹ̀rẹ̀", "Bẹ̀rẹ̀",
    "fẹ́ràn", "jẹ́jẹ́", "kẹ́kọ̀ọ́", "mọ̀ọ́mọ̀", "rẹ̀wẹ̀sì", "tọ́jú", "wọ̀nyí", "àwọn", "Àwọn",
    "kó", "sì", "máa", "ní", "bí", "ń", "ǹjẹ́", "Ǹjẹ́", "pé", "lè", "mú", "wá", "àti",
    "jáde", "yàwòrán", "ara", "wò", "ó", "o", "é", "sí", "ti", "fún", "láti", "nínú",
]

SYMBOL_AND_TINY_TEMPLATES = [
    "√ Distributed offsetting receipts",
    "√ Net operating surplus (deficit)",
    "√ Capital transfers and grants",
    "√ Cash flows from operating activities",
    "√ Total liabilities and equity",
    "tell A and B apart → APART",
    "look something up → LOOK",
    "see also → APPENDIX B",
    "turn down → REJECT, REFUSE",
    "temperament /ˈtemprəmənt/ noun [C,U] a person's nature",
    "temporarily /ˈtemprərəli/ adv. for a limited period",
    "temperature /ˈtemprətʃə/ noun [C,U] degree of heat",
    "contemporary /kənˈtemprəri/ adj. belonging to the present",
    "vulnerability /ˌvʌlnərəˈbɪləti/ noun [U,C] weakness",
    "administration /ədˌmɪnɪˈstreɪʃn/ noun [U] management",
    "interpretation /ɪnˌtɜːprəˈteɪʃn/ noun [C,U] explanation",
    "characteristic /ˌkærəktəˈrɪstɪk/ adj. typical feature",
    "approximately /əˈprɒksɪmətli/ adv. about, nearly",
    "representative /ˌreprɪˈzentətɪv/ noun [C] delegate",
    "± 0.05 µM | T ≤ 37.5°C | p < 0.001 × 10³",
    "Section §4.2 — Mean ± SD (n ≥ 120) • Note",
    "ΔG = −12.4 ± 0.3 kcal/mol → K_d ≤ 4.5 µM",
    "A → B (p ≤ 0.01) | B ← C (r ≥ 0.85)",
]


class EnhancedHardMiningSynth(LatinExtSynthGenerator):
    """Extends LatinExtSynthGenerator with rich double-diacritic Yoruba & tiny-font IPA/symbols."""

    def _sample_rich_yoruba(self, max_chars: int, rng: random.Random) -> str:
        n_words = rng.randint(4, 13)
        parts = []
        for wi in range(n_words):
            w = rng.choice(RICH_YORUBA_WORDS)
            if wi == 0 and rng.random() < 0.45:
                w = w[0].upper() + w[1:]
            elif rng.random() < 0.12:
                w = w[0].upper() + w[1:]
            if rng.random() < 0.16:
                w = w + rng.choice([",", ".", ";", ":", "?"])
            parts.append(w)
        s = unicodedata.normalize("NFC", " ".join(parts)).strip()
        if len(s) > max_chars:
            s = s[:max_chars].rsplit(" ", 1)[0].strip() or s[:max_chars]
        return s

    def _sample_tiny_symbol_ipa(self, max_chars: int, rng: random.Random) -> str:
        if rng.random() < 0.55:
            s = rng.choice(SYMBOL_AND_TINY_TEMPLATES)
            if rng.random() < 0.35:
                # Randomize numbers or prefix checkmark/arrow
                sym = rng.choice(["√ ", "→ ", "• ", "§", ""])
                if not s.startswith(("√", "→", "•")):
                    s = sym + s
        else:
            s = self._sample_text("ipa", max_chars, rng).replace("->", "→")
        s = unicodedata.normalize("NFC", s).strip()
        if len(s) > max_chars:
            s = s[:max_chars].rsplit(" ", 1)[0].strip() or s[:max_chars]
        return s

    def render_enhanced(self, bw: int, mode: str, rng: random.Random) -> tuple[np.ndarray, str, list[int]]:
        if mode == "euro_scan":
            return self.render_sample(bw, "euro_scan", rng)

        max_chars = max(10, int(bw / 10))
        if mode == "yoruba":
            text = self._sample_rich_yoruba(max_chars, rng)
            fsize = rng.randint(15, 28)
        else:  # tiny_ipa_sym
            text = self._sample_tiny_symbol_ipa(max_chars, rng)
            fsize = rng.randint(11, 21)

        ids = self.vocab.encode(text)
        if not ids:
            text = "sílẹ̀ kẹ̀rẹ̀kẹ̀rẹ̀"
            ids = self.vocab.encode(text)

        font_path = rng.choice(self.fonts)
        font = self._get_font(font_path, fsize)

        bg_v = rng.randint(232, 255)
        fg_v = rng.randint(0, 62)
        tmp = Image.new("RGB", (max(bw + 96, 760), 84), (bg_v, bg_v, bg_v))
        draw = ImageDraw.Draw(tmp)
        try:
            bbox = draw.textbbox((12, 18), text, font=font)
        except Exception:
            bbox = (12, 18, 12 + len(text) * fsize // 2, 18 + fsize)
        tw = max(8, bbox[2] - bbox[0])
        th = max(8, bbox[3] - bbox[1])
        pad_x = rng.randint(2, 9)
        pad_y = rng.randint(2, 8)
        canvas = Image.new("RGB", (tw + 2 * pad_x, th + 2 * pad_y), (bg_v, bg_v, bg_v))
        cdraw = ImageDraw.Draw(canvas)
        cdraw.text((pad_x - bbox[0] + 12, pad_y - bbox[1] + 18), text, font=font, fill=(fg_v, fg_v, fg_v))

        # Preserve crisp double-stacked diacritics on 45% of crops; apply realistic light scan aug on 55%
        if rng.random() < 0.55:
            if rng.random() < 0.45:
                sc = rng.uniform(0.68, 0.94)
                cw, ch = canvas.size
                canvas = canvas.resize((max(8, int(cw * sc)), max(8, int(ch * sc))), Image.Resampling.BILINEAR)
                canvas = canvas.resize((cw, ch), Image.Resampling.BILINEAR)
            if rng.random() < 0.35:
                canvas = canvas.rotate(rng.uniform(-1.0, 1.0), resample=Image.Resampling.BILINEAR, fillcolor=(bg_v, bg_v, bg_v))
            if rng.random() < 0.25:
                canvas = canvas.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.55)))
            arr = np.asarray(canvas, dtype=np.float32)
            if rng.random() < 0.45:
                arr += np.random.default_rng(rng.randrange(1 << 30)).normal(0.0, rng.uniform(2.0, 9.0), size=arr.shape)
            canvas = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
            if rng.random() < 0.40:
                canvas = ImageEnhance.Contrast(canvas).enhance(rng.uniform(0.78, 1.25))

        cw, ch = canvas.size
        nh = 48
        nw = max(16, min(bw, int(round(cw * (nh / max(1, ch))))))
        canvas = canvas.resize((nw, nh), Image.Resampling.BILINEAR)
        out = np.zeros((48, bw, 3), dtype=np.float32)
        out[:, :nw, :] = (np.asarray(canvas, dtype=np.float32) / 255.0 - 0.5) / 0.5
        return out.transpose(2, 0, 1), text, ids


class SeqKDMixedDataset(IterableDataset):
    """Yields (bucket_w, x [B,3,48,W], targets, target_lens, is_real [B])."""

    def __init__(
        self,
        real_bank: BinaryCropBank,
        pools: dict[int, list[int]],
        synth: EnhancedHardMiningSynth,
        buckets: list[int],
        batch_size: int,
        steps: int,
        real_ratio: float = 0.74,
        seed: int = 5153,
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

        if w > bw or rng.random() < 0.25:
            im = Image.fromarray(raw, mode="RGB")
            if w > bw:
                im = im.resize((bw, 48), Image.Resampling.BILINEAR)
                w = bw
            elif rng.random() < 0.35:
                nw = max(16, min(bw, int(round(w * rng.uniform(0.94, 1.06)))))
                if nw != w:
                    im = im.resize((nw, 48), Image.Resampling.BILINEAR)
                    w = nw
            if rng.random() < 0.35:
                im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.85, 1.18))
            if rng.random() < 0.35:
                im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.90, 1.12))
            if rng.random() < 0.15:
                im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.20, 0.50)))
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
                elif p < self.real_ratio + 0.12:
                    x, _, ids = self.synth.render_enhanced(bw, "yoruba", rng)
                elif p < self.real_ratio + 0.20:
                    x, _, ids = self.synth.render_enhanced(bw, "tiny_ipa_sym", rng)
                else:
                    x, _, ids = self.synth.render_enhanced(bw, "euro_scan", rng)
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


@torch.no_grad()
def decode_teacher_seqkd(
    t_logits: torch.Tensor,
    t2s_map_cpu: np.ndarray,
    conf_thresh: float = 0.85,
) -> tuple[list[int], list[int], list[int]]:
    """Greedy-decode frozen teacher CTC logits into confidence-gated student-vocab target sequences."""
    probs = F.softmax(t_logits.float(), dim=-1)
    max_p, argmax = probs.max(dim=-1)  # [N, T]
    argmax_np = argmax.cpu().numpy()
    max_p_np = max_p.cpu().numpy()

    keep_indices: list[int] = []
    kd_flat: list[int] = []
    kd_lens: list[int] = []
    T = argmax_np.shape[1]

    for i in range(argmax_np.shape[0]):
        seq: list[int] = []
        confs: list[float] = []
        prev = -1
        row_ids = argmax_np[i]
        row_p = max_p_np[i]
        for t in range(T):
            tid = int(row_ids[t])
            if tid != 0 and tid != prev:
                seq.append(int(t2s_map_cpu[tid]))
                confs.append(float(row_p[t]))
            prev = tid
        if seq and len(seq) < T - 2 and (sum(confs) / len(confs)) >= conf_thresh:
            keep_indices.append(i)
            kd_flat.extend(seq)
            kd_lens.append(len(seq))

    return keep_indices, kd_flat, kd_lens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-hyperturbo-1c-v1.5"))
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
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=160)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seqkd-weight", type=float, default=0.35)
    ap.add_argument("--seqkd-conf", type=float, default=0.85)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5153)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_dict = args.out_dir / "nebula_nano_dict.txt"
    out_dict.write_text(args.student_dict.read_text(encoding="utf-8"), encoding="utf-8")

    vocab = GraphemeVocab(out_dict)
    t_vocab = GraphemeVocab(args.teacher_dict)
    t2s_map_cpu = build_teacher_to_student_map(t_vocab, vocab).numpy()
    print(f"[nebula-v1.5-seqkd] Student vocab={vocab.num_classes}, Teacher vocab={t_vocab.num_classes} (SeqKD CTC)", flush=True)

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
    print(f"[nebula-v1.5-seqkd] Loaded frozen v1.0-SOTA Teacher ({sum(p.numel() for p in teacher.parameters()):,} params)", flush=True)

    model = NebulaRecTurbo(num_classes=vocab.num_classes, d_model=160, n_layers=2).to(device)
    model.load_state_dict(torch.load(args.student_ckpt, map_location=device, weights_only=True))
    aux_dec = AuxSemanticDecoder(vocab_size=vocab.num_classes, d_model=160, n_heads=4).to(device)
    ema_model = copy.deepcopy(model).eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[nebula-v1.5-seqkd] Student params={n_params:,} (~{n_params*4/1e6:.2f} MB FP32, 0.00ms delta!)", flush=True)

    rc0, re0, ec0, ee0, _ = evaluate_all(ema_model, real_val, synth, vocab, device)
    print(f"  [EVAL step=0] REAL_VAL_CER={rc0*100:.2f}% (exact={re0*100:.2f}%) | LATINEXT_VAL_CER={ec0*100:.2f}% (exact={ee0*100:.2f}%)", flush=True)

    all_params = list(model.parameters()) + list(aux_dec.parameters())
    optim = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98), fused=True)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    ds = SeqKDMixedDataset(real_bank, pools, synth, buckets, args.batch_size, args.steps, real_ratio=0.74, seed=args.seed)
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=4, persistent_workers=True)

    best_score = float("inf")
    best_onnx = args.out_dir / "nebula_nano_rec.onnx"
    best_pt = args.out_dir / "best_ema.pt"
    smooth_loss = 0.0
    t_start = time.perf_counter()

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

        log_probs_full = F.log_softmax(logits.float(), dim=-1)  # [B, T, C]
        ctc_gt = ctc_loss_fn(log_probs_full.transpose(0, 1), targets, input_lengths, target_lens)

        # Shift-invariant Sequence-Level KD (CTC on high-confidence v1.0-SOTA decoded sequences)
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
    print(f"[nebula-v1.5-seqkd] DONE in {elapsed:.1f}s | best_score={best_score*100:.2f}% | out={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

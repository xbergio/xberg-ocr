#!/usr/bin/env python3
"""Prepare clean, aligned multi-source cache for NebulaTSR-v4-MTP (`exp24`).

Combines:
  1. `nvidia/Synthetic-Tables-V1` (all 20 shards): Exact GT HTML structure (colspan/rowspan/thead/tbody)
     + `SLANet+` (exact `pad_postnorm_rgb` 488x488) aligned cell boxes when cell counts match.
  2. Real document tables from `layout_v3_distill` (`train_v3.jsonl` + `val_v3.jsonl`, class=21):
     Clean real crops (`docvqa`, `docmatix`, `cordv2`, `olmocr_*`, `synth_table_clean`, etc.)
     distilled with `SLANet+` on CLEAN crops (student sees heavy archival/skew degradation!).

Saves compact cache under `/home/ubuntu/nebula-ocr/training/data/tsr_v4_cache/`:
  - `images/{train,val}/<id>.jpg` (aspect-preserved crop, max_side <= 512, JPEG Q=93)
  - `train.pt` and `val.pt`: list of dicts `{id, src, img, w, h, toks, cell_boxes, has_boxes, is_gt_html}`
"""

from __future__ import annotations

import io
import json
import random
import tarfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from train_nebula_tsr_looped import html_to_slanet_tokens, load_slanet_vocab

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_slanet_pad(img: Image.Image, target: int = 488) -> np.ndarray:
    """Exact Paddle SLANet+ preprocessing: aspect-ratio resize max_side=488 -> ImageNet norm -> 0-pad."""
    w, h = img.size
    sc = float(target) / max(w, h)
    nw = max(1, min(target, int(round(w * sc))))
    nh = max(1, min(target, int(round(h * sc))))
    r = img.resize((nw, nh), Image.Resampling.BILINEAR)
    arr = (np.asarray(r, dtype=np.float32) / 255.0 - MEAN) / STD
    out = np.zeros((3, target, target), dtype=np.float32)
    out[:, :nh, :nw] = arr.transpose(2, 0, 1)
    return out


def canonicalize_slanet_seq(
    toks: list[int],
    boxes: np.ndarray,
    tok2id: dict[str, int],
    max_len: int = 440,
) -> tuple[list[int], list[np.ndarray]] | None:
    """Extract canonical HTML tokens (wrapping bare <tr> in <tbody>) + per-cell 8-coord boxes."""
    if 49 in toks:
        toks = toks[: toks.index(49) + 1]
    else:
        return None
    if len(toks) < 6 or len(toks) > max_len:
        return None

    td_id = tok2id["<td></td>"]
    td_open = tok2id["<td"]
    tbody_o = tok2id["<tbody>"]
    tbody_c = tok2id["</tbody>"]
    thead_o = tok2id["<thead>"]

    cell_boxes = [np.clip(boxes[i], 0.0, 1.0).astype(np.float32) for i, t in enumerate(toks) if t in (td_id, td_open)]
    if len(cell_boxes) < 2:
        return None

    if tbody_o not in toks and thead_o not in toks:
        toks = [tbody_o] + toks[:-1] + [tbody_c, 49]
        if len(toks) > max_len:
            return None
    return toks, cell_boxes


def run_slanet_batched(
    sess: ort.InferenceSession,
    images: list[Image.Image],
    batch_size: int = 32,
) -> tuple[list[list[int]], list[np.ndarray]]:
    all_toks: list[list[int]] = []
    all_boxes: list[np.ndarray] = []
    for i in range(0, len(images), batch_size):
        chunk = images[i : i + batch_size]
        x = np.stack([preprocess_slanet_pad(im) for im in chunk], axis=0)
        b_out, l_out = sess.run(None, {"x": x})
        ids = l_out.argmax(axis=-1)
        for j in range(len(chunk)):
            all_toks.append(ids[j].tolist())
            all_boxes.append(b_out[j])
    return all_toks, all_boxes


def save_crop(im: Image.Image, path: Path) -> tuple[int, int]:
    w, h = im.size
    if max(w, h) > 512:
        sc = 512.0 / max(w, h)
        im = im.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.BILINEAR)
        w, h = im.size
    im.save(path, format="JPEG", quality=93)
    return w, h


def main():
    t0 = time.perf_counter()
    out_dir = Path("/home/ubuntu/nebula-ocr/training/data/tsr_v4_cache")
    (out_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "images" / "val").mkdir(parents=True, exist_ok=True)

    dict_path = Path("/home/ubuntu/nebula-ocr/models/layout/table_structure_dict_ch.txt")
    slanet_path = Path("/home/ubuntu/nebula-ocr/models/layout/slanet_plus.onnx")
    vocab, tok2id = load_slanet_vocab(dict_path)
    td_id, td_open = tok2id["<td></td>"], tok2id["<td"]

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(slanet_path), opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print(f"[prep] Loaded SLANet+ on {sess.get_providers()[0]}", flush=True)

    train_records: list[dict] = []
    val_records: list[dict] = []

    # -------------------------------------------------------------------------
    # 1. nvidia/Synthetic-Tables-V1 (all 20 tar shards) — EXACT GT HTML + aligned boxes
    # -------------------------------------------------------------------------
    synth_dir = Path("/home/ubuntu/nebula-ocr/training/data/nvidia_phase5/Synthetic-Tables-V1/data/tables")
    tars = sorted(synth_dir.glob("*.tar"))
    print(f"[prep] Scanning {len(tars)} Synthetic-Tables-V1 shards...", flush=True)

    synth_raw: list[tuple[str, Image.Image, list[int]]] = []
    for ti_shard, tp in enumerate(tars):
        with tarfile.open(tp, "r") as tf:
            members = {m.name: m for m in tf.getmembers()}
            for name, m in members.items():
                if not name.endswith(".json"):
                    continue
                stem = name[:-5]
                img_m = members.get(stem + ".png") or members.get(stem + ".jpg")
                if img_m is None:
                    continue
                meta = json.loads(tf.extractfile(m).read())
                htmls = meta.get("table_html") or []
                boxes = meta.get("block_boxes") or []
                classes = meta.get("block_classes") or []
                t_indices = meta.get("block_table_indices") or []
                if not htmls:
                    continue
                img_bytes = tf.extractfile(img_m).read()
                im = None
                seen_ti = set()
                for b, c, t_idx in zip(boxes, classes, t_indices):
                    if c != "Table" or t_idx is None or t_idx in seen_ti or t_idx >= len(htmls):
                        continue
                    seen_ti.add(t_idx)
                    toks = html_to_slanet_tokens(htmls[t_idx], tok2id, max_len=440)
                    if len(toks) < 6 or len(toks) >= 438:
                        continue
                    n_cells = sum(1 for t in toks if t in (td_id, td_open))
                    if n_cells < 2:
                        continue
                    if im is None:
                        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    w, h = im.size
                    x1 = max(0, int(b[0]) - 6)
                    y1 = max(0, int(b[1]) - 6)
                    x2 = min(w, int(b[2]) + 6)
                    y2 = min(h, int(b[3]) + 6)
                    if x2 - x1 < 40 or y2 - y1 < 28:
                        continue
                    crop = im.crop((x1, y1, x2, y2))
                    rid = f"st_{ti_shard:02d}_{stem.replace('/', '_')}_t{t_idx}"
                    synth_raw.append((rid, crop, toks))
        if (ti_shard + 1) % 5 == 0 or ti_shard == len(tars) - 1:
            print(f"  shard {ti_shard+1}/{len(tars)} -> {len(synth_raw)} tables extracted ({time.perf_counter()-t0:.1f}s)", flush=True)

    rng = random.Random(42)
    rng.shuffle(synth_raw)
    n_sval = min(400, max(120, int(0.04 * len(synth_raw))))

    print(f"[prep] Running SLANet+ GPU teacher on {len(synth_raw)} Synthetic-Tables-V1 crops...", flush=True)
    t_tea = time.perf_counter()
    s_toks_pred, s_boxes_pred = run_slanet_batched(sess, [x[1] for x in synth_raw], batch_size=32)
    print(f"[prep] SLANet+ finished {len(synth_raw)} tables in {time.perf_counter()-t_tea:.1f}s", flush=True)

    aligned_cnt = 0
    for idx, ((rid, crop, gt_toks), pr_toks, pr_boxes) in enumerate(zip(synth_raw, s_toks_pred, s_boxes_pred)):
        split = "val" if idx < n_sval else "train"
        img_rel = f"images/{split}/{rid}.jpg"
        w, h = save_crop(crop, out_dir / img_rel)

        gt_n_cells = sum(1 for t in gt_toks if t in (td_id, td_open))
        pr_end = pr_toks.index(49) + 1 if 49 in pr_toks else len(pr_toks)
        pr_cut = pr_toks[:pr_end]
        pr_cell_boxes = [
            np.clip(pr_boxes[i], 0.0, 1.0).astype(np.float32)
            for i, t in enumerate(pr_cut)
            if t in (td_id, td_open)
        ]

        has_boxes = len(pr_cell_boxes) == gt_n_cells
        if has_boxes:
            aligned_cnt += 1
            cell_boxes_arr = np.stack(pr_cell_boxes, axis=0)
        else:
            cell_boxes_arr = np.zeros((0, 8), dtype=np.float32)

        rec = {
            "id": rid,
            "src": "synth_tables_v1",
            "img": img_rel,
            "w": w,
            "h": h,
            "toks": gt_toks,
            "cell_boxes": cell_boxes_arr,
            "has_boxes": has_boxes,
            "is_gt_html": True,
        }
        (val_records if split == "val" else train_records).append(rec)

    print(f"[prep] Synthetic-Tables-V1: total={len(synth_raw)} (train={len(synth_raw)-n_sval}, val={n_sval}) | box-aligned={aligned_cnt} ({100.0*aligned_cnt/max(1,len(synth_raw)):.1f}%)", flush=True)
    del synth_raw, s_toks_pred, s_boxes_pred

    # -------------------------------------------------------------------------
    # 2. Real document tables from layout_v3_distill (`train_v3.jsonl` + `val_v3.jsonl`)
    # -------------------------------------------------------------------------
    lay_dir = Path("/home/ubuntu/nebula-ocr/training/data/layout_v3_distill")
    for split, fname in [("train", "train_v3.jsonl"), ("val", "val_v3.jsonl")]:
        real_raw: list[tuple[str, str, Image.Image]] = []
        for l_idx, line in enumerate((lay_dir / fname).open()):
            r = json.loads(line)
            img_p = Path(r["image"])
            if not img_p.exists():
                img_p = lay_dir / r["image"]
            if not img_p.exists():
                continue
            src = r.get("source", "real_doc")
            w_p, h_p = r["w"], r["h"]
            tbl_boxes = [b for b in r["boxes"] if b[0] == 21 and b[1] >= 0.45]
            if not tbl_boxes:
                continue
            im = None
            for bi, b in enumerate(tbl_boxes):
                x1 = max(0, int(b[2] * w_p) - 4)
                y1 = max(0, int(b[3] * h_p) - 4)
                x2 = min(w_p, int(b[4] * w_p) + 4)
                y2 = min(h_p, int(b[5] * h_p) + 4)
                if x2 - x1 < 64 or y2 - y1 < 40:
                    continue
                if im is None:
                    im = Image.open(img_p).convert("RGB")
                crop = im.crop((x1, y1, x2, y2))
                rid = f"real_{split}_{l_idx:05d}_b{bi}"
                real_raw.append((rid, src, crop))

        print(f"[prep] Running SLANet+ GPU teacher on {len(real_raw)} real {split} tables...", flush=True)
        r_toks_pred, r_boxes_pred = run_slanet_batched(sess, [x[2] for x in real_raw], batch_size=32)
        kept = 0
        for (rid, src, crop), pr_toks, pr_boxes in zip(real_raw, r_toks_pred, r_boxes_pred):
            canon = canonicalize_slanet_seq(pr_toks, pr_boxes, tok2id, max_len=440)
            if canon is None:
                continue
            toks, cell_boxes = canon
            img_rel = f"images/{split}/{rid}.jpg"
            w, h = save_crop(crop, out_dir / img_rel)
            rec = {
                "id": rid,
                "src": f"real_{src}",
                "img": img_rel,
                "w": w,
                "h": h,
                "toks": toks,
                "cell_boxes": np.stack(cell_boxes, axis=0),
                "has_boxes": True,
                "is_gt_html": False,
            }
            (val_records if split == "val" else train_records).append(rec)
            kept += 1
        print(f"[prep] Real {split}: kept={kept}/{len(real_raw)} valid tables", flush=True)

    torch.save(train_records, out_dir / "train.pt")
    torch.save(val_records, out_dir / "val.pt")
    print(f"[prep] DONE in {time.perf_counter()-t0:.1f}s | train={len(train_records)}, val={len(val_records)} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""NebulaOCR prod_v1 — Standalone Strict 1-Core CPU INT8 ONNX Document OCR Engine.

Dependencies: ONLY `onnxruntime`, `numpy`, `Pillow` (zero PyTorch, zero GPU required).
Bundles 4 INT8 ONNX models (~21.8 MB total, lazy-loaded per page content):
  1. NebulaPage-1C v2   (3.84 MB) — Layout25 + ReadingOrder + DBNet++ Text Detection
  2. NebulaRead-1C v2   (3.00 MB / 1.75 MB EN slice) — EN/Scan/HW/Tiny + 5-Script CTC
  3. NebulaStruct-1C v2 (5.63 MB) — Tables+Quads & Charts 4-Token MTP
  4. NebulaMath-v2.3    (7.57 MB) — Printed & Archival Calculus LaTeX 4-Token MTP

CLI usage:
  python nebula_ocr.py page.png
  python nebula_ocr.py page.png --fast-en --json
  python nebula_ocr.py eq.png --mode math
  python nebula_ocr.py tbl.png --mode table
  python nebula_ocr.py chart.png --mode chart
  python nebula_ocr.py line.png --mode line
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
READ_BUCKETS = (320, 480, 640, 960, 1280)
_ARAB_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LTR_RUN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.,:/\-+%#@_']*")


def _load_image(image: str | Path | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.open(image).convert("RGB")


def _arab_visual_flip(s: str) -> str:
    """Self-inverse BiDi flip preserving LTR ASCII/digit runs inside RTL Arabic lines."""
    if not _ARAB_RE.search(s):
        return s
    rev = s[::-1]
    return _LTR_RUN_RE.sub(lambda m: m.group(0)[::-1], rev)


def _iou_box(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ab = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(1e-6, aa + ab - inter)


def _nms_layout(boxes: np.ndarray, score_thresh: float = 0.35, iou_thresh: float = 0.45) -> list[np.ndarray]:
    """Per-class NMS + cross-class duplicate suppression on [cls, score, x1, y1, x2, y2, order]."""
    valid = boxes[boxes[:, 1] >= score_thresh]
    if len(valid) == 0:
        return []
    per_cls: list[np.ndarray] = []
    for cls_id in np.unique(valid[:, 0]):
        sub = valid[valid[:, 0] == cls_id]
        sub = sub[np.argsort(-sub[:, 1])]
        selected: list[np.ndarray] = []
        for row in sub:
            if all(_iou_box(row[2:6], prev[2:6]) < iou_thresh for prev in selected):
                selected.append(row)
        per_cls.extend(selected)
    # Suppress near-identical cross-class overlaps (e.g., lower-score 'content' inside high-score 'table')
    per_cls.sort(key=lambda r: -float(r[1]))
    keep: list[np.ndarray] = []
    for row in per_cls:
        if all(_iou_box(row[2:6], prev[2:6]) < 0.70 for prev in keep):
            keep.append(row)
    return keep


def _extract_db_boxes(prob_map: np.ndarray, orig_w: int, orig_h: int, thresh: float = 0.30, min_area: int = 12) -> list[list[float]]:
    """Extracts tight text-line boxes [x1, y1, x2, y2] in original pixel coords from 640x640 DBNet++ prob map."""
    H, W = prob_map.shape
    mask = (prob_map >= thresh).astype(np.uint8)
    boxes_640: list[tuple[int, int, int, int]] = []

    try:
        import cv2  # Fast C++ connected components when available
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            boxes_640.append((x, y, x + bw, y + bh))
    except ImportError:
        # Pure-NumPy fallback (2-pass scanline union-find)
        visited = np.zeros_like(mask, dtype=np.bool_)
        ys, xs = np.nonzero(mask)
        for sy, sx in zip(ys.tolist(), xs.tolist()):
            if visited[sy, sx]:
                continue
            stack = [(sy, sx)]
            visited[sy, sx] = True
            x0 = x1 = sx
            y0 = y1 = sy
            cnt = 0
            while stack:
                cy, cx = stack.pop()
                cnt += 1
                if cx < x0: x0 = cx
                if cx > x1: x1 = cx
                if cy < y0: y0 = cy
                if cy > y1: y1 = cy
                for ny in (cy - 1, cy, cy + 1):
                    if 0 <= ny < H:
                        for nx in (cx - 1, cx, cx + 1):
                            if 0 <= nx < W and mask[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                stack.append((ny, nx))
            if cnt >= min_area:
                boxes_640.append((x0, y0, x1 + 1, y1 + 1))

    # Standard DBNet unclip expansion (~1.5x shrunk kernel) & rescale to original page size
    sx = orig_w / float(W)
    sy = orig_h / float(H)
    out: list[list[float]] = []
    for x0, y0, x1, y1 in boxes_640:
        bw, bh = x1 - x0, y1 - y0
        pad_y = max(1.0, bh * 0.25)
        pad_x = max(2.0, bh * 0.35)
        ox1 = max(0.0, (x0 - pad_x) * sx)
        oy1 = max(0.0, (y0 - pad_y) * sy)
        ox2 = min(float(orig_w), (x1 + pad_x) * sx)
        oy2 = min(float(orig_h), (y1 + pad_y) * sy)
        if (ox2 - ox1) >= 6.0 and (oy2 - oy1) >= 5.0:
            out.append([round(ox1, 1), round(oy1, 1), round(ox2, 1), round(oy2, 1)])
    out.sort(key=lambda b: (round(b[1] / 12.0), b[0]))
    return out


def _preprocess_slanet_pad(img: Image.Image, target: int = 488) -> np.ndarray:
    w, h = img.size
    sc = float(target) / max(1, max(w, h))
    nw = max(1, min(target, int(round(w * sc))))
    nh = max(1, min(target, int(round(h * sc))))
    r = img.resize((nw, nh), Image.Resampling.BILINEAR)
    arr = (np.asarray(r, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    out = np.zeros((3, target, target), dtype=np.float32)
    out[:, :nh, :nw] = arr.transpose(2, 0, 1)
    return out[None, ...]


def _preprocess_math_letterbox(img: Image.Image, target_h: int = 192, target_w: int = 384) -> np.ndarray:
    w, h = img.size
    sc = min(target_w / max(1, w), target_h / max(1, h))
    nw = max(1, min(target_w, int(round(w * sc))))
    nh = max(1, min(target_h, int(round(h * sc))))
    r = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    canvas.paste(r, ((target_w - nw) // 2, (target_h - nh) // 2))
    arr = (np.asarray(canvas, dtype=np.float32) / 255.0 - 0.5) / 0.5
    return arr.transpose(2, 0, 1)[None, ...]


class NebulaOCR:
    """Unified 4-Model Lazy-Routed INT8 ONNX Document OCR Engine (Strict 1C/1T CPU)."""

    def __init__(self, model_dir: str | Path | None = None, threads: int = 1, fast_en: bool = False):
        self.model_dir = Path(model_dir) if model_dir is not None else Path(__file__).resolve().parent
        self.threads = max(1, int(threads))
        self.fast_en = bool(fast_en)

        self._so = ort.SessionOptions()
        self._so.intra_op_num_threads = self.threads
        self._so.inter_op_num_threads = 1
        self._so.log_severity_level = 3

        # Load tiny JSON/dict vocabularies (<100 KB total)
        vdir = self.model_dir / "vocabs"
        self.layout_classes: list[str] = json.loads((vdir / "layout_classes.json").read_text(encoding="utf-8"))
        self.read_vocab: list[str] = ["<blank>"] + [
            ln.rstrip("\r\n") for ln in (vdir / "nebula_read_dict.txt").read_text(encoding="utf-8").splitlines() if ln.rstrip("\r\n") != ""
        ]
        en_tokens = [
            ln.rstrip("\r\n") for ln in (vdir / "nebula_read_en_dict.txt").read_text(encoding="utf-8").splitlines() if ln.rstrip("\r\n") != ""
        ]
        self.read_en_vocab: list[str] = ["<blank>"] + en_tokens + [" "]
        self.struct_meta: dict[str, Any] = json.loads((vdir / "nebula_struct_vocab.json").read_text(encoding="utf-8"))
        self.cm_vocab: list[str] = json.loads((vdir / "chartmath_vocab.json").read_text(encoding="utf-8"))["vocab"]
        self.cm_tok2id: dict[str, int] = {t: i for i, t in enumerate(self.cm_vocab)}

        # Lazy ONNX sessions (only loaded if a page actually needs them!)
        self._sess_page: ort.InferenceSession | None = None
        self._sess_read: ort.InferenceSession | None = None
        self._sess_read_en: ort.InferenceSession | None = None
        self._sess_struct_enc: ort.InferenceSession | None = None
        self._sess_struct_dec: ort.InferenceSession | None = None
        self._sess_math_enc: ort.InferenceSession | None = None
        self._sess_math_dec: ort.InferenceSession | None = None

    def _load_sess(self, rel_path: str) -> ort.InferenceSession:
        return ort.InferenceSession(str(self.model_dir / rel_path), self._so, providers=["CPUExecutionProvider"])

    def _page_sess(self) -> ort.InferenceSession:
        if self._sess_page is None:
            self._sess_page = self._load_sess("weights/page_int8.onnx")
        return self._sess_page

    def _read_sess(self, fast_en: bool) -> ort.InferenceSession:
        if fast_en:
            if self._sess_read_en is None:
                self._sess_read_en = self._load_sess("weights/read_en_int8.onnx")
            return self._sess_read_en
        if self._sess_read is None:
            self._sess_read = self._load_sess("weights/read_int8.onnx")
        return self._sess_read

    def _struct_sess(self) -> tuple[ort.InferenceSession, ort.InferenceSession]:
        if self._sess_struct_enc is None:
            self._sess_struct_enc = self._load_sess("weights/struct_enc_int8.onnx")
            self._sess_struct_dec = self._load_sess("weights/struct_dec_int8.onnx")
        return self._sess_struct_enc, self._sess_struct_dec  # type: ignore[return-value]

    def _math_sess(self) -> tuple[ort.InferenceSession, ort.InferenceSession]:
        if self._sess_math_enc is None:
            self._sess_math_enc = self._load_sess("weights/math_enc_int8.onnx")
            self._sess_math_dec = self._load_sess("weights/math_dec_int8.onnx")
        return self._sess_math_enc, self._sess_math_dec  # type: ignore[return-value]

    # -------------------------------------------------------------------------
    # Pillar 1 & 2: Layout25 + ReadingOrder + DBNet++ Text Detection
    # -------------------------------------------------------------------------
    def detect_page(
        self,
        image: str | Path | Image.Image,
        score_thresh: float = 0.35,
        det_thresh: float = 0.30,
    ) -> dict[str, Any]:
        im = _load_image(image)
        orig_w, orig_h = im.size
        im640 = im.resize((640, 640), Image.Resampling.BILINEAR)
        x = (np.asarray(im640, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        sf = np.array([[640.0 / orig_h, 640.0 / orig_w]], dtype=np.float32)
        im_shape = np.array([[640.0, 640.0]], dtype=np.float32)

        t0 = time.perf_counter()
        raw_boxes, _, text_prob = self._page_sess().run(
            None, {"image": x, "scale_factor": sf, "im_shape": im_shape}
        )
        ms = (time.perf_counter() - t0) * 1000.0

        kept = _nms_layout(raw_boxes, score_thresh=score_thresh, iou_thresh=0.45)
        layout_blocks = []
        for row in kept:
            cid = int(round(float(row[0])))
            cname = self.layout_classes[cid] if 0 <= cid < len(self.layout_classes) else f"cls_{cid}"
            layout_blocks.append({
                "label": cname,
                "score": round(float(row[1]), 4),
                "bbox": [round(float(row[2]), 1), round(float(row[3]), 1), round(float(row[4]), 1), round(float(row[5]), 1)],
                "order": round(float(row[6]), 4),
            })
        layout_blocks.sort(key=lambda b: (b["order"], b["bbox"][1], b["bbox"][0]))

        text_lines = _extract_db_boxes(text_prob[0, 0], orig_w, orig_h, thresh=det_thresh)
        return {"width": orig_w, "height": orig_h, "layout_blocks": layout_blocks, "text_lines": text_lines, "ms": round(ms, 2)}

    # -------------------------------------------------------------------------
    # Pillar 3 & 4: Unified EN/Scan/HW/Tiny + 5-Script CTC Recognizer
    # -------------------------------------------------------------------------
    def recognize_line(
        self,
        image: str | Path | Image.Image,
        fast_en: bool | None = None,
    ) -> dict[str, Any]:
        im = _load_image(image)
        use_en = self.fast_en if fast_en is None else bool(fast_en)
        w, h = im.size
        rw = max(16, int(round(w * 48.0 / max(1, h))))
        bw = next((b for b in READ_BUCKETS if rw <= b), READ_BUCKETS[-1])
        rw = min(bw, rw)
        im48 = im.resize((rw, 48), Image.Resampling.BILINEAR)
        arr = np.asarray(im48, dtype=np.float32) / 255.0

        if use_en:
            canvas = np.zeros((48, bw, 3), dtype=np.float32)
            canvas[:, :rw, :] = (arr - 0.5) / 0.5
            vocab = self.read_en_vocab
        else:
            canvas = np.ones((48, bw, 3), dtype=np.float32)
            canvas[:, :rw, :] = arr
            canvas = (canvas - 0.5) / 0.5
            vocab = self.read_vocab

        x = canvas.transpose(2, 0, 1)[None, ...]
        t0 = time.perf_counter()
        probs = self._read_sess(use_en).run(None, {"x": x})[0][0]
        ms = (time.perf_counter() - t0) * 1000.0

        ids = probs.argmax(axis=-1)
        chars: list[str] = []
        prev = -1
        for i in ids.tolist():
            if i != 0 and i != prev and i < len(vocab):
                chars.append(vocab[i])
            prev = i
        text = _arab_visual_flip("".join(chars)).strip()
        return {"text": text, "bucket_w": bw, "fast_en": use_en, "ms": round(ms, 2)}

    # -------------------------------------------------------------------------
    # Pillar 5 & 6: Unified Tables+Quads & Charts 4-Token MTP
    # -------------------------------------------------------------------------
    def _run_struct_mtp(self, img: Image.Image, task_id: int, max_len: int = 320) -> tuple[list[int], np.ndarray, int, float]:
        enc, dec = self._struct_sess()
        x = _preprocess_slanet_pad(img, 488)
        eos_id = int(self.struct_meta["eos_id"])

        t0 = time.perf_counter()
        mem_k, mem_v = enc.run(None, {"image": x})
        past_k = np.zeros((4, 1, 4, 0, 64), dtype=np.float32)
        past_v = np.zeros_like(past_k)
        logits, boxes, past_k, past_v = dec.run(
            None,
            {
                "input_ids": np.array([[task_id]], dtype=np.int64),
                "pos_offset": np.array([0], dtype=np.int64),
                "past_k": past_k, "past_v": past_v, "mem_k": mem_k, "mem_v": mem_v,
            },
        )
        n_steps = 1
        tok0 = int(logits[0, 0, 0].argmax())
        out_toks = [tok0]
        out_boxes = [boxes[0, 0]]
        if tok0 == eos_id:
            return out_toks, np.stack(out_boxes, axis=0), n_steps, (time.perf_counter() - t0) * 1000.0

        drafts = [int(logits[0, 0, k].argmax()) for k in (1, 2, 3)]
        cur_tok, t_past = tok0, 1

        while len(out_toks) < max_len:
            logits, boxes, pres_k, pres_v = dec.run(
                None,
                {
                    "input_ids": np.array([[cur_tok, drafts[0], drafts[1], drafts[2]]], dtype=np.int64),
                    "pos_offset": np.array([t_past], dtype=np.int64),
                    "past_k": past_k, "past_v": past_v, "mem_k": mem_k, "mem_v": mem_v,
                },
            )
            n_steps += 1
            matched_all = True
            for j in range(3):
                vj = int(logits[0, j, 0].argmax())
                out_toks.append(vj)
                out_boxes.append(boxes[0, j])
                if vj == eos_id or len(out_toks) >= max_len:
                    return out_toks, np.stack(out_boxes, axis=0), n_steps, (time.perf_counter() - t0) * 1000.0
                if vj != drafts[j]:
                    matched_all = False
                    keep = t_past + j + 1
                    past_k = pres_k[:, :, :, :keep, :]
                    past_v = pres_v[:, :, :, :keep, :]
                    t_past = keep
                    cur_tok = vj
                    drafts = [int(logits[0, j, k].argmax()) for k in (1, 2, 3)]
                    break
            if matched_all:
                v3 = int(logits[0, 3, 0].argmax())
                out_toks.append(v3)
                out_boxes.append(boxes[0, 3])
                if v3 == eos_id or len(out_toks) >= max_len:
                    return out_toks, np.stack(out_boxes, axis=0), n_steps, (time.perf_counter() - t0) * 1000.0
                past_k, past_v = pres_k, pres_v
                t_past += 4
                cur_tok = v3
                drafts = [int(logits[0, 3, k].argmax()) for k in (1, 2, 3)]

        return out_toks, np.stack(out_boxes, axis=0), n_steps, (time.perf_counter() - t0) * 1000.0

    def parse_table(self, image: str | Path | Image.Image) -> dict[str, Any]:
        im = _load_image(image)
        toks, boxes, steps, ms = self._run_struct_mtp(im, int(self.struct_meta["task_table_id"]), max_len=360)
        tsr_off = int(self.struct_meta["tsr_offset"])
        cm_off = int(self.struct_meta["cm_offset"])
        eos_id = int(self.struct_meta["eos_id"])
        tsr_vocab = self.struct_meta["tsr_vocab"]

        html_parts: list[str] = []
        cell_boxes: list[list[float]] = []
        for idx, t in enumerate(toks):
            if t == eos_id:
                break
            if tsr_off <= t < cm_off:
                tok_str = tsr_vocab[t - tsr_off]
                if tok_str not in ("<sos>", "<eos>"):
                    html_parts.append(tok_str)
                if tok_str in ("<td></td>", "<td"):
                    cell_boxes.append([round(float(v), 4) for v in boxes[idx].tolist()])
        html = "<table>" + "".join(html_parts) + "</table>"
        return {"html": html, "cell_boxes": cell_boxes, "tokens": len(toks), "steps": steps, "ms": round(ms, 2)}

    def parse_chart(self, image: str | Path | Image.Image) -> dict[str, Any]:
        im = _load_image(image)
        toks, _, steps, ms = self._run_struct_mtp(im, int(self.struct_meta["task_chart_id"]), max_len=240)
        cm_off = int(self.struct_meta["cm_offset"])
        eos_id = int(self.struct_meta["eos_id"])
        skip = {"<pad>", "<bos>", "<eos>", "<math>", "<chart>", "<unk>"}

        parts = []
        for t in toks:
            if t == eos_id:
                break
            if t >= cm_off and (t - cm_off) < len(self.cm_vocab):
                s = self.cm_vocab[t - cm_off]
                if s not in skip:
                    parts.append(s)
        return {"markdown": "".join(parts).strip(), "tokens": len(toks), "steps": steps, "ms": round(ms, 2)}

    # -------------------------------------------------------------------------
    # Pillar 7: Printed & Archival Calculus Math 4-Token MTP (stride=16)
    # -------------------------------------------------------------------------
    def parse_math(self, image: str | Path | Image.Image, max_new: int = 150, conf_thresh: float = 0.85) -> dict[str, Any]:
        im = _load_image(image)
        enc, dec = self._math_sess()
        x = _preprocess_math_letterbox(im, 192, 384)

        bos_id = self.cm_tok2id["<bos>"]
        math_id = self.cm_tok2id["<math>"]
        eos_id = self.cm_tok2id["<eos>"]
        skip = {"<pad>", "<bos>", "<eos>", "<math>", "<chart>", "<unk>"}

        t0 = time.perf_counter()
        mem = enc.run(None, {"image": x})[0]
        ids = [bos_id, math_id]
        steps = 0
        while len(ids) < max_new + 2:
            steps += 1
            mtp_logits = dec.run(None, {"token_ids": np.array([ids], dtype=np.int64), "memory": mem})[0][0]  # [4, V]
            done = False
            for k in range(4):
                lg = mtp_logits[k]
                m = float(lg.max())
                ex = np.exp(lg - m)
                probs = ex / float(ex.sum())
                tid = int(probs.argmax())
                conf = float(probs[tid])
                if k == 0 or conf >= conf_thresh:
                    ids.append(tid)
                    if tid == eos_id or len(ids) >= max_new + 2:
                        done = True
                        break
                else:
                    break
            if done:
                break
        ms = (time.perf_counter() - t0) * 1000.0

        latex = "".join(self.cm_vocab[i] for i in ids[2:] if i < len(self.cm_vocab) and self.cm_vocab[i] not in skip).strip()
        return {"latex": latex, "tokens": len(ids) - 2, "steps": steps, "ms": round(ms, 2)}

    # -------------------------------------------------------------------------
    # Full Page End-to-End Router (`parse` & `ocr`)
    # -------------------------------------------------------------------------
    def parse(self, image: str | Path | Image.Image, score_thresh: float = 0.35, det_thresh: float = 0.30) -> dict[str, Any]:
        im = _load_image(image)
        W, H = im.size
        t_start = time.perf_counter()

        page = self.detect_page(im, score_thresh=score_thresh, det_thresh=det_thresh)
        lines = page["text_lines"]
        used_lines = [False] * len(lines)
        parsed_blocks: list[dict[str, Any]] = []
        md_sections: list[str] = []

        def _crop(bbox: list[float], pad: int = 3) -> Image.Image:
            x1 = max(0, int(bbox[0]) - pad)
            y1 = max(0, int(bbox[1]) - pad)
            x2 = min(W, int(bbox[2]) + pad)
            y2 = min(H, int(bbox[3]) + pad)
            return im.crop((x1, y1, max(x1 + 2, x2), max(y1 + 2, y2)))

        for blk in page["layout_blocks"]:
            lbl = blk["label"]
            bx1, by1, bx2, by2 = blk["bbox"]
            # Find detected text lines whose center falls inside this layout block
            inside_idx = []
            for li, lb in enumerate(lines):
                cx = 0.5 * (lb[0] + lb[2])
                cy = 0.5 * (lb[1] + lb[3])
                if bx1 - 4 <= cx <= bx2 + 4 and by1 - 4 <= cy <= by2 + 4:
                    inside_idx.append(li)

            if lbl == "table":
                res = self.parse_table(_crop(blk["bbox"]))
                for li in inside_idx:
                    used_lines[li] = True
                entry = {**blk, "html": res["html"], "cell_boxes": res["cell_boxes"], "ms": res["ms"]}
                parsed_blocks.append(entry)
                md_sections.append(res["html"])
            elif lbl == "chart":
                res = self.parse_chart(_crop(blk["bbox"]))
                for li in inside_idx:
                    used_lines[li] = True
                entry = {**blk, "markdown": res["markdown"], "ms": res["ms"]}
                parsed_blocks.append(entry)
                if res["markdown"]:
                    md_sections.append(res["markdown"])
            elif lbl in ("display_formula", "inline_formula"):
                res = self.parse_math(_crop(blk["bbox"]))
                for li in inside_idx:
                    used_lines[li] = True
                entry = {**blk, "latex": res["latex"], "ms": res["ms"]}
                parsed_blocks.append(entry)
                if res["latex"]:
                    md_sections.append(f"$$\n{res['latex']}\n$$" if lbl == "display_formula" else f"${res['latex']}$")
            elif lbl in ("image", "header_image", "footer_image", "seal"):
                parsed_blocks.append({**blk, "text": ""})
            else:
                # Textual block: recognize constituent DBNet++ lines (or whole block if single short line)
                line_texts = []
                if inside_idx:
                    for li in inside_idx:
                        used_lines[li] = True
                        r = self.recognize_line(_crop(lines[li], pad=2))
                        if r["text"]:
                            line_texts.append(r["text"])
                elif (by2 - by1) <= 96:
                    r = self.recognize_line(_crop(blk["bbox"], pad=2))
                    if r["text"]:
                        line_texts.append(r["text"])
                txt = " ".join(line_texts).strip()
                parsed_blocks.append({**blk, "text": txt})
                if txt:
                    if lbl == "doc_title":
                        md_sections.append(f"# {txt}")
                    elif lbl == "paragraph_title":
                        md_sections.append(f"## {txt}")
                    else:
                        md_sections.append(txt)

        # Fallback: recognize any orphan text lines not covered by a layout box
        orphan_texts = []
        for li, lb in enumerate(lines):
            if not used_lines[li]:
                r = self.recognize_line(_crop(lb, pad=2))
                if r["text"]:
                    orphan_texts.append({"label": "text", "score": 1.0, "bbox": lb, "order": 1.0, "text": r["text"]})
        if orphan_texts:
            parsed_blocks.extend(orphan_texts)
            md_sections.append("\n".join(o["text"] for o in orphan_texts))

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "width": W,
            "height": H,
            "blocks": parsed_blocks,
            "markdown": "\n\n".join(s for s in md_sections if s),
            "timings_ms": {"page_det": page["ms"], "total": round(total_ms, 2)},
        }

    def ocr(self, image: str | Path | Image.Image, **kwargs: Any) -> str:
        return self.parse(image, **kwargs)["markdown"]


def main() -> None:
    ap = argparse.ArgumentParser(description="NebulaOCR prod_v1 — Strict 1-Core CPU INT8 Document OCR CLI")
    ap.add_argument("image", type=Path, help="Input image path")
    ap.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--mode", choices=["page", "line", "table", "chart", "math"], default="page")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--fast-en", action="store_true", help="Use 1.75 MB EN-only CTC slice (3.6 ms/line)")
    ap.add_argument("--json", action="store_true", help="Output structured JSON")
    args = ap.parse_args()

    engine = NebulaOCR(model_dir=args.model_dir, threads=args.threads, fast_en=args.fast_en)
    if args.mode == "page":
        res = engine.parse(args.image)
        print(json.dumps(res, indent=2, ensure_ascii=False) if args.json else res["markdown"])
    elif args.mode == "line":
        res = engine.recognize_line(args.image)
        print(json.dumps(res, indent=2, ensure_ascii=False) if args.json else res["text"])
    elif args.mode == "table":
        res = engine.parse_table(args.image)
        print(json.dumps(res, indent=2, ensure_ascii=False) if args.json else res["html"])
    elif args.mode == "chart":
        res = engine.parse_chart(args.image)
        print(json.dumps(res, indent=2, ensure_ascii=False) if args.json else res["markdown"])
    elif args.mode == "math":
        res = engine.parse_math(args.image)
        print(json.dumps(res, indent=2, ensure_ascii=False) if args.json else res["latex"])


if __name__ == "__main__":
    main()

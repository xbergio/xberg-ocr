#!/usr/bin/env python3
"""Prune unused instance-mask head from PP-DocLayoutV3 and apply INT8 quantization
to PP-DocLayout-M & PP-DocLayoutV3, then benchmark Strict 1C/1T CPU latency & box fidelity.
"""

from __future__ import annotations

import glob
import os
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pypdfium2 as pdfium
from onnx import helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from PIL import Image

LAYOUT_DIR = Path("/home/ubuntu/nebula-ocr/models/layout")


def prune_dead_nodes(model: onnx.ModelProto, keep_outputs: list[str]) -> onnx.ModelProto:
    """Keep only graph nodes & initializers reachable backward from `keep_outputs`."""
    g = model.graph
    new_outputs = [o for o in g.output if o.name in keep_outputs]
    assert len(new_outputs) == len(keep_outputs), f"Missing outputs: {keep_outputs}"

    prod_map: dict[str, onnx.NodeProto] = {}
    for node in g.node:
        for out in node.output:
            if out:
                prod_map[out] = node

    needed_tensors: set[str] = set(keep_outputs)
    queue = list(keep_outputs)
    needed_nodes: set[int] = set()
    node_idx = {id(n): i for i, n in enumerate(g.node)}

    while queue:
        t = queue.pop()
        node = prod_map.get(t)
        if node is None:
            continue
        idx = node_idx[id(node)]
        if idx in needed_nodes:
            continue
        needed_nodes.add(idx)
        for inp in node.input:
            if inp and inp not in needed_tensors:
                needed_tensors.add(inp)
                queue.append(inp)

    kept_nodes = [n for i, n in enumerate(g.node) if i in needed_nodes]
    kept_inits = [init for init in g.initializer if init.name in needed_tensors]
    kept_inputs = [inp for inp in g.input if inp.name in needed_tensors or inp.name in ("im_shape", "image", "scale_factor")]

    new_graph = helper.make_graph(
        kept_nodes,
        g.name,
        kept_inputs,
        new_outputs,
        initializer=kept_inits,
    )
    new_model = helper.make_model(new_graph, opset_imports=model.opset_import)
    new_model.ir_version = model.ir_version
    return new_model


def load_calib_images(n: int = 40) -> list[Image.Image]:
    pdfs: list[str] = []
    for pat in [
        "/home/ubuntu/nebula-ocr/benchmarks/parsebench/data_parsebench-2/**/*.pdf",
        "/home/ubuntu/nebula-ocr/benchmarks/omniparsebench/data/pages/*.pdf",
        "/home/ubuntu/nebula-ocr/benchmarks/olmocr/olmOCR-bench/bench_data/pdfs/**/*.pdf",
    ]:
        pdfs.extend(sorted(glob.glob(pat, recursive=True))[:20])
    imgs: list[Image.Image] = []
    for p in pdfs[:n]:
        try:
            doc = pdfium.PdfDocument(p)
            imgs.append(doc[0].render(scale=2.0).to_pil().convert("RGB"))
            doc.close()
        except Exception:
            continue
    return imgs


def make_feed(img: Image.Image, size: int, need_im_shape: bool) -> dict[str, np.ndarray]:
    w, h = img.size
    arr = np.asarray(img.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    arr = arr.transpose(2, 0, 1)[None] / 255.0
    feed = {
        "image": arr,
        "scale_factor": np.array([[size / float(h), size / float(w)]], dtype=np.float32),
    }
    if need_im_shape:
        feed["im_shape"] = np.array([[float(size), float(size)]], dtype=np.float32)
    return feed


class LayoutCalibReader(CalibrationDataReader):
    def __init__(self, imgs: list[Image.Image], size: int, need_im_shape: bool):
        self.feeds = [make_feed(im, size, need_im_shape) for im in imgs]
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.feeds):
            return None
        f = self.feeds[self.idx]
        self.idx += 1
        return f


def bench_model(path: Path, imgs: list[Image.Image], size: int, need_im_shape: bool) -> tuple[float, list[np.ndarray]]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    # warmup
    _ = sess.run(None, make_feed(imgs[0], size, need_im_shape))
    outs = []
    t0 = time.perf_counter()
    for im in imgs:
        out = sess.run(None, make_feed(im, size, need_im_shape))
        outs.append(out[0])
    dt = (time.perf_counter() - t0) * 1000.0 / len(imgs)
    return dt, outs


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
    x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(ua + ub - inter, 1e-6)


def compare_vs_ref(ref_outs: list[np.ndarray], cand_outs: list[np.ndarray], score_thr: float = 0.40) -> tuple[float, float]:
    matched, total_ref, ious = 0, 0, []
    for ref, cand in zip(ref_outs, cand_outs):
        r_rows = [r for r in ref if float(r[1]) >= score_thr]
        c_rows = [c for c in cand if float(c[1]) >= score_thr]
        total_ref += len(r_rows)
        for rr in r_rows:
            best = 0.0
            for cr in c_rows:
                if int(cr[0]) == int(rr[0]):
                    best = max(best, box_iou(rr[2:6], cr[2:6]))
            if best >= 0.5:
                matched += 1
                ious.append(best)
    rec = matched / max(1, total_ref)
    miou = float(np.mean(ious)) if ious else 0.0
    return rec, miou


def main() -> None:
    print("[1/4] Loading real PDF calibration & benchmark pages...")
    imgs = load_calib_images(36)
    eval_imgs = imgs[:12]
    print(f"  Loaded {len(imgs)} real pages (evaluating on {len(eval_imgs)} pages)")

    # 1. Prune PP-DocLayoutV3 unused 200x200 mask head (`fetch_name_2`)
    v3_path = LAYOUT_DIR / "pp-doclayoutv3.onnx"
    v3_nomask = LAYOUT_DIR / "pp-doclayoutv3-nomask.onnx"
    print(f"\n[2/4] Pruning unused mask head from {v3_path.name}...")
    m = onnx.load(str(v3_path))
    n_before = len(m.graph.node)
    i_before = len(m.graph.initializer)
    m_pruned = prune_dead_nodes(m, ["fetch_name_0", "fetch_name_1"])
    onnx.save(m_pruned, str(v3_nomask))
    print(
        f"  Nodes: {n_before} -> {len(m_pruned.graph.node)} | "
        f"Initializers: {i_before} -> {len(m_pruned.graph.initializer)} | "
        f"Size: {v3_path.stat().st_size/1e6:.2f} MB -> {v3_nomask.stat().st_size/1e6:.2f} MB"
    )

    # 2. Quantize PP-DocLayout-M (Dynamic INT8 + Static QDQ INT8) & V3-nomask (Dynamic INT8 + Static QDQ INT8)
    print("\n[3/4] Running INT8 quantization (Dynamic & Static QDQ)...")
    m_path = LAYOUT_DIR / "pp-doclayout-m.onnx"
    m_dyn = LAYOUT_DIR / "pp-doclayout-m-dyn-int8.onnx"
    m_qdq = LAYOUT_DIR / "pp-doclayout-m-qdq-int8.onnx"
    v3_dyn = LAYOUT_DIR / "pp-doclayoutv3-nomask-dyn-int8.onnx"
    v3_qdq = LAYOUT_DIR / "pp-doclayoutv3-nomask-qdq-int8.onnx"

    quantize_dynamic(str(m_path), str(m_dyn), weight_type=QuantType.QUInt8)
    print(f"  {m_dyn.name}: {m_dyn.stat().st_size/1e6:.2f} MB")

    # Static QDQ INT8 on PP-DocLayout-M (Conv + MatMul, keeping post-processing NMS/TopK FP32)
    quantize_static(
        str(m_path),
        str(m_qdq),
        LayoutCalibReader(imgs[:24], 640, False),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        per_channel=True,
    )
    print(f"  {m_qdq.name}: {m_qdq.stat().st_size/1e6:.2f} MB")

    quantize_dynamic(str(v3_nomask), str(v3_dyn), weight_type=QuantType.QUInt8)
    print(f"  {v3_dyn.name}: {v3_dyn.stat().st_size/1e6:.2f} MB")

    quantize_static(
        str(v3_nomask),
        str(v3_qdq),
        LayoutCalibReader(imgs[:20], 800, True),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        per_channel=True,
    )
    print(f"  {v3_qdq.name}: {v3_qdq.stat().st_size/1e6:.2f} MB")

    # 3. Strict 1C/1T CPU benchmark + Box fidelity vs FP32 PP-DocLayoutV3!
    print("\n[4/4] Strict 1C/1T CPU Latency & Box Fidelity vs FP32 PP-DocLayoutV3:")
    t_v3, ref_v3 = bench_model(v3_path, eval_imgs, 800, True)
    print(f"  {'pp-doclayoutv3 (FP32 ref)':34s} | {v3_path.stat().st_size/1e6:6.1f} MB | {t_v3:7.1f} ms/p | Recall@0.5=100.0% | mIoU=1.000")

    # Also benchmark V3-nomask & V3-QDQ at 640x640 vs 800x800? (im_shape dynamic, image is fixed 800x800 in V3)
    for label, p, sz, ims in [
        ("pp-doclayoutv3-nomask (FP32)", v3_nomask, 800, True),
        ("pp-doclayoutv3-nomask (Dyn INT8)", v3_dyn, 800, True),
        ("pp-doclayoutv3-nomask (QDQ INT8)", v3_qdq, 800, True),
        ("pp-doclayout-m (FP32 640px)", m_path, 640, False),
        ("pp-doclayout-m (Dyn INT8 640px)", m_dyn, 640, False),
        ("pp-doclayout-m (QDQ INT8 640px)", m_qdq, 640, False),
        ("pp-doclayout-s (FP32 480px)", LAYOUT_DIR / "pp-doclayout-s.onnx", 480, False),
    ]:
        dt, outs = bench_model(p, eval_imgs, sz, ims)
        rec, miou = compare_vs_ref(ref_v3, outs)
        print(f"  {label:34s} | {p.stat().st_size/1e6:6.1f} MB | {dt:7.1f} ms/p ({t_v3/dt:4.1f}x) | Recall@0.5={rec*100:5.1f}% | mIoU={miou:.3f}")


if __name__ == "__main__":
    main()

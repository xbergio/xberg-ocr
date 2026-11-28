#!/usr/bin/env python3
"""Package a Burn 0.22 raw ONNX export ([B, C, T] logits) into a drop-in,
Conv+BatchNorm-folded nebula-ocr-core / oar-ocr-core CRNN ONNX ([B, T, C] softmax
probabilities) for maximum CPU throughput and ultra-tiny footprint.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def fold_conv_batchnorm(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Algebraically fold every `Conv -> BatchNormalization` pair into `Conv(W_fused, b_fused)`.
    Exact mathematical equivalence (0 accuracy loss), removes ~18 memory passes on CPU!
    """
    g = model.graph
    inits = {t.name: numpy_helper.to_array(t).copy() for t in g.initializer}

    # Count consumers of each tensor so we only fold single-consumer Conv outputs
    consumer_count: dict[str, int] = {}
    for n in g.node:
        for inp in n.input:
            consumer_count[inp] = consumer_count.get(inp, 0) + 1

    new_nodes = []
    used_removed_inits: set[str] = set()
    i = 0
    folded = 0
    nodes = list(g.node)

    while i < len(nodes):
        if (
            i + 1 < len(nodes)
            and nodes[i].op_type == "Conv"
            and nodes[i + 1].op_type == "BatchNormalization"
            and nodes[i + 1].input[0] == nodes[i].output[0]
            and consumer_count.get(nodes[i].output[0], 0) == 1
        ):
            conv = nodes[i]
            bn = nodes[i + 1]

            w_name = conv.input[1]
            w = inits[w_name].astype(np.float64)
            out_c = w.shape[0]
            if len(conv.input) >= 3 and conv.input[2] in inits:
                b_name = conv.input[2]
                b = inits[b_name].astype(np.float64)
            else:
                b_name = f"{w_name}_fused_bias"
                b = np.zeros(out_c, dtype=np.float64)

            gamma_name, beta_name, mean_name, var_name = bn.input[1:5]
            gamma = inits[gamma_name].astype(np.float64)
            beta = inits[beta_name].astype(np.float64)
            mean = inits[mean_name].astype(np.float64)
            var = inits[var_name].astype(np.float64)
            eps = 1e-5
            for a in bn.attribute:
                if a.name == "epsilon":
                    eps = a.f

            scale = gamma / np.sqrt(var + eps)
            w_fused = (w * scale.reshape(-1, 1, 1, 1)).astype(np.float32)
            b_fused = ((b - mean) * scale + beta).astype(np.float32)

            inits[w_name] = w_fused
            inits[b_name] = b_fused
            used_removed_inits.update([gamma_name, beta_name, mean_name, var_name])

            fused_conv = onnx.NodeProto()
            fused_conv.CopyFrom(conv)
            del fused_conv.input[:]
            fused_conv.input.extend([conv.input[0], w_name, b_name])
            del fused_conv.output[:]
            fused_conv.output.extend(bn.output)
            new_nodes.append(fused_conv)
            folded += 1
            i += 2
        else:
            new_nodes.append(nodes[i])
            i += 1

    del g.node[:]
    g.node.extend(new_nodes)

    # Rebuild initializers keeping only referenced ones
    referenced = {inp for n in g.node for inp in n.input}
    del g.initializer[:]
    for name, arr in inits.items():
        if name in referenced and name not in used_removed_inits:
            g.initializer.append(numpy_helper.from_array(arr, name=name))

    return model, folded


def wrap_logits_to_crnn_onnx(raw_path: Path, out_path: Path, fold_bn: bool = True) -> int:
    model = onnx.load(str(raw_path))
    folded = 0
    if fold_bn:
        model, folded = fold_conv_batchnorm(model)

    g = model.graph
    assert len(g.input) == 1 and len(g.output) == 1

    old_in = g.input[0].name
    g.input[0].name = "x"
    for node in g.node:
        for i, inp in enumerate(node.input):
            if inp == old_in:
                node.input[i] = "x"

    raw_out_name = g.output[0].name
    raw_out_type = g.output[0].type.tensor_type
    dims = raw_out_type.shape.dim
    assert len(dims) == 3, f"expected 3D [B, C, T] output, got {len(dims)}D"

    transposed_name = f"{raw_out_name}_btc"
    g.node.append(
        helper.make_node(
            "Transpose",
            inputs=[raw_out_name],
            outputs=[transposed_name],
            name="nebula_output_transpose",
            perm=[0, 2, 1],
        )
    )
    g.node.append(
        helper.make_node(
            "Softmax",
            inputs=[transposed_name],
            outputs=["fetch_name_0"],
            name="nebula_output_softmax",
            axis=2,
        )
    )

    new_dims = [
        dims[0].dim_param or dims[0].dim_value or "batch",
        dims[2].dim_param or dims[2].dim_value or "seq_len",
        dims[1].dim_value or dims[1].dim_param,
    ]
    del g.output[:]
    g.output.append(
        helper.make_tensor_value_info("fetch_name_0", TensorProto.FLOAT, new_dims)
    )

    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return folded


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-fold-bn", action="store_true")
    args = ap.parse_args()

    folded = wrap_logits_to_crnn_onnx(args.raw, args.out, fold_bn=not args.no_fold_bn)
    fp32_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"[package] Wrote drop-in CRNN ONNX: {args.out} ({fp32_mb:.2f} MB, folded {folded} Conv+BN pairs)")

    # Verify exact numerical equivalence between raw and Conv+BN-folded ONNX!
    so = ort.SessionOptions()
    so.intra_op_num_threads = 16
    so.inter_op_num_threads = 1
    sess_raw = ort.InferenceSession(str(args.raw), sess_options=so, providers=["CPUExecutionProvider"])
    sess_out = ort.InferenceSession(str(args.out), sess_options=so, providers=["CPUExecutionProvider"])

    raw_in_name = sess_raw.get_inputs()[0].name
    x_test = np.random.randn(2, 3, 48, 320).astype(np.float32)
    y_raw = sess_raw.run(None, {raw_in_name: x_test})[0].transpose(0, 2, 1)
    y_raw_exp = np.exp(y_raw - y_raw.max(axis=2, keepdims=True))
    y_raw_prob = y_raw_exp / y_raw_exp.sum(axis=2, keepdims=True)
    y_out_prob = sess_out.run(None, {"x": x_test})[0]
    max_diff = float(np.abs(y_raw_prob - y_out_prob).max())
    print(f"[parity] Conv+BN folded vs raw max prob diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"Conv+BN fold parity mismatch: {max_diff}"

    for w in [160, 320, 640, 1280]:
        y = sess_out.run(None, {"x": np.zeros((2, 3, 48, w), dtype=np.float32)})[0]
        assert y.shape[0] == 2 and y.shape[1] in (w // 8, w // 4), f"unexpected shape {y.shape}"
        assert abs(float(y[0, 0].sum()) - 1.0) < 1e-4

    x16 = np.random.randn(16, 3, 48, 320).astype(np.float32)
    for _ in range(5):
        sess_out.run(None, {"x": x16})
    t0 = time.perf_counter()
    for _ in range(30):
        sess_out.run(None, {"x": x16})
    ms = (time.perf_counter() - t0) / 30 * 1000
    print(
        f"[bench CPU 16T] size={fp32_mb:5.2f} MB | batch=16x48x320 = {ms:5.2f} ms ({ms/16:.2f} ms/line)"
    )


if __name__ == "__main__":
    main()

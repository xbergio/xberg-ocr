# Phase 5 Overnight Autonomous Report (2026-12-01 18:55 UTC)

## Stage 1: exp20 NebulaMath-v2.2-LoopedKV
[VAL step=18000] CER=14.63% | Exact=25.00%
[EXPORT] enc=3.95 MB | dec_fp32=11.75 MB | dec_int8=9.36 MB
[VAL step=19000] CER=14.28% | Exact=28.91%
[EXPORT] enc=3.95 MB | dec_fp32=11.75 MB | dec_int8=9.36 MB
[VAL step=20000] CER=14.47% | Exact=28.12%
[VAL step=21000] CER=14.58% | Exact=25.78%
[VAL step=22000] CER=14.42% | Exact=28.91%
[DONE] NebulaMath-v2.2-LoopedKV best_cer=14.28%

## Stage 2: exp18c NebulaWorld-1C v3 (Top-5 Spoken + Top-5 Business)
[EXPORT] fp32=7.04 MB | int8=3.96 MB | vocab=4001
[VAL step=22000] CER=15.48% | Exact=11.40% | Latn:10.4% | Hans:18.2% | Deva:10.0% | Arab:26.2% | Jpan:12.3%
[VAL step=24000] CER=12.72% | Exact=33.30% | Latn:7.8% | Hans:16.6% | Deva:7.0% | Arab:22.4% | Jpan:9.6%
[EXPORT] fp32=7.04 MB | int8=3.96 MB | vocab=4001
[VAL step=26000] CER=15.59% | Exact=12.30% | Latn:11.0% | Hans:18.2% | Deva:10.5% | Arab:25.9% | Jpan:12.0%
[VAL step=28000] CER=14.20% | Exact=22.50% | Latn:9.2% | Hans:17.2% | Deva:8.6% | Arab:24.5% | Jpan:11.3%
[VAL step=30000] CER=12.70% | Exact=33.90% | Latn:7.8% | Hans:16.3% | Deva:7.1% | Arab:22.6% | Jpan:9.5%
[EXPORT] fp32=7.04 MB | int8=3.96 MB | vocab=4001
[VAL step=32000] CER=13.39% | Exact=28.70% | Latn:8.3% | Hans:16.6% | Deva:7.9% | Arab:23.6% | Jpan:10.3%
[DONE] NebulaWorld-1C-v3 best_cer=12.70%

## Stage 3: exp21 NebulaChart-v2.4-LoopedKV
[NebulaChart-v2.4-LoopedKV] params=3.97M | vocab=1024 | device=cuda

## Stage 4: Verified 1C/1T CPU Latency & End-to-End Benchmarks
Traceback (most recent call last):
  File "<string>", line 9, in <module>
  File "/home/ubuntu/nebula-ocr/training/.venv/lib/python3.12/site-packages/onnxruntime/capi/onnxruntime_inference_collection.py", line 694, in __init__
    self._create_inference_session(providers, provider_options, disabled_optimizers)
  File "/home/ubuntu/nebula-ocr/training/.venv/lib/python3.12/site-packages/onnxruntime/capi/onnxruntime_inference_collection.py", line 764, in _create_inference_session
    sess.initialize_session(providers, provider_options, disabled_optimizers)
onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Invalid model. Node input '/core/refiner/n1/Cast_1_output_0' is not a graph input, initializer, or output of a previous node.
### olmOCR-bench (L4 GPU, NebulaMath-v2.2-LoopedKV)
  [FAIL] Test 1_pg10_equation_02 on old_scans_math/1_pg10 page 1 average pass ratio: 0.000 (0/1 repeats passed). Ex: No match found for = \frac{1}{a} \tan^{-1} \frac{x}{a} anywhere in content
  [FAIL] Test 1_pg113_equation_12 on old_scans_math/1_pg113 page 1 average pass ratio: 0.000 (0/1 repeats passed). Ex: No match found for = 2 \sqrt{a} \int \sqrt{x} dx = \frac{4}{3}\sqrt{a}x^{\frac{3}{2}} anywhere in content
  [FAIL] Test 1_pg125_equation_04 on old_scans_math/1_pg125 page 1 average pass ratio: 0.000 (0/1 repeats passed). Ex: No match found for = \frac{(a +2b) 4b(a + b)}{4 a} \pi - \pi ab anywhere in content
  [FAIL] Test 2503.02004_pg9_math_008 on arxiv_math/2503.02004_pg9 page 1 average pass ratio: 0.000 (0/1 repeats passed). Ex: No match found for i=\underset{i\in T_{(l)}^{c}}{\arg\max}\ \bar{\mathbf{g}}_i,\ \operatorname{s.t.}\ D_1(\{i\},T_{(l)})\leq \Delta n anywhere in content
  [FAIL] Test 2503.02004_pg9_math_003 on arxiv_math/2503.02004_pg9 page 1 average pass ratio: 0.000 (0/1 repeats passed). Ex: No match found for i=\underset{i\in T_{(l)}^{c}}{\arg\max}\underset{k}{\min}\ \|\mathbf{h}_k\|_2,\ \text{s.t.}\ \mathbf{h}_k\in\text{Col}(\mathbf{H}_{T_{(l)}\cup\{i\}}) anywhere in content
  [FAIL] Test 2503.03754_pg10_math_001 on arxiv_math/2503.03754_pg10 page 1 average pass ratio: 0.000 (0/1 repeats passed). Ex: No match found for P_{XY}=\begin{pmatrix} 1-s & 0 \\ sd & s(1-d) \end{pmatrix} anywhere in content
  [FAIL] Test 2502.15977_pg21_math_003 on arxiv_math/2502.15977_pg21 page 1 average pass ratio: 0.000 (0/1 repeats passed). Ex: No match found for \theta_1 + ... + \theta_n anywhere in content
  Average Score: 64.4% (95% CI: [57.9%, 70.3%]) over 145 tests.
nebula_ocr_nano_cuda : Average Score: 64.4% ± 6.2% (average of per-JSONL scores)
        arxiv_math.jsonl              : 69.2% (9/13 tests)
        old_scans_math.jsonl          : 0.0% (0/35 tests)
  "pages_per_sec": 1.748,

[OVERNIGHT PIPELINE COMPLETE 2026-12-01 21:25 UTC]

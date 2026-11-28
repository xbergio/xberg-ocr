//! `nebula-train`: 100% Pure-Rust GPU trainer (Burn 0.22 + CUDA 13 + burn-onnx) for ultra-tiny,
//! CPU-first `NebulaRecNano` OCR recognizers.

mod model;
mod real_data;
mod synth;
mod vocab;

use anyhow::Result;
use burn::module::Module;
use burn::nn::loss::CTCLossConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Int, Tensor, TensorData};
use burn_onnx::export::{AxisSpec, InputSpec, OnnxExporter};
use burn_store::{BurnpackStore, ModuleSnapshot};
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::model::NebulaRecNano;
use crate::real_data::{RealCropShard, pack_items};
use crate::synth::{FontBank, SynthBatch, TextCorpus, generate_batch, synthesize_one};
use crate::vocab::{Vocab, cer};

#[derive(Parser, Debug)]
#[command(name = "nebula-train", about = "Pure-Rust Burn 0.22 GPU OCR trainer for NebulaRecNano")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Run a 5-step CUDA forward/backward + dynamic ONNX export smoke test
    SmokeTest {
        #[arg(long, default_value_t = 298)]
        num_classes: usize,
        #[arg(long, default_value_t = 0.85)]
        width_mult: f32,
        #[arg(long, default_value_t = 4)]
        horiz_stride: usize,
        #[arg(long, default_value = "/tmp/nebula_rec_nano_smoke.onnx")]
        export_onnx: PathBuf,
    },
    /// Train NebulaRecNano on CUDA with mixed Real MIT Document Crops + Parallel Rust Synthesis
    Train {
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        dict_path: Option<PathBuf>,
        #[arg(long)]
        corpus_file: Option<PathBuf>,
        /// One or more prefixes to real crop shards (`<prefix>.idx` + `<prefix>.bin`)
        #[arg(long)]
        real_shard: Vec<PathBuf>,
        /// Optional prefix to held-out real validation shard
        #[arg(long)]
        real_val_shard: Option<PathBuf>,
        /// Fraction of each training batch drawn from real document/handwritten crops (default 0.65)
        #[arg(long, default_value_t = 0.65)]
        real_ratio: f32,
        #[arg(long, default_value_t = 0.85)]
        width_mult: f32,
        /// Horizontal downsampling stride (4 = high-res 2x CTC timesteps for 6pt glyphs, 8 = ultra-fast)
        #[arg(long, default_value_t = 4)]
        horiz_stride: usize,
        #[arg(long, default_value_t = 12000)]
        steps: usize,
        #[arg(long, default_value_t = 96)]
        batch_size: usize,
        #[arg(long, default_value_t = 3e-3)]
        lr: f64,
        #[arg(long, default_value_t = 400)]
        warmup_steps: usize,
        #[arg(long, default_value_t = 500)]
        eval_every: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        /// Optional path to a `.bpk` Burnpack checkpoint to resume/fine-tune from
        #[arg(long)]
        resume_from: Option<PathBuf>,
    },
}

fn cosine_lr(step: usize, total_steps: usize, warmup_steps: usize, max_lr: f64) -> f64 {
    let min_lr = max_lr * 0.01;
    if step < warmup_steps {
        return max_lr * ((step + 1) as f64) / (warmup_steps.max(1) as f64);
    }
    let progress = ((step - warmup_steps) as f64)
        / ((total_steps.saturating_sub(warmup_steps)).max(1) as f64);
    let cos = 0.5 * (1.0 + (std::f64::consts::PI * progress.clamp(0.0, 1.0)).cos());
    min_lr + (max_lr - min_lr) * cos
}

fn export_dynamic_onnx(model: &NebulaRecNano, path: &Path) -> Result<u64> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let flex_dev = Device::flex();
    let eval_model = model.clone().valid().fork(&flex_dev);
    let sample = Tensor::<4>::zeros([2, 3, 48, 320], &flex_dev);
    let validation = Tensor::<4>::zeros([3, 3, 48, 640], &flex_dev);
    let specs = [InputSpec::new([
        AxisSpec::dynamic("batch"),
        AxisSpec::Static,
        AxisSpec::Static,
        AxisSpec::dynamic("width"),
    ])];
    let onnx = OnnxExporter::new().export_dynamic(
        &eval_model,
        sample,
        validation,
        &specs,
        NebulaRecNano::forward_logits_bct,
    )?;
    onnx.save(path)?;
    Ok(std::fs::metadata(path)?.len())
}

fn eval_batch(
    eval_model: &NebulaRecNano,
    batch: SynthBatch,
    vocab: &Vocab,
    eval_dev: &Device,
) -> (f32, usize, usize, Vec<(String, String)>) {
    let x = Tensor::<4>::from_data(
        TensorData::new(batch.images_chw, [batch.batch_size, 3, 48, batch.bucket_w]),
        eval_dev,
    );
    let logits = eval_model.forward_logits(x); // [B, T, C]
    let [b, t, _c] = logits.dims();
    let argmax = logits.argmax(2).squeeze_dim::<2>(2); // [B, T]
    let ids_vec: Vec<i32> = argmax
        .into_data()
        .convert::<i32>()
        .try_into_vec::<i32>()
        .unwrap_or_default();

    let mut total_cer = 0.0f32;
    let mut exact = 0usize;
    let mut examples = Vec::new();
    for i in 0..b {
        let row: Vec<usize> = ids_vec[i * t..(i + 1) * t]
            .iter()
            .map(|&v| v.max(0) as usize)
            .collect();
        let pred = vocab.decode_greedy(&row);
        let gt = &batch.texts[i];
        total_cer += cer(&pred, gt);
        if pred == *gt {
            exact += 1;
        }
        if examples.len() < 3 {
            examples.push((gt.clone(), pred));
        }
    }
    (total_cer, exact, b, examples)
}

fn evaluate_val(
    model: &NebulaRecNano,
    fonts: &FontBank,
    corpus: &TextCorpus,
    vocab: &Vocab,
    real_val: Option<&RealCropShard>,
    eval_dev: &Device,
    val_seed: u64,
) -> (f32, f32, Option<(f32, f32)>, Vec<(String, String)>) {
    let eval_model = model.clone().valid();

    let mut synth_cer = 0.0f32;
    let mut synth_exact = 0usize;
    let mut synth_total = 0usize;
    let mut examples = Vec::new();

    for (bi, &bucket_w) in [160usize, 320, 640].iter().enumerate() {
        let batch = generate_batch(
            fonts,
            corpus,
            vocab,
            64,
            bucket_w,
            val_seed + (bi as u64) * 997,
        );
        let (c, ex, n, exs) = eval_batch(&eval_model, batch, vocab, eval_dev);
        synth_cer += c;
        synth_exact += ex;
        synth_total += n;
        if examples.len() < 3 {
            examples.extend(exs.into_iter().take(1));
        }
    }

    let real_metrics = real_val.map(|rv| {
        let mut r_cer = 0.0f32;
        let mut r_exact = 0usize;
        let mut r_total = 0usize;
        // Evaluate real crops across 320, 640, 1280 buckets
        for &bw in &[320usize, 640, 1280] {
            if let Some(batch) = rv.build_eval_batch(bw, 128) {
                let (c, ex, n, exs) = eval_batch(&eval_model, batch, vocab, eval_dev);
                r_cer += c;
                r_exact += ex;
                r_total += n;
                if bw == 640 {
                    examples.extend(exs.into_iter().take(3));
                }
            }
        }
        (
            r_cer / (r_total.max(1) as f32),
            (r_exact as f32) / (r_total.max(1) as f32),
        )
    });

    (
        synth_cer / (synth_total.max(1) as f32),
        (synth_exact as f32) / (synth_total.max(1) as f32),
        real_metrics,
        examples,
    )
}

fn build_mixed_batch(
    fonts: &FontBank,
    corpus: &TextCorpus,
    vocab: &Vocab,
    real_shard: Option<&RealCropShard>,
    real_pool: Option<&[usize]>,
    real_ratio: f32,
    batch_size: usize,
    bucket_w: usize,
    base_seed: u64,
) -> SynthBatch {
    let n_real = match (real_shard, real_pool) {
        (Some(_), Some(pool)) if !pool.is_empty() => {
            ((batch_size as f32) * real_ratio.clamp(0.0, 1.0)).round() as usize
        }
        _ => 0,
    };

    let items: Vec<(Vec<f32>, Vec<i32>, String)> = (0..batch_size)
        .into_par_iter()
        .map(|i| {
            let s = base_seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((i as u64).wrapping_mul(1442695040888963407) + 1);
            if i < n_real {
                let shard = real_shard.unwrap();
                let pool = real_pool.unwrap();
                let pick = pool[(s as usize) % pool.len()];
                shard.sample_one(pick, bucket_w, true, s ^ 0x9E37_79B9_7F4A_7C15)
            } else {
                synthesize_one(fonts, corpus, vocab, bucket_w, s)
            }
        })
        .collect();

    pack_items(items, bucket_w)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::SmokeTest {
            num_classes,
            width_mult,
            horiz_stride,
            export_onnx,
        } => {
            let cuda_dev = Device::cuda(0);
            let train_dev = cuda_dev.clone().autodiff();
            println!(
                "[nebula-train] SmokeTest: NebulaRecNano v3 (classes={num_classes}, width_mult={width_mult}, horiz_stride={horiz_stride}) on CUDA(0)..."
            );
            let mut model = NebulaRecNano::new(num_classes, width_mult, horiz_stride, &train_dev);
            println!("[nebula-train] Total trainable params: {}", model.num_params());

            let ctc = CTCLossConfig::new().with_blank(0).with_zero_infinity(true).init();
            let mut optim = AdamWConfig::new().init();

            let x = Tensor::<4>::random(
                [4, 3, 48, 320],
                burn::tensor::Distribution::Uniform(-1.0, 1.0),
                &train_dev,
            );
            let targets = Tensor::<2, Int>::from_data(
                TensorData::new(vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [4, 3]),
                &train_dev,
            );
            let t_steps = (320 / horiz_stride) as i32;
            let input_lengths =
                Tensor::<1, Int>::from_data(TensorData::new(vec![t_steps; 4], [4]), &train_dev);
            let target_lengths =
                Tensor::<1, Int>::from_data(TensorData::new(vec![3i32; 4], [4]), &train_dev);

            for step in 0..5 {
                let logits = model.forward_logits(x.clone());
                let log_probs = log_softmax(logits, 2).swap_dims(0, 1);
                let loss = ctc
                    .forward(
                        log_probs,
                        targets.clone(),
                        input_lengths.clone(),
                        target_lengths.clone(),
                    )
                    .mean();
                let loss_val: f32 = loss.clone().into_scalar();
                let grads = loss.backward();
                let grads = GradientsParams::from_grads(grads, &model);
                model = optim.step(1e-3, model, grads);
                println!("  step {step}: ctc_loss = {loss_val:.4}");
            }

            let sz = export_dynamic_onnx(&model, &export_onnx)?;
            println!(
                "[nebula-train] SUCCESS! Saved ONNX ({:.2} MB) to {}",
                (sz as f64) / (1024.0 * 1024.0),
                export_onnx.display()
            );
        }
        Cmd::Train {
            out_dir,
            dict_path,
            corpus_file,
            real_shard,
            real_val_shard,
            real_ratio,
            width_mult,
            horiz_stride,
            steps,
            batch_size,
            lr,
            warmup_steps,
            eval_every,
            seed,
            resume_from,
        } => {
            std::fs::create_dir_all(&out_dir)?;
            let final_dict_path = out_dir.join("nebula_nano_dict.txt");
            let vocab = Arc::new(if let Some(dp) = dict_path {
                std::fs::copy(&dp, &final_dict_path)?;
                Vocab::from_file(&final_dict_path)?
            } else {
                Vocab::build_compact_doc2md(&final_dict_path)?
            });
            let fonts = Arc::new(FontBank::load_system_fonts()?);
            let corpus = Arc::new(TextCorpus::load(corpus_file.as_deref(), &vocab)?);

            let real_train = if !real_shard.is_empty() {
                let s = RealCropShard::load_many(&real_shard, &vocab)?;
                println!(
                    "[nebula-train] Loaded {} REAL train shard(s): {} crops (real_ratio={:.0}%)",
                    real_shard.len(),
                    s.total_entries,
                    real_ratio * 100.0
                );
                Some(Arc::new(s))
            } else {
                None
            };
            let real_val = match real_val_shard {
                Some(ref p) => {
                    let s = RealCropShard::load(p, &vocab)?;
                    println!(
                        "[nebula-train] Loaded REAL val shard: {} held-out crops",
                        s.total_entries
                    );
                    Some(s)
                }
                None => None,
            };

            // Precompute per-bucket eligible pools for all 7 exact inference buckets
            let unique_buckets = [160usize, 240, 320, 480, 640, 960, 1280];
            let mut real_pools: HashMap<usize, Vec<usize>> = HashMap::new();
            if let Some(ref rt) = real_train {
                let mut prev = 0usize;
                for &bw in &unique_buckets {
                    let pool = rt.eligible_indices(bw, prev);
                    println!("  [real pool] bucket_w={bw:4} -> {} crops", pool.len());
                    real_pools.insert(bw, pool);
                    prev = bw;
                }
            }
            let real_pools = Arc::new(real_pools);

            println!(
                "[nebula-train] Loaded fonts: serif={}, sans={}, mono={} (total={}) | prose_lines={} | dict_words={} | vocab_classes={}",
                fonts.serif.len(),
                fonts.sans.len(),
                fonts.mono.len(),
                fonts.serif.len() + fonts.sans.len() + fonts.mono.len(),
                corpus.prose_lines.len(),
                corpus.dict_words.len(),
                vocab.num_classes()
            );

            let cuda_dev = Device::cuda(0);
            let train_dev = cuda_dev.clone().autodiff();
            let mut model =
                NebulaRecNano::new(vocab.num_classes(), width_mult, horiz_stride, &train_dev);
            if let Some(ref ckpt) = resume_from {
                let mut store = BurnpackStore::from_file(ckpt);
                model
                    .load_from(&mut store)
                    .map_err(|e| anyhow::anyhow!("failed to load {}: {e:?}", ckpt.display()))?;
                println!("[nebula-train] Resumed weights from {}", ckpt.display());
            }
            let params = model.num_params();
            println!(
                "[nebula-train] Initialized NebulaRecNano v3 (width_mult={width_mult}, stride=W/{horiz_stride}, classes={}, params={params}, ~{:.2} MB FP32, fusion=ON, prefetch=6) on CUDA(0)",
                vocab.num_classes(),
                (params as f64 * 4.0) / (1024.0 * 1024.0)
            );

            let ctc = CTCLossConfig::new().with_blank(0).with_zero_infinity(true).init();
            let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();

            let mut best_score = f32::INFINITY;
            let raw_onnx_path = out_dir.join("nebula_nano_rec_raw.onnx");
            let best_ckpt_path = out_dir.join("best_model.bpk");
            let t_start = Instant::now();
            let mut smooth_loss = 0.0f32;

            // Exact 7-bucket curriculum matching nebula-ocr-core inference!
            let buckets = [320usize, 480, 640, 240, 320, 960, 160, 480, 640, 1280, 320, 640];

            // Background prefetch thread so CPU augmentation/synthesis overlaps 100% with GPU compute
            let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, usize, SynthBatch)>(6);
            {
                let fonts_bg = Arc::clone(&fonts);
                let corpus_bg = Arc::clone(&corpus);
                let vocab_bg = Arc::clone(&vocab);
                let real_train_bg = real_train.as_ref().map(Arc::clone);
                let real_pools_bg = Arc::clone(&real_pools);
                std::thread::spawn(move || {
                    for step in 1..=steps {
                        let bucket_w = buckets[step % buckets.len()];
                        let bs = if bucket_w >= 1280 {
                            (batch_size / 3).max(16)
                        } else if bucket_w >= 960 {
                            (batch_size / 2).max(16)
                        } else if bucket_w >= 640 {
                            (batch_size * 2 / 3).max(24)
                        } else {
                            batch_size
                        };
                        let pool = real_pools_bg.get(&bucket_w).map(|v| v.as_slice());
                        let batch = build_mixed_batch(
                            &fonts_bg,
                            &corpus_bg,
                            &vocab_bg,
                            real_train_bg.as_deref(),
                            pool,
                            real_ratio,
                            bs,
                            bucket_w,
                            seed + (step as u64),
                        );
                        if tx.send((bucket_w, bs, batch)).is_err() {
                            break;
                        }
                    }
                });
            }

            for step in 1..=steps {
                let (bucket_w, bs, batch) = rx
                    .recv()
                    .map_err(|e| anyhow::anyhow!("prefetch worker exited early: {e}"))?;
                let t_steps = (bucket_w / horiz_stride) as i32;

                let x = Tensor::<4>::from_data(
                    TensorData::new(batch.images_chw, [batch.batch_size, 3, 48, bucket_w]),
                    &train_dev,
                );
                let targets = Tensor::<2, Int>::from_data(
                    TensorData::new(batch.targets, [batch.batch_size, batch.max_target_len]),
                    &train_dev,
                );
                let input_lengths = Tensor::<1, Int>::from_data(
                    TensorData::new(vec![t_steps; batch.batch_size], [batch.batch_size]),
                    &train_dev,
                );
                let target_lengths = Tensor::<1, Int>::from_data(
                    TensorData::new(batch.target_lens, [batch.batch_size]),
                    &train_dev,
                );

                let logits = model.forward_logits(x); // [B, T, C]
                let log_probs = log_softmax(logits, 2).swap_dims(0, 1); // [T, B, C]
                let loss = ctc
                    .forward(log_probs, targets, input_lengths, target_lengths)
                    .mean();
                let loss_val: f32 = loss.clone().into_scalar();
                if loss_val.is_finite() {
                    let grads = loss.backward();
                    let grads = GradientsParams::from_grads(grads, &model);
                    let cur_lr = cosine_lr(step - 1, steps, warmup_steps, lr);
                    model = optim.step(cur_lr, model, grads);
                    smooth_loss = if smooth_loss == 0.0 {
                        loss_val
                    } else {
                        0.92 * smooth_loss + 0.08 * loss_val
                    };
                }

                if step == 1 || step % 100 == 0 || step == steps {
                    let cur_lr = cosine_lr(step - 1, steps, warmup_steps, lr);
                    let elapsed = t_start.elapsed().as_secs_f64();
                    let sps = (step as f64) / elapsed.max(1e-6);
                    println!(
                        "step {step:5}/{steps} | w={bucket_w:4} bs={bs:3} | loss={loss_val:7.4} (ema={smooth_loss:7.4}) | lr={cur_lr:.2e} | {sps:.2} steps/s | {:.1}s",
                        elapsed
                    );
                }

                if step % eval_every == 0 || step == steps {
                    let (synth_cer, synth_exact, real_m, examples) = evaluate_val(
                        &model,
                        &fonts,
                        &corpus,
                        &vocab,
                        real_val.as_ref(),
                        &cuda_dev,
                        999_983,
                    );
                    let score = if let Some((rc, re)) = real_m {
                        println!(
                            "  [EVAL step={step}] REAL_CER={:.2}% (exact={:.2}%) | SYNTH_CER={:.2}% (exact={:.2}%)",
                            rc * 100.0,
                            re * 100.0,
                            synth_cer * 100.0,
                            synth_exact * 100.0
                        );
                        0.75 * rc + 0.25 * synth_cer
                    } else {
                        println!(
                            "  [EVAL step={step}] SYNTH_CER={:.2}% (exact={:.2}%)",
                            synth_cer * 100.0,
                            synth_exact * 100.0
                        );
                        synth_cer
                    };
                    for (gt, pred) in examples {
                        println!("    GT  : {gt}");
                        println!("    PRED: {pred}");
                    }
                    if score < best_score {
                        best_score = score;
                        let mut store = BurnpackStore::from_file(&best_ckpt_path);
                        let _ = model.save_into(&mut store);
                        let sz = export_dynamic_onnx(&model, &raw_onnx_path)?;
                        println!(
                            "  [EXPORT] New best (score={:.2}%)! Saved {} ({:.2} MB FP32) + {}",
                            best_score * 100.0,
                            raw_onnx_path.display(),
                            (sz as f64) / (1024.0 * 1024.0),
                            best_ckpt_path.display()
                        );
                    }
                }
            }

            println!(
                "[nebula-train] DONE in {:.1}s | best_combined_CER={:.2}% | raw_onnx={}",
                t_start.elapsed().as_secs_f64(),
                best_score * 100.0,
                raw_onnx_path.display()
            );
        }
    }
    Ok(())
}

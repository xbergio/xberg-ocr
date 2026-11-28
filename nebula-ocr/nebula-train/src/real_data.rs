//! Ultra-fast zero-I/O real scanned & handwritten document crop loader for pure-Rust `nebula-train`.
//!
//! Reads binary shards (`*.idx` + `*.bin`) produced by `build_real_crops_shard.py` directly into
//! RAM and yields width-matched, lightly augmented `[3, 48, bucket_w]` BGR `[-1, 1]` right-zero-padded
//! tensors matching `oar-ocr-core::normalize_crnn_chw_into` bit-for-bit.

use anyhow::{Context, Result};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::path::Path;

use crate::synth::SynthBatch;
use crate::vocab::Vocab;

#[derive(Debug, Clone)]
struct ShardEntry {
    img_off: usize,
    width: usize,
    text: String,
    target_ids: Vec<i32>,
}

pub struct RealCropShard {
    data: Vec<u8>,
    entries: Vec<ShardEntry>,
    /// Indices grouped by bucket upper bound so every batch samples non-squished crops.
    pub total_entries: usize,
}

impl RealCropShard {
    pub fn load(prefix: &Path, vocab: &Vocab) -> Result<Self> {
        Self::load_many(&[prefix.to_path_buf()], vocab)
    }

    /// Load and concatenate one or more binary crop shards into a single zero-I/O RAM buffer.
    pub fn load_many(prefixes: &[std::path::PathBuf], vocab: &Vocab) -> Result<Self> {
        let mut data = Vec::new();
        let mut entries = Vec::new();

        for prefix in prefixes {
            let idx_path = prefix.with_extension("idx");
            let bin_path = prefix.with_extension("bin");

            let idx_bytes = std::fs::read(&idx_path).with_context(|| {
                format!("failed to read real shard index {}", idx_path.display())
            })?;
            let shard_data = std::fs::read(&bin_path).with_context(|| {
                format!("failed to read real shard data {}", bin_path.display())
            })?;

            anyhow::ensure!(idx_bytes.len() >= 8, "corrupt shard index (too short)");
            let magic = u32::from_le_bytes(idx_bytes[0..4].try_into().unwrap());
            anyhow::ensure!(magic == 0x4E454231, "invalid shard magic {magic:#x}");
            let count = u32::from_le_bytes(idx_bytes[4..8].try_into().unwrap()) as usize;
            anyhow::ensure!(
                idx_bytes.len() >= 8 + count * 24,
                "truncated shard index: expected {} bytes",
                8 + count * 24
            );

            let base_off = data.len();
            data.extend_from_slice(&shard_data);

            entries.reserve(count);
            for i in 0..count {
                let off = 8 + i * 24;
                let img_off =
                    u64::from_le_bytes(idx_bytes[off..off + 8].try_into().unwrap()) as usize;
                let width =
                    u32::from_le_bytes(idx_bytes[off + 8..off + 12].try_into().unwrap()) as usize;
                let text_len =
                    u32::from_le_bytes(idx_bytes[off + 12..off + 16].try_into().unwrap()) as usize;
                let text_off =
                    u64::from_le_bytes(idx_bytes[off + 16..off + 24].try_into().unwrap()) as usize;

                let img_len = 48usize * width * 3;
                if img_off + img_len > shard_data.len() || text_off + text_len > shard_data.len() {
                    continue;
                }
                let Ok(text) = std::str::from_utf8(&shard_data[text_off..text_off + text_len])
                else {
                    continue;
                };
                let target_ids = vocab.encode(text);
                if target_ids.is_empty() {
                    continue;
                }
                entries.push(ShardEntry {
                    img_off: base_off + img_off,
                    width,
                    text: text.to_string(),
                    target_ids,
                });
            }
        }

        let total_entries = entries.len();
        anyhow::ensure!(total_entries > 0, "no valid real crops loaded from {:?}", prefixes);
        Ok(Self {
            data,
            entries,
            total_entries,
        })
    }

    /// Return entry indices whose `width` fits comfortably inside `bucket_w` (preferring crops
    /// close to `bucket_w` so long buckets train on long lines and short buckets on short lines).
    pub fn eligible_indices(&self, bucket_w: usize, prev_bucket_w: usize) -> Vec<usize> {
        let tight: Vec<usize> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                if e.width <= bucket_w && e.width > prev_bucket_w.saturating_sub(32) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        if tight.len() >= 64 {
            return tight;
        }
        let relaxed: Vec<usize> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| if e.width <= bucket_w { Some(i) } else { None })
            .collect();
        if !relaxed.is_empty() {
            relaxed
        } else {
            (0..self.entries.len()).collect()
        }
    }

    /// Sample one real crop, apply optional light online augmentation, and pack into CHW `[3, 48, bucket_w]`.
    pub fn sample_one(
        &self,
        entry_idx: usize,
        bucket_w: usize,
        augment: bool,
        seed: u64,
    ) -> (Vec<f32>, Vec<i32>, String) {
        let e = &self.entries[entry_idx];
        let mut rng = SmallRng::seed_from_u64(seed);
        let src_w = e.width;
        let src_h = 48usize;
        let raw = &self.data[e.img_off..e.img_off + src_h * src_w * 3];

        // Light online horizontal stretch + vertical shift + brightness/contrast jitter
        let (stretch, shift_y, contrast, bias, noise_std) = if augment {
            (
                rng.random_range(0.88..=1.12f32),
                rng.random_range(-2.0..=2.0f32),
                rng.random_range(0.80..=1.22f32),
                rng.random_range(-0.10..=0.10f32),
                if rng.random_bool(0.35) {
                    rng.random_range(0.01..=0.045f32)
                } else {
                    0.0
                },
            )
        } else {
            (1.0, 0.0, 1.0, 0.0, 0.0)
        };

        let dst_w = ((src_w as f32 * stretch).round() as usize).clamp(8, bucket_w);
        let sx_scale = (src_w as f32) / (dst_w as f32);

        let plane = src_h * bucket_w;
        let mut chw = vec![0.0f32; 3 * plane];

        for y in 0..src_h {
            let sy = (y as f32 + shift_y).clamp(0.0, (src_h - 1) as f32);
            let y0 = (sy.floor() as usize).min(src_h - 1);
            let y1 = (y0 + 1).min(src_h - 1);
            let fy = sy - (y0 as f32);
            let row_off = y * bucket_w;

            for x in 0..dst_w {
                let sx = (((x as f32) + 0.5) * sx_scale - 0.5).clamp(0.0, (src_w - 1) as f32);
                let x0 = (sx.floor() as usize).min(src_w - 1);
                let x1 = (x0 + 1).min(src_w - 1);
                let fx = sx - (x0 as f32);

                let i00 = (y0 * src_w + x0) * 3;
                let i01 = (y0 * src_w + x1) * 3;
                let i10 = (y1 * src_w + x0) * 3;
                let i11 = (y1 * src_w + x1) * 3;

                let n = if noise_std > 0.0 {
                    (rng.random::<f32>() - 0.5) * 2.0 * noise_std
                } else {
                    0.0
                };

                // Bilinear sample RGB in [0, 1] -> contrast/bias -> BGR in [-1, 1]
                let mut rgb = [0.0f32; 3];
                for c in 0..3 {
                    let top = (raw[i00 + c] as f32) * (1.0 - fx) + (raw[i01 + c] as f32) * fx;
                    let bot = (raw[i10 + c] as f32) * (1.0 - fx) + (raw[i11 + c] as f32) * fx;
                    let v = (top * (1.0 - fy) + bot * fy) / 255.0;
                    let adj = ((v - 0.5) * contrast + 0.5 + bias + n).clamp(0.0, 1.0);
                    rgb[c] = adj * 2.0 - 1.0;
                }
                // BGR order matching PaddleOCR / oar-ocr-core `normalize_crnn_chw_into`!
                chw[row_off + x] = rgb[2];
                chw[plane + row_off + x] = rgb[1];
                chw[2 * plane + row_off + x] = rgb[0];
            }
        }

        // Ensure CTC feasibility against bucket_w / 8
        let t_steps = bucket_w / 8;
        let mut text = e.text.clone();
        let mut target_ids = e.target_ids.clone();
        let ctc_min_len = |ids: &[i32]| -> usize {
            if ids.is_empty() {
                return 0;
            }
            let repeats = ids.windows(2).filter(|w| w[0] == w[1]).count();
            ids.len() + repeats
        };
        while ctc_min_len(&target_ids) + 2 > t_steps && !target_ids.is_empty() {
            text.pop();
            target_ids = e.target_ids[..target_ids.len() - 1].to_vec();
        }
        (chw, target_ids, text)
    }

    /// Build a full validation batch from the real shard for a given bucket width.
    pub fn build_eval_batch(&self, bucket_w: usize, max_items: usize) -> Option<SynthBatch> {
        let idxs: Vec<usize> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| if e.width <= bucket_w { Some(i) } else { None })
            .take(max_items)
            .collect();
        if idxs.is_empty() {
            return None;
        }
        let items: Vec<(Vec<f32>, Vec<i32>, String)> = idxs
            .into_par_iter()
            .map(|idx| self.sample_one(idx, bucket_w, false, idx as u64))
            .collect();
        Some(pack_items(items, bucket_w))
    }
}

/// Pack a list of `(chw, target_ids, text)` items into a contiguous [`SynthBatch`].
pub fn pack_items(items: Vec<(Vec<f32>, Vec<i32>, String)>, bucket_w: usize) -> SynthBatch {
    let batch_size = items.len();
    let max_target_len = items
        .iter()
        .map(|(_, ids, _)| ids.len())
        .max()
        .unwrap_or(1)
        .max(1);

    let img_elems = 3 * 48 * bucket_w;
    let mut images_chw = Vec::with_capacity(batch_size * img_elems);
    let mut targets = vec![0i32; batch_size * max_target_len];
    let mut target_lens = Vec::with_capacity(batch_size);
    let mut texts = Vec::with_capacity(batch_size);

    for (bi, (chw, ids, txt)) in items.into_iter().enumerate() {
        images_chw.extend_from_slice(&chw);
        target_lens.push(ids.len() as i32);
        for (ti, &id) in ids.iter().enumerate() {
            targets[bi * max_target_len + ti] = id;
        }
        texts.push(txt);
    }

    SynthBatch {
        images_chw,
        targets,
        target_lens,
        texts,
        batch_size,
        bucket_w,
        max_target_len,
    }
}

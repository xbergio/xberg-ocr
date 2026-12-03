//! `NebulaWorld-1C v3`: Ultra-compact 2.30 MB INT8 (7.04 MB FP32) 5-script multilingual
//! CTC line recognizer covering the world's Top-5 Spoken + Top-5 Business languages:
//! Latin (EN/ES/FR/DE/PT), Simplified Chinese (Hans), Hindi/Devanagari (Deva),
//! Arabic (Arab, with automatic RTL CTC un-reversal), and Japanese (Jpan).
//!
//! Designed for strict 1-Core · 1-Thread CPU production (~4.07 ms/line):
//! - Loaded lazily on first non-Latin / multilingual request (`0 B` RAM & `0.00 ms` on English/Latin).
//! - Uses exact RGB `[-1, 1]` normalization with `+1.0` (white) right-padding matching training.

use std::path::{Path, PathBuf};

use image::{RgbImage, imageops::FilterType};
use oar_ocr_core::core::config::{ModelInferenceConfig, OrtSessionConfig};
use oar_ocr_core::core::inference::OrtInfer;
use oar_ocr_core::processors::simd::argmax as simd_argmax;
use ort::session::SessionInputs;
use ort::value::TensorRef;

use crate::{NebulaError, select_bucket_index};

pub const WORLD_REC_HEIGHT: usize = 48;
pub const WORLD_REC_MAX_WIDTH: usize = 448;
pub const WORLD_WIDTH_BUCKETS: [usize; 4] = [128, 256, 384, 448];

/// Returns `true` for Arabic script characters (Basic, Supplement, Extended-A, Presentation Forms).
#[inline]
pub fn is_arabic_char(c: char) -> bool {
    matches!(
        c as u32,
        0x0600..=0x06FF
            | 0x0750..=0x077F
            | 0x08A0..=0x08FF
            | 0xFB50..=0xFDFF
            | 0xFE70..=0xFEFF
    )
}

/// Returns `true` when `lang` explicitly requests Arabic.
pub fn lang_requests_arabic(lang: &str) -> bool {
    lang.split(|c: char| matches!(c, '+' | ',' | '_' | '-' | ' ' | ';'))
        .map(|tok| tok.trim().to_ascii_lowercase())
        .any(|tok| matches!(tok.as_str(), "ar" | "ara" | "arab" | "arabic"))
}

/// Returns `true` when `lang` requests Hindi/Devanagari, Arabic, or explicit multilingual (`world`/`multi`).
pub fn lang_requests_non_cjk_world(lang: &str) -> bool {
    lang.split(|c: char| matches!(c, '+' | ',' | '_' | '-' | ' ' | ';'))
        .map(|tok| tok.trim().to_ascii_lowercase())
        .any(|tok| {
            matches!(
                tok.as_str(),
                "hi" | "hin"
                    | "deva"
                    | "hindi"
                    | "ar"
                    | "ara"
                    | "arab"
                    | "arabic"
                    | "world"
                    | "multi"
                    | "multilingual"
            )
        })
}

/// Locate default `NebulaWorld-1C v3` ONNX & dictionary paths (prefers 2.30 MB INT8, falls back to 7.04 MB FP32).
pub fn default_world_model_paths() -> Option<(PathBuf, PathBuf)> {
    let disabled = std::env::var("NEBULA_OCR_WORLD")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        .unwrap_or(false);
    if disabled {
        return None;
    }

    let explicit_model = std::env::var("NEBULA_OCR_WORLD_MODEL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let explicit_dict = std::env::var("NEBULA_OCR_WORLD_DICT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);

    let dir = if let Ok(d) = std::env::var("NEBULA_OCR_WORLD_DIR")
        && !d.trim().is_empty()
    {
        PathBuf::from(d)
    } else if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join("nebula-ocr/models/nebula-world-1c-v3")
    } else {
        PathBuf::from("models/nebula-world-1c-v3")
    };

    let model_path = explicit_model.unwrap_or_else(|| {
        let int8 = dir.join("nebula_world_1c_v3_int8.onnx");
        if int8.exists() {
            int8
        } else {
            dir.join("nebula_world_1c_v3_fp32.onnx")
        }
    });
    let dict_path = explicit_dict.unwrap_or_else(|| dir.join("nebula_world_dict.txt"));

    if model_path.exists() && dict_path.exists() {
        Some((model_path, dict_path))
    } else {
        None
    }
}

/// Greedy CTC decoder for `NebulaWorld-1C v3` (`0 = blank`, `1..=dict.len() = dict[idx - 1]`).
/// Automatically reverses RTL Arabic lines to match `WorldOCRDeskewDataset` CTC target reversal.
pub fn decode_world_ctc_item(
    probs: &[f32],
    seq_len: usize,
    vocab_size: usize,
    dict: &[char],
    lang: &str,
) -> (String, f32) {
    let mut text = String::new();
    let mut prev: usize = 0;
    let mut conf_sum: f32 = 0.0;
    let mut count: usize = 0;

    for t in 0..seq_len {
        let row = &probs[t * vocab_size..(t + 1) * vocab_size];
        let (idx, prob) = simd_argmax(row).unwrap_or((0, 0.0));
        if idx != 0 && idx != prev
            && let Some(&ch) = dict.get(idx - 1)
        {
            text.push(ch);
            conf_sum += prob;
            count += 1;
        }
        prev = idx;
    }

    let conf = if count > 0 {
        (conf_sum / count as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Un-reverse Arabic RTL CTC output (trained with `ctc_txt = txt[::-1]` for Arab script).
    let mut n_arabic = 0usize;
    let mut n_other_alpha = 0usize;
    for c in text.chars() {
        if is_arabic_char(c) {
            n_arabic += 1;
        } else if c.is_alphabetic() {
            n_other_alpha += 1;
        }
    }
    if n_arabic > 0 && (lang_requests_arabic(lang) || n_arabic >= n_other_alpha) {
        text = text.chars().rev().collect();
    }

    (text, conf)
}

/// In-process `NebulaWorld-1C v3` multilingual CTC recognizer.
pub struct NebulaWorldRecognizer {
    infer: OrtInfer,
    dict: Vec<char>,
}

impl NebulaWorldRecognizer {
    pub fn new(
        model_path: &Path,
        dict_path: &Path,
        ort_cfg: OrtSessionConfig,
    ) -> Result<Self, NebulaError> {
        let dict_text = std::fs::read_to_string(dict_path)?;
        // Preserve leading space line (`nebula_world_dict.txt` line 1 is `' '`).
        let dict: Vec<char> = dict_text
            .split('\n')
            .filter_map(|line| {
                let l = line.strip_suffix('\r').unwrap_or(line);
                l.chars().next()
            })
            .collect();
        if dict.is_empty() {
            return Err(NebulaError::Config(format!(
                "world recognizer dictionary is empty: {}",
                dict_path.display()
            )));
        }

        let model_cfg = ModelInferenceConfig::new()
            .model_name("nebula_world_1c_v3")
            .ort_session(ort_cfg);
        let infer = OrtInfer::from_config(&model_cfg, model_path, Some("x"))?;
        Ok(Self { infer, dict })
    }

    /// Recognize a batch of line crops with fixed-width bucketing (`128/256/384/448`)
    /// and exact RGB `[-1, 1]` + white (`+1.0`) padding.
    pub fn recognize_crops(
        &self,
        crops: &[&RgbImage],
        lang: &str,
        batch_limit: usize,
    ) -> Result<Vec<(String, f32)>, NebulaError> {
        let n = crops.len();
        let mut results: Vec<(String, f32)> = vec![(String::new(), 0.0); n];
        if n == 0 {
            return Ok(results);
        }

        let mut bucket_groups: [Vec<(usize, usize)>; 4] = Default::default();
        for (idx, crop) in crops.iter().enumerate() {
            let ratio = crop.width() as f32 / crop.height().max(1) as f32;
            let scaled_w = ((WORLD_REC_HEIGHT as f32 * ratio).round() as usize)
                .clamp(1, WORLD_REC_MAX_WIDTH);
            let b_idx = select_bucket_index(scaled_w, &WORLD_WIDTH_BUCKETS);
            bucket_groups[b_idx].push((idx, scaled_w));
        }

        let batch_cap = batch_limit.max(1);
        let mut sess = self.infer.get_session(0)?;

        for (b_idx, group) in bucket_groups.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let bucket_w = WORLD_WIDTH_BUCKETS[b_idx];
            let plane = WORLD_REC_HEIGHT * bucket_w;
            let image_len = 3 * plane;

            for chunk in group.chunks(batch_cap) {
                let bs = chunk.len();
                // White canvas right-padding: (255/255 - 0.5) / 0.5 = +1.0
                let mut tensor_data = vec![1.0f32; bs * image_len];

                for (bi, &(crop_idx, resized_w)) in chunk.iter().enumerate() {
                    let resized = image::imageops::resize(
                        crops[crop_idx],
                        resized_w as u32,
                        WORLD_REC_HEIGHT as u32,
                        FilterType::Triangle,
                    );
                    let dst = &mut tensor_data[bi * image_len..(bi + 1) * image_len];
                    let raw = resized.as_raw();
                    for y in 0..WORLD_REC_HEIGHT {
                        let row_off = y * bucket_w;
                        let src_row = y * resized_w * 3;
                        for x in 0..resized_w {
                            let p = src_row + x * 3;
                            let o = row_off + x;
                            dst[o] = (raw[p] as f32 / 255.0 - 0.5) * 2.0;
                            dst[plane + o] = (raw[p + 1] as f32 / 255.0 - 0.5) * 2.0;
                            dst[2 * plane + o] = (raw[p + 2] as f32 / 255.0 - 0.5) * 2.0;
                        }
                    }
                }

                let inp = TensorRef::from_array_view((
                    vec![bs as i64, 3, WORLD_REC_HEIGHT as i64, bucket_w as i64],
                    tensor_data.as_slice(),
                ))
                .map_err(|e| NebulaError::Config(format!("world_rec input err: {e}")))?;

                let outputs = sess
                    .run(SessionInputs::from(vec![("x", inp.into_dyn())]))
                    .map_err(|e| NebulaError::Config(format!("world_rec run err: {e}")))?;
                let (shape, probs) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| NebulaError::Config(format!("world_rec out err: {e}")))?;

                let seq_len = shape.get(1).copied().unwrap_or(0) as usize;
                let vocab_size = shape.get(2).copied().unwrap_or(0) as usize;
                if seq_len == 0 || vocab_size == 0 {
                    continue;
                }
                let item_stride = seq_len * vocab_size;
                for (bi, &(crop_idx, _)) in chunk.iter().enumerate() {
                    let slice = &probs[bi * item_stride..(bi + 1) * item_stride];
                    results[crop_idx] =
                        decode_world_ctc_item(slice, seq_len, vocab_size, &self.dict, lang);
                }
            }
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_lang_routing_helpers_work() {
        assert!(lang_requests_non_cjk_world("hi"));
        assert!(lang_requests_non_cjk_world("hin"));
        assert!(lang_requests_non_cjk_world("en+hi"));
        assert!(lang_requests_non_cjk_world("ar"));
        assert!(lang_requests_non_cjk_world("ara-SA"));
        assert!(lang_requests_non_cjk_world("world"));
        assert!(!lang_requests_non_cjk_world("en"));
        assert!(!lang_requests_non_cjk_world("fr"));
        assert!(!lang_requests_non_cjk_world("zh"));
        assert!(lang_requests_arabic("ar"));
        assert!(!lang_requests_arabic("hi"));
    }

    #[test]
    fn ctc_decode_collapses_blanks_and_unreverses_arabic() {
        // dict[0] = ' ', dict[1] = 'م', dict[2] = 'ر', dict[3] = 'ح', dict[4] = 'ب', dict[5] = 'ا'
        let dict = vec![' ', 'م', 'ر', 'ح', 'ب', 'ا', 'A', 'B'];
        let vocab_size = dict.len() + 1;
        // Reversed Arabic CTC sequence for "مرحبا" -> ['ا', 'ب', 'ح', 'ر', 'م'] with repeats & blanks
        let seq = [6usize, 6, 0, 5, 4, 0, 3, 2]; // 6='ا', 5='ب', 4='ح', 3='ر', 2='م'
        let mut probs = vec![0.0f32; seq.len() * vocab_size];
        for (t, &idx) in seq.iter().enumerate() {
            probs[t * vocab_size + idx] = 0.95;
        }
        let (txt, conf) = decode_world_ctc_item(&probs, seq.len(), vocab_size, &dict, "ar");
        assert_eq!(txt, "مرحبا");
        assert!((conf - 0.95).abs() < 1e-4);

        // Pure Latin line even with lang="ar" should NOT reverse
        let seq_lat = [7usize, 8]; // 'A', 'B'
        let mut probs_lat = vec![0.0f32; seq_lat.len() * vocab_size];
        for (t, &idx) in seq_lat.iter().enumerate() {
            probs_lat[t * vocab_size + idx] = 0.98;
        }
        let (txt_lat, _) = decode_world_ctc_item(&probs_lat, seq_lat.len(), vocab_size, &dict, "ar");
        assert_eq!(txt_lat, "AB");
    }

    #[test]
    fn real_world_v3_int8_recognizes_five_scripts_on_1c_cpu() {
        let Some((model_path, dict_path)) = default_world_model_paths() else {
            return;
        };
        let smoke_dir = Path::new("/tmp/world_smoke");
        if !smoke_dir.join("Arab.png").exists() {
            return;
        }
        let ort_cfg = OrtSessionConfig::new()
            .with_execution_providers(vec![oar_ocr_core::core::config::OrtExecutionProvider::CPU])
            .with_intra_threads(1)
            .with_inter_threads(1);
        let rec = NebulaWorldRecognizer::new(&model_path, &dict_path, ort_cfg)
            .expect("load NebulaWorld-1C v3 INT8");

        let cases = [
            ("Latn", "en"),
            ("Hans", "zh"),
            ("Deva", "hi"),
            ("Arab", "ar"),
            ("Jpan", "ja"),
        ];
        for (sc, lang) in cases {
            let img = image::open(smoke_dir.join(format!("{sc}.png")))
                .expect("open smoke png")
                .to_rgb8();
            let t0 = std::time::Instant::now();
            let out = rec
                .recognize_crops(&[&img], lang, 1)
                .expect("recognize_crops");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let (ref text, conf) = out[0];
            println!("[Rust NebulaWorld-1C v3 INT8 | {sc} lang={lang}] {ms:.2} ms | conf={conf:.3} | pred={text:?}");
            assert!(!text.trim().is_empty(), "empty prediction for {sc}");
            if sc == "Arab" {
                assert!(text.chars().any(is_arabic_char), "expected Arabic chars in {text:?}");
            }
        }
    }
}

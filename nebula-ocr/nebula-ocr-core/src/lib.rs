//! `nebula-ocr-core`: Commercial-safe (Apache-2.0) in-process OCR engine wrapping
//! `oar-ocr` / `oar-ocr-core` with ONNX Runtime (CPU + CUDA EP).
//!
//! Features:
//! - Configurable DBNet `unclip_ratio` (default `1.3` for tight table-cell boxes)
//! - Fixed-width recognition bucketing (`48x160`, `48x320`, `48x640`, `48x1280`)
//! - Zero-copy raw RGB buffer entry point for in-process LiteParse integration
//! - Direct encoded-image entry point `recognize_page(image_bytes_or_buffer, lang)`

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use image::RgbImage;
use ndarray::{Array3, Array4};
use oar_ocr_core::core::config::{OrtExecutionProvider, OrtGraphOptimizationLevel, OrtSessionConfig};
use oar_ocr_core::models::recognition::{CRNNModel, CRNNModelBuilder};
use oar_ocr_core::predictors::{DocumentOrientationPredictor, TextDetectionPredictor};
use oar_ocr_core::processors::simd::{argmax as simd_argmax, normalize_crnn_chw_into};
use oar_ocr_core::utils::get_rotate_crop_image;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod chart_math;
pub mod table_layout;
pub mod world_rec;
pub use chart_math::{
    ChartMathMode, NebulaChartMathConfig, NebulaChartMathEngine, ParsedChartOutput,
    parse_chart_output,
};
pub use table_layout::{
    DetectedLayoutBlock, DetectedTable, DetectedTableCell, NebulaTableLayoutConfig,
    NebulaTableLayoutEngine, PageLayoutResult, TableMode, TextSpan, WordSubSpan,
};
pub use world_rec::{
    NebulaWorldRecognizer, default_world_model_paths, is_arabic_char, lang_requests_arabic,
    lang_requests_non_cjk_world,
};

/// Fixed recognition height used by PP-OCRv6 models.
pub const REC_HEIGHT: usize = 48;

/// Default fixed-width recognition buckets tuned for minimal CPU zero-padding waste
/// (all multiples of 32; eliminates the large 640->960->1280 zero-padding jumps).
pub const DEFAULT_REC_WIDTH_BUCKETS: [usize; 8] = [128, 256, 384, 512, 640, 832, 1024, 1280];

/// Default DBNet unclip ratio tuned for tight table-cell bounding boxes.
pub const DEFAULT_UNCLIP_RATIO: f32 = 1.3;

/// Error type returned by `nebula-ocr-core`.
#[derive(Debug, Error)]
pub enum NebulaError {
    #[error("OCR configuration error: {0}")]
    Config(String),
    #[error("image decode/buffer error: {0}")]
    Image(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("oar-ocr runtime error: {0}")]
    Ocr(#[from] oar_ocr_core::core::OCRError),
}

/// Execution device preference for ONNX Runtime sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    /// CPU execution provider only.
    Cpu,
    /// NVIDIA CUDA execution provider on the given GPU index (with CPU fallback if requested).
    Cuda(i32),
    /// Try CUDA(0) when compiled with `cuda`, else CPU.
    Auto,
}

impl Default for Device {
    fn default() -> Self {
        Self::Auto
    }
}

impl std::str::FromStr for Device {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let lower = s.trim().to_ascii_lowercase();
        if lower == "cpu" {
            Ok(Self::Cpu)
        } else if lower == "auto" {
            Ok(Self::Auto)
        } else if lower == "cuda" || lower == "gpu" {
            Ok(Self::Cuda(0))
        } else if let Some(rest) = lower.strip_prefix("cuda:") {
            let id = rest
                .parse::<i32>()
                .map_err(|e| format!("invalid CUDA device id '{rest}': {e}"))?;
            Ok(Self::Cuda(id))
        } else {
            Err(format!(
                "unknown device '{s}', expected 'cpu', 'cuda', 'cuda:<id>', or 'auto'"
            ))
        }
    }
}

/// Model size variant for `nebula-ocr` (all strictly Apache-2.0 / MIT).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelVariant {
    /// Accuracy-first baseline (`pp-ocrv6_small_det.onnx` + `pp-ocrv6_small_rec.onnx` + `ppocrv6_dict.txt`).
    Small,
    /// Speed-first baseline (`pp-ocrv6_tiny_det.onnx` + `pp-ocrv6_tiny_rec.onnx` + `ppocrv6_tiny_dict.txt`).
    Tiny,
    /// Ultra-tiny CPU-first pure-Rust-trained recognizer (`pp-ocrv6_tiny_det.onnx` 1.7 MB + `nebula_nano_rec.onnx` 2.7 MB).
    Nano,
    /// Ultra-compact 5-script multilingual engine (`pp-ocrv6_tiny_det.onnx` 1.7 MB + `NebulaWorld-1C v3` 2.3 MB INT8).
    World,
}

impl Default for ModelVariant {
    fn default() -> Self {
        Self::Small
    }
}

impl std::str::FromStr for ModelVariant {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "small" | "v0-small" | "nebula-ocr-v0-small" => Ok(Self::Small),
            "tiny" | "v0-tiny" | "nebula-ocr-v0-tiny" => Ok(Self::Tiny),
            "nano" | "v1-nano" | "nebula-ocr-nano" => Ok(Self::Nano),
            "world" | "multi" | "multilingual" | "nebula-world" => Ok(Self::World),
            other => Err(format!(
                "unknown nebula-ocr variant '{other}', expected 'small', 'tiny', 'nano', or 'world'"
            )),
        }
    }
}

/// Script-aware CTC decoding filter mode (`NEBULA_OCR_SCRIPT_FILTER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptFilterMode {
    /// Disable script filtering; decode raw multilingual CTC output.
    Off,
    /// Suppress isolated / stroke-confusable CJK hallucinations on Latin lines while preserving
    /// genuine CJK text (default).
    Adaptive,
    /// Always suppress CJK token logits unless `lang` explicitly requests CJK.
    StrictLatin,
}

impl Default for ScriptFilterMode {
    fn default() -> Self {
        Self::Adaptive
    }
}

impl std::str::FromStr for ScriptFilterMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" => Ok(Self::Off),
            "adaptive" | "auto" => Ok(Self::Adaptive),
            "strict_latin" | "strict-latin" | "latin" => Ok(Self::StrictLatin),
            other => Err(format!(
                "unknown script filter mode '{other}', expected 'off', 'adaptive', or 'strict_latin'"
            )),
        }
    }
}

/// Returns `true` when `lang` explicitly requests a CJK language/script.
pub fn lang_requests_cjk(lang: &str) -> bool {
    lang.split(|c: char| matches!(c, '+' | ',' | '_' | '-' | ' ' | ';'))
        .map(|tok| tok.trim().to_ascii_lowercase())
        .any(|tok| {
            matches!(
                tok.as_str(),
                "zh" | "ja" | "ko" | "ch" | "chi" | "jpn" | "kor" | "cjk" | "cmn" | "hans" | "hant"
            )
        })
}

/// Returns `true` for CJK ideographs, Kana, Hangul, and Bopomofo characters.
#[inline]
pub fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x2E80..=0x2FDF   // CJK Radicals Supplement & Kangxi Radicals
        | 0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0x3100..=0x312F // Bopomofo
        | 0x3130..=0x318F // Hangul Compatibility Jamo
        | 0x31F0..=0x31FF // Katakana Phonetic Extensions
        | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0x1100..=0x11FF // Hangul Jamo
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0x20000..=0x2FA1F // CJK Extensions B+ & Compatibility Supplement
    )
}

/// Returns `true` for simple 1–3 stroke CJK glyphs frequently hallucinated from Latin math
/// operators, horizontal rules, brackets, or scan noise (`一`, `二`, `三`, `十`, `口`, `丨`, etc.).
#[inline]
pub fn is_stroke_confusable_cjk(c: char) -> bool {
    matches!(
        c,
        '一' | '二'
            | '三'
            | '亖'
            | '十'
            | '口'
            | '丨'
            | '丿'
            | '丶'
            | '乙'
            | '乛'
            | '亅'
            | '八'
            | '人'
            | '入'
            | '厂'
            | '匚'
            | '卜'
            | '又'
            | '丁'
            | '七'
            | '九'
            | '几'
            | '工'
            | '土'
            | '士'
            | '干'
            | '王'
            | '中'
            | '日'
            | '目'
            | '田'
            | '小'
            | '大'
            | '上'
            | '下'
            | '山'
            | '川'
            | '彡'
            | 'メ'
            | 'ノ'
            | 'ロ'
            | 'ニ'
            | 'ー'
            | '〇'
    )
}

/// Precomputed per-token script metadata matching `CTCLabelDecode::from_string_list(Some(&dict), true, false)`
/// (`0 = blank '\0'`, `1..=N = dict chars`, `N+1 = ' '`).
#[derive(Debug, Clone)]
pub(crate) struct TokenScriptTable {
    is_cjk: Vec<bool>,
    is_stroke_confusable: Vec<bool>,
    is_non_cjk_alnum: Vec<bool>,
    cjk_indices: Vec<usize>,
}

impl TokenScriptTable {
    pub(crate) fn from_dict(char_dict: &[String]) -> Self {
        let mut chars: Vec<char> = Vec::with_capacity(char_dict.len() + 2);
        chars.push('\0'); // CTC blank token at index 0
        chars.extend(char_dict.iter().filter_map(|s| s.chars().next()));
        chars.push(' '); // trailing space token matching use_space_char=true

        let mut is_cjk = Vec::with_capacity(chars.len());
        let mut is_stroke_confusable = Vec::with_capacity(chars.len());
        let mut is_non_cjk_alnum = Vec::with_capacity(chars.len());
        let mut cjk_indices = Vec::new();

        for (idx, &ch) in chars.iter().enumerate() {
            let cjk = idx != 0 && is_cjk_char(ch);
            is_cjk.push(cjk);
            is_stroke_confusable.push(cjk && is_stroke_confusable_cjk(ch));
            is_non_cjk_alnum.push(idx != 0 && !cjk && ch.is_alphanumeric());
            if cjk {
                cjk_indices.push(idx);
            }
        }

        Self {
            is_cjk,
            is_stroke_confusable,
            is_non_cjk_alnum,
            cjk_indices,
        }
    }

    /// Inspect each batch item's greedy CTC path and selectively mask CJK logits to
    /// `f32::NEG_INFINITY` when adaptive heuristics (or `StrictLatin`) indicate a non-CJK line.
    pub(crate) fn apply_script_filter(
        &self,
        preds: &mut Array3<f32>,
        mode: ScriptFilterMode,
        lang: &str,
    ) {
        if mode == ScriptFilterMode::Off || self.cjk_indices.is_empty() || lang_requests_cjk(lang) {
            return;
        }
        let shape = preds.shape();
        let (batch_size, seq_len, vocab_size) = (shape[0], shape[1], shape[2]);
        if batch_size == 0 || seq_len == 0 || vocab_size == 0 {
            return;
        }

        let item_stride = seq_len * vocab_size;
        if let Some(slice) = preds.as_slice_mut() {
            slice
                .par_chunks_exact_mut(item_stride)
                .for_each(|item_buf| self.filter_batch_item(item_buf, seq_len, vocab_size, mode));
        } else {
            for b in 0..batch_size {
                let mut item_view = preds.index_axis_mut(ndarray::Axis(0), b);
                if let Some(item_buf) = item_view.as_slice_mut() {
                    self.filter_batch_item(item_buf, seq_len, vocab_size, mode);
                } else {
                    let mut owned: Vec<f32> = item_view.iter().copied().collect();
                    self.filter_batch_item(&mut owned, seq_len, vocab_size, mode);
                    for (dst, src) in item_view.iter_mut().zip(owned) {
                        *dst = src;
                    }
                }
            }
        }
    }

    fn filter_batch_item(
        &self,
        item_buf: &mut [f32],
        seq_len: usize,
        vocab_size: usize,
        mode: ScriptFilterMode,
    ) {
        let suppress = match mode {
            ScriptFilterMode::Off => false,
            ScriptFilterMode::StrictLatin => true,
            ScriptFilterMode::Adaptive => self.should_suppress_cjk(item_buf, seq_len, vocab_size),
        };
        if !suppress {
            return;
        }
        for t in 0..seq_len {
            let row_start = t * vocab_size;
            let row = &mut item_buf[row_start..row_start + vocab_size];
            for &idx in &self.cjk_indices {
                if idx < vocab_size {
                    row[idx] = f32::NEG_INFINITY;
                }
            }
        }
    }

    fn should_suppress_cjk(&self, item_buf: &[f32], seq_len: usize, vocab_size: usize) -> bool {
        let mut prev_idx: Option<usize> = None;
        let mut n_cjk: usize = 0;
        let mut cjk_conf_sum: f32 = 0.0;
        let mut all_stroke_confusable = true;
        let mut n_non_cjk_alnum: usize = 0;

        for t in 0..seq_len {
            let row = &item_buf[t * vocab_size..(t + 1) * vocab_size];
            let (idx, prob) = simd_argmax(row).unwrap_or((0, 0.0));
            let is_dup = prev_idx == Some(idx);
            prev_idx = Some(idx);
            if idx == 0 || is_dup {
                continue;
            }
            if *self.is_cjk.get(idx).unwrap_or(&false) {
                n_cjk += 1;
                cjk_conf_sum += prob;
                if !*self.is_stroke_confusable.get(idx).unwrap_or(&false) {
                    all_stroke_confusable = false;
                }
            } else if *self.is_non_cjk_alnum.get(idx).unwrap_or(&false) {
                n_non_cjk_alnum += 1;
            }
        }

        if n_cjk == 0 {
            return false;
        }
        let mean_cjk_conf = cjk_conf_sum / (n_cjk as f32);

        // Rule 1: All CJK tokens on the line are simple stroke-confusable glyphs (一, 二, 三, 十, 口, ...)
        if all_stroke_confusable && (n_cjk < 3 || mean_cjk_conf < 0.90) {
            return true;
        }
        // Rule 2: Isolated low-confidence single CJK glyph
        if n_cjk == 1 && mean_cjk_conf < 0.92 {
            return true;
        }
        // Rule 3: < 20% stray CJK glyphs inside a predominantly Latin/numeric line
        let total_alnum = n_cjk + n_non_cjk_alnum;
        if n_non_cjk_alnum >= 3
            && total_alnum > 0
            && (n_cjk as f32) / (total_alnum as f32) < 0.20
            && mean_cjk_conf < 0.95
        {
            return true;
        }
        false
    }
}

/// Configuration for [`NebulaOcrEngine`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NebulaOcrConfig {
    pub det_model_path: PathBuf,
    pub rec_model_path: PathBuf,
    pub dict_path: PathBuf,
    /// DBNet pixel binarization threshold (PP-OCRv6 default: `0.2`).
    pub score_threshold: f32,
    /// DBNet box confidence threshold (PP-OCRv6 default: `0.45` small, `0.40` tiny).
    pub box_threshold: f32,
    /// DBNet polygon unclip ratio (default: `1.3` for tight table-cell boxes).
    pub unclip_ratio: f32,
    /// Maximum DBNet candidate boxes per page (PP-OCRv6 default: `3000`).
    pub max_candidates: usize,
    /// Minimum recognition confidence to retain a region.
    pub rec_score_threshold: f32,
    /// Maximum number of line crops per recognition forward pass within a width bucket.
    pub rec_batch_size: usize,
    /// Sorted list of fixed recognition widths (default: `[160, 320, 640, 1280]`).
    pub rec_width_buckets: Vec<usize>,
    /// Execution provider preference.
    pub device: Device,
    /// Optional ONNX Runtime intra-op thread count (for CPU benchmarking/tuning).
    pub intra_threads: Option<usize>,
    /// Optional ONNX Runtime inter-op thread count.
    pub inter_threads: Option<usize>,
    /// Script-aware CTC decoding filter (`NEBULA_OCR_SCRIPT_FILTER`, default: `Adaptive`).
    #[serde(default)]
    pub script_filter: ScriptFilterMode,
    /// Optional DBNet `limit_side_len` (`NEBULA_OCR_DET_LIMIT_SIDE_LEN`; default `736` on CPU, `960` on GPU).
    #[serde(default)]
    pub det_limit_side_len: Option<u32>,
    /// Optional document orientation classifier ONNX (`pp-lcnet_x1_0_doc_ori.onnx`, Apache-2.0, ~4ms on 1C CPU).
    #[serde(default)]
    pub doc_ori_model_path: Option<PathBuf>,
    /// Optional on-demand 5-script multilingual recognizer (`NebulaWorld-1C v3`, 2.3 MB INT8).
    #[serde(default)]
    pub world_model_path: Option<PathBuf>,
    /// Character dictionary paired with `world_model_path` (`nebula_world_dict.txt`).
    #[serde(default)]
    pub world_dict_path: Option<PathBuf>,
    /// When `true` (`ModelVariant::World`), always route recognition through `NebulaWorld-1C v3`.
    #[serde(default)]
    pub always_use_world: bool,
}

impl NebulaOcrConfig {
    /// Construct a configuration for `nebula-ocr-v0-small` (PP-OCRv6 small, Apache-2.0) in `model_dir`.
    pub fn pp_ocrv6_small(model_dir: impl AsRef<Path>) -> Self {
        let dir = model_dir.as_ref();
        Self {
            det_model_path: dir.join("pp-ocrv6_small_det.onnx"),
            rec_model_path: dir.join("pp-ocrv6_small_rec.onnx"),
            dict_path: dir.join("ppocrv6_dict.txt"),
            score_threshold: 0.2,
            box_threshold: 0.45,
            unclip_ratio: DEFAULT_UNCLIP_RATIO,
            max_candidates: 3000,
            rec_score_threshold: 0.0,
            rec_batch_size: 32,
            rec_width_buckets: DEFAULT_REC_WIDTH_BUCKETS.to_vec(),
            device: Device::Auto,
            intra_threads: None,
            inter_threads: None,
            script_filter: ScriptFilterMode::Adaptive,
            det_limit_side_len: None,
            doc_ori_model_path: None,
            world_model_path: None,
            world_dict_path: None,
            always_use_world: false,
        }
    }

    /// Construct a configuration for `nebula-ocr-v0-tiny` (PP-OCRv6 tiny, Apache-2.0) in `model_dir`.
    pub fn pp_ocrv6_tiny(model_dir: impl AsRef<Path>) -> Self {
        let dir = model_dir.as_ref();
        Self {
            det_model_path: dir.join("pp-ocrv6_tiny_det.onnx"),
            rec_model_path: dir.join("pp-ocrv6_tiny_rec.onnx"),
            dict_path: dir.join("ppocrv6_tiny_dict.txt"),
            score_threshold: 0.2,
            box_threshold: 0.40,
            unclip_ratio: DEFAULT_UNCLIP_RATIO,
            max_candidates: 3000,
            rec_score_threshold: 0.0,
            rec_batch_size: 32,
            rec_width_buckets: DEFAULT_REC_WIDTH_BUCKETS.to_vec(),
            device: Device::Auto,
            intra_threads: None,
            inter_threads: None,
            script_filter: ScriptFilterMode::Adaptive,
            det_limit_side_len: None,
            doc_ori_model_path: None,
            world_model_path: None,
            world_dict_path: None,
            always_use_world: false,
        }
    }

    /// Construct a configuration for `nebula-ocr-nano` (ultra-tiny pure-Rust-trained
    /// `NebulaRecNano` 2.7 MB + `pp-ocrv6_tiny_det` 1.7 MB = 4.4 MB total OCR engine).
    pub fn nebula_nano(model_dir: impl AsRef<Path>) -> Self {
        let dir = model_dir.as_ref();
        Self {
            det_model_path: dir.join("pp-ocrv6_tiny_det.onnx"),
            rec_model_path: dir.join("nebula_nano_rec.onnx"),
            dict_path: dir.join("nebula_nano_dict.txt"),
            score_threshold: 0.2,
            box_threshold: 0.40,
            unclip_ratio: DEFAULT_UNCLIP_RATIO,
            max_candidates: 3000,
            rec_score_threshold: 0.0,
            rec_batch_size: 32,
            rec_width_buckets: DEFAULT_REC_WIDTH_BUCKETS.to_vec(),
            device: Device::Auto,
            intra_threads: None,
            inter_threads: None,
            script_filter: ScriptFilterMode::Adaptive,
            det_limit_side_len: None,
            doc_ori_model_path: None,
            world_model_path: None,
            world_dict_path: None,
            always_use_world: false,
        }
    }

    /// Construct a configuration for `nebula-ocr-world` (`pp-ocrv6_tiny_det` 1.7 MB +
    /// `NebulaWorld-1C v3` 2.3 MB INT8 = 4.0 MB 5-script multilingual OCR engine).
    pub fn nebula_world(model_dir: impl AsRef<Path>) -> Self {
        let dir = model_dir.as_ref();
        let (world_model_path, world_dict_path) = match default_world_model_paths() {
            Some((m, d)) => (Some(m), Some(d)),
            None => (
                Some(dir.join("nebula_world_1c_v3_int8.onnx")),
                Some(dir.join("nebula_world_dict.txt")),
            ),
        };
        Self {
            det_model_path: dir.join("pp-ocrv6_tiny_det.onnx"),
            rec_model_path: dir.join("nebula_nano_rec.onnx"),
            dict_path: dir.join("nebula_nano_dict.txt"),
            score_threshold: 0.2,
            box_threshold: 0.40,
            unclip_ratio: DEFAULT_UNCLIP_RATIO,
            max_candidates: 3000,
            rec_score_threshold: 0.0,
            rec_batch_size: 32,
            rec_width_buckets: DEFAULT_REC_WIDTH_BUCKETS.to_vec(),
            device: Device::Auto,
            intra_threads: None,
            inter_threads: None,
            script_filter: ScriptFilterMode::Off,
            det_limit_side_len: None,
            doc_ori_model_path: None,
            world_model_path,
            world_dict_path,
            always_use_world: true,
        }
    }

    /// Construct a configuration for the given variant in `model_dir`.
    pub fn for_variant(variant: ModelVariant, model_dir: impl AsRef<Path>) -> Self {
        match variant {
            ModelVariant::Small => Self::pp_ocrv6_small(model_dir),
            ModelVariant::Tiny => Self::pp_ocrv6_tiny(model_dir),
            ModelVariant::Nano => Self::nebula_nano(model_dir),
            ModelVariant::World => Self::nebula_world(model_dir),
        }
    }

    /// Default model directory (`$NEBULA_OCR_MODEL_DIR` or `~/nebula-ocr/models/nebula-ocr-v0`).
    pub fn default_model_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("NEBULA_OCR_MODEL_DIR")
            && !dir.trim().is_empty()
        {
            return PathBuf::from(dir);
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join("nebula-ocr/models/nebula-ocr-v0");
        }
        PathBuf::from("models/nebula-ocr-v0")
    }

    /// Build a configuration from environment variables with optional variant override.
    ///
    /// Recognized env vars:
    /// - `NEBULA_OCR_MODEL_DIR`: path to model directory (default: `~/nebula-ocr/models/nebula-ocr-v0`)
    /// - `NEBULA_OCR_VARIANT`: `small` or `tiny` (default: `small`)
    /// - `NEBULA_OCR_DEVICE`: `cpu`, `cuda`, `cuda:<id>`, or `auto` (default: `auto`)
    /// - `NEBULA_OCR_UNCLIP_RATIO`: DBNet unclip ratio float (default: `1.3`)
    /// - `NEBULA_OCR_INTRA_THREADS`: ONNX Runtime intra-op thread count
    /// - `NEBULA_OCR_REC_BATCH_SIZE`: recognition batch size per bucket (default: `32`)
    /// - `NEBULA_OCR_SCRIPT_FILTER`: `adaptive` (default), `off`, or `strict_latin`
    pub fn from_env(variant_override: Option<ModelVariant>) -> Result<Self, NebulaError> {
        let model_dir = Self::default_model_dir();
        let variant = match variant_override {
            Some(v) => v,
            None => match std::env::var("NEBULA_OCR_VARIANT") {
                Ok(v) if !v.trim().is_empty() => v.parse().map_err(NebulaError::Config)?,
                _ => ModelVariant::Small,
            },
        };
        let mut cfg = Self::for_variant(variant, model_dir);
        if let Ok(dev) = std::env::var("NEBULA_OCR_DEVICE")
            && !dev.trim().is_empty()
        {
            cfg.device = dev.parse().map_err(NebulaError::Config)?;
        }
        if let Ok(unclip) = std::env::var("NEBULA_OCR_UNCLIP_RATIO")
            && !unclip.trim().is_empty()
        {
            cfg.unclip_ratio = unclip
                .trim()
                .parse::<f32>()
                .map_err(|e| NebulaError::Config(format!("invalid NEBULA_OCR_UNCLIP_RATIO: {e}")))?;
        }
        if let Ok(threads) = std::env::var("NEBULA_OCR_INTRA_THREADS")
            && !threads.trim().is_empty()
        {
            cfg.intra_threads = Some(
                threads
                    .trim()
                    .parse::<usize>()
                    .map_err(|e| NebulaError::Config(format!("invalid NEBULA_OCR_INTRA_THREADS: {e}")))?,
            );
        }
        if let Ok(bs) = std::env::var("NEBULA_OCR_REC_BATCH_SIZE")
            && !bs.trim().is_empty()
        {
            cfg.rec_batch_size = bs
                .trim()
                .parse::<usize>()
                .map_err(|e| NebulaError::Config(format!("invalid NEBULA_OCR_REC_BATCH_SIZE: {e}")))?;
        }
        if let Ok(sf) = std::env::var("NEBULA_OCR_SCRIPT_FILTER")
            && !sf.trim().is_empty()
        {
            cfg.script_filter = sf
                .parse()
                .map_err(|e| NebulaError::Config(format!("invalid NEBULA_OCR_SCRIPT_FILTER: {e}")))?;
        }
        if let Ok(dl) = std::env::var("NEBULA_OCR_DET_LIMIT_SIDE_LEN")
            && !dl.trim().is_empty()
        {
            cfg.det_limit_side_len = Some(dl.trim().parse::<u32>().map_err(|e| {
                NebulaError::Config(format!("invalid NEBULA_OCR_DET_LIMIT_SIDE_LEN: {e}"))
            })?);
        }
        // Strict 1-core CPU defaults: DBNet limit=736 (50.1ms vs 88.7ms at 960) & inter_threads=1.
        if matches!(cfg.device, Device::Cpu) {
            if cfg.det_limit_side_len.is_none() {
                cfg.det_limit_side_len = Some(736);
            }
            if cfg.inter_threads.is_none() {
                cfg.inter_threads = Some(1);
            }
        }
        // Optional document orientation classifier (`pp-lcnet_x1_0_doc_ori.onnx`, Apache-2.0, ~4ms on 1C CPU).
        let doc_ori_disabled = std::env::var("NEBULA_OCR_DOC_ORI")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
            .unwrap_or(false);
        if !doc_ori_disabled {
            if let Ok(explicit) = std::env::var("NEBULA_OCR_DOC_ORI_MODEL")
                && !explicit.trim().is_empty()
            {
                let p = PathBuf::from(explicit.trim());
                if p.exists() {
                    cfg.doc_ori_model_path = Some(p);
                }
            } else {
                let layout_dir = table_layout::NebulaTableLayoutConfig::default_layout_dir();
                let cand = layout_dir.join("pp-lcnet_x1_0_doc_ori.onnx");
                if cand.exists() {
                    cfg.doc_ori_model_path = Some(cand);
                }
            }
        }
        // Optional on-demand 5-script multilingual specialist (`NebulaWorld-1C v3`, 2.3 MB INT8).
        // Zero RAM / zero latency on English & Latin pages; lazily loaded on first non-Latin call.
        if cfg.world_model_path.is_none()
            && let Some((w_model, w_dict)) = default_world_model_paths()
        {
            cfg.world_model_path = Some(w_model);
            cfg.world_dict_path = Some(w_dict);
        }
        Ok(cfg)
    }

    fn build_ort_config(&self) -> Result<OrtSessionConfig, NebulaError> {
        let mut ort_cfg = match self.device {
            Device::Cpu => OrtSessionConfig::new()
                .with_execution_providers(vec![OrtExecutionProvider::CPU]),
            Device::Cuda(device_id) => {
                #[cfg(feature = "cuda")]
                {
                    OrtSessionConfig::new()
                        .with_execution_providers(vec![
                            OrtExecutionProvider::CUDA {
                                device_id: Some(device_id),
                                gpu_mem_limit: None,
                                arena_extend_strategy: Some("SameAsRequested".to_string()),
                                cudnn_conv_algo_search: Some("HEURISTIC".to_string()),
                                cudnn_conv_use_max_workspace: Some(true),
                            },
                            OrtExecutionProvider::CPU,
                        ])
                        .with_arena_shrinkage(false)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = device_id;
                    return Err(NebulaError::Config(
                        "CUDA device requested but nebula-ocr-core was built without the `cuda` feature".into(),
                    ));
                }
            }
            Device::Auto => OrtSessionConfig::auto().resolve_auto(),
        };

        ort_cfg = ort_cfg.with_optimization_level(OrtGraphOptimizationLevel::All);
        if let Some(intra) = self.intra_threads {
            ort_cfg = ort_cfg.with_intra_threads(intra);
        }
        if let Some(inter) = self.inter_threads {
            ort_cfg = ort_cfg.with_inter_threads(inter);
        } else if matches!(self.device, Device::Cpu) {
            ort_cfg = ort_cfg.with_inter_threads(1);
        }
        Ok(ort_cfg)
    }
}

/// One detected and recognized OCR text region on a page.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrRegion {
    /// Axis-aligned bounding box `[x1, y1, x2, y2]` in pixel coordinates.
    pub bbox: [f32; 4],
    /// Recognized text string.
    pub text: String,
    /// Mean CTC character confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Original 4-point detection polygon when available (TL -> TR -> BR -> BL).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polygon: Option<[[f32; 2]; 4]>,
    /// Detected page/line CCW rotation angle in degrees (`0`, `90`, `180`, `270`) when orientation
    /// classification corrected a rotated scan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<f32>,
}

/// Input image representation accepted by [`recognize_page`].
pub enum ImageInput<'a> {
    /// Encoded PNG, JPEG, WebP, TIFF, or BMP bytes.
    Encoded(&'a [u8]),
    /// Raw tightly-packed 8-bit RGB buffer (`width * height * 3` bytes).
    Rgb {
        data: &'a [u8],
        width: u32,
        height: u32,
    },
}

/// Commercial-safe in-process OCR engine wrapping `oar-ocr-core`.
pub struct NebulaOcrEngine {
    doc_ori: Option<Mutex<DocumentOrientationPredictor>>,
    detector: Mutex<TextDetectionPredictor>,
    recognizer: Option<Mutex<CRNNModel>>,
    world_recognizer: OnceLock<Result<Mutex<NebulaWorldRecognizer>, String>>,
    token_table: TokenScriptTable,
    config: NebulaOcrConfig,
}

impl NebulaOcrEngine {
    /// Build a new `NebulaOcrEngine` from the provided [`NebulaOcrConfig`].
    pub fn new(mut config: NebulaOcrConfig) -> Result<Self, NebulaError> {
        if !config.det_model_path.exists() {
            return Err(NebulaError::Config(format!(
                "detection model not found: {}",
                config.det_model_path.display()
            )));
        }
        if config.always_use_world {
            let wm = config.world_model_path.as_ref().ok_or_else(|| {
                NebulaError::Config("world variant requires world_model_path".into())
            })?;
            let wd = config.world_dict_path.as_ref().ok_or_else(|| {
                NebulaError::Config("world variant requires world_dict_path".into())
            })?;
            if !wm.exists() {
                return Err(NebulaError::Config(format!(
                    "world recognition model not found: {}",
                    wm.display()
                )));
            }
            if !wd.exists() {
                return Err(NebulaError::Config(format!(
                    "world character dictionary not found: {}",
                    wd.display()
                )));
            }
        } else {
            if !config.rec_model_path.exists() {
                return Err(NebulaError::Config(format!(
                    "recognition model not found: {}",
                    config.rec_model_path.display()
                )));
            }
            if !config.dict_path.exists() {
                return Err(NebulaError::Config(format!(
                    "character dictionary not found: {}",
                    config.dict_path.display()
                )));
            }
        }
        if config.rec_width_buckets.is_empty() {
            config.rec_width_buckets = DEFAULT_REC_WIDTH_BUCKETS.to_vec();
        }
        config.rec_width_buckets.sort_unstable();
        config.rec_width_buckets.dedup();
        if config.rec_batch_size == 0 {
            config.rec_batch_size = 32;
        }

        let ort_cfg = config.build_ort_config()?;

        let doc_ori = if let Some(ref ori_path) = config.doc_ori_model_path
            && ori_path.exists()
        {
            let predictor = DocumentOrientationPredictor::builder()
                .score_threshold(0.70)
                .topk(1)
                .with_ort_config(ort_cfg.clone())
                .build(ori_path)?;
            Some(Mutex::new(predictor))
        } else {
            None
        };

        let mut det_builder = TextDetectionPredictor::builder()
            .score_threshold(config.score_threshold)
            .box_threshold(config.box_threshold)
            .unclip_ratio(config.unclip_ratio)
            .max_candidates(config.max_candidates)
            .with_ort_config(ort_cfg.clone());
        if let Some(limit) = config.det_limit_side_len {
            det_builder = det_builder.limit_side_len(limit);
        }
        let detector = det_builder.build(&config.det_model_path)?;

        let (recognizer, token_table) = if config.always_use_world {
            (None, TokenScriptTable::from_dict(&[]))
        } else {
            let char_dict: Vec<String> = std::fs::read_to_string(&config.dict_path)?
                .lines()
                .map(str::to_owned)
                .collect();
            if char_dict.is_empty() {
                return Err(NebulaError::Config(format!(
                    "character dictionary is empty: {}",
                    config.dict_path.display()
                )));
            }
            let token_table = TokenScriptTable::from_dict(&char_dict);
            let max_bucket_w = *config.rec_width_buckets.last().unwrap_or(&1280);
            let recognizer = CRNNModelBuilder::new()
                .character_dict(char_dict)
                .model_input_shape([3, REC_HEIGHT, config.rec_width_buckets[0]])
                .max_img_w(max_bucket_w)
                .with_ort_config(ort_cfg)
                .build(&config.rec_model_path)?;
            (Some(Mutex::new(recognizer)), token_table)
        };

        Ok(Self {
            doc_ori,
            detector: Mutex::new(detector),
            recognizer,
            world_recognizer: OnceLock::new(),
            token_table,
            config,
        })
    }

    /// Returns `true` when this page should route through `NebulaWorld-1C v3`
    /// (`ModelVariant::World`, Hindi/Arabic/`world` requests, or CJK requests on a Latin-only model).
    fn should_use_world_recognizer(&self, lang: &str) -> bool {
        if self.config.always_use_world {
            return true;
        }
        let has_world = self
            .config
            .world_model_path
            .as_ref()
            .is_some_and(|p| p.exists())
            && self
                .config
                .world_dict_path
                .as_ref()
                .is_some_and(|p| p.exists());
        if !has_world {
            return false;
        }
        lang_requests_non_cjk_world(lang)
            || (lang_requests_cjk(lang) && self.token_table.cjk_indices.is_empty())
    }

    fn get_or_init_world_recognizer(&self) -> Result<&Mutex<NebulaWorldRecognizer>, NebulaError> {
        let res = self.world_recognizer.get_or_init(|| {
            let wm = self
                .config
                .world_model_path
                .as_ref()
                .ok_or_else(|| "world_model_path not configured".to_string())?;
            let wd = self
                .config
                .world_dict_path
                .as_ref()
                .ok_or_else(|| "world_dict_path not configured".to_string())?;
            let ort_cfg = self.config.build_ort_config().map_err(|e| e.to_string())?;
            NebulaWorldRecognizer::new(wm, wd, ort_cfg)
                .map(Mutex::new)
                .map_err(|e| e.to_string())
        });
        res.as_ref().map_err(|e| NebulaError::Config(e.clone()))
    }

    /// Return the active configuration.
    pub fn config(&self) -> &NebulaOcrConfig {
        &self.config
    }

    /// Recognize text regions from encoded image bytes (PNG, JPEG, WebP, etc.).
    pub fn recognize_bytes(
        &self,
        image_bytes: &[u8],
        lang: &str,
    ) -> Result<Vec<OcrRegion>, NebulaError> {
        let dyn_img = image::load_from_memory(image_bytes)
            .map_err(|e| NebulaError::Image(format!("failed to decode image bytes: {e}")))?;
        self.recognize_image(&dyn_img.to_rgb8(), lang)
    }

    /// Recognize text regions from a raw tightly-packed 8-bit RGB buffer.
    pub fn recognize_rgb(
        &self,
        rgb_data: &[u8],
        width: u32,
        height: u32,
        lang: &str,
    ) -> Result<Vec<OcrRegion>, NebulaError> {
        if width == 0 || height == 0 {
            return Err(NebulaError::Image(format!(
                "invalid zero-sized RGB image: {width}x{height}"
            )));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| {
                NebulaError::Image(format!("RGB dimensions overflow: {width}x{height}"))
            })?;
        if rgb_data.len() != expected {
            return Err(NebulaError::Image(format!(
                "invalid RGB buffer length for {width}x{height}: expected {expected}, got {}",
                rgb_data.len()
            )));
        }
        let img = RgbImage::from_raw(width, height, rgb_data.to_vec()).ok_or_else(|| {
            NebulaError::Image(format!("failed to construct RgbImage {width}x{height}"))
        })?;
        self.recognize_image(&img, lang)
    }

    /// Recognize text regions from either encoded bytes or a raw RGB buffer.
    pub fn recognize_page(
        &self,
        input: ImageInput<'_>,
        lang: &str,
    ) -> Result<Vec<OcrRegion>, NebulaError> {
        match input {
            ImageInput::Encoded(bytes) => self.recognize_bytes(bytes, lang),
            ImageInput::Rgb {
                data,
                width,
                height,
            } => self.recognize_rgb(data, width, height, lang),
        }
    }

    /// Core detection + perspective crop + fixed-width bucketed recognition pipeline.
    pub fn recognize_image(
        &self,
        image: &RgbImage,
        lang: &str,
    ) -> Result<Vec<OcrRegion>, NebulaError> {
        let orig_w = image.width() as f32;
        let orig_h = image.height() as f32;

        // 0. Fast document orientation detection (`pp-lcnet_x1_0_doc_ori.onnx`, ~4ms on 1C CPU).
        //    PP-LCNet labels ("0", "90", "180", "270") report clockwise rotation of the input page:
        //    - "90"  (top edge on right, reading top->bottom) -> rotate270 to upright; CCW rot = 270°
        //    - "180" (upside down)                            -> rotate180 to upright; CCW rot = 180°
        //    - "270" (top edge on left, reading bottom->top)  -> rotate90  to upright; CCW rot = 90°
        let cw_angle: i32 = if let Some(ref ori_mtx) = self.doc_ori {
            let ori = ori_mtx.lock().map_err(|_| {
                NebulaError::Config("nebula-ocr doc_ori mutex poisoned".to_string())
            })?;
            match ori.predict(vec![image.clone()]) {
                Ok(res) => res
                    .orientations
                    .into_iter()
                    .next()
                    .and_then(|v| v.into_iter().next())
                    .filter(|c| c.score >= 0.70)
                    .and_then(|c| c.label.trim().trim_end_matches('°').parse::<i32>().ok())
                    .filter(|&a| matches!(a, 90 | 180 | 270))
                    .unwrap_or(0),
                Err(_) => 0,
            }
        } else {
            0
        };

        let rotated_owned: Option<RgbImage> = match cw_angle {
            90 => Some(image::imageops::rotate270(image)),
            180 => Some(image::imageops::rotate180(image)),
            270 => Some(image::imageops::rotate90(image)),
            _ => None,
        };
        let work_img: &RgbImage = rotated_owned.as_ref().unwrap_or(image);
        let region_rotation: Option<f32> = match cw_angle {
            90 => Some(270.0),
            180 => Some(180.0),
            270 => Some(90.0),
            _ => None,
        };

        // 1. Text detection (DBNet with configured unclip_ratio)
        let detections = {
            let det = self.detector.lock().map_err(|_| {
                NebulaError::Config("nebula-ocr detector mutex poisoned".to_string())
            })?;
            let res = det.predict(vec![work_img.clone()])?;
            res.detections.into_iter().next().unwrap_or_default()
        };

        if detections.is_empty() {
            return Ok(Vec::new());
        }

        // 2. Filter valid boxes, compute axis-aligned bboxes, sort top-to-bottom / left-to-right,
        //    and extract perspective-warped line crops in parallel.
        struct CropItem {
            bbox: [f32; 4],
            polygon: Option<[[f32; 2]; 4]>,
            crop: RgbImage,
            bucket_idx: usize,
            resized_w: usize,
        }

        let buckets = &self.config.rec_width_buckets;
        let max_bucket_w = *buckets.last().unwrap_or(&1280);

        let build_crop = |det: oar_ocr_core::domain::tasks::text_detection::Detection| {
            let pts = &det.bbox.points;
            if pts.is_empty() || pts.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
                return None;
            }
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for p in pts {
                min_x = min_x.min(p.x);
                min_y = min_y.min(p.y);
                max_x = max_x.max(p.x);
                max_y = max_y.max(p.y);
            }
            if (max_x - min_x) < 1.0 || (max_y - min_y) < 1.0 {
                return None;
            }
            let polygon = match pts.as_slice() {
                [a, b, c, d] => Some([[a.x, a.y], [b.x, b.y], [c.x, c.y], [d.x, d.y]]),
                _ => None,
            };
            let mut crop = get_rotate_crop_image(work_img, pts).ok()?;
            if crop.width() == 0 || crop.height() == 0 {
                return None;
            }
            // Rotate vertical text crops upright (standard PaddleOCR heuristic)
            if (crop.height() as f32) / (crop.width() as f32) >= 1.5 {
                crop = image::imageops::rotate270(&crop);
            }
            let ratio = crop.width() as f32 / crop.height().max(1) as f32;
            let scaled_w = ((REC_HEIGHT as f32 * ratio).ceil() as usize).clamp(1, max_bucket_w);
            let bucket_idx = select_bucket_index(scaled_w, buckets);
            let bucket_w = buckets[bucket_idx];
            let resized_w = scaled_w.min(bucket_w);
            Some(CropItem {
                bbox: [min_x, min_y, max_x, max_y],
                polygon,
                crop,
                bucket_idx,
                resized_w,
            })
        };

        let mut items: Vec<CropItem> = if self.config.intra_threads == Some(1) {
            detections.into_iter().filter_map(build_crop).collect()
        } else {
            detections.into_par_iter().filter_map(build_crop).collect()
        };

        if items.is_empty() {
            return Ok(Vec::new());
        }

        // Strict total-order reading sort (quantized 10px row bucket, then x1, then y1)
        items.sort_by(|a, b| {
            let row_a = (a.bbox[1] / 10.0).floor() as i64;
            let row_b = (b.bbox[1] / 10.0).floor() as i64;
            row_a
                .cmp(&row_b)
                .then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
                .then_with(|| a.bbox[1].total_cmp(&b.bbox[1]))
        });

        // 3. & 4. Run batched recognition (route through NebulaWorld-1C v3 when requested;
        //    otherwise run primary bucketed CRNN recognizer with 0 B / 0 ms overhead).
        let mut recognized: Vec<Option<(String, f32)>> = vec![None; items.len()];
        let batch_limit = self.config.rec_batch_size;

        if self.should_use_world_recognizer(lang) {
            let world_mtx = self.get_or_init_world_recognizer()?;
            let world = world_mtx.lock().map_err(|_| {
                NebulaError::Config("nebula-ocr world recognizer mutex poisoned".to_string())
            })?;
            let crop_refs: Vec<&RgbImage> = items.iter().map(|it| &it.crop).collect();
            let world_out = world.recognize_crops(&crop_refs, lang, batch_limit)?;
            for (idx, pair) in world_out.into_iter().enumerate() {
                recognized[idx] = Some(pair);
            }
        } else {
            let rec_mtx = self.recognizer.as_ref().ok_or_else(|| {
                NebulaError::Config("primary recognizer not initialized".to_string())
            })?;
            let mut bucket_groups: Vec<Vec<usize>> = vec![Vec::new(); buckets.len()];
            for (idx, item) in items.iter().enumerate() {
                bucket_groups[item.bucket_idx].push(idx);
            }

            for (b_idx, indices) in bucket_groups.into_iter().enumerate() {
                if indices.is_empty() {
                    continue;
                }
                let bucket_w = buckets[b_idx];
                let plane = REC_HEIGHT * bucket_w;
                let image_len = 3 * plane;

                for chunk in indices.chunks(batch_limit) {
                    let batch_size = chunk.len();
                    let mut tensor_data = vec![0.0f32; batch_size * image_len];

                    // Resize + SIMD BGR normalize directly into the fixed-width [B, 3, 48, bucket_w] buffer
                    let fill_one = |(dst, &item_idx): (&mut [f32], &usize)| {
                        let item = &items[item_idx];
                        let resized = image::imageops::resize(
                            &item.crop,
                            item.resized_w as u32,
                            REC_HEIGHT as u32,
                            image::imageops::FilterType::Triangle,
                        );
                        normalize_crnn_chw_into(
                            resized.as_raw(),
                            item.resized_w,
                            REC_HEIGHT,
                            bucket_w,
                            dst,
                        );
                    };
                    if self.config.intra_threads == Some(1) {
                        tensor_data
                            .chunks_exact_mut(image_len)
                            .zip(chunk.iter())
                            .for_each(fill_one);
                    } else {
                        tensor_data
                            .par_chunks_mut(image_len)
                            .zip(chunk.par_iter())
                            .for_each(fill_one);
                    }

                    let batch_tensor =
                        Array4::from_shape_vec((batch_size, 3, REC_HEIGHT, bucket_w), tensor_data)
                            .map_err(|e| {
                                NebulaError::Image(format!(
                                    "failed to build recognition tensor [{batch_size}, 3, {REC_HEIGHT}, {bucket_w}]: {e}"
                                ))
                            })?;

                    let output = {
                        let rec = rec_mtx.lock().map_err(|_| {
                            NebulaError::Config("nebula-ocr recognizer mutex poisoned".to_string())
                        })?;
                        let mut preds = rec.infer(&batch_tensor)?;
                        self.token_table
                            .apply_script_filter(&mut preds, self.config.script_filter, lang);
                        rec.postprocess(&preds, false)
                    };

                    for ((&item_idx, text), score) in chunk
                        .iter()
                        .zip(output.texts.into_iter())
                        .zip(output.scores.into_iter())
                    {
                        recognized[item_idx] = Some((text, score));
                    }
                }
            }
        }

        // 5. Assemble final OcrRegion list in reading order, mapping rotated coordinates back
        //    into the original image frame so LiteParse's `upright_rotated_scan` turns the page upright.
        let unrotate_pt = |ux: f32, uy: f32| -> [f32; 2] {
            match cw_angle {
                90 => [(orig_w - uy).clamp(0.0, orig_w), ux.clamp(0.0, orig_h)],
                180 => [
                    (orig_w - ux).clamp(0.0, orig_w),
                    (orig_h - uy).clamp(0.0, orig_h),
                ],
                270 => [uy.clamp(0.0, orig_w), (orig_h - ux).clamp(0.0, orig_h)],
                _ => [ux, uy],
            }
        };
        let unrotate_bbox = |b: [f32; 4]| -> [f32; 4] {
            match cw_angle {
                90 => [
                    (orig_w - b[3]).clamp(0.0, orig_w),
                    b[0].clamp(0.0, orig_h),
                    (orig_w - b[1]).clamp(0.0, orig_w),
                    b[2].clamp(0.0, orig_h),
                ],
                180 => [
                    (orig_w - b[2]).clamp(0.0, orig_w),
                    (orig_h - b[3]).clamp(0.0, orig_h),
                    (orig_w - b[0]).clamp(0.0, orig_w),
                    (orig_h - b[1]).clamp(0.0, orig_h),
                ],
                270 => [
                    b[1].clamp(0.0, orig_w),
                    (orig_h - b[2]).clamp(0.0, orig_h),
                    b[3].clamp(0.0, orig_w),
                    (orig_h - b[0]).clamp(0.0, orig_h),
                ],
                _ => b,
            }
        };

        let mut results = Vec::with_capacity(items.len());
        for (item, rec) in items.into_iter().zip(recognized.into_iter()) {
            let Some((raw_text, confidence)) = rec else {
                continue;
            };
            let text = raw_text.trim().to_owned();
            if text.is_empty()
                || !confidence.is_finite()
                || confidence < self.config.rec_score_threshold
            {
                continue;
            }
            let polygon = item.polygon.map(|p| {
                [
                    unrotate_pt(p[0][0], p[0][1]),
                    unrotate_pt(p[1][0], p[1][1]),
                    unrotate_pt(p[2][0], p[2][1]),
                    unrotate_pt(p[3][0], p[3][1]),
                ]
            });
            results.push(OcrRegion {
                bbox: unrotate_bbox(item.bbox),
                text,
                confidence: confidence.clamp(0.0, 1.0),
                polygon,
                rotation: region_rotation,
            });
        }

        Ok(results)
    }
}

/// Pick the smallest bucket index whose width is `>= scaled_w` (clamping to the largest bucket).
#[inline]
pub fn select_bucket_index(scaled_w: usize, buckets: &[usize]) -> usize {
    for (i, &w) in buckets.iter().enumerate() {
        if scaled_w <= w {
            return i;
        }
    }
    buckets.len().saturating_sub(1)
}

static GLOBAL_ENGINE: OnceLock<Result<NebulaOcrEngine, String>> = OnceLock::new();

/// Direct top-level in-process entry point backed by a lazily initialized global engine
/// configured via environment variables (`NEBULA_OCR_MODEL_DIR`, `NEBULA_OCR_VARIANT`,
/// `NEBULA_OCR_DEVICE`, `NEBULA_OCR_UNCLIP_RATIO`).
pub fn recognize_page(
    image: ImageInput<'_>,
    lang: &str,
) -> Result<Vec<OcrRegion>, NebulaError> {
    let engine = GLOBAL_ENGINE
        .get_or_init(|| {
            NebulaOcrConfig::from_env(None)
                .and_then(NebulaOcrEngine::new)
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| NebulaError::Config(e.clone()))?;
    engine.recognize_page(image, lang)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_selection_matches_fixed_widths() {
        let b = &DEFAULT_REC_WIDTH_BUCKETS;
        assert_eq!(b[select_bucket_index(1, b)], 128);
        assert_eq!(b[select_bucket_index(128, b)], 128);
        assert_eq!(b[select_bucket_index(160, b)], 192);
        assert_eq!(b[select_bucket_index(241, b)], 256);
        assert_eq!(b[select_bucket_index(320, b)], 352);
        assert_eq!(b[select_bucket_index(400, b)], 480);
        assert_eq!(b[select_bucket_index(500, b)], 640);
        assert_eq!(b[select_bucket_index(800, b)], 832);
        assert_eq!(b[select_bucket_index(1000, b)], 1024);
        assert_eq!(b[select_bucket_index(2500, b)], 1280);
    }

    #[test]
    fn default_unclip_ratio_is_1_3() {
        let cfg = NebulaOcrConfig::pp_ocrv6_small("/tmp/models");
        assert!((cfg.unclip_ratio - 1.3).abs() < 1e-6);
        assert_eq!(
            cfg.rec_width_buckets,
            vec![128, 192, 256, 352, 480, 640, 832, 1024, 1280]
        );
        assert_eq!(cfg.script_filter, ScriptFilterMode::Adaptive);

        let nano = NebulaOcrConfig::for_variant(ModelVariant::Nano, "/tmp/models");
        assert!(nano.rec_model_path.ends_with("nebula_nano_rec.onnx"));
        assert!(nano.dict_path.ends_with("nebula_nano_dict.txt"));
    }

    fn build_test_dict() -> Vec<String> {
        // Includes ASCII, math symbols, stroke-confusable CJK, Chinese, Japanese, Korean
        let chars = [
            "a", "b", "c", "d", "e", "H", "l", "o", "W", "r", "0", "1", "2", "3", "4", "8", "=",
            "-", "+", "一", "二", "三", "十", "有", "仓", "长", "年", "中", "金", "公", "司", "日",
            "本", "語", "テ", "ス", "ト", "한", "국", "어",
        ];
        chars.iter().map(|s| (*s).to_string()).collect()
    }

    /// Build a `[1, T, V]` probability tensor where each timestep has `(primary_char, primary_p)`
    /// and optional `(fallback_char, fallback_p)`.
    fn make_preds(
        dict: &[String],
        steps: &[(char, f32, Option<(char, f32)>)],
    ) -> (
        oar_ocr_core::processors::CTCLabelDecode,
        TokenScriptTable,
        Array3<f32>,
    ) {
        let decoder =
            oar_ocr_core::processors::CTCLabelDecode::from_string_list(Some(dict), true, false);
        let table = TokenScriptTable::from_dict(dict);
        let vocab = decoder.get_character_list();
        assert_eq!(vocab.len(), table.is_cjk.len());

        let idx_of = |c: char| -> usize {
            vocab
                .iter()
                .position(|&x| x == c)
                .unwrap_or_else(|| panic!("char {c:?} missing from test vocab"))
        };

        let mut preds = Array3::<f32>::zeros((1, steps.len(), vocab.len()));
        for (t, &(ch, p, fallback)) in steps.iter().enumerate() {
            preds[[0, t, idx_of(ch)]] = p;
            if let Some((fb_ch, fb_p)) = fallback {
                preds[[0, t, idx_of(fb_ch)]] = fb_p;
            }
        }
        (decoder, table, preds)
    }

    fn decode_greedy(
        decoder: &oar_ocr_core::processors::CTCLabelDecode,
        preds: &Array3<f32>,
    ) -> String {
        let vocab = decoder.get_character_list();
        let seq_len = preds.shape()[1];
        let vocab_size = preds.shape()[2];
        let slice = preds.as_slice().unwrap();
        let mut out = String::new();
        let mut prev = None;
        for t in 0..seq_len {
            let (idx, _) = simd_argmax(&slice[t * vocab_size..(t + 1) * vocab_size]).unwrap();
            let dup = prev == Some(idx);
            prev = Some(idx);
            if idx != 0 && !dup {
                out.push(vocab[idx]);
            }
        }
        out
    }

    #[test]
    fn adaptive_suppresses_stroke_confusable_cjk_to_latin_runner_up() {
        let dict = build_test_dict();
        // "8十=3" where '十' has runner-up '+', and '二' has runner-up '='
        let (decoder, table, mut preds) = make_preds(
            &dict,
            &[
                ('8', 0.99, None),
                ('十', 0.95, Some(('+', 0.04))),
                ('二', 0.96, Some(('=', 0.03))),
                ('3', 0.99, None),
            ],
        );
        table.apply_script_filter(&mut preds, ScriptFilterMode::Adaptive, "eng");
        assert_eq!(decode_greedy(&decoder, &preds), "8+=3");
    }

    #[test]
    fn adaptive_suppresses_isolated_low_conf_and_stray_cjk_in_latin() {
        let dict = build_test_dict();

        // Isolated low-conf '长' (0.85 < 0.92) -> falls back to blank
        let (decoder, table, mut preds) =
            make_preds(&dict, &[('长', 0.85, Some(('\0', 0.12)))]);
        table.apply_script_filter(&mut preds, ScriptFilterMode::Adaptive, "eng");
        assert_eq!(decode_greedy(&decoder, &preds), "");

        // Stray '< 20%' CJK '仓' (conf 0.93 < 0.95) in Latin line "仓HelloWorld" (1/11 = 9.1%)
        let (decoder, table, mut preds) = make_preds(
            &dict,
            &[
                ('仓', 0.93, Some(('\0', 0.05))),
                ('H', 0.99, None),
                ('e', 0.99, None),
                ('l', 0.99, None),
                ('\0', 0.99, None),
                ('l', 0.99, None),
                ('o', 0.99, None),
                ('W', 0.99, None),
                ('o', 0.99, None),
                ('r', 0.99, None),
                ('l', 0.99, None),
                ('d', 0.99, None),
            ],
        );
        table.apply_script_filter(&mut preds, ScriptFilterMode::Adaptive, "eng");
        assert_eq!(decode_greedy(&decoder, &preds), "HelloWorld");
    }

    #[test]
    fn adaptive_preserves_genuine_cjk_and_mixed_year() {
        let dict = build_test_dict();

        // Genuine Chinese: "中金公司"
        let (decoder, table, mut preds) = make_preds(
            &dict,
            &[
                ('中', 0.95, Some(('H', 0.01))),
                ('金', 0.96, None),
                ('公', 0.97, None),
                ('司', 0.95, None),
            ],
        );
        table.apply_script_filter(&mut preds, ScriptFilterMode::Adaptive, "eng");
        assert_eq!(decode_greedy(&decoder, &preds), "中金公司");

        // Mixed year: "2024年" (1/5 = 20%, not < 20%, high conf 0.94 >= 0.92)
        let (decoder, table, mut preds) = make_preds(
            &dict,
            &[
                ('2', 0.99, None),
                ('0', 0.99, None),
                ('2', 0.99, None),
                ('4', 0.99, None),
                ('年', 0.94, Some(('a', 0.01))),
            ],
        );
        table.apply_script_filter(&mut preds, ScriptFilterMode::Adaptive, "eng");
        assert_eq!(decode_greedy(&decoder, &preds), "2024年");

        // Japanese: "日本語テスト"
        let (decoder, table, mut preds) = make_preds(
            &dict,
            &[
                ('日', 0.95, None),
                ('本', 0.96, None),
                ('語', 0.95, None),
                ('テ', 0.94, None),
                ('ス', 0.94, None),
                ('ト', 0.95, None),
            ],
        );
        table.apply_script_filter(&mut preds, ScriptFilterMode::Adaptive, "eng");
        assert_eq!(decode_greedy(&decoder, &preds), "日本語テスト");

        // Korean: "한국어"
        let (decoder, table, mut preds) = make_preds(
            &dict,
            &[('한', 0.95, None), ('국', 0.96, None), ('어', 0.95, None)],
        );
        table.apply_script_filter(&mut preds, ScriptFilterMode::Adaptive, "eng");
        assert_eq!(decode_greedy(&decoder, &preds), "한국어");
    }

    #[test]
    fn explicit_cjk_lang_and_filter_modes_behave_as_configured() {
        let dict = build_test_dict();

        // Explicit CJK lang skips filtering even on stroke-confusable "二"
        assert!(lang_requests_cjk("zh"));
        assert!(lang_requests_cjk("eng+chi_sim"));
        assert!(lang_requests_cjk("ja-JP"));
        assert!(lang_requests_cjk("kor"));
        assert!(!lang_requests_cjk("eng"));

        let (decoder, table, mut preds) =
            make_preds(&dict, &[('二', 0.96, Some(('=', 0.03)))]);
        table.apply_script_filter(&mut preds, ScriptFilterMode::Adaptive, "zh");
        assert_eq!(decode_greedy(&decoder, &preds), "二");

        // Off mode skips filtering
        let (decoder, table, mut preds) =
            make_preds(&dict, &[('二', 0.96, Some(('=', 0.03)))]);
        table.apply_script_filter(&mut preds, ScriptFilterMode::Off, "eng");
        assert_eq!(decode_greedy(&decoder, &preds), "二");

        // StrictLatin suppresses even genuine Chinese when lang is non-CJK
        let (decoder, table, mut preds) = make_preds(
            &dict,
            &[
                ('中', 0.99, Some(('H', 0.01))),
                ('金', 0.99, Some(('a', 0.01))),
            ],
        );
        table.apply_script_filter(&mut preds, ScriptFilterMode::StrictLatin, "eng");
        assert_eq!(decode_greedy(&decoder, &preds), "Ha");
    }
}

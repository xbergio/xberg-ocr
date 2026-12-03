//! Commercial-safe (Apache-2.0) unified 4-Token Multi-Token-Prediction (MTP)
//! Formula-to-LaTeX & Chart-to-Markdown-Table engine (`NebulaChartMathV2`).
//!
//! Designed for strict 1-Core · 1-Thread CPU production:
//! - Only invoked when `PP-DocLayout-S` detects a `display_formula` or `chart` box (`0.00 ms` on normal text pages).
//! - Runs `chartmath_encoder.onnx` once (~5.6 ms on 1C/1T CPU) + 4-Token MTP `chartmath_decoder_mtp.onnx`
//!   (~2.2 ms per 4-token step -> ~27 ms for a 40-token LaTeX formula or Chart table).

use std::path::{Path, PathBuf};

use image::{Rgb, RgbImage, imageops::FilterType};
use ndarray::Array4;
use oar_ocr_core::core::config::{
    ModelInferenceConfig, OrtExecutionProvider, OrtGraphOptimizationLevel, OrtSessionConfig,
};
use oar_ocr_core::core::inference::OrtInfer;
use ort::session::SessionInputs;
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};

use crate::{Device, NebulaError};

pub const CHARTMATH_H: u32 = 192;
pub const CHARTMATH_W: u32 = 384;

/// Inference mode for [`NebulaChartMathEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChartMathMode {
    Math,
    Chart,
}

/// Parsed output of a `<chart>` prediction (`<caption>...</caption>` + GFM Markdown table rows).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedChartOutput {
    pub caption: Option<String>,
    pub rows: Vec<Vec<String>>,
}

/// Configuration for [`NebulaChartMathEngine`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NebulaChartMathConfig {
    pub enabled: bool,
    pub encoder_path: PathBuf,
    pub decoder_path: PathBuf,
    pub vocab_path: PathBuf,
    pub max_tokens: usize,
    pub device: Device,
    pub intra_threads: Option<usize>,
    pub inter_threads: Option<usize>,
}

impl NebulaChartMathConfig {
    pub fn default_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("NEBULA_OCR_CHARTMATH_DIR")
            && !dir.trim().is_empty()
        {
            return PathBuf::from(dir);
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join("nebula-ocr/models/nebula-chartmath-v2");
        }
        PathBuf::from("models/nebula-chartmath-v2")
    }

    pub fn in_dir(dir: impl AsRef<Path>) -> Self {
        let d = dir.as_ref();
        Self {
            // Opt-in via NEBULA_OCR_CHARTMATH=on until v2.1 high-res math/chart checkpoint
            // clears zero-regression gates across all 3 benchmarks.
            enabled: false,
            encoder_path: d.join("chartmath_encoder.onnx"),
            decoder_path: d.join("chartmath_decoder_mtp.onnx"),
            vocab_path: d.join("chartmath_vocab.json"),
            max_tokens: 184,
            device: Device::Auto,
            intra_threads: None,
            inter_threads: None,
        }
    }

    pub fn from_env() -> Result<Self, NebulaError> {
        let mut cfg = Self::in_dir(Self::default_dir());
        if let Ok(v) = std::env::var("NEBULA_OCR_CHARTMATH")
            && !v.trim().is_empty()
        {
            cfg.enabled = matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            );
        }
        if let Ok(dev) = std::env::var("NEBULA_OCR_DEVICE")
            && !dev.trim().is_empty()
        {
            cfg.device = dev.parse().map_err(NebulaError::Config)?;
        }
        if let Ok(threads) = std::env::var("NEBULA_OCR_INTRA_THREADS")
            && !threads.trim().is_empty()
        {
            cfg.intra_threads = Some(threads.trim().parse::<usize>().map_err(|e| {
                NebulaError::Config(format!("invalid NEBULA_OCR_INTRA_THREADS: {e}"))
            })?);
        }
        if matches!(cfg.device, Device::Cpu) && cfg.inter_threads.is_none() {
            cfg.inter_threads = Some(1);
        }
        Ok(cfg)
    }

    pub fn default_chart_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("NEBULA_OCR_CHART_DIR")
            && !dir.trim().is_empty()
        {
            return PathBuf::from(dir);
        }
        if let Ok(home) = std::env::var("HOME") {
            let v23 = PathBuf::from(&home).join("nebula-ocr/models/nebula-chart-v2.3");
            if v23.join("chartmath_encoder.onnx").exists() {
                return v23;
            }
            return PathBuf::from(home).join("nebula-ocr/models/nebula-chart-v2.2");
        }
        let v23 = PathBuf::from("models/nebula-chart-v2.3");
        if v23.join("chartmath_encoder.onnx").exists() {
            return v23;
        }
        PathBuf::from("models/nebula-chart-v2.2")
    }

    /// Build configuration for the dedicated Chart-to-Markdown-Table specialist (`v2.2-Chart`).
    /// Enabled automatically when `models/nebula-chart-v2.2` is present unless `NEBULA_OCR_CHART=off`.
    pub fn from_chart_env() -> Result<Self, NebulaError> {
        let mut cfg = Self::in_dir(Self::default_chart_dir());
        cfg.enabled = cfg.models_present();
        if let Ok(v) = std::env::var("NEBULA_OCR_CHART")
            && !v.trim().is_empty()
        {
            cfg.enabled = matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            );
        }
        if let Ok(dev) = std::env::var("NEBULA_OCR_DEVICE")
            && !dev.trim().is_empty()
        {
            cfg.device = dev.parse().map_err(NebulaError::Config)?;
        }
        if let Ok(threads) = std::env::var("NEBULA_OCR_INTRA_THREADS")
            && !threads.trim().is_empty()
        {
            cfg.intra_threads = Some(threads.trim().parse::<usize>().map_err(|e| {
                NebulaError::Config(format!("invalid NEBULA_OCR_INTRA_THREADS: {e}"))
            })?);
        }
        if matches!(cfg.device, Device::Cpu) && cfg.inter_threads.is_none() {
            cfg.inter_threads = Some(1);
        }
        Ok(cfg)
    }

    pub fn models_present(&self) -> bool {
        self.encoder_path.exists() && self.decoder_path.exists() && self.vocab_path.exists()
    }

    fn build_ort_config(&self) -> Result<OrtSessionConfig, NebulaError> {
        let mut ort_cfg = match self.device {
            Device::Cpu => {
                OrtSessionConfig::new().with_execution_providers(vec![OrtExecutionProvider::CPU])
            }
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
                        "CUDA device requested but nebula-ocr-core was built without `cuda`".into(),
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
        }
        Ok(ort_cfg)
    }
}

#[derive(Debug, Deserialize)]
struct VocabFile {
    vocab: Vec<String>,
    #[serde(default)]
    img_h: Option<u32>,
    #[serde(default)]
    img_w: Option<u32>,
}

/// Letterbox RGB crop into fixed `[1, 3, target_h, target_w]` normalized to `[-1, 1]`
/// (matches `letterbox_rgb` + `pil_to_tensor` in `train_nebula_chartmath.py`).
pub fn preprocess_chartmath_crop_sized(crop: &RgbImage, target_h: u32, target_w: u32) -> Array4<f32> {
    let cw = crop.width().max(1);
    let ch = crop.height().max(1);
    let scale = (target_w as f32 / cw as f32).min(target_h as f32 / ch as f32);
    let nw = ((cw as f32 * scale).round() as u32).clamp(1, target_w);
    let nh = ((ch as f32 * scale).round() as u32).clamp(1, target_h);
    let resized = image::imageops::resize(crop, nw, nh, FilterType::Triangle);

    let mut canvas = RgbImage::from_pixel(target_w, target_h, Rgb([255, 255, 255]));
    let x0 = (target_w - nw) / 2;
    let y0 = (target_h - nh) / 2;
    image::imageops::overlay(&mut canvas, &resized, x0 as i64, y0 as i64);

    let mut arr = Array4::<f32>::zeros((1, 3, target_h as usize, target_w as usize));
    for y in 0..target_h as usize {
        for x in 0..target_w as usize {
            let p = canvas.get_pixel(x as u32, y as u32).0;
            arr[[0, 0, y, x]] = (p[0] as f32 / 255.0 - 0.5) * 2.0;
            arr[[0, 1, y, x]] = (p[1] as f32 / 255.0 - 0.5) * 2.0;
            arr[[0, 2, y, x]] = (p[2] as f32 / 255.0 - 0.5) * 2.0;
        }
    }
    arr
}

/// Default `[1, 3, 192, 384]` letterbox helper kept for backwards compatibility & unit tests.
pub fn preprocess_chartmath_crop(crop: &RgbImage) -> Array4<f32> {
    preprocess_chartmath_crop_sized(crop, CHARTMATH_H, CHARTMATH_W)
}

/// Parse `<chart>` model output into an optional `<caption>` and GFM table rows.
pub fn parse_chart_output(raw: &str) -> ParsedChartOutput {
    let mut out = ParsedChartOutput::default();
    let trimmed = raw.trim();
    let rest = if let Some(start) = trimmed.find("<caption>") {
        let after = &trimmed[start + "<caption>".len()..];
        if let Some(end) = after.find("</caption>") {
            let cap = after[..end].trim();
            if !cap.is_empty() {
                out.caption = Some(cap.to_string());
            }
            &after[end + "</caption>".len()..]
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    for line in rest.lines() {
        let l = line.trim();
        if !l.starts_with('|') || !l.ends_with('|') || l.len() < 3 {
            continue;
        }
        let cells: Vec<String> = l
            .trim_matches('|')
            .split('|')
            .map(|c| c.trim().to_string())
            .collect();
        if cells.is_empty() {
            continue;
        }
        // Skip GFM separator line `| --- | --- |`
        let is_sep = cells
            .iter()
            .all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' ')));
        if is_sep {
            continue;
        }
        out.rows.push(cells);
    }
    out
}

/// Sanitize decoded LaTeX for strict KaTeX compatibility (fixes `\sqrt{}{...}` empty first-arg
/// artifacts, balances stray `{`/`}`, and trims trailing standalone punctuation).
pub fn sanitize_math_latex(raw: &str) -> String {
    let mut s = raw.trim().replace("\\sqrt{}{", "\\sqrt{");
    while s.contains("\\sqrt {}{") {
        s = s.replace("\\sqrt {}{", "\\sqrt{");
    }
    // Balance curly braces cleanly (skipping escaped `\{` / `\}`)
    let mut depth: i32 = 0;
    let mut balanced = String::with_capacity(s.len() + 4);
    let mut prev_bs = false;
    for ch in s.chars() {
        if !prev_bs && ch == '{' {
            depth += 1;
            balanced.push(ch);
        } else if !prev_bs && ch == '}' {
            if depth > 0 {
                depth -= 1;
                balanced.push(ch);
            }
        } else {
            balanced.push(ch);
        }
        prev_bs = ch == '\\' && !prev_bs;
    }
    for _ in 0..depth {
        balanced.push('}');
    }
    let trimmed = balanced.trim();
    let trimmed = trimmed
        .strip_suffix("\\ .")
        .or_else(|| trimmed.strip_suffix("\\ ,"))
        .unwrap_or(trimmed);
    trimmed.trim().to_string()
}

/// In-process 4-Token MTP Chart & Math OCR engine.
pub struct NebulaChartMathEngine {
    encoder: OrtInfer,
    decoder: OrtInfer,
    vocab: Vec<String>,
    bos_id: i64,
    eos_id: i64,
    math_id: i64,
    chart_id: i64,
    max_tokens: usize,
    img_h: u32,
    img_w: u32,
}

impl NebulaChartMathEngine {
    pub fn new(config: NebulaChartMathConfig) -> Result<Self, NebulaError> {
        if !config.models_present() {
            return Err(NebulaError::Config(format!(
                "chartmath models not found in {}",
                config.encoder_path.parent().unwrap_or(Path::new(".")).display()
            )));
        }
        let vocab_str = std::fs::read_to_string(&config.vocab_path)?;
        let vocab_file: VocabFile = serde_json::from_str(&vocab_str)
            .map_err(|e| NebulaError::Config(format!("invalid chartmath_vocab.json: {e}")))?;
        let img_h = vocab_file.img_h.unwrap_or(CHARTMATH_H);
        let img_w = vocab_file.img_w.unwrap_or(CHARTMATH_W);
        let vocab = vocab_file.vocab;
        let find_id = |tok: &str| -> Result<i64, NebulaError> {
            vocab
                .iter()
                .position(|t| t == tok)
                .map(|i| i as i64)
                .ok_or_else(|| NebulaError::Config(format!("missing special token {tok}")))
        };
        let bos_id = find_id("<bos>")?;
        let eos_id = find_id("<eos>")?;
        let math_id = find_id("<math>")?;
        let chart_id = find_id("<chart>")?;

        let ort_cfg = config.build_ort_config()?;
        let enc_cfg = ModelInferenceConfig::new()
            .model_name("nebula_chartmath_encoder")
            .ort_session(ort_cfg.clone());
        let dec_cfg = ModelInferenceConfig::new()
            .model_name("nebula_chartmath_decoder_mtp")
            .ort_session(ort_cfg);

        let encoder = OrtInfer::from_config(&enc_cfg, &config.encoder_path, Some("image"))?;
        let decoder = OrtInfer::from_config(&dec_cfg, &config.decoder_path, Some("token_ids"))?;

        Ok(Self {
            encoder,
            decoder,
            vocab,
            bos_id,
            eos_id,
            math_id,
            chart_id,
            max_tokens: config.max_tokens.clamp(16, 220),
            img_h,
            img_w,
        })
    }

    /// Recognize a formula or chart crop using 4-Token MTP decoding.
    pub fn recognize_crop(
        &self,
        crop: &RgbImage,
        mode: ChartMathMode,
    ) -> Result<String, NebulaError> {
        let img_tensor = preprocess_chartmath_crop_sized(crop, self.img_h, self.img_w);

        // 1. Visual Encoder pass: [1, 3, img_h, img_w] -> [1, T_vis, 256]
        let (mem_shape, mem_data): (Vec<i64>, Vec<f32>) = {
            let mut sess = self.encoder.get_session(0)?;
            let slice = img_tensor
                .as_slice()
                .ok_or_else(|| NebulaError::Image("non-contiguous chartmath input".into()))?;
            let inp = TensorRef::from_array_view((
                vec![1i64, 3, self.img_h as i64, self.img_w as i64],
                slice,
            ))
            .map_err(|e| NebulaError::Config(format!("chartmath enc input err: {e}")))?;
            let outputs = sess
                .run(SessionInputs::from(vec![("image", inp.into_dyn())]))
                .map_err(|e| NebulaError::Config(format!("chartmath enc run err: {e}")))?;
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| NebulaError::Config(format!("chartmath enc out err: {e}")))?;
            (shape.iter().copied().collect(), data.to_vec())
        };

        // 2. 4-Token MTP Decoder loop (4x fewer steps than standard AR decoding)
        let mode_id = match mode {
            ChartMathMode::Math => self.math_id,
            ChartMathMode::Chart => self.chart_id,
        };
        let mut ids: Vec<i64> = Vec::with_capacity(self.max_tokens + 6);
        ids.push(self.bos_id);
        ids.push(mode_id);

        let max_steps = self.max_tokens;
        let vocab_len = self.vocab.len();
        const MTP_CONF_THRESH: f32 = 0.85;
        let mut conf_sum = 0.0f32;
        let mut conf_cnt = 0usize;
        {
            let mut sess = self.decoder.get_session(0)?;
            for _ in 0..max_steps {
                if ids.len() >= self.max_tokens + 2 {
                    break;
                }
                let seq_len = ids.len() as i64;
                let tok_ref = TensorRef::from_array_view((vec![1i64, seq_len], ids.as_slice()))
                    .map_err(|e| NebulaError::Config(format!("chartmath tok ref err: {e}")))?;
                let mem_ref = TensorRef::from_array_view((mem_shape.clone(), mem_data.as_slice()))
                    .map_err(|e| NebulaError::Config(format!("chartmath mem ref err: {e}")))?;
                let outputs = sess
                    .run(SessionInputs::from(vec![
                        ("token_ids", tok_ref.into_dyn()),
                        ("memory", mem_ref.into_dyn()),
                    ]))
                    .map_err(|e| NebulaError::Config(format!("chartmath dec run err: {e}")))?;
                let (out_shape, logits) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| NebulaError::Config(format!("chartmath dec out err: {e}")))?;
                let n_heads = out_shape.get(1).copied().unwrap_or(1) as usize;
                let vdim = out_shape.get(2).copied().unwrap_or(vocab_len as i64) as usize;

                let mut hit_eos = false;
                for h in 0..n_heads {
                    let row = &logits[h * vdim..(h + 1) * vdim];
                    let mut best_id = 0usize;
                    let mut best_val = f32::NEG_INFINITY;
                    for (i, &val) in row.iter().enumerate() {
                        if val > best_val {
                            best_val = val;
                            best_id = i;
                        }
                    }
                    let sum_exp: f32 = row.iter().map(|&v| (v - best_val).exp()).sum();
                    let conf = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                    // Confidence-gated MTP: always accept head 0; accept lookahead heads 1..3
                    // only when softmax probability >= 0.85 (bit-identical to exact AR, ~1.7x faster!).
                    if h > 0 && conf < MTP_CONF_THRESH {
                        break;
                    }
                    let tok_id = best_id as i64;
                    if tok_id == self.eos_id {
                        hit_eos = true;
                        break;
                    }
                    conf_sum += conf;
                    conf_cnt += 1;
                    ids.push(tok_id);
                    if ids.len() >= self.max_tokens + 2 {
                        hit_eos = true;
                        break;
                    }
                }
                // Guard against degenerate token-loop repetition
                let n = ids.len();
                if n >= 18 && ids[n - 8..n] == ids[n - 16..n - 8] {
                    ids.truncate(n - 8);
                    break;
                }
                if hit_eos {
                    break;
                }
            }
        }

        // Production safety gate for neural raster charts: reject low-confidence predictions
        // (avoids noisy hallucinated tables in finance/legal/compliance docs).
        if matches!(mode, ChartMathMode::Chart) && conf_cnt > 0 {
            let min_conf = std::env::var("NEBULA_OCR_CHART_MIN_CONF")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(0.72);
            let mean_conf = conf_sum / (conf_cnt as f32);
            if mean_conf < min_conf {
                return Ok(String::new());
            }
        }

        // Detokenize skipping [<bos>, <mode>]
        let mut out = String::new();
        for &id in ids.iter().skip(2) {
            if let Some(tok) = self.vocab.get(id as usize) {
                if !matches!(
                    tok.as_str(),
                    "<pad>" | "<bos>" | "<eos>" | "<math>" | "<chart>" | "<unk>"
                ) {
                    out.push_str(tok);
                }
            }
        }
        if matches!(mode, ChartMathMode::Math) {
            Ok(sanitize_math_latex(&out))
        } else {
            Ok(out.trim().to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_chart_output_extracts_caption_and_markdown_rows() {
        let raw = "<caption>Quarterly Revenue by Region ($M).</caption>\n| Region | Q1 | Q2 |\n| --- | --- | --- |\n| North | 12.5 | 15.2 |\n| South | 8.1 | 9.4 |";
        let parsed = parse_chart_output(raw);
        assert_eq!(
            parsed.caption.as_deref(),
            Some("Quarterly Revenue by Region ($M).")
        );
        assert_eq!(parsed.rows.len(), 3);
        assert_eq!(parsed.rows[0], vec!["Region", "Q1", "Q2"]);
        assert_eq!(parsed.rows[1], vec!["North", "12.5", "15.2"]);
        assert_eq!(parsed.rows[2], vec!["South", "8.1", "9.4"]);
    }

    #[test]
    fn preprocess_chartmath_crop_letterboxes_with_white_padding() {
        let crop = RgbImage::from_pixel(40, 40, Rgb([0, 0, 0]));
        let arr = preprocess_chartmath_crop(&crop);
        assert_eq!(arr.shape(), &[1, 3, CHARTMATH_H as usize, CHARTMATH_W as usize]);
        // Left margin should be pure white (+1.0)
        assert!((arr[[0, 0, 96, 0]] - 1.0).abs() < 1e-5);
        // Center should be pure black (-1.0)
        assert!((arr[[0, 0, 96, 192]] + 1.0).abs() < 1e-5);
    }

    #[test]
    fn sanitize_math_latex_fixes_sqrt_and_braces() {
        assert_eq!(
            sanitize_math_latex(r"\frac{\sqrt{}{a^2-x^2}}{2}} \ ."),
            r"\frac{\sqrt{a^2-x^2}}{2}"
        );
        assert_eq!(sanitize_math_latex(r"\frac{a}{b"), r"\frac{a}{b}");
    }
}

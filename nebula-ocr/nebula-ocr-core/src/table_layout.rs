//! In-process commercial-safe (Apache-2.0) layout detection and table structure engine
//! wrapping `oar-ocr-core`'s `LayoutDetectionPredictor` (`PP-DocLayoutV3`) and
//! `TableStructureRecognitionPredictor` (`SLANet_plus`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use image::RgbImage;
use oar_ocr_core::core::config::{OrtExecutionProvider, OrtGraphOptimizationLevel, OrtSessionConfig};
use oar_ocr_core::domain::tasks::layout_detection::{LayoutDetectionConfig, MergeBboxMode};
use oar_ocr_core::predictors::{LayoutDetectionPredictor, TableStructureRecognitionPredictor};
use serde::{Deserialize, Serialize};

use crate::{Device, NebulaError};

/// Table/layout execution mode (`NEBULA_OCR_TABLE_MODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TableMode {
    /// Automatically enable layout + SLANet_plus when model files are present (default).
    Auto,
    /// Require layout + SLANet_plus; error if models are missing.
    Slanet,
    /// Disable learned layout and table structure recognition.
    Off,
}

impl Default for TableMode {
    fn default() -> Self {
        Self::Auto
    }
}

impl std::str::FromStr for TableMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "slanet" | "on" | "true" | "1" => Ok(Self::Slanet),
            "off" | "none" | "false" | "0" => Ok(Self::Off),
            other => Err(format!(
                "unknown NEBULA_OCR_TABLE_MODE '{other}', expected 'auto', 'slanet', or 'off'"
            )),
        }
    }
}

/// Configuration for [`NebulaTableLayoutEngine`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NebulaTableLayoutConfig {
    pub mode: TableMode,
    pub layout_model_path: PathBuf,
    pub layout_model_name: String,
    pub table_model_path: PathBuf,
    pub table_dict_path: PathBuf,
    pub table_score_threshold: f32,
    pub emit_layout_blocks: bool,
    pub device: Device,
    pub intra_threads: Option<usize>,
    pub inter_threads: Option<usize>,
}

impl NebulaTableLayoutConfig {
    /// Default layout model directory (`$NEBULA_OCR_LAYOUT_DIR` or `~/nebula-ocr/models/layout`).
    pub fn default_layout_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("NEBULA_OCR_LAYOUT_DIR")
            && !dir.trim().is_empty()
        {
            return PathBuf::from(dir);
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join("nebula-ocr/models/layout");
        }
        PathBuf::from("models/layout")
    }

    pub fn in_dir(dir: impl AsRef<Path>) -> Self {
        let d = dir.as_ref();
        Self {
            mode: TableMode::Auto,
            layout_model_path: d.join("pp-doclayoutv3.onnx"),
            layout_model_name: "pp-doclayoutv3".to_string(),
            table_model_path: d.join("slanet_plus.onnx"),
            table_dict_path: d.join("table_structure_dict_ch.txt"),
            table_score_threshold: 0.40,
            emit_layout_blocks: false,
            device: Device::Auto,
            intra_threads: None,
            inter_threads: None,
        }
    }

    /// Build configuration from environment variables:
    /// - `NEBULA_OCR_TABLE_MODE`: `auto` (default), `slanet`, or `off`
    /// - `NEBULA_OCR_LAYOUT_DIR`: directory containing layout + table ONNX models
    /// - `NEBULA_OCR_LAYOUT_MODEL`: optional explicit layout `.onnx` path
    /// - `NEBULA_OCR_LAYOUT_MODEL_NAME`: layout model preset name (default `pp-doclayoutv3`)
    /// - `NEBULA_OCR_TABLE_MODEL`: optional explicit `slanet_plus.onnx` path
    /// - `NEBULA_OCR_TABLE_DICT`: optional explicit table structure dictionary path
    /// - `NEBULA_OCR_TABLE_SCORE_THRESH`: confidence threshold for table detections (default `0.40`)
    /// - `NEBULA_OCR_LAYOUT_BLOCKS`: `on`/`true`/`1` to emit `ModelBlock`s (default `off`)
    /// - `NEBULA_OCR_DEVICE` & `NEBULA_OCR_INTRA_THREADS`: shared ORT execution settings
    pub fn from_env() -> Result<Self, NebulaError> {
        let layout_dir = Self::default_layout_dir();
        let mut cfg = Self::in_dir(&layout_dir);
        let mut explicit_layout_model = false;
        if let Ok(m) = std::env::var("NEBULA_OCR_TABLE_MODE")
            && !m.trim().is_empty()
        {
            cfg.mode = m.parse().map_err(NebulaError::Config)?;
        }
        if let Ok(p) = std::env::var("NEBULA_OCR_LAYOUT_MODEL")
            && !p.trim().is_empty()
        {
            cfg.layout_model_path = PathBuf::from(p);
            explicit_layout_model = true;
        }
        if let Ok(n) = std::env::var("NEBULA_OCR_LAYOUT_MODEL_NAME")
            && !n.trim().is_empty()
        {
            cfg.layout_model_name = n.trim().to_string();
            explicit_layout_model = true;
        }
        if let Ok(p) = std::env::var("NEBULA_OCR_TABLE_MODEL")
            && !p.trim().is_empty()
        {
            cfg.table_model_path = PathBuf::from(p);
        }
        if let Ok(p) = std::env::var("NEBULA_OCR_TABLE_DICT")
            && !p.trim().is_empty()
        {
            cfg.table_dict_path = PathBuf::from(p);
        }
        if let Ok(t) = std::env::var("NEBULA_OCR_TABLE_SCORE_THRESH")
            && !t.trim().is_empty()
        {
            cfg.table_score_threshold = t.trim().parse::<f32>().map_err(|e| {
                NebulaError::Config(format!("invalid NEBULA_OCR_TABLE_SCORE_THRESH: {e}"))
            })?;
        }
        if let Ok(b) = std::env::var("NEBULA_OCR_LAYOUT_BLOCKS")
            && !b.trim().is_empty()
        {
            cfg.emit_layout_blocks = matches!(
                b.trim().to_ascii_lowercase().as_str(),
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
        // CPU-first default: prefer distilled NebulaLayout-1C (512px, 25 V3 classes, ~60ms 1C CPU)
        // when present, falling back to ultra-tiny 4.7 MB PP-DocLayout-S unless overridden.
        if matches!(cfg.device, Device::Cpu) && !explicit_layout_model {
            let nebula_layout = layout_dir.join("nebula-layout-1c.onnx");
            let tiny_layout = layout_dir.join("pp-doclayout-s.onnx");
            if nebula_layout.exists() {
                cfg.layout_model_path = nebula_layout;
                cfg.layout_model_name = "nebula_layout_1c".to_string();
            } else if tiny_layout.exists() {
                cfg.layout_model_path = tiny_layout;
                cfg.layout_model_name = "pp_doclayout_s".to_string();
            }
            if cfg.inter_threads.is_none() {
                cfg.inter_threads = Some(1);
            }
        }
        Ok(cfg)
    }

    pub fn models_present(&self) -> bool {
        self.layout_model_path.exists()
            && self.table_model_path.exists()
            && self.table_dict_path.exists()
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

/// A word-level sub-span inside a [`TextSpan`], used only when the parent span straddles
/// multiple horizontally adjacent table cells.
#[derive(Debug, Clone)]
pub struct WordSubSpan {
    pub bbox: [f32; 4],
    pub text: String,
}

/// A page text span (from born-digital PDF or OCR) in page-point coordinates `[x0, y0, x1, y1]`.
#[derive(Debug, Clone)]
pub struct TextSpan {
    pub bbox: [f32; 4],
    pub text: String,
    /// Optional word sub-boxes from PDFium; expanded only when this span straddles >= 2 table cells.
    pub words: Vec<WordSubSpan>,
    /// Counter-clockwise text rotation in degrees (0, 90, 180, 270) from PDFium or orientation model.
    pub rotation: f32,
}

/// A recognized table cell placed in a grid with coordinates in PDF page points.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedTableCell {
    pub r0: usize,
    pub c0: usize,
    pub r1: usize,
    pub c1: usize,
    pub bbox: [f32; 4],
    pub text: String,
}

/// A recognized table on a page in PDF page-point coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedTable {
    pub bbox: [f32; 4],
    pub cells: Vec<DetectedTableCell>,
    pub head_rows: Vec<usize>,
    pub n_rows: usize,
    pub n_cols: usize,
}

/// A detected document layout block mapped to LiteParse's 13 `BLOCK_CLASSES`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedLayoutBlock {
    pub bbox: [f32; 4],
    pub label: String,
    /// Index into LiteParse's `BLOCK_CLASSES` (`0..13`).
    pub class_idx: usize,
    pub score: f32,
    pub text: String,
}

/// Combined layout + table structure analysis output for a single page.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PageLayoutResult {
    pub tables: Vec<DetectedTable>,
    pub blocks: Vec<DetectedLayoutBlock>,
    /// Lightweight layout boxes (bbox + class_idx + score, no text join) always populated
    /// from the already-computed layout detector pass for zero-cost PageHeader/PageFooter
    /// furniture suppression without perturbing body text segmentation.
    #[serde(default)]
    pub chrome_blocks: Vec<DetectedLayoutBlock>,
}

/// Maps a PP-DocLayoutV3 / PicoDet layout label to LiteParse's `BLOCK_CLASSES` index:
/// `0: Text, 1: Heading, 2: Title, 3: PageHeader, 4: PageFooter, 5: List, 6: Table,`
/// `7: Caption, 8: Footnote, 9: Formula, 10: Code, 11: FigureText, 12: KeyValue`.
pub fn map_layout_label_to_liteparse_class(label: &str) -> usize {
    match label.trim().to_ascii_lowercase().as_str() {
        "paragraph_title" | "title" | "section_header" => 1, // Heading
        "doc_title" => 2,                                    // Title
        "header" | "header_image" => 3,                      // PageHeader
        "footer" | "footer_image" | "number" => 4,           // PageFooter
        "list" | "list_item" => 5,                           // List
        "table" => 6,                                        // Table
        "figure_title" | "caption" | "table_title" => 7,     // Caption
        "footnote" | "vision_footnote" => 8,                 // Footnote
        "display_formula" | "inline_formula" | "formula" | "formula_number" => 9, // Formula
        "algorithm" | "code" => 10,                          // Code
        "image" | "figure" | "chart" | "seal" => 11,         // FigureText
        _ => 0,                                              // Text
    }
}

/// Parsed cell placement from SLANet HTML structure tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedStructureCell {
    pub r0: usize,
    pub c0: usize,
    pub r1: usize,
    pub c1: usize,
    pub in_thead: bool,
}

/// Parsed SLANet table structure grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedTableStructure {
    pub cells: Vec<ParsedStructureCell>,
    pub head_rows: Vec<usize>,
    pub n_rows: usize,
    pub n_cols: usize,
}

fn parse_span_attr(token: &str, attr: &str) -> Option<usize> {
    let needle = format!("{attr}=\"");
    let start = token.find(&needle)? + needle.len();
    let end = token[start..].find('"')?;
    token[start..start + end].parse::<usize>().ok()
}

/// Parses `SLANet` / `SLANet_plus` HTML structure tokens into cell grid coordinates and header rows.
///
/// The returned `cells` vector has one entry per `<td>` cell in exact 1-to-1 order with the
/// bounding boxes emitted by `TableStructureRecognitionPredictor`.
pub fn parse_slanet_structure(tokens: &[String]) -> ParsedTableStructure {
    let mut cells = Vec::new();
    let mut occupied: HashSet<(usize, usize)> = HashSet::new();
    let mut head_row_set: HashSet<usize> = HashSet::new();

    let mut in_thead = false;
    let mut current_row: usize = 0;
    let mut current_col: usize = 0;
    let mut in_row = false;
    let mut idx = 0usize;

    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        match tok {
            "<thead>" => {
                in_thead = true;
                idx += 1;
            }
            "</thead>" => {
                in_thead = false;
                idx += 1;
            }
            "<tr>" => {
                if in_row {
                    current_row += 1;
                }
                in_row = true;
                current_col = 0;
                while occupied.contains(&(current_row, current_col)) {
                    current_col += 1;
                }
                if in_thead {
                    head_row_set.insert(current_row);
                }
                idx += 1;
            }
            "</tr>" => {
                if in_row {
                    current_row += 1;
                    in_row = false;
                }
                idx += 1;
            }
            "<td></td>" => {
                if !in_row {
                    in_row = true;
                    current_col = 0;
                    if in_thead {
                        head_row_set.insert(current_row);
                    }
                }
                while occupied.contains(&(current_row, current_col)) {
                    current_col += 1;
                }
                cells.push(ParsedStructureCell {
                    r0: current_row,
                    c0: current_col,
                    r1: current_row,
                    c1: current_col,
                    in_thead,
                });
                current_col += 1;
                idx += 1;
            }
            t if t.starts_with("<td") => {
                if !in_row {
                    in_row = true;
                    current_col = 0;
                    if in_thead {
                        head_row_set.insert(current_row);
                    }
                }
                let mut col_span = 1usize;
                let mut row_span = 1usize;
                if let Some(v) = parse_span_attr(t, "colspan") {
                    col_span = v.max(1);
                }
                if let Some(v) = parse_span_attr(t, "rowspan") {
                    row_span = v.max(1);
                }
                // Consume split attribute tokens (e.g. "<td", " colspan=\"2\"", ">", "</td>")
                let mut next_idx = idx + 1;
                if !t.contains('>') {
                    while next_idx < tokens.len() {
                        let sub = tokens[next_idx].as_str();
                        if sub == ">" {
                            next_idx += 1;
                            break;
                        }
                        if sub == "<tr>" || sub == "</tr>" || sub == "</td>" || sub.starts_with("<td")
                        {
                            break;
                        }
                        if let Some(v) = parse_span_attr(sub, "colspan") {
                            col_span = v.max(1);
                        }
                        if let Some(v) = parse_span_attr(sub, "rowspan") {
                            row_span = v.max(1);
                        }
                        if sub.ends_with('>') {
                            next_idx += 1;
                            break;
                        }
                        next_idx += 1;
                    }
                }
                // Skip optional closing "</td>"
                if next_idx < tokens.len() && tokens[next_idx] == "</td>" {
                    next_idx += 1;
                }

                while occupied.contains(&(current_row, current_col)) {
                    current_col += 1;
                }

                let r1 = current_row + row_span - 1;
                let c1 = current_col + col_span - 1;
                cells.push(ParsedStructureCell {
                    r0: current_row,
                    c0: current_col,
                    r1,
                    c1,
                    in_thead,
                });
                if in_thead {
                    for r in current_row..=r1 {
                        head_row_set.insert(r);
                    }
                }
                if row_span > 1 {
                    for r in (current_row + 1)..=r1 {
                        for c in current_col..=c1 {
                            occupied.insert((r, c));
                        }
                    }
                }
                current_col += col_span;
                idx = next_idx;
            }
            _ => {
                idx += 1;
            }
        }
    }

    let n_rows = cells.iter().map(|c| c.r1 + 1).max().unwrap_or(0);
    let n_cols = cells.iter().map(|c| c.c1 + 1).max().unwrap_or(0);
    let mut head_rows: Vec<usize> = head_row_set.into_iter().filter(|&r| r < n_rows).collect();
    head_rows.sort_unstable();
    if head_rows.is_empty() && n_rows >= 2 {
        head_rows.push(0);
    }

    ParsedTableStructure {
        cells,
        head_rows,
        n_rows,
        n_cols,
    }
}

/// Computes intersection area of two `[x0, y0, x1, y1]` boxes.
#[inline]
fn inter_area(a: [f32; 4], b: [f32; 4]) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    w * h
}

#[inline]
fn box_area(b: [f32; 4]) -> f32 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

#[inline]
fn point_to_box_dist_sq(px: f32, py: f32, b: [f32; 4]) -> f32 {
    let dx = if px < b[0] {
        b[0] - px
    } else if px > b[2] {
        px - b[2]
    } else {
        0.0
    };
    let dy = if py < b[1] {
        b[1] - py
    } else if py > b[3] {
        py - b[3]
    } else {
        0.0
    };
    dx * dx + dy * dy
}

/// Sort text fragments `(bbox, text)` inside a cell or block in natural top-to-bottom,
/// left-to-right reading order and join them with gap-aware spacing (preserving abutting tokens
/// such as `"0"` + `".77"` -> `"0.77"` and `"$1"` + `".00"` -> `"$1.00"`).
fn join_fragments_reading_order(mut frags: Vec<([f32; 4], &str)>) -> String {
    if frags.is_empty() {
        return String::new();
    }
    if frags.len() == 1 {
        return frags[0].1.trim().to_string();
    }
    frags.sort_by(|a, b| {
        let ya = 0.5 * (a.0[1] + a.0[3]);
        let yb = 0.5 * (b.0[1] + b.0[3]);
        ya.total_cmp(&yb).then_with(|| a.0[0].total_cmp(&b.0[0]))
    });

    let mut lines: Vec<(f32, f32, Vec<([f32; 4], &str)>)> = Vec::new();
    for frag in frags {
        let y0 = frag.0[1];
        let y1 = frag.0[3];
        if let Some(last) = lines.last_mut() {
            let ov = last.1.min(y1) - last.0.max(y0);
            let min_h = (last.1 - last.0).min(y1 - y0).max(1.0);
            if ov > 0.45 * min_h {
                last.0 = last.0.min(y0);
                last.1 = last.1.max(y1);
                last.2.push(frag);
                continue;
            }
        }
        lines.push((y0, y1, vec![frag]));
    }

    let mut line_strings = Vec::with_capacity(lines.len());
    for (_, _, mut line) in lines {
        line.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
        let mut s = String::new();
        let mut prev_box: Option<[f32; 4]> = None;
        let mut prev_last_char: Option<char> = None;
        for (bx, raw) in line {
            let t = raw.trim();
            if t.is_empty() {
                continue;
            }
            if let Some(pb) = prev_box {
                let min_h = (pb[3] - pb[1]).min(bx[3] - bx[1]).max(1.0);
                let gap = bx[0] - pb[2];
                let first_ch = t.chars().next();
                let next_tight_punct = first_ch.is_some_and(|c| {
                    matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '%' | ')' | ']' | '}')
                });
                let prev_open_punct = prev_last_char
                    .is_some_and(|c| matches!(c, '(' | '[' | '{' | '$' | '€' | '£' | '¥' | '.'));
                let no_space = gap <= 0.14 * min_h
                    || (next_tight_punct && gap <= 0.25 * min_h)
                    || (prev_open_punct && gap <= 0.22 * min_h);
                if !no_space && !s.ends_with(' ') {
                    s.push(' ');
                }
            }
            s.push_str(t);
            prev_box = Some(bx);
            prev_last_char = t.chars().last();
        }
        if !s.is_empty() {
            line_strings.push(s);
        }
    }
    line_strings.join(" ")
}

/// Count distinct horizontal text lines among a slice of bounding boxes (using vertical overlap).
fn group_distinct_text_lines(boxes: &[[f32; 4]]) -> Vec<(f32, f32)> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let mut ys: Vec<(f32, f32)> = boxes.iter().map(|b| (b[1], b[3])).collect();
    ys.sort_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
    let mut lines: Vec<(f32, f32)> = Vec::new();
    for (y0, y1) in ys {
        if let Some(last) = lines.last_mut() {
            let ov = last.1.min(y1) - last.0.max(y0);
            let min_h = (last.1 - last.0).min(y1 - y0).max(1.0);
            if ov > 0.40 * min_h {
                last.0 = last.0.min(y0);
                last.1 = last.1.max(y1);
                continue;
            }
        }
        lines.push((y0, y1));
    }
    lines
}

fn count_distinct_text_lines(boxes: &[[f32; 4]]) -> usize {
    group_distinct_text_lines(boxes).len()
}

/// Compute clean whitespace-aligned vertical `(y0_pt, y1_pt)` slices for tall tables that exceed
/// `SLANet_plus`'s 500-token ceiling or dense-row resolution limit. Never slices through a text line.
pub fn compute_tall_table_y_chunks(
    table_bbox_pt: [f32; 4],
    spans: &[TextSpan],
    target_lines_per_chunk: usize,
) -> Vec<(f32, f32)> {
    let pad = 3.0f32;
    let boxes: Vec<[f32; 4]> = spans
        .iter()
        .filter(|sp| !sp.text.trim().is_empty())
        .filter(|sp| {
            let cx = 0.5 * (sp.bbox[0] + sp.bbox[2]);
            let cy = 0.5 * (sp.bbox[1] + sp.bbox[3]);
            cx >= table_bbox_pt[0] - pad
                && cx <= table_bbox_pt[2] + pad
                && cy >= table_bbox_pt[1] - pad
                && cy <= table_bbox_pt[3] + pad
        })
        .map(|sp| sp.bbox)
        .collect();
    let lines = group_distinct_text_lines(&boxes);
    let min_trigger = target_lines_per_chunk.max(8) + 4;
    if lines.len() < min_trigger {
        return Vec::new();
    }
    let n_chunks = ((lines.len() + target_lines_per_chunk - 1) / target_lines_per_chunk).clamp(2, 4);
    let mut cuts = Vec::with_capacity(n_chunks + 1);
    cuts.push(table_bbox_pt[1]);
    for k in 1..n_chunks {
        let idx = (k * lines.len()) / n_chunks;
        if idx > 0 && idx < lines.len() {
            let y_mid = 0.5 * (lines[idx - 1].1 + lines[idx].0);
            if y_mid > *cuts.last().unwrap() + 8.0 && y_mid < table_bbox_pt[3] - 8.0 {
                cuts.push(y_mid);
            }
        }
    }
    cuts.push(table_bbox_pt[3]);
    if cuts.len() < 3 {
        return Vec::new();
    }
    cuts.windows(2).map(|w| (w[0], w[1])).collect()
}

/// Stitch vertically chunked `DetectedTable` slices with matching column counts into one table.
pub fn stitch_table_chunks(chunks: Vec<DetectedTable>) -> Option<DetectedTable> {
    if chunks.len() < 2 {
        return None;
    }
    let n_cols = chunks[0].n_cols;
    if n_cols < 2 || chunks.iter().any(|c| c.n_cols != n_cols || c.n_rows == 0) {
        return None;
    }
    let head_rows = chunks[0].head_rows.clone();
    let mut bbox = chunks[0].bbox;
    let mut cells = Vec::new();
    let mut row_offset = 0usize;
    for chunk in chunks {
        bbox = [
            bbox[0].min(chunk.bbox[0]),
            bbox[1].min(chunk.bbox[1]),
            bbox[2].max(chunk.bbox[2]),
            bbox[3].max(chunk.bbox[3]),
        ];
        for mut c in chunk.cells {
            c.r0 += row_offset;
            c.r1 += row_offset;
            cells.push(c);
        }
        row_offset += chunk.n_rows;
    }
    Some(DetectedTable {
        bbox,
        cells,
        head_rows,
        n_rows: row_offset,
        n_cols,
    })
}

/// Assign page text spans inside `table_bbox` into predicted cell boxes using IoA + nearest fallback,
/// with structural quality gates that reject truncated or collapsed `SLANet_plus` grids so
/// LiteParse can fall back cleanly to its native ruled/projection table detector.
pub fn assemble_table_from_structure(
    table_bbox: [f32; 4],
    structure: &ParsedTableStructure,
    cell_bboxes_pt: &[[f32; 4]],
    page_spans: &[TextSpan],
    raw_token_count: usize,
) -> Option<DetectedTable> {
    if structure.n_rows < 2 || structure.n_cols < 2 || structure.cells.is_empty() {
        return None;
    }
    // Quality gate 1: SLANet_plus sequence truncation ceiling (max_structure_length = 500)
    if raw_token_count >= 480 {
        return None;
    }
    let n_cells = structure.cells.len().min(cell_bboxes_pt.len());
    if n_cells == 0 {
        return None;
    }

    let pad = 3.0f32;
    let tx0 = table_bbox[0] - pad;
    let ty0 = table_bbox[1] - pad;
    let tx1 = table_bbox[2] + pad;
    let ty1 = table_bbox[3] + pad;

    // Expand a TextSpan into its WordSubSpans ONLY when the parent span overlaps >= 2 distinct
    // horizontally-separated cells; otherwise keep the parent span verbatim to preserve exact spacing.
    let mut active_frags: Vec<([f32; 4], &str)> = Vec::new();
    for sp in page_spans {
        if sp.text.trim().is_empty() {
            continue;
        }
        let cx = 0.5 * (sp.bbox[0] + sp.bbox[2]);
        let cy = 0.5 * (sp.bbox[1] + sp.bbox[3]);
        if cx < tx0 || cx > tx1 || cy < ty0 || cy > ty1 {
            continue;
        }
        let should_split = if sp.words.len() >= 2 {
            let mut hit_cols = HashSet::new();
            for (ci, &cb) in cell_bboxes_pt.iter().take(n_cells).enumerate() {
                let horiz_ov = (sp.bbox[2].min(cb[2]) - sp.bbox[0].max(cb[0])).max(0.0);
                let vert_ov = (sp.bbox[3].min(cb[3]) - sp.bbox[1].max(cb[1])).max(0.0);
                let sp_h = (sp.bbox[3] - sp.bbox[1]).max(1.0);
                let cell_w = (cb[2] - cb[0]).max(1.0);
                if vert_ov > 0.30 * sp_h && horiz_ov > 0.15 * cell_w.min(sp.bbox[2] - sp.bbox[0]) {
                    hit_cols.insert(structure.cells[ci].c0);
                }
            }
            hit_cols.len() >= 2
        } else {
            false
        };

        if should_split {
            for w in &sp.words {
                if !w.text.trim().is_empty() {
                    active_frags.push((w.bbox, w.text.as_str()));
                }
            }
        } else {
            active_frags.push((sp.bbox, sp.text.as_str()));
        }
    }

    if active_frags.len() < 2 {
        return None;
    }

    // Quality gate 2: Catastrophic dense row-collapse guard (e.g. 115-row dense tables collapsed
    // into 9 rows), while allowing normal 2-3 line wrapped cells in smaller/financial tables.
    let all_boxes: Vec<[f32; 4]> = active_frags.iter().map(|(b, _)| *b).collect();
    let n_text_rows = count_distinct_text_lines(&all_boxes);
    if n_text_rows >= 20 && (structure.n_rows as f32) < (n_text_rows as f32) * 0.35 {
        return None;
    }

    let mut cell_frags: Vec<Vec<([f32; 4], &str)>> = vec![Vec::new(); n_cells];
    let mut total_chars = 0usize;
    let mut assigned_chars = 0usize;

    for &(fbx, ftext) in &active_frags {
        let n_ch = ftext.chars().filter(|c| !c.is_whitespace()).count();
        total_chars += n_ch;
        let cx = 0.5 * (fbx[0] + fbx[2]);
        let cy = 0.5 * (fbx[1] + fbx[3]);

        let sp_area = box_area(fbx).max(1e-3);
        let mut best_ioa_cell: Option<(usize, f32, f32)> = None;
        let mut nearest_cell: Option<(usize, f32)> = None;

        for (ci, &cb) in cell_bboxes_pt.iter().take(n_cells).enumerate() {
            let ia = inter_area(fbx, cb);
            let ioa = ia / sp_area;
            let ccx = 0.5 * (cb[0] + cb[2]);
            let ccy = 0.5 * (cb[1] + cb[3]);
            let cdist = (cx - ccx) * (cx - ccx) + (cy - ccy) * (cy - ccy);

            if ioa > 0.15 {
                let better = match best_ioa_cell {
                    None => true,
                    Some((_, best_ioa, best_cdist)) => {
                        ioa > best_ioa + 0.05
                            || ((ioa - best_ioa).abs() <= 0.05 && cdist < best_cdist)
                    }
                };
                if better {
                    best_ioa_cell = Some((ci, ioa, cdist));
                }
            }

            let d_sq = point_to_box_dist_sq(cx, cy, cb);
            if nearest_cell.is_none_or(|(_, best_d)| d_sq < best_d) {
                nearest_cell = Some((ci, d_sq));
            }
        }

        if let Some((ci, _, _)) = best_ioa_cell {
            cell_frags[ci].push((fbx, ftext));
            assigned_chars += n_ch;
        } else if let Some((ci, d_sq)) = nearest_cell {
            let max_snap = ((fbx[3] - fbx[1]).max(10.0) * 1.5).max(14.0);
            if d_sq <= max_snap * max_snap {
                cell_frags[ci].push((fbx, ftext));
                assigned_chars += n_ch;
            }
        }
    }

    // Quality gate 3: Character coverage guard
    if total_chars > 0 && (assigned_chars as f32) / (total_chars as f32) < 0.60 {
        return None;
    }

    let mut cells = Vec::with_capacity(n_cells);
    let mut non_empty = 0usize;
    let mut total_cell_lines = 0usize;
    let mut actual_bbox = table_bbox;

    for (ci, (sc, &pred_bx)) in structure
        .cells
        .iter()
        .zip(cell_bboxes_pt.iter())
        .take(n_cells)
        .enumerate()
    {
        let assigned = &cell_frags[ci];
        let text = join_fragments_reading_order(assigned.clone());
        let mut bx = pred_bx;
        if !assigned.is_empty() {
            non_empty += 1;
            let cboxes: Vec<[f32; 4]> = assigned.iter().map(|(b, _)| *b).collect();
            total_cell_lines += count_distinct_text_lines(&cboxes);
            let mut sx0 = f32::INFINITY;
            let mut sy0 = f32::INFINITY;
            let mut sx1 = f32::NEG_INFINITY;
            let mut sy1 = f32::NEG_INFINITY;
            for &(sbx, _) in assigned {
                sx0 = sx0.min(sbx[0]);
                sy0 = sy0.min(sbx[1]);
                sx1 = sx1.max(sbx[2]);
                sy1 = sy1.max(sbx[3]);
            }
            bx = [
                bx[0].min(sx0),
                bx[1].min(sy0),
                bx[2].max(sx1),
                bx[3].max(sy1),
            ];
            actual_bbox = [
                actual_bbox[0].min(sx0),
                actual_bbox[1].min(sy0),
                actual_bbox[2].max(sx1),
                actual_bbox[3].max(sy1),
            ];
        }
        cells.push(DetectedTableCell {
            r0: sc.r0,
            c0: sc.c0,
            r1: sc.r1,
            c1: sc.c1,
            bbox: bx,
            text,
        });
    }

    if non_empty < 2 {
        return None;
    }
    // Quality gate 4: Multi-row cell merge guard (rejects tables where SLANet collapsed rows into cells)
    if (total_cell_lines as f32) / (non_empty as f32) > 4.0 {
        return None;
    }

    // General post-SLANet collapsed-row de-merger (<0.05 ms):
    // On dense born-digital tables (>= 6 rows), SLANet_plus occasionally merges 2-3 adjacent
    // data rows into a single `<tr>` when rows are tightly packed. Detect any non-header row
    // without active rowspans where >= 2 columns simultaneously contain identical `K` (2..=3)
    // vertically aligned text lines (centers matching across columns within 5.0 pt), and split
    // that `<tr>` cleanly into `K` rows along the shared horizontal y-bands.
    if structure.n_rows >= 6 && structure.n_cols >= 2 {
        let mut row_has_rowspan = vec![false; structure.n_rows];
        let mut row_cell_indices: Vec<Vec<usize>> = vec![Vec::new(); structure.n_rows];
        for (ci, sc) in structure.cells.iter().take(n_cells).enumerate() {
            if sc.r1 > sc.r0 + 1 {
                for r in sc.r0..sc.r1.min(structure.n_rows) {
                    row_has_rowspan[r] = true;
                }
            } else if sc.r0 < structure.n_rows {
                row_cell_indices[sc.r0].push(ci);
            }
        }

        let mut split_plan: Vec<Option<Vec<f32>>> = vec![None; structure.n_rows];
        let mut any_split = false;
        for r in 0..structure.n_rows {
            if structure.head_rows.contains(&r) || row_has_rowspan[r] {
                continue;
            }
            // Gather per-cell distinct text lines for non-empty cells in row `r`
            let mut per_cell_lines: Vec<Vec<(f32, f32)>> = Vec::new();
            for &ci in &row_cell_indices[r] {
                if !cell_frags[ci].is_empty() {
                    let boxes: Vec<[f32; 4]> = cell_frags[ci].iter().map(|(b, _)| *b).collect();
                    let lines = group_distinct_text_lines(&boxes);
                    if lines.len() >= 2 && lines.len() <= 3 {
                        per_cell_lines.push(lines);
                    }
                }
            }
            if per_cell_lines.len() < 2 {
                continue;
            }
            // Pick `k` (2 or 3) supported by >= 2 columns whose line y-centers align within 5.0 pt
            for k in [2usize, 3usize] {
                let matching: Vec<&Vec<(f32, f32)>> =
                    per_cell_lines.iter().filter(|l| l.len() == k).collect();
                if matching.len() < 2 {
                    continue;
                }
                let mut band_centers = Vec::with_capacity(k);
                let mut aligned = true;
                for j in 0..k {
                    let mut min_c = f32::INFINITY;
                    let mut max_c = f32::NEG_INFINITY;
                    let mut sum_c = 0.0f32;
                    for lines in &matching {
                        let c = 0.5 * (lines[j].0 + lines[j].1);
                        min_c = min_c.min(c);
                        max_c = max_c.max(c);
                        sum_c += c;
                    }
                    if max_c - min_c > 5.0 {
                        aligned = false;
                        break;
                    }
                    band_centers.push(sum_c / (matching.len() as f32));
                }
                if aligned
                    && band_centers
                        .windows(2)
                        .all(|w| (w[1] - w[0]) >= 7.5)
                {
                    split_plan[r] = Some(band_centers);
                    any_split = true;
                    break;
                }
            }
        }

        if any_split {
            let mut row_start = vec![0usize; structure.n_rows + 1];
            for r in 0..structure.n_rows {
                let mult = split_plan[r].as_ref().map_or(1, |b| b.len());
                row_start[r + 1] = row_start[r] + mult;
            }
            let new_n_rows = row_start[structure.n_rows];
            let new_head_rows: Vec<usize> = structure
                .head_rows
                .iter()
                .filter_map(|&r| if r < structure.n_rows { Some(row_start[r]) } else { None })
                .collect();
            let mut new_cells: Vec<DetectedTableCell> = Vec::with_capacity(cells.len() + 8);
            for (ci, cell) in cells.into_iter().enumerate() {
                if cell.r0 < structure.n_rows
                    && cell.r1 == cell.r0 + 1
                    && let Some(ref bands) = split_plan[cell.r0]
                {
                    let k = bands.len();
                    let mut buckets: Vec<Vec<([f32; 4], &str)>> = vec![Vec::new(); k];
                    for &(fbx, ftxt) in &cell_frags[ci] {
                        let cy = 0.5 * (fbx[1] + fbx[3]);
                        let mut best_sub = 0usize;
                        let mut best_d = f32::INFINITY;
                        for (sub, &by) in bands.iter().enumerate() {
                            let d = (cy - by).abs();
                            if d < best_d {
                                best_d = d;
                                best_sub = sub;
                            }
                        }
                        buckets[best_sub].push((fbx, ftxt));
                    }
                    let base_r = row_start[cell.r0];
                    for (sub, bfrags) in buckets.into_iter().enumerate() {
                        let sub_text = join_fragments_reading_order(bfrags.clone());
                        let sub_bx = if bfrags.is_empty() {
                            cell.bbox
                        } else {
                            let mut bx = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
                            for &(fbx, _) in &bfrags {
                                bx[0] = bx[0].min(fbx[0]);
                                bx[1] = bx[1].min(fbx[1]);
                                bx[2] = bx[2].max(fbx[2]);
                                bx[3] = bx[3].max(fbx[3]);
                            }
                            bx
                        };
                        new_cells.push(DetectedTableCell {
                            r0: base_r + sub,
                            c0: cell.c0,
                            r1: base_r + sub + 1,
                            c1: cell.c1,
                            bbox: sub_bx,
                            text: sub_text,
                        });
                    }
                } else {
                    let nr0 = row_start[cell.r0.min(structure.n_rows)];
                    let nr1 = row_start[cell.r1.min(structure.n_rows)];
                    new_cells.push(DetectedTableCell {
                        r0: nr0,
                        c0: cell.c0,
                        r1: nr1.max(nr0 + 1),
                        c1: cell.c1,
                        bbox: cell.bbox,
                        text: cell.text,
                    });
                }
            }
            return Some(DetectedTable {
                bbox: actual_bbox,
                cells: new_cells,
                head_rows: new_head_rows,
                n_rows: new_n_rows,
                n_cols: structure.n_cols,
            });
        }
    }

    Some(DetectedTable {
        bbox: actual_bbox,
        cells,
        head_rows: structure.head_rows.clone(),
        n_rows: structure.n_rows,
        n_cols: structure.n_cols,
    })
}

/// Convert an 8-point `[x1, y1, x2, y2, x3, y3, x4, y4]` SLANet cell box (in crop pixel coords)
/// to an axis-aligned `[x0, y0, x1, y1]` box in PDF page points.
fn quad_to_page_points(
    quad: &[f32],
    crop_x0: f32,
    crop_y0: f32,
    sx: f32,
    sy: f32,
) -> Option<[f32; 4]> {
    if quad.len() >= 8 {
        let xs = [quad[0], quad[2], quad[4], quad[6]];
        let ys = [quad[1], quad[3], quad[5], quad[7]];
        let min_x = xs.into_iter().fold(f32::INFINITY, f32::min);
        let max_x = xs.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let min_y = ys.into_iter().fold(f32::INFINITY, f32::min);
        let max_y = ys.into_iter().fold(f32::NEG_INFINITY, f32::max);
        if min_x.is_finite() && max_x.is_finite() && min_y.is_finite() && max_y.is_finite() {
            return Some([
                (crop_x0 + min_x) * sx,
                (crop_y0 + min_y) * sy,
                (crop_x0 + max_x) * sx,
                (crop_y0 + max_y) * sy,
            ]);
        }
    } else if quad.len() >= 4 {
        let (x0, y0, x1, y1) = (
            quad[0].min(quad[2]),
            quad[1].min(quad[3]),
            quad[0].max(quad[2]),
            quad[1].max(quad[3]),
        );
        return Some([
            (crop_x0 + x0) * sx,
            (crop_y0 + y0) * sy,
            (crop_x0 + x1) * sx,
            (crop_y0 + y1) * sy,
        ]);
    }
    None
}

/// Commercial-safe (Apache-2.0) in-process Layout + Table Structure Engine.
pub struct NebulaTableLayoutEngine {
    layout_detector: Mutex<LayoutDetectionPredictor>,
    /// Optional ultra-tiny 7.3 MB `picodet_layout_1x_table.onnx` fallback used ONLY on CPU
    /// (`pp-doclayout-s`) when primary layout finds 0 tables on a page with strong tabular cues.
    table_fallback_detector: Option<Mutex<LayoutDetectionPredictor>>,
    table_recognizer: Mutex<TableStructureRecognitionPredictor>,
    config: NebulaTableLayoutConfig,
}

/// Returns true if a rotated-row text line looks like a table/figure caption rather than column headers.
fn looks_like_table_caption(texts: &[&str]) -> bool {
    let joined = texts.join(" ");
    let t = joined.trim();
    let lower = t.to_ascii_lowercase();
    if lower.starts_with("table ") || lower.starts_with("figure ") || lower.starts_with("fig.") {
        return true;
    }
    // Single very long sentence spanning almost the whole table width
    texts.len() == 1 && t.len() >= 60
}

/// Expand a detected rotated table bbox (`rot_deg == 270` -> expand left `x0`; `rot_deg == 90` -> expand right `x1`)
/// to capture an immediately adjacent outer multi-column header row that tight layout detectors
/// frequently clip by 5-20 pt (e.g. PMC landscape tables where the top super-header sits just outside the rule).
fn expand_rotated_table_header_edge(
    mut tb: [f32; 4],
    rot_deg: u16,
    spans: &[TextSpan],
) -> [f32; 4] {
    if !matches!(rot_deg, 90 | 270) {
        return tb;
    }
    let y0 = tb[1] - 6.0;
    let y1 = tb[3] + 6.0;
    for _ in 0..2 {
        // Collect rotated spans lying just outside the header edge (within 26 pt).
        let mut cands: Vec<&TextSpan> = spans
            .iter()
            .filter(|s| {
                if s.text.trim().is_empty() {
                    return false;
                }
                let deg = s.rotation.rem_euclid(360.0);
                let ok_rot = (deg - (rot_deg as f32)).abs() <= 15.0;
                if !ok_rot {
                    return false;
                }
                let cy = 0.5 * (s.bbox[1] + s.bbox[3]);
                if cy < y0 || cy > y1 {
                    return false;
                }
                let cx = 0.5 * (s.bbox[0] + s.bbox[2]);
                match rot_deg {
                    270 => cx < tb[0] && (tb[0] - s.bbox[2]) <= 24.0 && (tb[0] - s.bbox[0]) <= 30.0,
                    90 => cx > tb[2] && (s.bbox[0] - tb[2]) <= 24.0 && (s.bbox[2] - tb[2]) <= 30.0,
                    _ => false,
                }
            })
            .collect();
        if cands.len() < 2 {
            break;
        }
        // Group by nearest x-band to the header edge (5 pt tolerance)
        if rot_deg == 270 {
            cands.sort_by(|a, b| b.bbox[2].total_cmp(&a.bbox[2]));
        } else {
            cands.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));
        }
        let anchor_x = 0.5 * (cands[0].bbox[0] + cands[0].bbox[2]);
        let row: Vec<&TextSpan> = cands
            .into_iter()
            .filter(|s| (0.5 * (s.bbox[0] + s.bbox[2]) - anchor_x).abs() <= 5.5)
            .collect();
        if row.len() < 2 {
            break;
        }
        let texts: Vec<&str> = row.iter().map(|s| s.text.trim()).collect();
        if looks_like_table_caption(&texts) {
            break;
        }
        let min_x = row.iter().map(|s| s.bbox[0]).fold(f32::INFINITY, f32::min);
        let max_x = row.iter().map(|s| s.bbox[2]).fold(f32::NEG_INFINITY, f32::max);
        let min_y = row.iter().map(|s| s.bbox[1]).fold(f32::INFINITY, f32::min);
        let max_y = row.iter().map(|s| s.bbox[3]).fold(f32::NEG_INFINITY, f32::max);
        if rot_deg == 270 {
            tb[0] = tb[0].min(min_x - 2.0);
        } else {
            tb[2] = tb[2].max(max_x + 2.0);
        }
        tb[1] = tb[1].min(min_y - 2.0);
        tb[3] = tb[3].max(max_y + 2.0);
    }
    tb
}

/// Geometric rotated-table detector (0.1 ms): when primary layout finds 0 tables on a page
/// dominated (>= 60% of chars) by 90°/270° rotated text forming >= 4 multi-column rotated rows,
/// synthesize the rotated table bbox (excluding leading Table/Figure caption rows) for SLANet+.
fn detect_rotated_table_bbox_pt(spans: &[TextSpan], page_w: f32, page_h: f32) -> Option<[f32; 4]> {
    let page_tb = [0.0, 0.0, page_w, page_h];
    let rot_deg = dominant_table_rotation_deg(page_tb, spans);
    if !matches!(rot_deg, 90 | 270) {
        return None;
    }
    let mut rot_spans: Vec<&TextSpan> = spans
        .iter()
        .filter(|s| {
            !s.text.trim().is_empty()
                && (s.rotation.rem_euclid(360.0) - (rot_deg as f32)).abs() <= 15.0
        })
        .collect();
    if rot_spans.len() < 12 {
        return None;
    }
    // Sort rows along the reading progression axis: left->right for 270°, right->left for 90°
    if rot_deg == 270 {
        rot_spans.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));
    } else {
        rot_spans.sort_by(|a, b| b.bbox[2].total_cmp(&a.bbox[2]));
    }
    // Group into distinct x-bands (tolerance 5.5 pt)
    let mut bands: Vec<Vec<&TextSpan>> = Vec::new();
    for s in rot_spans {
        let cx = 0.5 * (s.bbox[0] + s.bbox[2]);
        if let Some(last) = bands.last_mut() {
            let lcx = 0.5 * (last[0].bbox[0] + last[0].bbox[2]);
            if (cx - lcx).abs() <= 5.5 {
                last.push(s);
                continue;
            }
        }
        bands.push(vec![s]);
    }
    // Drop leading caption / title bands (e.g. "Table 2 ...")
    let mut start = 0usize;
    while start < bands.len() {
        let texts: Vec<&str> = bands[start].iter().map(|s| s.text.trim()).collect();
        if looks_like_table_caption(&texts) {
            start += 1;
        } else {
            break;
        }
    }
    let body = &bands[start..];
    let multi_col_bands = body.iter().filter(|b| b.len() >= 2).count();
    if body.len() < 4 || multi_col_bands < 3 {
        return None;
    }
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for band in body {
        for s in band {
            x0 = x0.min(s.bbox[0]);
            y0 = y0.min(s.bbox[1]);
            x1 = x1.max(s.bbox[2]);
            y1 = y1.max(s.bbox[3]);
        }
    }
    if x1 - x0 < 30.0 || y1 - y0 < 40.0 {
        return None;
    }
    Some([
        (x0 - 3.0).max(0.0),
        (y0 - 3.0).max(0.0),
        (x1 + 3.0).min(page_w),
        (y1 + 3.0).min(page_h),
    ])
}

/// Returns true if a text span looks like a financial/tabular numeric cell (`$1,234`, `(567)`, `12.3%`, `1,234`).
fn is_numeric_table_token(t: &str) -> bool {
    let s = t.trim();
    if s.is_empty() || s.len() > 24 {
        return false;
    }
    let mut digits = 0usize;
    let mut allowed = 0usize;
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            digits += 1;
            allowed += 1;
        } else if matches!(ch, '$' | '€' | '£' | '%' | ',' | '.' | '(' | ')' | '-' | '+' | '—' | '–' | ' ') {
            allowed += 1;
        }
    }
    digits >= 1 && allowed == s.chars().count()
}

/// Fast (0.1 ms) check whether a page has strong multi-column tabular evidence (used to gate
/// the lazy CPU `picodet_layout_1x_table` fallback so non-table prose/form pages pay 0.00 ms).
/// Requires genuinely separated column gaps (`>= 14 pt`), not inline bold/italic span splits.
fn page_has_tabular_evidence(spans: &[TextSpan]) -> bool {
    let mut sorted: Vec<&TextSpan> = spans
        .iter()
        .filter(|s| !s.text.trim().is_empty() && s.rotation.rem_euclid(360.0) < 15.0)
        .collect();
    if sorted.len() < 16 {
        return false;
    }
    sorted.sort_by(|a, b| {
        let ca = 0.5 * (a.bbox[1] + a.bbox[3]);
        let cb = 0.5 * (b.bbox[1] + b.bbox[3]);
        ca.total_cmp(&cb).then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
    });
    let mut lines: Vec<Vec<&TextSpan>> = Vec::new();
    for s in sorted {
        let cy = 0.5 * (s.bbox[1] + s.bbox[3]);
        if let Some(last) = lines.last_mut() {
            let lcy = 0.5 * (last[0].bbox[1] + last[0].bbox[3]);
            if (cy - lcy).abs() <= 4.0 {
                last.push(s);
                continue;
            }
        }
        lines.push(vec![s]);
    }
    let mut wide_gap_rows = 0usize;
    let mut numeric_col_rows = 0usize;
    for line in &mut lines {
        line.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));
        let mut wide_gaps = 0usize;
        for w in line.windows(2) {
            if w[1].bbox[0] - w[0].bbox[2] >= 14.0 {
                wide_gaps += 1;
            }
        }
        if wide_gaps >= 2 {
            wide_gap_rows += 1;
        }
        let n_num = line.iter().filter(|s| is_numeric_table_token(&s.text)).count();
        if n_num >= 2 && wide_gaps >= 1 {
            numeric_col_rows += 1;
        }
    }
    wide_gap_rows >= 6 || numeric_col_rows >= 5
}

/// Fast (0.1 ms) borderless financial/multi-column table bbox detector for CPU fallback when both
/// `pp-doclayout-s` and `picodet_layout_1x_table` miss an unruled table (e.g. 10-K financial/cover tables).
fn detect_financial_table_bbox_pt(spans: &[TextSpan], page_w: f32, page_h: f32) -> Option<[f32; 4]> {
    let mut sorted: Vec<&TextSpan> = spans
        .iter()
        .filter(|s| !s.text.trim().is_empty() && s.rotation.rem_euclid(360.0) < 15.0)
        .collect();
    if sorted.len() < 16 {
        return None;
    }
    sorted.sort_by(|a, b| {
        let ca = 0.5 * (a.bbox[1] + a.bbox[3]);
        let cb = 0.5 * (b.bbox[1] + b.bbox[3]);
        ca.total_cmp(&cb).then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
    });
    let mut lines: Vec<Vec<&TextSpan>> = Vec::new();
    for s in sorted {
        let cy = 0.5 * (s.bbox[1] + s.bbox[3]);
        if let Some(last) = lines.last_mut() {
            let lcy = 0.5 * (last[0].bbox[1] + last[0].bbox[3]);
            if (cy - lcy).abs() <= 4.5 {
                last.push(s);
                continue;
            }
        }
        lines.push(vec![s]);
    }
    for line in &mut lines {
        line.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));
    }
    // Pass 1: contiguous runs of lines with >= 2 numeric tokens (allowing 1-line subheader gaps)
    let is_num_row = |line: &[&TextSpan]| -> bool {
        let n_num = line.iter().filter(|s| is_numeric_table_token(&s.text)).count();
        let has_label = line.iter().any(|s| s.text.chars().any(|c| c.is_alphabetic()));
        n_num >= 2 && (has_label || n_num >= 3)
    };
    // Pass 2: contiguous runs of lines with >= 2 wide column gaps (>= 24 pt), e.g. 10-K cover securities tables
    let is_wide_col_row = |line: &[&TextSpan]| -> bool {
        let gaps = line
            .windows(2)
            .filter(|w| w[1].bbox[0] - w[0].bbox[2] >= 24.0)
            .count();
        gaps >= 2
    };
    let find_best_run = |pred: &dyn Fn(&[&TextSpan]) -> bool, min_rows: usize| -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        let mut i = 0;
        while i < lines.len() {
            if !pred(&lines[i]) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            let mut hit_cnt = 1usize;
            let mut gap = 0usize;
            while j < lines.len() {
                let dy = lines[j][0].bbox[1] - lines[j - 1][0].bbox[3];
                if dy > 28.0 {
                    break;
                }
                if pred(&lines[j]) {
                    hit_cnt += 1;
                    gap = 0;
                    j += 1;
                } else if gap < 2 && lines[j].len() <= 5 {
                    gap += 1;
                    j += 1;
                } else {
                    break;
                }
            }
            let end = j - gap;
            if hit_cnt >= min_rows {
                // Pull up to 3 immediate header rows directly above (within 22 pt each)
                let mut start = i;
                for _ in 0..3 {
                    if start == 0 {
                        break;
                    }
                    let prev = &lines[start - 1];
                    let dy = lines[start][0].bbox[1] - prev[0].bbox[3];
                    let prev_len: usize = prev.iter().map(|s| s.text.len()).sum();
                    if dy <= 22.0 && prev_len <= 95 {
                        let first_txt = prev.first().map(|s| s.text.trim()).unwrap_or("");
                        if first_txt.ends_with(':') {
                            break;
                        }
                        start -= 1;
                    } else {
                        break;
                    }
                }
                if best.is_none_or(|(bs, be)| (end - start) > (be - bs)) {
                    best = Some((start, end));
                }
            }
            i = j;
        }
        best
    };
    let (s_idx, e_idx) = find_best_run(&is_num_row, 6)
        .or_else(|| find_best_run(&is_wide_col_row, 5))?;
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for line in &lines[s_idx..e_idx] {
        for sp in line {
            x0 = x0.min(sp.bbox[0]);
            y0 = y0.min(sp.bbox[1]);
            x1 = x1.max(sp.bbox[2]);
            y1 = y1.max(sp.bbox[3]);
        }
    }
    if x1 - x0 < page_w * 0.35 || y1 - y0 < 50.0 {
        return None;
    }
    Some([
        (x0 - 6.0).max(0.0),
        (y0 - 4.0).max(0.0),
        (x1 + 6.0).min(page_w),
        (y1 + 4.0).min(page_h),
    ])
}

/// Pure native-span geometric table builder for wide born-digital rotated tables (`>= 8` columns,
/// where 488x488 `SLANet_plus` physically squeezes narrow columns together and leaks header text
/// into section rows). Preserves exact column alignment, multi-row super-header `colspan`/`rowspan`,
/// and single-cell section header rows (e.g. `Cattle`, `Sheep`).
fn assemble_table_from_native_grid(
    upright_tb: [f32; 4],
    uspans: &[TextSpan],
) -> Option<DetectedTable> {
    let mut spans: Vec<&TextSpan> = uspans
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .collect();
    if spans.len() < 30 {
        return None;
    }
    let mut heights: Vec<f32> = spans
        .iter()
        .map(|s| (s.bbox[3] - s.bbox[1]).max(1.0))
        .collect();
    heights.sort_by(f32::total_cmp);
    let med_h = heights[heights.len() / 2];
    let row_tol = (med_h * 0.48).clamp(2.5, 5.5);

    spans.sort_by(|a, b| {
        let ca = 0.5 * (a.bbox[1] + a.bbox[3]);
        let cb = 0.5 * (b.bbox[1] + b.bbox[3]);
        ca.total_cmp(&cb).then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
    });
    let mut rows: Vec<(f32, Vec<&TextSpan>)> = Vec::new();
    for sp in spans {
        let cy = 0.5 * (sp.bbox[1] + sp.bbox[3]);
        if let Some(last) = rows.last_mut()
            && (cy - last.0).abs() <= row_tol
        {
            last.1.push(sp);
            let n = last.1.len() as f32;
            last.0 = last.1.iter().map(|t| 0.5 * (t.bbox[1] + t.bbox[3])).sum::<f32>() / n;
            continue;
        }
        rows.push((cy, vec![sp]));
    }
    if rows.len() < 5 {
        return None;
    }
    for (_, r) in &mut rows {
        r.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));
    }
    let max_row_spans = rows.iter().map(|(_, r)| r.len()).max().unwrap_or(0);
    if max_row_spans < 8 {
        return None;
    }

    // Build exact column x-intervals from dense data rows (`>= 2/3` of max_row_spans)
    let dense_thresh = ((max_row_spans * 2) / 3).max(6);
    let mut raw_x_intervals: Vec<(f32, f32)> = Vec::new();
    for (_, r) in &rows {
        if r.len() >= dense_thresh {
            for sp in r {
                raw_x_intervals.push((sp.bbox[0], sp.bbox[2]));
            }
        }
    }
    if raw_x_intervals.is_empty() {
        return None;
    }
    raw_x_intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut cols: Vec<(f32, f32)> = Vec::new();
    for (x0, x1) in raw_x_intervals {
        if let Some(last) = cols.last_mut()
            && x0 <= last.1 + 1.5
        {
            last.1 = last.1.max(x1);
        } else {
            cols.push((x0, x1));
        }
    }
    let n_cols = cols.len();
    if n_cols < 8 {
        return None;
    }

    // Determine header band: rows before the first section row (len == 1) or numeric data row
    let mut head_end = 1usize;
    for (ri, (_, r)) in rows.iter().enumerate().take(5) {
        let num_cnt = r
            .iter()
            .filter(|s| {
                let t = s.text.trim();
                t.chars().any(|c| c.is_ascii_digit())
                    && t.chars()
                        .filter(|c| c.is_alphabetic())
                        .count()
                        <= 1
            })
            .count();
        if ri >= 1 && (r.len() == 1 || (r.len() >= 4 && num_cnt * 2 >= r.len())) {
            head_end = ri;
            break;
        }
        head_end = ri + 1;
    }
    head_end = head_end.clamp(1, 4.min(rows.len() - 1));

    // Helper: map a span's x-start / x-interval to its starting column index
    let start_col_of = |sp: &TextSpan| -> usize {
        // Prefer column whose interval contains sp.x0 (with 4pt margin), else nearest column left edge >= sp.x0 - 4, else nearest center
        let mut best_c = 0usize;
        let mut best_score = f32::INFINITY;
        for (ci, &(cx0, cx1)) in cols.iter().enumerate() {
            if sp.bbox[0] >= cx0 - 4.0 && sp.bbox[0] <= cx1 + 4.0 {
                return ci;
            }
            let d = (sp.bbox[0] - cx0).abs();
            if d < best_score {
                best_score = d;
                best_c = ci;
            }
        }
        best_c
    };
    let best_col_of = |sp: &TextSpan| -> usize {
        let mut best_c = 0usize;
        let mut best_ov = -1.0f32;
        for (ci, &(cx0, cx1)) in cols.iter().enumerate() {
            let ov = sp.bbox[2].min(cx1) - sp.bbox[0].max(cx0);
            if ov > best_ov {
                best_ov = ov;
                best_c = ci;
            }
        }
        if best_ov > 0.0 {
            return best_c;
        }
        let scx = 0.5 * (sp.bbox[0] + sp.bbox[2]);
        cols.iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (scx - 0.5 * (a.0 + a.1)).abs();
                let db = (scx - 0.5 * (b.0 + b.1)).abs();
                da.total_cmp(&db)
            })
            .map(|(ci, _)| ci)
            .unwrap_or(0)
    };

    // Collect deduplicated (c0, text, bbox) per header row
    let mut head_items: Vec<Vec<(usize, String, [f32; 4])>> = vec![Vec::new(); head_end];
    for r in 0..head_end {
        for sp in &rows[r].1 {
            let c0 = if r + 1 == head_end {
                best_col_of(sp)
            } else {
                start_col_of(sp)
            };
            let t = sp.text.trim();
            if let Some(last) = head_items[r].last_mut()
                && last.0 == c0
            {
                last.1.push(' ');
                last.1.push_str(t);
                last.2[0] = last.2[0].min(sp.bbox[0]);
                last.2[1] = last.2[1].min(sp.bbox[1]);
                last.2[2] = last.2[2].max(sp.bbox[2]);
                last.2[3] = last.2[3].max(sp.bbox[3]);
            } else {
                head_items[r].push((c0, t.to_string(), sp.bbox));
            }
        }
    }

    let n_rows = rows.len();
    let mut occupied = vec![vec![false; n_cols]; n_rows];
    let mut cells: Vec<DetectedTableCell> = Vec::new();

    // Emit header rows with exact colspan/rowspan
    for r in 0..head_end {
        let items = &head_items[r];
        for (idx, (c0, text, bx)) in items.iter().enumerate() {
            let c0 = *c0;
            if occupied[r][c0] {
                continue;
            }
            let mut limit_c1 = if idx + 1 < items.len() {
                items[idx + 1].0.saturating_sub(1).max(c0)
            } else {
                n_cols - 1
            };
            // Stop at any already-occupied column from an earlier rowspan
            while limit_c1 > c0 && (c0..=limit_c1).any(|c| occupied[r][c]) {
                limit_c1 -= 1;
            }
            // Check if any lower header row has child headers strictly inside (c0+1)..=limit_c1
            let has_children_right = (r + 1..head_end).any(|r2| {
                head_items[r2]
                    .iter()
                    .any(|(cc, _, _)| *cc > c0 && *cc <= limit_c1)
            });
            let phys_c1 = cols
                .iter()
                .enumerate()
                .rev()
                .find(|(ci, (cx0, cx1))| *ci >= c0 && *ci <= limit_c1 && 0.5 * (*cx0 + *cx1) <= bx[2] + 3.0)
                .map(|(ci, _)| ci)
                .unwrap_or(c0);
            let c1 = if r + 1 < head_end && has_children_right {
                limit_c1
            } else {
                phys_c1.min(limit_c1)
            };
            // Check rowspan down through head_end if no child headers occupy c0..=c1 below
            let mut r1 = r;
            if r + 1 < head_end {
                let any_below = (r + 1..head_end).any(|r2| {
                    head_items[r2]
                        .iter()
                        .any(|(cc, _, _)| *cc >= c0 && *cc <= c1)
                });
                if !any_below {
                    r1 = head_end - 1;
                }
            }
            for rr in r..=r1 {
                for cc in c0..=c1 {
                    occupied[rr][cc] = true;
                }
            }
            cells.push(DetectedTableCell {
                r0: r,
                c0,
                r1,
                c1,
                text: text.clone(),
                bbox: [cols[c0].0, bx[1], cols[c1].1, bx[3]],
            });
        }
        // Fill any remaining uncovered header cells as empty 1x1
        for c in 0..n_cols {
            if !occupied[r][c] {
                occupied[r][c] = true;
                let ry = rows[r].0;
                cells.push(DetectedTableCell {
                    r0: r,
                    c0: c,
                    r1: r,
                    c1: c,
                    text: String::new(),
                    bbox: [cols[c].0, ry - 4.0, cols[c].1, ry + 4.0],
                });
            }
        }
    }

    // Emit body rows
    for r in head_end..n_rows {
        let mut row_texts: Vec<String> = vec![String::new(); n_cols];
        let mut row_bxs: Vec<Option<[f32; 4]>> = vec![None; n_cols];
        for sp in &rows[r].1 {
            let c = best_col_of(sp);
            let t = sp.text.trim();
            if !row_texts[c].is_empty() {
                row_texts[c].push(' ');
            }
            row_texts[c].push_str(t);
            row_bxs[c] = Some(match row_bxs[c] {
                None => sp.bbox,
                Some(b) => [
                    b[0].min(sp.bbox[0]),
                    b[1].min(sp.bbox[1]),
                    b[2].max(sp.bbox[2]),
                    b[3].max(sp.bbox[3]),
                ],
            });
        }
        let ry = rows[r].0;
        for c in 0..n_cols {
            let bx = row_bxs[c].unwrap_or([cols[c].0, ry - 4.0, cols[c].1, ry + 4.0]);
            cells.push(DetectedTableCell {
                r0: r,
                c0: c,
                r1: r,
                c1: c,
                text: std::mem::take(&mut row_texts[c]),
                bbox: bx,
            });
        }
    }

    cells.sort_by_key(|c| (c.r0, c.c0));
    Some(DetectedTable {
        bbox: upright_tb,
        n_rows,
        n_cols,
        head_rows: (0..head_end).collect(),
        cells,
    })
}

/// Detect the dominant right-angle CCW rotation (0, 90, or 270) of text spans inside a table bbox.
fn dominant_table_rotation_deg(table_bbox_pt: [f32; 4], spans: &[TextSpan]) -> u16 {
    let mut chars_0: usize = 0;
    let mut chars_90: usize = 0;
    let mut chars_270: usize = 0;
    let mut total: usize = 0;
    for s in spans {
        let cx = 0.5 * (s.bbox[0] + s.bbox[2]);
        let cy = 0.5 * (s.bbox[1] + s.bbox[3]);
        if cx < table_bbox_pt[0] - 4.0
            || cx > table_bbox_pt[2] + 4.0
            || cy < table_bbox_pt[1] - 4.0
            || cy > table_bbox_pt[3] + 4.0
        {
            continue;
        }
        let n = s.text.trim().chars().count();
        if n == 0 {
            continue;
        }
        let deg = s.rotation.rem_euclid(360.0);
        if (deg - 90.0).abs() <= 15.0 {
            chars_90 += n;
        } else if (deg - 270.0).abs() <= 15.0 {
            chars_270 += n;
        } else if deg <= 15.0 || deg >= 345.0 {
            chars_0 += n;
        }
        total += n;
    }
    if total < 12 {
        return 0;
    }
    if chars_90 * 10 >= total * 6 && chars_90 > chars_0 && chars_90 >= chars_270 {
        90
    } else if chars_270 * 10 >= total * 6 && chars_270 > chars_0 {
        270
    } else {
        0
    }
}

/// Transform a bbox from original page points inside `table_bbox_pt = [tx0, ty0, tx1, ty1]`
/// into upright table-local points `[0..uw, 0..uh]` after rotating the crop upright.
/// Note: LiteParse `rotation = 90` means clockwise-rotated text (header on right, reading
/// downwards), which becomes upright under `imageops::rotate270` (90° CCW); `rotation = 270`
/// means counter-clockwise text (header on left, reading upwards), upright under `rotate90`.
fn map_bbox_to_upright_table(b: [f32; 4], tb: [f32; 4], rot_deg: u16) -> [f32; 4] {
    let [tx0, ty0, tx1, ty1] = tb;
    match rot_deg {
        90 => [b[1] - ty0, tx1 - b[2], b[3] - ty0, tx1 - b[0]],
        270 => [ty1 - b[3], b[0] - tx0, ty1 - b[1], b[2] - tx0],
        _ => b,
    }
}

/// Inverse of [`map_bbox_to_upright_table`]: map upright table-local bbox back to original page points.
fn map_bbox_from_upright_table(u: [f32; 4], tb: [f32; 4], rot_deg: u16) -> [f32; 4] {
    let [tx0, ty0, tx1, ty1] = tb;
    match rot_deg {
        90 => [tx1 - u[3], ty0 + u[0], tx1 - u[1], ty0 + u[2]],
        270 => [tx0 + u[1], ty1 - u[2], tx0 + u[3], ty1 - u[0]],
        _ => u,
    }
}

/// Filter and transform page spans inside `table_bbox_pt` into upright table-local coordinates.
fn extract_upright_table_spans(
    table_bbox_pt: [f32; 4],
    spans: &[TextSpan],
    rot_deg: u16,
) -> Vec<TextSpan> {
    let mut out = Vec::new();
    for s in spans {
        let cx = 0.5 * (s.bbox[0] + s.bbox[2]);
        let cy = 0.5 * (s.bbox[1] + s.bbox[3]);
        if cx < table_bbox_pt[0] - 4.0
            || cx > table_bbox_pt[2] + 4.0
            || cy < table_bbox_pt[1] - 4.0
            || cy > table_bbox_pt[3] + 4.0
        {
            continue;
        }
        let words = s
            .words
            .iter()
            .map(|w| WordSubSpan {
                bbox: map_bbox_to_upright_table(w.bbox, table_bbox_pt, rot_deg),
                text: w.text.clone(),
            })
            .collect();
        out.push(TextSpan {
            bbox: map_bbox_to_upright_table(s.bbox, table_bbox_pt, rot_deg),
            text: s.text.clone(),
            words,
            rotation: 0.0,
        });
    }
    out
}

/// Maximum distinct text rows inside a single detected table box before we skip SLANet+
/// upfront (SLANet+ has a 500-token autoregressive ceiling and takes >1.5s on CPU only to
/// overflow and be rejected by the quality gate on 100+ row dense tables).
const SLANET_MAX_TEXT_LINES: usize = 115;

impl NebulaTableLayoutEngine {
    pub fn new(config: NebulaTableLayoutConfig) -> Result<Self, NebulaError> {
        if !config.layout_model_path.exists() {
            return Err(NebulaError::Config(format!(
                "layout model not found: {}",
                config.layout_model_path.display()
            )));
        }
        if !config.table_model_path.exists() {
            return Err(NebulaError::Config(format!(
                "table structure model not found: {}",
                config.table_model_path.display()
            )));
        }
        if !config.table_dict_path.exists() {
            return Err(NebulaError::Config(format!(
                "table structure dict not found: {}",
                config.table_dict_path.display()
            )));
        }

        let ort_cfg = config.build_ort_config()?;

        let is_nebula_layout = config
            .layout_model_name
            .eq_ignore_ascii_case("nebula_layout_1c")
            || config
                .layout_model_name
                .eq_ignore_ascii_case("nebula-layout-1c");

        let mut layout_task_cfg = LayoutDetectionConfig::with_pp_doclayoutv2_defaults();
        if let Some(ref mut ct) = layout_task_cfg.class_thresholds {
            if is_nebula_layout {
                let tbl_thr = config.table_score_threshold.max(0.56);
                ct.insert("table".to_string(), tbl_thr);
                ct.insert("formula".to_string(), 0.38);
                ct.insert("display_formula".to_string(), 0.38);
                ct.insert("chart".to_string(), 0.38);
                ct.insert("text".to_string(), 0.45);
                ct.insert("paragraph_title".to_string(), 0.48);
                ct.insert("doc_title".to_string(), 0.48);
            } else {
                ct.insert("table".to_string(), config.table_score_threshold);
                ct.insert("formula".to_string(), 0.33);
                ct.insert("display_formula".to_string(), 0.33);
                ct.insert("chart".to_string(), 0.24);
            }
        }
        // Prevent a lower-confidence secondary `chart` prediction from deleting a
        // high-confidence overlapping `table` via PaddleX's `MergeBboxMode::Large` containment rule.
        if is_nebula_layout
            && let Some(ref mut cm) = layout_task_cfg.class_merge_modes
        {
            cm.insert("chart".to_string(), MergeBboxMode::Union);
        }
        layout_task_cfg.score_threshold = if is_nebula_layout {
            0.35
        } else {
            layout_task_cfg
                .score_threshold
                .min(config.table_score_threshold)
                .min(0.33)
        };

        let layout_detector = LayoutDetectionPredictor::builder()
            .with_config(layout_task_cfg)
            .model_name(&config.layout_model_name)
            .with_ort_config(ort_cfg.clone())
            .build(&config.layout_model_path)?;

        // Optional 7.3 MB `picodet_layout_1x_table.onnx` fallback on CPU (`pp-doclayout-s` only;
        // `nebula_layout_1c` v3 already has 87.9% table recall so skipping the 91ms fallback
        // eliminates wasted latency on non-table numerical pages!).
        let table_fallback_detector = if matches!(config.device, Device::Cpu)
            && config.layout_model_name.eq_ignore_ascii_case("pp_doclayout_s")
        {
            let fallback_path = config
                .layout_model_path
                .parent()
                .map(|d| d.join("picodet_layout_1x_table.onnx"));
            if let Some(fp) = fallback_path
                && fp.exists()
            {
                let mut fb_cfg = LayoutDetectionConfig::with_pp_doclayoutv2_defaults();
                fb_cfg.score_threshold = 0.45;
                LayoutDetectionPredictor::builder()
                    .with_config(fb_cfg)
                    .model_name("picodet_layout_1x_table")
                    .with_ort_config(ort_cfg.clone())
                    .build(&fp)
                    .ok()
                    .map(Mutex::new)
            } else {
                None
            }
        } else {
            None
        };

        // Hybrid GPU/CPU routing for SLANet_plus: SLANet_plus is a tiny 7.7 MB sequential
        // RNN/attention decoder whose per-step CUDA launch overhead takes 180-470 ms on L4 GPU
        // vs ~25-45 ms on CPU! Run SLANet_plus on CPU (4 threads) when overall device is CUDA
        // (keeping strict 1-thread CPU when overall device is CPU) for a ~3x GPU speedup with
        // 100% bit-identical table structure output!
        let table_ort_cfg = if matches!(config.device, Device::Cuda(_)) {
            OrtSessionConfig::new()
                .with_execution_providers(vec![OrtExecutionProvider::CPU])
                .with_optimization_level(OrtGraphOptimizationLevel::All)
                .with_intra_threads(4)
                .with_inter_threads(1)
        } else {
            ort_cfg
        };

        let table_recognizer = TableStructureRecognitionPredictor::builder()
            .model_name("SLANet_plus")
            .dict_path(&config.table_dict_path)
            .with_ort_config(table_ort_cfg)
            .build(&config.table_model_path)?;

        Ok(Self {
            layout_detector: Mutex::new(layout_detector),
            table_fallback_detector,
            table_recognizer: Mutex::new(table_recognizer),
            config,
        })
    }

    pub fn config(&self) -> &NebulaTableLayoutConfig {
        &self.config
    }

    /// Analyze a rendered page RGB buffer and attach recognized tables + layout blocks.
    pub fn analyze_page_rgb(
        &self,
        rgb_data: &[u8],
        img_w: u32,
        img_h: u32,
        page_w: f32,
        page_h: f32,
        spans: &[TextSpan],
    ) -> Result<PageLayoutResult, NebulaError> {
        if img_w == 0 || img_h == 0 || page_w <= 0.0 || page_h <= 0.0 || spans.is_empty() {
            return Ok(PageLayoutResult::default());
        }
        let expected = (img_w as usize)
            .checked_mul(img_h as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| NebulaError::Image(format!("RGB overflow {img_w}x{img_h}")))?;
        if rgb_data.len() != expected {
            return Err(NebulaError::Image(format!(
                "invalid RGB buffer length for {img_w}x{img_h}: expected {expected}, got {}",
                rgb_data.len()
            )));
        }

        let img = RgbImage::from_raw(img_w, img_h, rgb_data.to_vec())
            .ok_or_else(|| NebulaError::Image(format!("failed to construct RgbImage {img_w}x{img_h}")))?;

        self.analyze_page_image(&img, page_w, page_h, spans)
    }

    pub fn analyze_page_image(
        &self,
        image: &RgbImage,
        page_w: f32,
        page_h: f32,
        spans: &[TextSpan],
    ) -> Result<PageLayoutResult, NebulaError> {
        let img_w = image.width();
        let img_h = image.height();
        if img_w == 0 || img_h == 0 || spans.is_empty() {
            return Ok(PageLayoutResult::default());
        }

        let elements = {
            let det = self.layout_detector.lock().map_err(|_| {
                NebulaError::Config("nebula layout detector mutex poisoned".to_string())
            })?;
            let out = det.predict(vec![image.clone()])?;
            out.elements.into_iter().next().unwrap_or_default()
        };

        if elements.is_empty() {
            return Ok(PageLayoutResult::default());
        }

        let sx = page_w / (img_w as f32);
        let sy = page_h / (img_h as f32);

        let is_nebula_layout = self
            .config
            .layout_model_name
            .eq_ignore_ascii_case("nebula_layout_1c")
            || self
                .config
                .layout_model_name
                .eq_ignore_ascii_case("nebula-layout-1c");
        let eff_table_thresh = if is_nebula_layout {
            self.config.table_score_threshold.max(0.56)
        } else {
            self.config.table_score_threshold
        };

        // 1. Collect deduplicated table regions
        // For `nebula_layout_1c`, resolve mutually exclusive overlapping `table` vs `chart`
        // detections by confidence (`chart.score > table.score + 0.05` yields to the chart
        // extractor instead of running SLANet+ on a bar/line chart!).
        let chart_boxes: Vec<([f32; 4], f32)> = if is_nebula_layout {
            elements
                .iter()
                .filter(|el| el.element_type.eq_ignore_ascii_case("chart") && el.score >= 0.40)
                .map(|el| {
                    (
                        [
                            el.bbox.x_min().clamp(0.0, img_w as f32),
                            el.bbox.y_min().clamp(0.0, img_h as f32),
                            el.bbox.x_max().clamp(0.0, img_w as f32),
                            el.bbox.y_max().clamp(0.0, img_h as f32),
                        ],
                        el.score,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut raw_tables: Vec<([f32; 4], f32)> = elements
            .iter()
            .filter(|el| {
                if !(el.element_type.eq_ignore_ascii_case("table") && el.score >= eff_table_thresh) {
                    return false;
                }
                if is_nebula_layout && !chart_boxes.is_empty() {
                    let tb = [
                        el.bbox.x_min().clamp(0.0, img_w as f32),
                        el.bbox.y_min().clamp(0.0, img_h as f32),
                        el.bbox.x_max().clamp(0.0, img_w as f32),
                        el.bbox.y_max().clamp(0.0, img_h as f32),
                    ];
                    let ta = box_area(tb).max(1.0);
                    let beaten_by_chart = chart_boxes.iter().any(|&(cb, csc)| {
                        csc >= 0.48
                            && csc + 0.10 >= el.score
                            && inter_area(tb, cb) / ta.min(box_area(cb).max(1.0)) > 0.50
                    });
                    if beaten_by_chart {
                        return false;
                    }
                }
                true
            })
            .filter_map(|el| {
                let mut x0 = el.bbox.x_min().clamp(0.0, img_w as f32);
                let mut y0 = el.bbox.y_min().clamp(0.0, img_h as f32);
                let mut x1 = el.bbox.x_max().clamp(0.0, img_w as f32);
                let mut y1 = el.bbox.y_max().clamp(0.0, img_h as f32);
                // Mild general safety margin for 512x512 anchor-free `nebula_layout_1c` table boxes
                // + general multi-column header-row snapping when a table's top horizontal rule
                // sits directly below its header row.
                if is_nebula_layout && (x1 - x0) >= 24.0 && (y1 - y0) >= 24.0 {
                    let px = ((x1 - x0) * 0.012).clamp(3.0, 20.0);
                    let py = ((y1 - y0) * 0.015).clamp(4.0, 18.0);
                    x0 = (x0 - px).clamp(0.0, img_w as f32);
                    y0 = (y0 - py).clamp(0.0, img_h as f32);
                    x1 = (x1 + px).clamp(0.0, img_w as f32);
                    y1 = (y1 + py).clamp(0.0, img_h as f32);
                    if sx > 0.0 && sy > 0.0 {
                        let bx0_pt = x0 * sx;
                        let by0_pt = y0 * sy;
                        let bx1_pt = x1 * sx;
                        let by1_pt = y1 * sy;
                        let mut above: Vec<(f32, f32, f32, &str)> = spans
                            .iter()
                            .filter(|sp| !sp.text.trim().is_empty())
                            .filter_map(|sp| {
                                let cx = 0.5 * (sp.bbox[0] + sp.bbox[2]);
                                let cy = 0.5 * (sp.bbox[1] + sp.bbox[3]);
                                if cx >= bx0_pt - 8.0
                                    && cx <= bx1_pt + 8.0
                                    && sp.bbox[3] <= by0_pt + 4.0
                                    && sp.bbox[1] >= by0_pt - 28.0
                                {
                                    Some((cy, sp.bbox[0], sp.bbox[1], sp.text.trim()))
                                } else {
                                    None
                                }
                            })
                            .collect();
                        if above.len() >= 3 {
                            above.sort_by(|a, b| a.1.total_cmp(&b.1));
                            let first_txt = above[0].3.to_ascii_lowercase();
                            let is_caption = first_txt.starts_with("table ")
                                || first_txt.starts_with("figure ")
                                || first_txt.starts_with("fig.");
                            // Count horizontally distinct columns (separated by >= 8 pt)
                            let mut distinct_cols = 0usize;
                            let mut prev_x = f32::NEG_INFINITY;
                            let mut min_y = f32::INFINITY;
                            let mut max_y = f32::NEG_INFINITY;
                            for &(_, sx0, sy0, _) in &above {
                                if sx0 - prev_x >= 8.0 {
                                    distinct_cols += 1;
                                    prev_x = sx0;
                                }
                                min_y = min_y.min(sy0);
                                max_y = max_y.max(sy0);
                            }
                            if !is_caption
                                && distinct_cols >= 4
                                && min_y.is_finite()
                                && min_y >= page_h * 0.06
                                && (max_y - min_y) <= 12.0
                            {
                                y0 = ((min_y - 4.0).max(0.0) / sy).clamp(0.0, img_h as f32);
                            }
                        } else if !above.is_empty() && above.len() <= 2 {
                            // General wrapped 2-line column-header top continuation snap:
                            // if 1-2 short non-sentence spans sit tightly (<= 6 pt gap) right
                            // above the first line inside the table box, include them so wrapped
                            // column headers (e.g. "Name of each exchange / on which registered")
                            // aren't sliced in half.
                            let top_in_y = spans
                                .iter()
                                .filter(|sp| !sp.text.trim().is_empty())
                                .filter(|sp| {
                                    let cx = 0.5 * (sp.bbox[0] + sp.bbox[2]);
                                    let cy = 0.5 * (sp.bbox[1] + sp.bbox[3]);
                                    cx >= bx0_pt - 4.0
                                        && cx <= bx1_pt + 4.0
                                        && cy >= by0_pt - 2.0
                                        && cy <= by1_pt + 2.0
                                })
                                .map(|sp| sp.bbox[1])
                                .fold(f32::INFINITY, f32::min);
                            if top_in_y.is_finite() {
                                let mut min_ay = f32::INFINITY;
                                let mut max_ay_bot = f32::NEG_INFINITY;
                                let mut ok = true;
                                for &(_, _, ay0, atxt) in &above {
                                    let t = atxt.trim();
                                    let tl = t.to_ascii_lowercase();
                                    if t.len() > 42
                                        || t.ends_with(':')
                                        || t.ends_with('.')
                                        || tl.starts_with("table ")
                                        || tl.starts_with("figure ")
                                        || tl.starts_with("fig.")
                                        || ay0 < page_h * 0.07
                                    {
                                        ok = false;
                                        break;
                                    }
                                    min_ay = min_ay.min(ay0);
                                }
                                if ok && min_ay.is_finite() {
                                    for sp in spans.iter().filter(|sp| !sp.text.trim().is_empty()) {
                                        let cx = 0.5 * (sp.bbox[0] + sp.bbox[2]);
                                        if cx >= bx0_pt - 8.0
                                            && cx <= bx1_pt + 8.0
                                            && sp.bbox[1] >= min_ay - 1.0
                                            && sp.bbox[3] <= by0_pt + 4.0
                                        {
                                            max_ay_bot = max_ay_bot.max(sp.bbox[3]);
                                        }
                                    }
                                    if max_ay_bot.is_finite()
                                        && (top_in_y - max_ay_bot) <= 6.5
                                        && (top_in_y - min_ay) <= 18.0
                                    {
                                        y0 = ((min_ay - 3.0).max(0.0) / sy).clamp(0.0, img_h as f32);
                                    }
                                }
                            }
                        }
                        // General top-margin running-header trim: if a table box extends into the
                        // top 7.5% page margin and its topmost text line sits in the top 6.8%
                        // margin separated by a >= 12 pt whitespace gap from the rest of the
                        // table, clip `y0` below that running page header so it isn't swallowed
                        // into `<thead>`.
                        if y0 * sy < page_h * 0.075 {
                            let cur_y0_pt = y0 * sy;
                            let cur_y1_pt = y1 * sy;
                            let in_boxes: Vec<[f32; 4]> = spans
                                .iter()
                                .filter(|sp| !sp.text.trim().is_empty())
                                .filter(|sp| {
                                    let cx = 0.5 * (sp.bbox[0] + sp.bbox[2]);
                                    let cy = 0.5 * (sp.bbox[1] + sp.bbox[3]);
                                    cx >= bx0_pt - 4.0
                                        && cx <= bx1_pt + 4.0
                                        && cy >= cur_y0_pt - 2.0
                                        && cy <= cur_y1_pt + 2.0
                                })
                                .map(|sp| sp.bbox)
                                .collect();
                            let lines = group_distinct_text_lines(&in_boxes);
                            if lines.len() >= 3
                                && lines[0].1 <= page_h * 0.068
                                && (lines[1].0 - lines[0].1) >= 7.5
                            {
                                y0 = ((lines[1].0 - 2.0) / sy).clamp(y0, (y1 - 24.0).max(y0));
                            }
                        }
                        // Similarly snap bottom edge down if an immediately contiguous
                        // multi-column data row sits within 18 pt below y1 (never notes/captions).
                        let mut below: Vec<(f32, f32, &str)> = spans
                            .iter()
                            .filter(|sp| !sp.text.trim().is_empty())
                            .filter_map(|sp| {
                                let cx = 0.5 * (sp.bbox[0] + sp.bbox[2]);
                                if cx >= bx0_pt - 8.0
                                    && cx <= bx1_pt + 8.0
                                    && sp.bbox[1] >= by1_pt - 4.0
                                    && sp.bbox[3] <= by1_pt + 22.0
                                {
                                    Some((sp.bbox[0], sp.bbox[3], sp.text.trim()))
                                } else {
                                    None
                                }
                            })
                            .collect();
                        if below.len() >= 4 {
                            below.sort_by(|a, b| a.0.total_cmp(&b.0));
                            let ft = below[0].2.to_ascii_lowercase();
                            let is_note = ft.starts_with("note")
                                || ft.starts_with("source")
                                || ft.starts_with("table ")
                                || ft.starts_with("figure ")
                                || ft.starts_with("*");
                            let mut dcols = 0usize;
                            let mut px_prev = f32::NEG_INFINITY;
                            let mut max_y = f32::NEG_INFINITY;
                            for &(sx0, sy1, _) in &below {
                                if sx0 - px_prev >= 8.0 {
                                    dcols += 1;
                                    px_prev = sx0;
                                }
                                max_y = max_y.max(sy1);
                            }
                            if !is_note && dcols >= 4 && max_y.is_finite() {
                                y1 = ((max_y + 4.0) / sy).clamp(0.0, img_h as f32);
                            }
                        }
                        // Trim excessive blank horizontal margin (>= 24 pt) inside the table box
                        // so SLANet+ (488x488) preserves full column resolution on wide tables.
                        let cur_y0_pt = y0 * sy;
                        let cur_y1_pt = y1 * sy;
                        let mut min_sx = f32::INFINITY;
                        let mut max_sx = f32::NEG_INFINITY;
                        for sp in spans.iter().filter(|sp| !sp.text.trim().is_empty()) {
                            let cx = 0.5 * (sp.bbox[0] + sp.bbox[2]);
                            let cy = 0.5 * (sp.bbox[1] + sp.bbox[3]);
                            if cx >= bx0_pt - 2.0
                                && cx <= bx1_pt + 2.0
                                && cy >= cur_y0_pt - 2.0
                                && cy <= cur_y1_pt + 2.0
                            {
                                min_sx = min_sx.min(sp.bbox[0]);
                                max_sx = max_sx.max(sp.bbox[2]);
                            }
                        }
                        if min_sx.is_finite() && (min_sx - bx0_pt) >= 24.0 {
                            x0 = ((min_sx - 8.0).max(bx0_pt) / sx).clamp(0.0, img_w as f32);
                        }
                        if max_sx.is_finite() && (bx1_pt - max_sx) >= 24.0 {
                            x1 = ((max_sx + 8.0).min(bx1_pt) / sx).clamp(0.0, img_w as f32);
                        }
                    }
                }
                if (x1 - x0) >= 24.0 && (y1 - y0) >= 24.0 {
                    Some(([x0, y0, x1, y1], el.score))
                } else {
                    None
                }
            })
            .collect();

        raw_tables.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut kept_tables: Vec<[f32; 4]> = Vec::new();
        for (bx, _) in raw_tables {
            let a = box_area(bx).max(1.0);
            let dup = kept_tables.iter().any(|&k| {
                let ia = inter_area(bx, k);
                ia / a.min(box_area(k).max(1.0)) > 0.65
            });
            if !dup {
                kept_tables.push(bx);
            }
        }
        // Sort tables top-to-bottom
        kept_tables.sort_by(|a, b| a[1].total_cmp(&b[1]).then_with(|| a[0].total_cmp(&b[0])));

        // 1b. Zero-cost rotated-table geometric refinement/fallback (0.1 ms): catches 90°/270° rotated
        //     tables missed OR partially clipped by fast CPU layout models (e.g. PMC12285077).
        if let Some(rtb_pt) = detect_rotated_table_bbox_pt(spans, page_w, page_h)
            && sx > 0.0
            && sy > 0.0
        {
            let rtb_px = [
                (rtb_pt[0] / sx).clamp(0.0, img_w as f32),
                (rtb_pt[1] / sy).clamp(0.0, img_h as f32),
                (rtb_pt[2] / sx).clamp(0.0, img_w as f32),
                (rtb_pt[3] / sy).clamp(0.0, img_h as f32),
            ];
            let ra = box_area(rtb_px).max(1.0);
            let mut merged = false;
            for kt in &mut kept_tables {
                let ia = inter_area(*kt, rtb_px);
                if ia / ra.min(box_area(*kt).max(1.0)) > 0.25 {
                    kt[0] = kt[0].min(rtb_px[0]);
                    kt[1] = kt[1].min(rtb_px[1]);
                    kt[2] = kt[2].max(rtb_px[2]);
                    kt[3] = kt[3].max(rtb_px[3]);
                    merged = true;
                    break;
                }
            }
            if !merged && kept_tables.is_empty() {
                kept_tables.push(rtb_px);
            }
        }

        // 1c. CPU-only selective table fallback (`picodet_layout_1x_table.onnx` + borderless
        //     financial-table geometry): runs ONLY when `pp-doclayout-s` found 0 tables on a
        //     page with strong tabular evidence (0.00 ms on non-table pages!).
        if kept_tables.is_empty() && page_has_tabular_evidence(spans) {
            // Avoid triggering on pages that clearly contain chart regions (charts have their
            // own dedicated hybrid Chart-to-Table extractor).
            let has_chart_el = elements.iter().any(|el| {
                el.element_type.eq_ignore_ascii_case("chart") && el.score >= 0.24
            });
            if !has_chart_el {
                if let Some(ref fb_mtx) = self.table_fallback_detector
                    && let Ok(fb) = fb_mtx.lock()
                    && let Ok(fb_out) = fb.predict(vec![image.clone()])
                {
                    for el in fb_out.elements.into_iter().next().unwrap_or_default() {
                        if el.element_type.eq_ignore_ascii_case("table") && el.score >= 0.45 {
                            let x0 = el.bbox.x_min().clamp(0.0, img_w as f32);
                            let mut y0 = el.bbox.y_min().clamp(0.0, img_h as f32);
                            let x1 = el.bbox.x_max().clamp(0.0, img_w as f32);
                            let y1 = el.bbox.y_max().clamp(0.0, img_h as f32);
                            // Trim large empty top diagram/chemical-structure bands inside a
                            // `picodet_layout_1x_table` box down to the first actual native text
                            // row inside the box so `SLANet_plus` doesn't lose the top header row.
                            if sx > 0.0 && sy > 0.0 {
                                let bx0_pt = x0 * sx;
                                let by0_pt = y0 * sy;
                                let bx1_pt = x1 * sx;
                                let by1_pt = y1 * sy;
                                let min_span_y = spans
                                    .iter()
                                    .filter(|sp| !sp.text.trim().is_empty())
                                    .filter(|sp| {
                                        let cx = 0.5 * (sp.bbox[0] + sp.bbox[2]);
                                        let cy = 0.5 * (sp.bbox[1] + sp.bbox[3]);
                                        cx >= bx0_pt - 2.0
                                            && cx <= bx1_pt + 2.0
                                            && cy >= by0_pt - 2.0
                                            && cy <= by1_pt + 2.0
                                    })
                                    .map(|sp| sp.bbox[1])
                                    .fold(f32::INFINITY, f32::min);
                                if min_span_y.is_finite() && (min_span_y - by0_pt) >= 36.0 {
                                    y0 = ((min_span_y - 6.0).max(by0_pt) / sy).clamp(0.0, img_h as f32);
                                }
                            }
                            if (x1 - x0) >= 24.0 && (y1 - y0) >= 24.0 {
                                kept_tables.push([x0, y0, x1, y1]);
                            }
                        }
                    }
                }
                if kept_tables.is_empty()
                    && matches!(self.config.device, Device::Cpu)
                    && let Some(ftb_pt) = detect_financial_table_bbox_pt(spans, page_w, page_h)
                    && sx > 0.0
                    && sy > 0.0
                {
                    kept_tables.push([
                        (ftb_pt[0] / sx).clamp(0.0, img_w as f32),
                        (ftb_pt[1] / sy).clamp(0.0, img_h as f32),
                        (ftb_pt[2] / sx).clamp(0.0, img_w as f32),
                        (ftb_pt[3] / sy).clamp(0.0, img_h as f32),
                    ]);
                }
            }
        }

        // 2. Crop each table and run batched SLANet_plus structure recognition
        let mut table_crops: Vec<RgbImage> = Vec::with_capacity(kept_tables.len());
        // (cx0, cy0, cw, ch, table_bbox_pt, rot_deg, upright_spans_if_rotated)
        let mut crop_meta: Vec<(u32, u32, u32, u32, [f32; 4], u16, Option<Vec<TextSpan>>)> =
            Vec::with_capacity(kept_tables.len());

        for bx in &kept_tables {
            let pad = 4.0f32;
            let mut cx0 = (bx[0] - pad).floor().max(0.0) as u32;
            let mut cy0 = (bx[1] - pad).floor().max(0.0) as u32;
            let mut cx1 = (bx[2] + pad).ceil().min(img_w as f32) as u32;
            let mut cy1 = (bx[3] + pad).ceil().min(img_h as f32) as u32;
            let mut cw = cx1.saturating_sub(cx0);
            let mut ch = cy1.saturating_sub(cy0);
            if cw < 16 || ch < 16 {
                continue;
            }
            let mut table_bbox_pt = [
                (cx0 as f32) * sx,
                (cy0 as f32) * sy,
                (cx1 as f32) * sx,
                (cy1 as f32) * sy,
            ];
            let rot_deg = dominant_table_rotation_deg(table_bbox_pt, spans);
            if matches!(rot_deg, 90 | 270) && sx > 0.0 && sy > 0.0 {
                let expanded_pt = expand_rotated_table_header_edge(table_bbox_pt, rot_deg, spans);
                if expanded_pt != table_bbox_pt {
                    cx0 = (expanded_pt[0] / sx).floor().clamp(0.0, img_w as f32) as u32;
                    cy0 = (expanded_pt[1] / sy).floor().clamp(0.0, img_h as f32) as u32;
                    cx1 = (expanded_pt[2] / sx).ceil().clamp(0.0, img_w as f32) as u32;
                    cy1 = (expanded_pt[3] / sy).ceil().clamp(0.0, img_h as f32) as u32;
                    cw = cx1.saturating_sub(cx0);
                    ch = cy1.saturating_sub(cy0);
                    table_bbox_pt = [
                        (cx0 as f32) * sx,
                        (cy0 as f32) * sy,
                        (cx1 as f32) * sx,
                        (cy1 as f32) * sy,
                    ];
                }
            }
            let (upright_spans, n_in_spans, n_text_lines) = if rot_deg != 0 {
                let uspans = extract_upright_table_spans(table_bbox_pt, spans, rot_deg);
                let uboxes: Vec<[f32; 4]> = uspans.iter().map(|s| s.bbox).collect();
                let nl = count_distinct_text_lines(&uboxes);
                let ns = uboxes.len();
                (Some(uspans), ns, nl)
            } else {
                let in_boxes: Vec<[f32; 4]> = spans
                    .iter()
                    .filter(|s| !s.text.trim().is_empty())
                    .filter(|s| {
                        let cx = 0.5 * (s.bbox[0] + s.bbox[2]);
                        let cy = 0.5 * (s.bbox[1] + s.bbox[3]);
                        cx >= table_bbox_pt[0] - 4.0
                            && cx <= table_bbox_pt[2] + 4.0
                            && cy >= table_bbox_pt[1] - 4.0
                            && cy <= table_bbox_pt[3] + 4.0
                    })
                    .map(|s| s.bbox)
                    .collect();
                let nl = count_distinct_text_lines(&in_boxes);
                let ns = in_boxes.len();
                (None, ns, nl)
            };
            // Skip SLANet+ upfront on:
            // (a) ultra-tall dense tables (>75 text rows) where SLANet+'s 500-token ceiling ALWAYS overflows;
            // (b) empty/1-line boxes (<2 spans or <2 text lines) that cannot form a >=2x2 table (e.g. blank form boxes).
            if n_text_lines > SLANET_MAX_TEXT_LINES
                || (!spans.is_empty() && (n_in_spans < 2 || n_text_lines < 2))
            {
                continue;
            }
            let raw_crop = image::imageops::crop_imm(image, cx0, cy0, cw, ch).to_image();
            let crop = match rot_deg {
                90 => image::imageops::rotate270(&raw_crop),
                270 => image::imageops::rotate90(&raw_crop),
                _ => raw_crop,
            };
            table_crops.push(crop);
            crop_meta.push((cx0, cy0, cw, ch, table_bbox_pt, rot_deg, upright_spans));
        }

        let mut tables = Vec::new();
        if !table_crops.is_empty() {
            let slanet_out = {
                let rec = self.table_recognizer.lock().map_err(|_| {
                    NebulaError::Config("nebula table recognizer mutex poisoned".to_string())
                })?;
                rec.predict(table_crops)?
            };

            for ((cx0, cy0, cw, ch, table_bbox_pt, rot_deg, upright_spans), (tokens, quads)) in
                crop_meta
                    .into_iter()
                    .zip(slanet_out.structures.into_iter().zip(slanet_out.bboxes.into_iter()))
            {
                let crop_x0 = cx0 as f32;
                let crop_y0 = cy0 as f32;
                let raw_token_count = tokens.len();
                let structure = parse_slanet_structure(&tokens);

                if rot_deg != 0 {
                    let uspans = upright_spans.as_deref().unwrap_or(&[]);
                    let uw_pt = table_bbox_pt[3] - table_bbox_pt[1];
                    let uh_pt = table_bbox_pt[2] - table_bbox_pt[0];
                    let upright_tb = [0.0, 0.0, uw_pt, uh_pt];
                    // Prefer exact native-span grid reconstruction on wide born-digital rotated
                    // tables (`>= 8` columns) where 488x488 `SLANet_plus` squeezes narrow columns.
                    let native_wide = assemble_table_from_native_grid(upright_tb, uspans);
                    let assembled = native_wide.or_else(|| {
                        // After rotate90/rotate270, crop x-axis has scale `sy` and y-axis has scale `sx`.
                        let cell_bboxes_upright: Vec<[f32; 4]> = quads
                            .iter()
                            .filter_map(|q| quad_to_page_points(q, 0.0, 0.0, sy, sx))
                            .collect();
                        assemble_table_from_structure(
                            upright_tb,
                            &structure,
                            &cell_bboxes_upright,
                            uspans,
                            raw_token_count,
                        )
                    });
                    if let Some(mut table) = assembled {
                        table.bbox = table_bbox_pt;
                        for cell in &mut table.cells {
                            cell.bbox =
                                map_bbox_from_upright_table(cell.bbox, table_bbox_pt, rot_deg);
                        }
                        tables.push(table);
                    }
                    continue;
                }

                let cell_bboxes_pt: Vec<[f32; 4]> = quads
                    .iter()
                    .filter_map(|q| quad_to_page_points(q, crop_x0, crop_y0, sx, sy))
                    .collect();
                if let Some(table) = assemble_table_from_structure(
                    table_bbox_pt,
                    &structure,
                    &cell_bboxes_pt,
                    spans,
                    raw_token_count,
                ) {
                    tables.push(table);
                    continue;
                }

                // Tall-table vertical chunking fallback (0.00ms on normal tables!):
                // When SLANet_plus hits its 500-token ceiling or collapses dense rows on a tall
                // table, slice along clean inter-line gaps and stitch consistent sub-grids.
                // On strict CPU, guard against running 5-8 wasted SLANet+ passes on non-tabular
                // blocks where the full-crop pass wasn't even close to a real dense table.
                let allow_chunk = !matches!(self.config.device, Device::Cpu)
                    || (raw_token_count >= 380 && structure.n_cols >= 2)
                    || (structure.n_rows >= 14 && structure.n_cols >= 3);
                if ch >= 320 && allow_chunk {
                    let y_slices = compute_tall_table_y_chunks(table_bbox_pt, spans, 14);
                    let max_chunks = if matches!(self.config.device, Device::Cpu) { 4 } else { 12 };
                    if y_slices.len() >= 2 && y_slices.len() <= max_chunks {
                        let mut sub_crops = Vec::with_capacity(y_slices.len());
                        let mut sub_meta = Vec::with_capacity(y_slices.len());
                        for &(y0_pt, y1_pt) in &y_slices {
                            let sy0 = (y0_pt / sy).floor().max(cy0 as f32) as u32;
                            let sy1 = (y1_pt / sy).ceil().min((cy0 + ch) as f32) as u32;
                            let sh = sy1.saturating_sub(sy0);
                            if sh >= 24 {
                                sub_crops.push(
                                    image::imageops::crop_imm(image, cx0, sy0, cw, sh).to_image(),
                                );
                                sub_meta.push((
                                    cx0 as f32,
                                    sy0 as f32,
                                    [table_bbox_pt[0], y0_pt, table_bbox_pt[2], y1_pt],
                                ));
                            }
                        }
                        if sub_crops.len() >= 2 {
                            let sub_out = {
                                let rec = self.table_recognizer.lock().map_err(|_| {
                                    NebulaError::Config(
                                        "nebula table recognizer mutex poisoned".to_string(),
                                    )
                                })?;
                                rec.predict(sub_crops)?
                            };
                            let mut assembled = Vec::with_capacity(sub_meta.len());
                            let mut all_ok = true;
                            for ((sx0, sy0, sub_bbox_pt), (stoks, squads)) in sub_meta
                                .into_iter()
                                .zip(sub_out.structures.into_iter().zip(sub_out.bboxes.into_iter()))
                            {
                                let sstruct = parse_slanet_structure(&stoks);
                                let scells: Vec<[f32; 4]> = squads
                                    .iter()
                                    .filter_map(|q| quad_to_page_points(q, sx0, sy0, sx, sy))
                                    .collect();
                                if let Some(stbl) = assemble_table_from_structure(
                                    sub_bbox_pt,
                                    &sstruct,
                                    &scells,
                                    spans,
                                    stoks.len(),
                                ) {
                                    assembled.push(stbl);
                                } else {
                                    all_ok = false;
                                    break;
                                }
                            }
                            if all_ok
                                && let Some(stitched) = stitch_table_chunks(assembled)
                            {
                                tables.push(stitched);
                            }
                        }
                    }
                }
            }
        }

        // 3. Always emit lightweight chrome_blocks (bbox + class_idx + score, zero text join)
        // for zero-cost PageHeader/PageFooter furniture suppression without perturbing body layout.
        let mut chrome_blocks = Vec::with_capacity(elements.len());
        for el in &elements {
            let x0 = (el.bbox.x_min().clamp(0.0, img_w as f32)) * sx;
            let y0 = (el.bbox.y_min().clamp(0.0, img_h as f32)) * sy;
            let x1 = (el.bbox.x_max().clamp(0.0, img_w as f32)) * sx;
            let y1 = (el.bbox.y_max().clamp(0.0, img_h as f32)) * sy;
            if (x1 - x0) < 2.0 || (y1 - y0) < 2.0 {
                continue;
            }
            chrome_blocks.push(DetectedLayoutBlock {
                bbox: [x0, y0, x1, y1],
                label: el.element_type.clone(),
                class_idx: map_layout_label_to_liteparse_class(&el.element_type),
                score: el.score,
                text: String::new(),
            });
        }

        // 4. Optionally build full layout blocks in PDF page points
        let mut blocks = Vec::new();
        if self.config.emit_layout_blocks {
            for el in &elements {
                let x0 = (el.bbox.x_min().clamp(0.0, img_w as f32)) * sx;
                let y0 = (el.bbox.y_min().clamp(0.0, img_h as f32)) * sy;
                let x1 = (el.bbox.x_max().clamp(0.0, img_w as f32)) * sx;
                let y1 = (el.bbox.y_max().clamp(0.0, img_h as f32)) * sy;
                if (x1 - x0) < 2.0 || (y1 - y0) < 2.0 {
                    continue;
                }
                let bx = [x0, y0, x1, y1];
                let class_idx = map_layout_label_to_liteparse_class(&el.element_type);
                let inside_frags: Vec<([f32; 4], &str)> = spans
                    .iter()
                    .filter(|sp| {
                        let cx = 0.5 * (sp.bbox[0] + sp.bbox[2]);
                        let cy = 0.5 * (sp.bbox[1] + sp.bbox[3]);
                        cx >= x0 - 1.5 && cx <= x1 + 1.5 && cy >= y0 - 1.5 && cy <= y1 + 1.5
                    })
                    .map(|sp| (sp.bbox, sp.text.as_str()))
                    .collect();
                let text = join_fragments_reading_order(inside_frags);
                blocks.push(DetectedLayoutBlock {
                    bbox: bx,
                    label: el.element_type.clone(),
                    class_idx,
                    score: el.score,
                    text,
                });
            }
        }

        Ok(PageLayoutResult {
            tables,
            blocks,
            chrome_blocks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_slanet_structure_handles_thead_colspan_rowspan() {
        let tokens: Vec<String> = [
            "<thead>",
            "<tr>",
            "<td",
            " rowspan=\"2\"",
            ">",
            "</td>",
            "<td",
            " colspan=\"2\"",
            ">",
            "</td>",
            "</tr>",
            "<tr>",
            "<td></td>",
            "<td></td>",
            "</tr>",
            "</thead>",
            "<tbody>",
            "<tr>",
            "<td></td>",
            "<td></td>",
            "<td></td>",
            "</tr>",
            "</tbody>",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();

        let parsed = parse_slanet_structure(&tokens);
        assert_eq!(parsed.n_rows, 3);
        assert_eq!(parsed.n_cols, 3);
        assert_eq!(parsed.head_rows, vec![0, 1]);
        assert_eq!(parsed.cells.len(), 7);

        // (0,0) rowspan 2 -> r0=0..=1, c0=0..=0
        assert_eq!((parsed.cells[0].r0, parsed.cells[0].c0, parsed.cells[0].r1, parsed.cells[0].c1), (0, 0, 1, 0));
        // (0,1) colspan 2 -> r0=0..=0, c0=1..=2
        assert_eq!((parsed.cells[1].r0, parsed.cells[1].c0, parsed.cells[1].r1, parsed.cells[1].c1), (0, 1, 0, 2));
        // Row 1 skips col 0 due to rowspan!
        assert_eq!((parsed.cells[2].r0, parsed.cells[2].c0), (1, 1));
        assert_eq!((parsed.cells[3].r0, parsed.cells[3].c0), (1, 2));
        // Row 2 has all 3 columns
        assert_eq!((parsed.cells[4].r0, parsed.cells[4].c0), (2, 0));
        assert_eq!((parsed.cells[5].r0, parsed.cells[5].c0), (2, 1));
        assert_eq!((parsed.cells[6].r0, parsed.cells[6].c0), (2, 2));
    }

    #[test]
    fn assemble_table_assigns_spans_by_ioa_and_reading_order() {
        let tokens: Vec<String> = [
            "<thead>",
            "<tr>",
            "<td></td>",
            "<td></td>",
            "</tr>",
            "</thead>",
            "<tbody>",
            "<tr>",
            "<td></td>",
            "<td></td>",
            "</tr>",
            "</tbody>",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let structure = parse_slanet_structure(&tokens);
        let cell_boxes = vec![
            [10.0, 10.0, 100.0, 30.0],
            [100.0, 10.0, 200.0, 30.0],
            [10.0, 30.0, 100.0, 60.0],
            [100.0, 30.0, 200.0, 60.0],
        ];
        let spans = vec![
            TextSpan { bbox: [15.0, 12.0, 60.0, 24.0], text: "Metric".into(), words: vec![], rotation: 0.0 },
            TextSpan { bbox: [110.0, 12.0, 160.0, 24.0], text: "Value".into(), words: vec![], rotation: 0.0 },
            // Multi-line cell in (1, 0)
            TextSpan { bbox: [15.0, 46.0, 75.0, 56.0], text: "Revenue".into(), words: vec![], rotation: 0.0 },
            TextSpan { bbox: [15.0, 33.0, 60.0, 43.0], text: "Total".into(), words: vec![], rotation: 0.0 },
            // Abutting decimal tokens in (1, 1): "$1" + ".2B" -> "$1.2B" (no space!)
            TextSpan { bbox: [110.0, 38.0, 125.0, 50.0], text: "$1".into(), words: vec![], rotation: 0.0 },
            TextSpan { bbox: [125.5, 38.0, 148.0, 50.0], text: ".2B".into(), words: vec![], rotation: 0.0 },
        ];

        let table = assemble_table_from_structure(
            [10.0, 10.0, 200.0, 60.0],
            &structure,
            &cell_boxes,
            &spans,
            tokens.len(),
        )
        .expect("table should assemble");
        assert_eq!(table.n_rows, 2);
        assert_eq!(table.n_cols, 2);
        assert_eq!(table.head_rows, vec![0]);
        assert_eq!(table.cells[0].text, "Metric");
        assert_eq!(table.cells[1].text, "Value");
        assert_eq!(table.cells[2].text, "Total Revenue");
        assert_eq!(table.cells[3].text, "$1.2B");
    }

    #[test]
    fn quality_gates_reject_truncated_and_collapsed_tables() {
        let tokens: Vec<String> = [
            "<thead>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</thead>",
            "<tbody>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</tbody>",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let structure = parse_slanet_structure(&tokens);
        let cell_boxes = vec![
            [10.0, 10.0, 100.0, 30.0],
            [100.0, 10.0, 200.0, 30.0],
            [10.0, 30.0, 100.0, 200.0],
            [100.0, 30.0, 200.0, 200.0],
        ];
        // Gate 1: token truncation (>= 480 tokens)
        let simple_spans = vec![
            TextSpan { bbox: [15.0, 12.0, 60.0, 24.0], text: "A".into(), words: vec![], rotation: 0.0 },
            TextSpan { bbox: [110.0, 12.0, 160.0, 24.0], text: "B".into(), words: vec![], rotation: 0.0 },
            TextSpan { bbox: [15.0, 35.0, 60.0, 47.0], text: "1".into(), words: vec![], rotation: 0.0 },
            TextSpan { bbox: [110.0, 35.0, 160.0, 47.0], text: "2".into(), words: vec![], rotation: 0.0 },
        ];
        assert!(
            assemble_table_from_structure([10.0, 10.0, 200.0, 200.0], &structure, &cell_boxes, &simple_spans, 495).is_none(),
            "truncated SLANet output must be rejected"
        );

        // Gate 2: dense row collapse (24 text rows squeezed into 2 predicted rows)
        let mut dense_spans = Vec::new();
        for r in 0..24 {
            let y0 = 12.0 + (r as f32) * 7.5;
            dense_spans.push(TextSpan { bbox: [15.0, y0, 80.0, y0 + 5.0], text: format!("Row {r}"), words: vec![], rotation: 0.0 });
            dense_spans.push(TextSpan { bbox: [110.0, y0, 180.0, y0 + 5.0], text: format!("{r}.00"), words: vec![], rotation: 0.0 });
        }
        assert!(
            assemble_table_from_structure([10.0, 10.0, 200.0, 200.0], &structure, &cell_boxes, &dense_spans, tokens.len()).is_none(),
            "collapsed dense table must be rejected for native fallback"
        );
    }

    #[test]
    fn rotated_table_bbox_transform_roundtrips_and_orders_headers_at_top() {
        let tb = [100.0, 50.0, 400.0, 650.0]; // w=300, h=600 -> upright w=600, h=300
        // 90° CW: header row near x=390 (right of portrait page), left col near y=60 (top)
        let header_left = [378.0, 60.0, 392.0, 120.0];
        let u = map_bbox_to_upright_table(header_left, tb, 90);
        assert!((u[0] - 10.0).abs() < 1e-4 && (u[1] - 8.0).abs() < 1e-4);
        assert!((u[2] - 70.0).abs() < 1e-4 && (u[3] - 22.0).abs() < 1e-4);
        let back = map_bbox_from_upright_table(u, tb, 90);
        for i in 0..4 {
            assert!((back[i] - header_left[i]).abs() < 1e-4);
        }

        // 270° (90° CCW) roundtrip
        let u270 = map_bbox_to_upright_table(header_left, tb, 270);
        let back270 = map_bbox_from_upright_table(u270, tb, 270);
        for i in 0..4 {
            assert!((back270[i] - header_left[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn tall_table_chunking_and_stitching_preserves_columns_and_row_order() {
        let mut spans = Vec::new();
        for r in 0..28 {
            let y0 = 10.0 + (r as f32) * 12.0;
            spans.push(TextSpan {
                bbox: [15.0, y0, 90.0, y0 + 8.0],
                text: format!("Row {r}"),
                words: vec![],
                rotation: 0.0,
            });
            spans.push(TextSpan {
                bbox: [110.0, y0, 180.0, y0 + 8.0],
                text: format!("{r}.50"),
                words: vec![],
                rotation: 0.0,
            });
        }
        let slices = compute_tall_table_y_chunks([10.0, 8.0, 200.0, 350.0], &spans, 14);
        assert_eq!(slices.len(), 2);
        // Cut line must fall cleanly between text line 13 (y1=174) and line 14 (y0=178)
        assert!(slices[0].1 > 174.0 && slices[0].1 < 178.0, "slice cut={:?}", slices);

        let c1 = DetectedTable {
            bbox: [10.0, 8.0, 200.0, 176.0],
            cells: vec![
                DetectedTableCell { r0: 0, c0: 0, r1: 0, c1: 0, bbox: [10.0, 8.0, 100.0, 20.0], text: "Header".into() },
                DetectedTableCell { r0: 0, c0: 1, r1: 0, c1: 1, bbox: [100.0, 8.0, 200.0, 20.0], text: "Val".into() },
                DetectedTableCell { r0: 1, c0: 0, r1: 1, c1: 0, bbox: [10.0, 20.0, 100.0, 32.0], text: "R1".into() },
                DetectedTableCell { r0: 1, c0: 1, r1: 1, c1: 1, bbox: [100.0, 20.0, 200.0, 32.0], text: "1.5".into() },
            ],
            head_rows: vec![0],
            n_rows: 2,
            n_cols: 2,
        };
        let c2 = DetectedTable {
            bbox: [10.0, 176.0, 200.0, 350.0],
            cells: vec![
                DetectedTableCell { r0: 0, c0: 0, r1: 0, c1: 0, bbox: [10.0, 176.0, 100.0, 188.0], text: "R2".into() },
                DetectedTableCell { r0: 0, c0: 1, r1: 0, c1: 1, bbox: [100.0, 176.0, 200.0, 188.0], text: "2.5".into() },
            ],
            head_rows: vec![0],
            n_rows: 1,
            n_cols: 2,
        };
        let stitched = stitch_table_chunks(vec![c1, c2]).expect("matching chunks must stitch");
        assert_eq!(stitched.n_rows, 3);
        assert_eq!(stitched.n_cols, 2);
        assert_eq!(stitched.head_rows, vec![0]);
        assert_eq!(stitched.cells.last().unwrap().r0, 2);
        assert_eq!(stitched.cells.last().unwrap().text, "2.5");
    }
}

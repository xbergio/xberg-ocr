//! Blazing-fast pure-Rust synthetic Doc2MD line generator (`fontdue` + `rayon`).
//!
//! Generates realistic, DBNet-crop-matched 48px-tall OCR training lines on the fly across all CPU
//! cores (zero disk I/O bottleneck, infinite unique degradations per epoch) covering:
//! 1. Natural English/scientific/legal/historical prose from real corpora + 100k dictionary words.
//! 2. Degraded archival / old book scans (EB Garamond, CMU, TeX Gyre, Liberation/Free/DejaVu Serif,
//!    aged paper, uneven illumination, bleed-through, ink erosion/dilation, dust, low-DPI blur,
//!    neighbor-line ascender/descender intrusion, tight/loose DBNet crop jitter).
//! 3. Dense tiny 6-8pt footnotes, citations, headers, page numbers.
//! 4. Financial & scientific table cells (currency, decimals, percentages, parentheses, dates,
//!    clipping horizontal/vertical table borders, tinted/inverted headers).
//! 5. Technical/scientific inline formulas, units, Greek & math symbols, European accented Latin,
//!    and full-vocabulary character coverage so zero output classes go untrained.

use anyhow::Result;
use fontdue::{Font, FontSettings};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

use crate::vocab::Vocab;

pub struct FontBank {
    pub serif: Vec<Font>,
    pub sans: Vec<Font>,
    pub mono: Vec<Font>,
}

fn collect_font_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_font_files(&p, out);
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            let ext_l = ext.to_ascii_lowercase();
            if ext_l == "ttf" || ext_l == "otf" {
                out.push(p);
            }
        }
    }
}

impl FontBank {
    /// Automatically discover all installed document fonts (CMU, EB Garamond, TeX Gyre,
    /// Caladea, Carlito, Liberation, DejaVu, FreeFont, etc.) under `/usr/share/fonts`.
    pub fn load_system_fonts() -> Result<Self> {
        let mut paths = Vec::new();
        collect_font_files(Path::new("/usr/share/fonts/truetype"), &mut paths);
        collect_font_files(Path::new("/usr/share/fonts/opentype"), &mut paths);
        paths.sort();

        let mut serif = Vec::new();
        let mut sans = Vec::new();
        let mut mono = Vec::new();

        for p in paths {
            let name = p.to_string_lossy().to_ascii_lowercase();
            // Exclude emoji, pixel unifont, Thai-only, math-only symbol fonts, and decorative initials
            if name.contains("emoji")
                || name.contains("unifont")
                || name.contains("tlwg")
                || name.contains("ipafont")
                || name.contains("initials")
                || name.contains("-math")
                || name.contains("math.otf")
                || name.contains("chorus")
            {
                continue;
            }
            let Ok(bytes) = std::fs::read(&p) else {
                continue;
            };
            let Ok(font) = Font::from_bytes(bytes, FontSettings::default()) else {
                continue;
            };
            // Sanity check: must contain basic ASCII glyphs
            if font.lookup_glyph_index('A') == 0 || font.lookup_glyph_index('e') == 0 {
                continue;
            }

            if name.contains("mono")
                || name.contains("cursor")
                || name.contains("cmunt")
                || name.contains("cmutt")
                || name.contains("typewriter")
            {
                mono.push(font);
            } else if name.contains("serif")
                || name.contains("garamond")
                || name.contains("caladea")
                || name.contains("termes")
                || name.contains("pagella")
                || name.contains("bonum")
                || name.contains("schola")
                || name.contains("cmunrm")
                || name.contains("cmunbx")
                || name.contains("cmunti")
                || name.contains("cmunbi")
                || name.contains("cmunsl")
            {
                serif.push(font);
            } else {
                sans.push(font);
            }
        }

        anyhow::ensure!(
            !serif.is_empty() && !sans.is_empty(),
            "no system document fonts found under /usr/share/fonts/"
        );
        Ok(Self { serif, sans, mono })
    }

    fn pick_font(&self, rng: &mut SmallRng, prefer_serif: bool, prefer_sans: bool) -> &Font {
        let roll: f32 = rng.random();
        if prefer_serif {
            if roll < 0.78 {
                &self.serif[rng.random_range(0..self.serif.len())]
            } else if roll < 0.94 {
                &self.sans[rng.random_range(0..self.sans.len())]
            } else if !self.mono.is_empty() {
                &self.mono[rng.random_range(0..self.mono.len())]
            } else {
                &self.serif[rng.random_range(0..self.serif.len())]
            }
        } else if prefer_sans {
            if roll < 0.65 {
                &self.sans[rng.random_range(0..self.sans.len())]
            } else if roll < 0.90 {
                &self.serif[rng.random_range(0..self.serif.len())]
            } else if !self.mono.is_empty() {
                &self.mono[rng.random_range(0..self.mono.len())]
            } else {
                &self.sans[rng.random_range(0..self.sans.len())]
            }
        } else if roll < 0.48 {
            &self.serif[rng.random_range(0..self.serif.len())]
        } else if roll < 0.86 || self.mono.is_empty() {
            &self.sans[rng.random_range(0..self.sans.len())]
        } else {
            &self.mono[rng.random_range(0..self.mono.len())]
        }
    }
}

/// Real text & dictionary corpus loaded once in RAM for zero-I/O parallel synthesis.
pub struct TextCorpus {
    pub prose_lines: Vec<String>,
    pub dict_words: Vec<String>,
    pub vocab_chars: Vec<char>,
}

impl TextCorpus {
    pub fn load(corpus_file: Option<&Path>, vocab: &Vocab) -> Result<Self> {
        let mut prose_lines = Vec::new();
        if let Some(p) = corpus_file {
            if let Ok(content) = std::fs::read_to_string(p) {
                for line in content.lines() {
                    let s = line.trim();
                    if s.len() >= 8 {
                        prose_lines.push(s.to_string());
                    }
                }
            }
        }

        let mut dict_words = Vec::new();
        if let Ok(content) = std::fs::read_to_string("/usr/share/dict/words") {
            for w in content.lines() {
                let s = w.trim();
                if (2..=18).contains(&s.len()) && s.chars().all(|c| c.is_ascii_alphabetic() || c == '\'') {
                    dict_words.push(s.to_string());
                }
            }
        }
        if dict_words.is_empty() {
            dict_words = FALLBACK_WORDS.iter().map(|s| s.to_string()).collect();
        }

        let vocab_chars: Vec<char> = vocab
            .id_to_char
            .iter()
            .skip(1)
            .filter_map(|s| s.chars().next())
            .filter(|&c| c != ' ')
            .collect();

        Ok(Self {
            prose_lines,
            dict_words,
            vocab_chars,
        })
    }
}

const FALLBACK_WORDS: &[&str] = &[
    "the", "of", "and", "to", "in", "a", "is", "that", "for", "with", "financial", "statements",
    "operating", "revenue", "income", "assets", "liabilities", "theorem", "equation", "algorithm",
    "Section", "Table", "Figure", "Chapter", "University", "Proceedings", "historical", "clinical",
];

const EURO_SNIPPETS: &[&str] = &[
    "Résumé des résultats financiers",
    "Überblick über die Geschäftsentwicklung",
    "Evaluación económica y estadística",
    "Électricité de France — Rapport annuel",
    "Universität München, Fakultät für Physik",
    "São Paulo · Rio de Janeiro · Brasília",
    "François, Müller & García (2024)",
    "Größe: 14,5 mm · Länge: 28,0 cm",
    "Prüfung gemäß § 317 HGB",
    "L'étude démontre une corrélation",
    "Łódź, Kraków, Gdańsk — Polska",
    "København · Malmö · Århus",
    "naïve café façade résumé rôle",
    "Ñoño, España — año 1998",
    "Œuvre complète, édition révisée",
    "Česká republika, Šumava, Žižkov",
];

const TECH_SNIPPETS: &[&str] = &[
    "p < 0.001, R² = 0.948",
    "α = 0.05, β = 0.20, γ = 1.42",
    "μ ± σ = 14.72 ± 2.35",
    "ΔT = +1.5°C (±0.2°C)",
    "H₂O + CO₂ → H₂CO₃",
    "x₁ + x₂ ≤ 100, ∀x ∈ R",
    "λ = 532 nm, ν = 5.64 × 10¹⁴ Hz",
    "∑ wᵢxᵢ + b ≥ 0",
    "f(x) ≈ 3.14159 · exp(-x²/2)",
    "O(n log n) vs. O(n²)",
    "10⁻⁶ mol/L (pH = 7.4)",
    "§ 12.4(b)(ii) — Rev. 2025",
    "© 1924–2026 All Rights Reserved",
    "95% CI: [0.812, 0.934]",
    "RMSE = 0.0421, MAE = 0.0318",
    "∂f/∂x = 0, ∫ f(t) dt = ∞",
    "θ = 45° ± 0.5°, φ = 2π/3",
    "Ω = 120 kΩ, η = 94.6%, ρ = 1.225",
];

const TABLE_LABELS: &[&str] = &[
    "Net sales",
    "Cost of revenue",
    "Gross margin",
    "Operating income",
    "Net income (loss)",
    "Diluted EPS",
    "Total current assets",
    "Long-term debt",
    "Cash & equivalents",
    "R&D expenses",
    "SG&A expenses",
    "EBITDA margin (%)",
    "Effective tax rate",
    "Shares outstanding",
    "North America",
    "EMEA",
    "Asia-Pacific",
    "Latin America",
    "Q1 2024",
    "Q2 2024",
    "Q3 2025",
    "FY 2026",
    "N/A",
    "Total",
    "Subtotal",
    "Variance (%)",
    "Mean (SD)",
    "Median [IQR]",
    "Control group",
    "Treatment arm",
    "p-value",
    "Item #",
    "Account No.",
    "Yes",
    "No",
    "Approved",
    "Pending",
];

#[derive(Debug, Clone, Copy)]
enum Domain {
    RealProse,
    OldScan,
    TinyDense,
    TableCell,
    TechMath,
    EuroLatin,
    RandomAlphaNum,
    FullVocabSweep,
}

fn pick_dict_phrase(rng: &mut SmallRng, corpus: &TextCorpus, min_w: usize, max_w: usize) -> String {
    let n_words = rng.random_range(min_w..=max_w);
    let mut s = String::new();
    for i in 0..n_words {
        let mut w = corpus.dict_words[rng.random_range(0..corpus.dict_words.len())].clone();
        if i == 0 && rng.random_bool(0.60) {
            let mut c = w.chars();
            if let Some(first) = c.next() {
                w = first.to_uppercase().collect::<String>() + c.as_str();
            }
        } else if rng.random_bool(0.06) {
            w = w.to_uppercase();
        }
        if !s.is_empty() {
            s.push(' ');
        }
        s.push_str(&w);
        let p_roll: f32 = rng.random();
        if p_roll < 0.08 {
            s.push(',');
        } else if p_roll < 0.11 {
            s.push_str(&format!(" ({})", rng.random_range(1820..=2026)));
        } else if p_roll < 0.14 {
            s.push_str(&format!(", p. {}", rng.random_range(1..=650)));
        } else if p_roll < 0.16 {
            s.push(';');
        } else if p_roll < 0.18 {
            s.push(':');
        }
    }
    if rng.random_bool(0.40) {
        s.push('.');
    }
    s
}

fn generate_text(
    rng: &mut SmallRng,
    corpus: &TextCorpus,
    domain: Domain,
    max_chars: usize,
) -> String {
    let raw = match domain {
        Domain::RealProse => {
            if !corpus.prose_lines.is_empty() && rng.random_bool(0.82) {
                let line = &corpus.prose_lines[rng.random_range(0..corpus.prose_lines.len())];
                let chars: Vec<char> = line.chars().collect();
                if chars.len() <= max_chars {
                    line.clone()
                } else {
                    // Take a clean word-boundary substring
                    let max_start = chars.len().saturating_sub(max_chars);
                    let start = if max_start > 0 && rng.random_bool(0.5) {
                        rng.random_range(0..=max_start)
                    } else {
                        0
                    };
                    let slice: String = chars[start..(start + max_chars).min(chars.len())]
                        .iter()
                        .collect();
                    slice.trim().to_string()
                }
            } else {
                pick_dict_phrase(rng, corpus, 3, 12)
            }
        }
        Domain::OldScan | Domain::TinyDense => {
            if !corpus.prose_lines.is_empty() && rng.random_bool(0.50) {
                let line = &corpus.prose_lines[rng.random_range(0..corpus.prose_lines.len())];
                let chars: Vec<char> = line.chars().collect();
                let take = chars.len().min(max_chars);
                chars[..take].iter().collect::<String>().trim().to_string()
            } else {
                pick_dict_phrase(rng, corpus, 3, 12)
            }
        }
        Domain::TableCell => {
            let kind = rng.random_range(0..7);
            match kind {
                0 => {
                    let sym = ["$", "€", "£", ""][rng.random_range(0..4)];
                    let neg = rng.random_bool(0.28);
                    let a = rng.random_range(0..=999);
                    let b = rng.random_range(0..=999);
                    let dec = rng.random_range(0..=99);
                    let num = if a > 0 {
                        format!("{sym}{a},{b:03}.{dec:02}")
                    } else {
                        format!("{sym}{b}.{dec:02}")
                    };
                    if neg {
                        if rng.random_bool(0.55) {
                            format!("({num})")
                        } else {
                            format!("-{num}")
                        }
                    } else {
                        num
                    }
                }
                1 => {
                    let val = rng.random_range(-500..=1500) as f32 / 10.0;
                    if rng.random_bool(0.5) {
                        format!("{val:.1}%")
                    } else {
                        format!("{val:.2}")
                    }
                }
                2 => {
                    let y = rng.random_range(1920..=2026);
                    let m = rng.random_range(1..=12);
                    let d = rng.random_range(1..=28);
                    match rng.random_range(0..3) {
                        0 => format!("{m:02}/{d:02}/{y}"),
                        1 => format!("{y}-{m:02}-{d:02}"),
                        _ => format!("{d} Dec {y}"),
                    }
                }
                3 => TABLE_LABELS[rng.random_range(0..TABLE_LABELS.len())].to_string(),
                4 => {
                    let lbl = TABLE_LABELS[rng.random_range(0..TABLE_LABELS.len())];
                    let v = rng.random_range(1..=99999);
                    format!("{lbl}: {v}")
                }
                5 => {
                    let m = rng.random_range(10..=999) as f32 / 10.0;
                    let sd = rng.random_range(1..=99) as f32 / 10.0;
                    format!("{m:.1} ({sd:.1})")
                }
                _ => {
                    // Single integer / code / footnote number
                    let n = rng.random_range(0..=999999);
                    format!("{n}")
                }
            }
        }
        Domain::TechMath => TECH_SNIPPETS[rng.random_range(0..TECH_SNIPPETS.len())].to_string(),
        Domain::EuroLatin => EURO_SNIPPETS[rng.random_range(0..EURO_SNIPPETS.len())].to_string(),
        Domain::RandomAlphaNum => {
            let kind = rng.random_range(0..3);
            match kind {
                0 => {
                    let a = rng.random_range(10..=99);
                    let b = rng.random_range(1000..=99999);
                    let c = (b'A' + rng.random_range(0..26u8)) as char;
                    let d = (b'A' + rng.random_range(0..26u8)) as char;
                    format!("{c}{d}-{a}-{b}")
                }
                1 => {
                    let a = rng.random_range(1..=999);
                    let b = rng.random_range(100..=9999);
                    let c = rng.random_range(0..=999);
                    format!("{a}.{b}.{c} / v{}.{}.{}", a % 10, b % 10, c % 10)
                }
                _ => {
                    let pool = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,;:-+/()%$#@&*?![]{}'\"";
                    let len = rng.random_range(6..=26);
                    (0..len)
                        .map(|_| {
                            if rng.random_bool(0.14) {
                                ' '
                            } else {
                                pool[rng.random_range(0..pool.len())] as char
                            }
                        })
                        .collect::<String>()
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                }
            }
        }
        Domain::FullVocabSweep => {
            // Actively sample from the entire vocabulary so ZERO output classes are dead!
            let len = rng.random_range(6..=20);
            let mut s = String::new();
            for _ in 0..len {
                if !s.is_empty() && rng.random_bool(0.15) {
                    s.push(' ');
                } else if !corpus.vocab_chars.is_empty() {
                    s.push(corpus.vocab_chars[rng.random_range(0..corpus.vocab_chars.len())]);
                }
            }
            s
        }
    };

    let trimmed = raw.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        trimmed.chars().take(max_chars).collect::<String>().trim().to_string()
    }
}

/// Render a text string into a TIGHT ink-bounded grayscale canvas `(w, h)` with randomized
/// per-side DBNet crop margins (`pad_top`, `pad_bot`, `pad_left`, `pad_right`).
///
/// NOTE: `fontdue` coordinate convention:
/// - `ymin`: offset from baseline UPWARD (negative for descenders like 'g','p','y'; 0 for 'A','x').
/// - Top of glyph in screen-Y-down coordinates (baseline = 0): `y_top = -ymin - height`.
/// - Bottom of glyph in screen-Y-down coordinates (baseline = 0): `y_bot = -ymin`.
fn rasterize_line(
    font: &Font,
    text: &str,
    px: f32,
    tracking_px: f32,
    rng: &mut SmallRng,
) -> (usize, usize, Vec<f32>) {
    let mut glyphs = Vec::with_capacity(text.len());
    let mut cursor_x = 0.0f32;
    let mut min_y = i32::MAX;
    let mut max_y = i32::MIN;
    let mut min_x = i32::MAX;
    let mut max_x = i32::MIN;

    // Realistic inter-word space compression (real 6-pt dense books/dictionaries often have
    // 0.38x–0.75x tighter spaces than default fontdue metrics!)
    let space_scale: f32 = rng.random_range(0.38..=1.12);

    for ch in text.chars() {
        let (metrics, bitmap) = font.rasterize(ch, px);
        if metrics.width > 0 && metrics.height > 0 {
            let y_top = -metrics.ymin - (metrics.height as i32);
            let y_bot = -metrics.ymin;
            let x_left = (cursor_x.round() as i32) + metrics.xmin;
            let x_right = x_left + (metrics.width as i32);
            min_y = min_y.min(y_top);
            max_y = max_y.max(y_bot);
            min_x = min_x.min(x_left);
            max_x = max_x.max(x_right);
        }
        glyphs.push((cursor_x, metrics, bitmap));
        let adv = if ch == ' ' {
            (metrics.advance_width * space_scale).max(px * 0.14)
        } else {
            metrics.advance_width
        };
        cursor_x += adv + tracking_px;
    }

    // Fallback if string had no inked pixels
    if min_y >= max_y || min_x >= max_x {
        min_y = -(px.ceil() as i32).max(8);
        max_y = 2;
        min_x = 0;
        max_x = (cursor_x.ceil() as i32).max(8);
    }

    let ink_h = (max_y - min_y).max(6) as f32;
    let ink_w = (max_x - min_x).max(6) as f32;

    // Realistic per-side DBNet crop padding (tight to slightly loose, asymmetric!)
    let pad_top = (ink_h * rng.random_range(0.04..=0.34)).round() as i32;
    let pad_bot = (ink_h * rng.random_range(0.04..=0.34)).round() as i32;
    let pad_left = (px * rng.random_range(0.06..=0.45)).round() as i32;
    let pad_right = (px * rng.random_range(0.06..=0.45)).round() as i32;

    let w = ((ink_w as i32) + pad_left + pad_right).max(8) as usize;
    let h = ((ink_h as i32) + pad_top + pad_bot).max(8) as usize;
    let baseline = pad_top - min_y;
    let x_origin = pad_left - min_x;

    let mut alpha = vec![0.0f32; w * h];
    for (cx, m, bmp) in glyphs {
        if m.width == 0 || m.height == 0 {
            continue;
        }
        let gx0 = x_origin + (cx.round() as i32) + m.xmin;
        let gy0 = baseline - m.ymin - (m.height as i32);
        for row in 0..m.height {
            let dy = gy0 + (row as i32);
            if dy < 0 || dy >= (h as i32) {
                continue;
            }
            for col in 0..m.width {
                let dx = gx0 + (col as i32);
                if dx < 0 || dx >= (w as i32) {
                    continue;
                }
                let a = (bmp[row * m.width + col] as f32) / 255.0;
                let idx = (dy as usize) * w + (dx as usize);
                alpha[idx] = alpha[idx].max(a);
            }
        }
    }

    // Optional neighbor-line ascender/descender intrusion (top/bottom 1-3px edge)
    // Very common in dense 2-column books & tiny footnotes!
    if rng.random_bool(0.20) && h >= 14 {
        let intrude_h = rng.random_range(1..=(h / 8).clamp(1, 3));
        let top = rng.random_bool(0.5);
        let y_range = if top { 0..intrude_h } else { (h - intrude_h)..h };
        let mut x = rng.random_range(0..w.min(12));
        while x < w {
            let seg = rng.random_range(2..=14).min(w - x);
            let intensity = rng.random_range(0.30..=0.85);
            for y in y_range.clone() {
                for xx in x..(x + seg) {
                    alpha[y * w + xx] = alpha[y * w + xx].max(intensity);
                }
            }
            x += seg + rng.random_range(6..=28);
        }
    }

    (w, h, alpha)
}

/// Bilinear resize of an RGB image buffer `[h * w * 3]` (values in `[0, 1]`).
fn resize_rgb_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dw * dh * 3];
    let sx_scale = (sw as f32) / (dw as f32);
    let sy_scale = (sh as f32) / (dh as f32);
    for y in 0..dh {
        let sy = ((y as f32) + 0.5) * sy_scale - 0.5;
        let y0 = (sy.floor() as isize).clamp(0, (sh as isize) - 1) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (sy - (y0 as f32)).clamp(0.0, 1.0);
        for x in 0..dw {
            let sx = ((x as f32) + 0.5) * sx_scale - 0.5;
            let x0 = (sx.floor() as isize).clamp(0, (sw as isize) - 1) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = (sx - (x0 as f32)).clamp(0.0, 1.0);
            let i00 = (y0 * sw + x0) * 3;
            let i01 = (y0 * sw + x1) * 3;
            let i10 = (y1 * sw + x0) * 3;
            let i11 = (y1 * sw + x1) * 3;
            let out = (y * dw + x) * 3;
            for c in 0..3 {
                let top = src[i00 + c] * (1.0 - fx) + src[i01 + c] * fx;
                let bot = src[i10 + c] * (1.0 - fx) + src[i11 + c] * fx;
                dst[out + c] = top * (1.0 - fy) + bot * fy;
            }
        }
    }
    dst
}

/// Fast 3x3 blur on RGB.
fn blur_rgb_3x3(src: &[f32], w: usize, h: usize, strength: f32) -> Vec<f32> {
    if w < 3 || h < 3 || strength <= 0.01 {
        return src.to_vec();
    }
    let mut dst = src.to_vec();
    let s = strength.clamp(0.0, 1.0);
    let center_w = 1.0 - 0.75 * s;
    let nbr_w = (1.0 - center_w) / 8.0;
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = (y * w + x) * 3;
            for c in 0..3 {
                let sum_nbr = src[((y - 1) * w + (x - 1)) * 3 + c]
                    + src[((y - 1) * w + x) * 3 + c]
                    + src[((y - 1) * w + (x + 1)) * 3 + c]
                    + src[(y * w + (x - 1)) * 3 + c]
                    + src[(y * w + (x + 1)) * 3 + c]
                    + src[((y + 1) * w + (x - 1)) * 3 + c]
                    + src[((y + 1) * w + x) * 3 + c]
                    + src[((y + 1) * w + (x + 1)) * 3 + c];
                dst[idx + c] = src[idx + c] * center_w + sum_nbr * nbr_w;
            }
        }
    }
    dst
}

/// Morphological erosion (faded/broken ink) or dilation (over-inked letterpress) on alpha.
fn morph_alpha(alpha: &mut [f32], w: usize, h: usize, dilate: bool, mix: f32) {
    if w < 3 || h < 3 {
        return;
    }
    let orig = alpha.to_vec();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            let mut ext = orig[idx];
            for dy in [-1isize, 0, 1] {
                for dx in [-1isize, 0, 1] {
                    let v = orig[((y as isize + dy) as usize) * w + ((x as isize + dx) as usize)];
                    ext = if dilate { ext.max(v) } else { ext.min(v) };
                }
            }
            alpha[idx] = orig[idx] * (1.0 - mix) + ext * mix;
        }
    }
}

/// Synthesize one single normalized CHW `[3, 48, bucket_w]` crop + target token IDs.
pub fn synthesize_one(
    fonts: &FontBank,
    corpus: &TextCorpus,
    vocab: &Vocab,
    bucket_w: usize,
    seed: u64,
) -> (Vec<f32>, Vec<i32>, String) {
    let mut rng = SmallRng::seed_from_u64(seed);

    let r_dom: f32 = rng.random();
    let domain = if r_dom < 0.30 {
        Domain::RealProse
    } else if r_dom < 0.50 {
        Domain::OldScan
    } else if r_dom < 0.72 {
        Domain::TinyDense
    } else if r_dom < 0.85 {
        Domain::TableCell
    } else if r_dom < 0.91 {
        Domain::TechMath
    } else if r_dom < 0.95 {
        Domain::EuroLatin
    } else if r_dom < 0.98 {
        Domain::RandomAlphaNum
    } else {
        Domain::FullVocabSweep
    };

    // CTC T = bucket_w / 8; keep max_chars <= T * 3 / 5 for clean CTC alignment headroom
    let t_steps = bucket_w / 8;
    let max_chars = ((t_steps * 3) / 5).max(6);

    let mut text = generate_text(&mut rng, corpus, domain, max_chars);
    let mut target_ids = vocab.encode(&text);
    let ctc_min_len = |ids: &[i32]| -> usize {
        if ids.is_empty() {
            return 0;
        }
        let repeats = ids.windows(2).filter(|w| w[0] == w[1]).count();
        ids.len() + repeats
    };
    while ctc_min_len(&target_ids) + 2 > t_steps && !target_ids.is_empty() {
        text.pop();
        target_ids = vocab.encode(&text);
    }
    if target_ids.is_empty() {
        text = "123".to_string();
        target_ids = vocab.encode(&text);
    }

    let prefer_serif = matches!(domain, Domain::OldScan | Domain::TinyDense);
    let prefer_sans = matches!(domain, Domain::TableCell);
    let font = fonts.pick_font(&mut rng, prefer_serif, prefer_sans);

    // Realistic source font sizes (tiny 6-8pt dictionary/footnotes render at 8-15px then upscale to 48px!)
    let font_px: f32 = match domain {
        Domain::TinyDense => rng.random_range(8.5..=16.0),
        Domain::OldScan => rng.random_range(12.0..=30.0),
        Domain::TableCell => rng.random_range(11.0..=28.0),
        _ => rng.random_range(13.0..=34.0),
    };
    let tracking = rng.random_range(-0.5..=1.2);
    let (rw, rh, mut alpha) = rasterize_line(font, &text, font_px, tracking, &mut rng);

    // Ink spread (over-inked old press) or ink break (faded toner/scan)
    if matches!(domain, Domain::OldScan | Domain::TinyDense) && rng.random_bool(0.45) {
        let dilate = rng.random_bool(0.5);
        let mix = rng.random_range(0.15..=0.55);
        morph_alpha(&mut alpha, rw, rh, dilate, mix);
    } else if rng.random_bool(0.15) {
        // Light gamma / stroke weight jitter on clean PDFs
        let gamma = rng.random_range(0.75..=1.35);
        for a in &mut alpha {
            *a = a.powf(gamma);
        }
    }

    // Background & foreground colors (pure white, aged cream/sepia, light gray, or inverted header)
    let inverted = matches!(domain, Domain::TableCell) && rng.random_bool(0.08);
    let (bg, fg): ([f32; 3], [f32; 3]) = if inverted {
        let dark = rng.random_range(0.05..=0.25);
        ([dark, dark * 1.05, dark * 1.2], [0.95, 0.96, 0.98])
    } else if matches!(domain, Domain::OldScan) {
        let base = rng.random_range(0.72..=0.96);
        let sepia = rng.random_range(0.0..=0.14);
        let ink = rng.random_range(0.04..=0.36);
        (
            [base, (base - sepia * 0.4).max(0.45), (base - sepia).max(0.35)],
            [ink + 0.04, ink + 0.02, ink],
        )
    } else if matches!(domain, Domain::TableCell) && rng.random_bool(0.30) {
        let tint = rng.random_range(0.82..=0.95);
        let ink = rng.random_range(0.0..=0.20);
        ([tint - 0.03, tint - 0.01, tint + 0.02], [ink, ink, ink])
    } else {
        let white = rng.random_range(0.90..=1.0);
        let ink = rng.random_range(0.0..=0.26);
        ([white, white, white], [ink, ink, ink])
    };

    // Compose RGB with uneven lighting + optional bleed-through + sensor noise
    let mut rgb = vec![0.0f32; rw * rh * 3];
    let grad_x: f32 = rng.random_range(-0.10..=0.10);
    let grad_y: f32 = rng.random_range(-0.08..=0.08);
    let noise_std: f32 = if matches!(domain, Domain::OldScan) {
        rng.random_range(0.015..=0.070)
    } else {
        rng.random_range(0.0..=0.025)
    };
    let bleed_through = matches!(domain, Domain::OldScan) && rng.random_bool(0.30);

    for y in 0..rh {
        let ny = (y as f32) / (rh.max(1) as f32) - 0.5;
        for x in 0..rw {
            let nx = (x as f32) / (rw.max(1) as f32) - 0.5;
            let illum = (1.0 + grad_x * nx + grad_y * ny).clamp(0.72, 1.15);
            let mut a = alpha[y * rw + x];
            if bleed_through {
                let bx = rw - 1 - x;
                let by = (y + 2) % rh;
                a = (a + 0.14 * alpha[by * rw + bx]).min(1.0);
            }
            let n = (rng.random::<f32>() - 0.5) * 2.0 * noise_std;
            let idx = (y * rw + x) * 3;
            for c in 0..3 {
                let col = bg[c] * illum * (1.0 - a) + fg[c] * a + n;
                rgb[idx + c] = col.clamp(0.0, 1.0);
            }
        }
    }

    // Optional table ruling lines along edges
    if matches!(domain, Domain::TableCell) && rng.random_bool(0.45) {
        let line_col = rng.random_range(0.05..=0.45);
        let thick = rng.random_range(1..=2);
        if rng.random_bool(0.55) {
            for y in 0..thick.min(rh) {
                for x in 0..rw {
                    let i = (y * rw + x) * 3;
                    rgb[i] = line_col;
                    rgb[i + 1] = line_col;
                    rgb[i + 2] = line_col;
                }
            }
        }
        if rng.random_bool(0.55) {
            for y in rh.saturating_sub(thick)..rh {
                for x in 0..rw {
                    let i = (y * rw + x) * 3;
                    rgb[i] = line_col;
                    rgb[i + 1] = line_col;
                    rgb[i + 2] = line_col;
                }
            }
        }
        if rng.random_bool(0.30) {
            for y in 0..rh {
                for x in 0..thick.min(rw) {
                    let i = (y * rw + x) * 3;
                    rgb[i] = line_col;
                    rgb[i + 1] = line_col;
                    rgb[i + 2] = line_col;
                }
            }
        }
    }

    // Optional archival dust speckles
    if matches!(domain, Domain::OldScan) && rng.random_bool(0.45) {
        let n_dots = rng.random_range(3..=24);
        for _ in 0..n_dots {
            let x = rng.random_range(0..rw);
            let y = rng.random_range(0..rh);
            let v = if rng.random_bool(0.75) {
                rng.random_range(0.05..=0.35)
            } else {
                rng.random_range(0.85..=1.0)
            };
            let i = (y * rw + x) * 3;
            rgb[i] = v;
            rgb[i + 1] = v;
            rgb[i + 2] = v;
        }
    }

    // Optional low-DPI downscale-then-upscale degradation (simulates 100-150 DPI scanned PDFs!)
    if matches!(domain, Domain::OldScan | Domain::TinyDense) && rng.random_bool(0.35) && rh >= 16 {
        let down_scale = rng.random_range(0.55..=0.80);
        let dw = ((rw as f32) * down_scale).round().max(8.0) as usize;
        let dh = ((rh as f32) * down_scale).round().max(10.0) as usize;
        let small = resize_rgb_bilinear(&rgb, rw, rh, dw, dh);
        rgb = resize_rgb_bilinear(&small, dw, dh, rw, rh);
    } else if rng.random_bool(0.35) {
        let strength = if matches!(domain, Domain::OldScan | Domain::TinyDense) {
            rng.random_range(0.20..=0.80)
        } else {
            rng.random_range(0.08..=0.40)
        };
        rgb = blur_rgb_3x3(&rgb, rw, rh, strength);
    }

    // Optional slight shear/skew
    let shear: f32 = if rng.random_bool(0.40) {
        rng.random_range(-0.045..=0.045)
    } else {
        0.0
    };
    if shear.abs() > 0.005 {
        let mut sheared = vec![0.0f32; rw * rh * 3];
        let cy = (rh as f32) * 0.5;
        for y in 0..rh {
            let dy_shift = ((y as f32) - cy) * shear;
            for x in 0..rw {
                let sx = ((x as f32) + dy_shift).round() as isize;
                let dst_i = (y * rw + x) * 3;
                if sx >= 0 && sx < (rw as isize) {
                    let src_i = (y * rw + (sx as usize)) * 3;
                    sheared[dst_i..dst_i + 3].copy_from_slice(&rgb[src_i..src_i + 3]);
                } else {
                    sheared[dst_i..dst_i + 3].copy_from_slice(&bg);
                }
            }
        }
        rgb = sheared;
    }

    // Resize preserving aspect ratio to height=48 (exact oar-ocr-core CRNN preprocessing!)
    // and right-pad with 0.0 in normalized [-1, 1] space!
    let target_h = 48usize;
    let aspect = (rw as f32) / (rh.max(1) as f32);
    let stretch: f32 = rng.random_range(0.82..=1.18);
    let resized_w = ((target_h as f32 * aspect * stretch).round() as usize).clamp(8, bucket_w);
    let resized = resize_rgb_bilinear(&rgb, rw, rh, resized_w, target_h);

    let plane = target_h * bucket_w;
    let mut chw = vec![0.0f32; 3 * plane];
    for y in 0..target_h {
        let row_off = y * bucket_w;
        for x in 0..resized_w {
            let src_i = (y * resized_w + x) * 3;
            // BGR order matches PaddleOCR / oar-ocr-core `normalize_crnn_chw_into`!
            let b = resized[src_i + 2] * 2.0 - 1.0;
            let g = resized[src_i + 1] * 2.0 - 1.0;
            let r = resized[src_i] * 2.0 - 1.0;
            chw[row_off + x] = b;
            chw[plane + row_off + x] = g;
            chw[2 * plane + row_off + x] = r;
        }
    }

    (chw, target_ids, text)
}

pub struct SynthBatch {
    pub images_chw: Vec<f32>, // [B, 3, 48, bucket_w]
    pub targets: Vec<i32>,    // [B, max_t]
    pub target_lens: Vec<i32>,
    pub texts: Vec<String>,
    pub batch_size: usize,
    pub bucket_w: usize,
    pub max_target_len: usize,
}

/// Generate a batch of synthetic Doc2MD crops in parallel across all CPU cores!
pub fn generate_batch(
    fonts: &FontBank,
    corpus: &TextCorpus,
    vocab: &Vocab,
    batch_size: usize,
    bucket_w: usize,
    base_seed: u64,
) -> SynthBatch {
    let items: Vec<(Vec<f32>, Vec<i32>, String)> = (0..batch_size)
        .into_par_iter()
        .map(|i| {
            let s = base_seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((i as u64).wrapping_mul(1442695040888963407) + 1);
            synthesize_one(fonts, corpus, vocab, bucket_w, s)
        })
        .collect();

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

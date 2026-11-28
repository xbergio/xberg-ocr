//! Character vocabulary management and CTC greedy decoding (exact alignment with
//! `oar-ocr-core`'s `CTCLabelDecode`: `0 = blank`, `1..=N = dict`, `N+1 = ' '`).

use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Vocab {
    /// Index 0 is CTC blank (`""`), indices `1..=N` are dict lines, index `N+1` is `' '`.
    pub id_to_char: Vec<String>,
    pub char_to_id: HashMap<char, usize>,
    pub space_id: usize,
}

impl Vocab {
    /// Load a PaddleOCR-format dictionary file (one character per line).
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read dict: {}", path.display()))?;
        let mut id_to_char = vec![String::new()]; // 0 = CTC blank
        let mut char_to_id = HashMap::new();
        for raw_line in content.lines() {
            let line = raw_line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            let mut chars = line.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                if !char_to_id.contains_key(&ch) && ch != ' ' {
                    let id = id_to_char.len();
                    id_to_char.push(ch.to_string());
                    char_to_id.insert(ch, id);
                }
            }
        }
        let space_id = id_to_char.len();
        id_to_char.push(" ".to_string());
        char_to_id.insert(' ', space_id);
        Ok(Self {
            id_to_char,
            char_to_id,
            space_id,
        })
    }

    /// Build a compact, CPU-optimal Doc2MD dictionary (ASCII + Latin-Extended + Greek/Math +
    /// Currency/Punctuation) and save it in exact PaddleOCR dict format.
    pub fn build_compact_doc2md(save_path: &Path) -> Result<Self> {
        let mut chars: Vec<char> = Vec::new();
        let mut push_unique = |c: char| {
            if c != ' ' && !chars.contains(&c) {
                chars.push(c);
            }
        };
        // 1. Printable ASCII (33..=126)
        for b in 33u8..=126u8 {
            push_unique(b as char);
        }
        // 2. Core European Latin-1 / Polish / Nordic, Greek, Currency, Typography & Math
        // Every character here is actively trained in `synth.rs` (zero dead classes!).
        let extra = concat!(
            "£¥§©®°±²³µ¶·¹¼½¾",
            "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÑÒÓÔÕÖ×ØÙÚÛÜÝß",
            "àáâãäåæçèéêëìíîïñòóôõö÷øùúûüýÿ",
            "ĄąĆćĘęŁłŃńŚśŹźŻżŒœŠšŽž",
            "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ",
            "αβγδεζηθικλμνξοπρστυφχψω",
            "–—‘’“”†‡•…‰′″€₹™←↑→↓⇒",
            "∀∂∃∇∈∑−√∞∫≈≠≡≤≥",
            "⁰⁴⁵⁶⁷⁸⁹⁺⁻₀₁₂₃₄₅₆₇₈₉✓"
        );
        for c in extra.chars() {
            push_unique(c);
        }

        if let Some(parent) = save_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut text = String::new();
        for c in &chars {
            text.push(*c);
            text.push('\n');
        }
        std::fs::write(save_path, text)?;
        Self::from_file(save_path)
    }

    #[inline]
    pub fn num_classes(&self) -> usize {
        self.id_to_char.len()
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        text.chars()
            .filter_map(|c| self.char_to_id.get(&c).map(|&id| id as i32))
            .collect()
    }

    pub fn decode_greedy(&self, argmax_ids: &[usize]) -> String {
        let mut out = String::new();
        let mut prev = 0usize;
        for &id in argmax_ids {
            if id != 0 && id != prev && id < self.id_to_char.len() {
                out.push_str(&self.id_to_char[id]);
            }
            prev = id;
        }
        out
    }
}

/// Normalized Levenshtein Character Error Rate (0.0 = perfect, 1.0 = completely wrong).
pub fn cer(pred: &str, target: &str) -> f32 {
    let a: Vec<char> = pred.chars().collect();
    let b: Vec<char> = target.chars().collect();
    if b.is_empty() {
        return if a.is_empty() { 0.0 } else { 1.0 };
    }
    let m = a.len();
    let n = b.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    (prev[n] as f32) / (n as f32)
}

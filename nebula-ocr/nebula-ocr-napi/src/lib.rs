use napi::bindgen_prelude::*;
use napi_derive::napi;
use nebula_ocr_core::{
    Device, ImageInput, ModelVariant, NebulaOcrConfig, NebulaOcrEngine, OcrRegion,
};

#[napi(object)]
pub struct JsOcrRegion {
    pub bbox: Vec<f64>,
    pub text: String,
    pub confidence: f64,
    pub polygon: Option<Vec<Vec<f64>>>,
}

impl From<OcrRegion> for JsOcrRegion {
    fn from(r: OcrRegion) -> Self {
        Self {
            bbox: r.bbox.iter().map(|&v| v as f64).collect(),
            text: r.text,
            confidence: r.confidence as f64,
            polygon: r.polygon.map(|quad| {
                quad.iter()
                    .map(|pt| vec![pt[0] as f64, pt[1] as f64])
                    .collect()
            }),
        }
    }
}

#[napi(object)]
pub struct JsNebulaOcrOptions {
    pub model_dir: Option<String>,
    pub variant: Option<String>,
    pub device: Option<String>,
    pub unclip_ratio: Option<f64>,
    pub intra_threads: Option<u32>,
    pub rec_batch_size: Option<u32>,
}

#[napi]
pub struct NebulaOcr {
    engine: NebulaOcrEngine,
}

#[napi]
impl NebulaOcr {
    #[napi(constructor)]
    pub fn new(options: Option<JsNebulaOcrOptions>) -> Result<Self> {
        let opts = options.unwrap_or(JsNebulaOcrOptions {
            model_dir: None,
            variant: None,
            device: None,
            unclip_ratio: None,
            intra_threads: None,
            rec_batch_size: None,
        });
        let variant = match opts.variant.as_deref() {
            Some(v) => Some(v.parse::<ModelVariant>().map_err(Error::from_reason)?),
            None => None,
        };
        let mut cfg = match opts.model_dir {
            Some(dir) => NebulaOcrConfig::for_variant(variant.unwrap_or_default(), dir),
            None => NebulaOcrConfig::from_env(variant)
                .map_err(|e| Error::from_reason(e.to_string()))?,
        };
        if let Some(dev) = opts.device {
            cfg.device = dev.parse::<Device>().map_err(Error::from_reason)?;
        }
        if let Some(unclip) = opts.unclip_ratio {
            cfg.unclip_ratio = unclip as f32;
        }
        if let Some(threads) = opts.intra_threads {
            cfg.intra_threads = Some(threads as usize);
        }
        if let Some(bs) = opts.rec_batch_size {
            cfg.rec_batch_size = bs as usize;
        }
        let engine = NebulaOcrEngine::new(cfg).map_err(|e| Error::from_reason(e.to_string()))?;
        Ok(Self { engine })
    }

    /// Recognize text regions from encoded image bytes (PNG, JPEG, WebP, etc.).
    #[napi]
    pub fn recognize_page(&self, image_bytes: Buffer, lang: Option<String>) -> Result<Vec<JsOcrRegion>> {
        let regions = self
            .engine
            .recognize_bytes(image_bytes.as_ref(), lang.as_deref().unwrap_or("en"))
            .map_err(|e| Error::from_reason(e.to_string()))?;
        Ok(regions.into_iter().map(Into::into).collect())
    }

    /// Recognize text regions from a raw RGB24 buffer (zero-copy FFI entry point).
    #[napi]
    pub fn recognize_rgb(
        &self,
        rgb_buffer: Buffer,
        width: u32,
        height: u32,
        lang: Option<String>,
    ) -> Result<Vec<JsOcrRegion>> {
        let regions = self
            .engine
            .recognize_rgb(
                rgb_buffer.as_ref(),
                width,
                height,
                lang.as_deref().unwrap_or("en"),
            )
            .map_err(|e| Error::from_reason(e.to_string()))?;
        Ok(regions.into_iter().map(Into::into).collect())
    }
}

/// Top-level convenience function using the process-global NebulaOcr engine.
#[napi]
pub fn recognize_page(image_bytes: Buffer, lang: Option<String>) -> Result<Vec<JsOcrRegion>> {
    let regions = nebula_ocr_core::recognize_page(
        ImageInput::Encoded(image_bytes.as_ref()),
        lang.as_deref().unwrap_or("en"),
    )
    .map_err(|e| Error::from_reason(e.to_string()))?;
    Ok(regions.into_iter().map(Into::into).collect())
}

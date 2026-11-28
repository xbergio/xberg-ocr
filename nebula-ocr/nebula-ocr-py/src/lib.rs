use nebula_ocr_core::{
    Device, ImageInput, ModelVariant, NebulaOcrConfig, NebulaOcrEngine, OcrRegion,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

#[pyclass(name = "OcrRegion", get_all, from_py_object)]
#[derive(Clone)]
pub struct PyOcrRegion {
    pub bbox: [f32; 4],
    pub text: String,
    pub confidence: f32,
    pub polygon: Option<[[f32; 2]; 4]>,
}

impl From<OcrRegion> for PyOcrRegion {
    fn from(r: OcrRegion) -> Self {
        Self {
            bbox: r.bbox,
            text: r.text,
            confidence: r.confidence,
            polygon: r.polygon,
        }
    }
}

#[pymethods]
impl PyOcrRegion {
    fn __repr__(&self) -> String {
        format!(
            "OcrRegion(text={:?}, confidence={:.3}, bbox={:?})",
            self.text, self.confidence, self.bbox
        )
    }
}

#[pyclass(name = "NebulaOcr")]
pub struct PyNebulaOcr {
    engine: NebulaOcrEngine,
}

#[pymethods]
impl PyNebulaOcr {
    #[new]
    #[pyo3(signature = (*, model_dir=None, variant=None, device=None, unclip_ratio=None, intra_threads=None, rec_batch_size=None))]
    fn new(
        model_dir: Option<String>,
        variant: Option<String>,
        device: Option<String>,
        unclip_ratio: Option<f32>,
        intra_threads: Option<usize>,
        rec_batch_size: Option<usize>,
    ) -> PyResult<Self> {
        let variant_parsed = match variant.as_deref() {
            Some(v) => Some(v.parse::<ModelVariant>().map_err(PyValueError::new_err)?),
            None => None,
        };
        let mut cfg = match model_dir {
            Some(dir) => NebulaOcrConfig::for_variant(variant_parsed.unwrap_or_default(), dir),
            None => NebulaOcrConfig::from_env(variant_parsed)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        };
        if let Some(dev) = device {
            cfg.device = dev.parse::<Device>().map_err(PyValueError::new_err)?;
        }
        if let Some(u) = unclip_ratio {
            cfg.unclip_ratio = u;
        }
        if let Some(t) = intra_threads {
            cfg.intra_threads = Some(t);
        }
        if let Some(bs) = rec_batch_size {
            cfg.rec_batch_size = bs;
        }
        let engine =
            NebulaOcrEngine::new(cfg).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { engine })
    }

    /// Recognize text regions from encoded image bytes (PNG, JPEG, WebP, etc.).
    #[pyo3(signature = (image_bytes, lang="en"))]
    fn recognize_page(
        &self,
        py: Python<'_>,
        image_bytes: &[u8],
        lang: &str,
    ) -> PyResult<Vec<PyOcrRegion>> {
        let bytes = image_bytes.to_vec();
        let lang_owned = lang.to_owned();
        let regions = py
            .detach(|| self.engine.recognize_bytes(&bytes, &lang_owned))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(regions.into_iter().map(Into::into).collect())
    }

    /// Recognize text regions from raw RGB24 bytes.
    #[pyo3(signature = (rgb_bytes, width, height, lang="en"))]
    fn recognize_rgb(
        &self,
        py: Python<'_>,
        rgb_bytes: &[u8],
        width: u32,
        height: u32,
        lang: &str,
    ) -> PyResult<Vec<PyOcrRegion>> {
        let bytes = rgb_bytes.to_vec();
        let lang_owned = lang.to_owned();
        let regions = py
            .detach(|| self.engine.recognize_rgb(&bytes, width, height, &lang_owned))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(regions.into_iter().map(Into::into).collect())
    }
}

/// Top-level convenience function using the process-global NebulaOcr engine.
#[pyfunction]
#[pyo3(signature = (image_bytes, lang="en"))]
fn recognize_page(
    py: Python<'_>,
    image_bytes: &[u8],
    lang: &str,
) -> PyResult<Vec<PyOcrRegion>> {
    let bytes = image_bytes.to_vec();
    let lang_owned = lang.to_owned();
    let regions = py
        .detach(|| nebula_ocr_core::recognize_page(ImageInput::Encoded(&bytes), &lang_owned))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(regions.into_iter().map(Into::into).collect())
}

#[pymodule]
fn nebula_ocr(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOcrRegion>()?;
    m.add_class::<PyNebulaOcr>()?;
    m.add_function(wrap_pyfunction!(recognize_page, m)?)?;
    Ok(())
}

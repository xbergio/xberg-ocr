"""Hugging Face AutoModel wrapper for NebulaOCR prod_v1.

Usage:
    from transformers import AutoModel
    model = AutoModel.from_pretrained("./prod_v1", trust_remote_code=True)
    markdown = model.ocr("page.png")
    result   = model.parse("page.png")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

try:
    from .configuration_nebula_ocr import NebulaOCRConfig
    from .nebula_ocr import NebulaOCR
except ImportError:
    from configuration_nebula_ocr import NebulaOCRConfig
    from nebula_ocr import NebulaOCR

try:
    from transformers import PreTrainedModel
except ImportError:  # Allow direct import without transformers installed
    class PreTrainedModel:  # type: ignore[no-redef]
        config_class = NebulaOCRConfig
        def __init__(self, config: NebulaOCRConfig):
            self.config = config


class NebulaOCRModel(PreTrainedModel):
    """Unified 1-Core CPU INT8 ONNX Document OCR model exposed via AutoModel."""

    config_class = NebulaOCRConfig

    def __init__(self, config: NebulaOCRConfig, model_dir: str | Path | None = None):
        super().__init__(config)
        resolved_dir = Path(model_dir) if model_dir is not None else Path(__file__).resolve().parent
        self.engine = NebulaOCR(
            model_dir=resolved_dir,
            threads=int(getattr(config, "intra_op_num_threads", 1)),
            fast_en=bool(getattr(config, "fast_en", False)),
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *model_args: Any,
        config: NebulaOCRConfig | None = None,
        threads: int | None = None,
        fast_en: bool | None = None,
        **kwargs: Any,
    ) -> "NebulaOCRModel":
        local_path = Path(pretrained_model_name_or_path)
        if not local_path.exists():
            from huggingface_hub import snapshot_download
            local_path = Path(
                snapshot_download(
                    repo_id=str(pretrained_model_name_or_path),
                    revision=kwargs.get("revision"),
                    token=kwargs.get("token"),
                    cache_dir=kwargs.get("cache_dir"),
                )
            )

        if config is None:
            cfg_file = local_path / "config.json"
            if cfg_file.exists():
                import json
                cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
                config = NebulaOCRConfig(**cfg_data)
            else:
                config = NebulaOCRConfig()

        if threads is not None:
            config.intra_op_num_threads = threads
        if fast_en is not None:
            config.fast_en = fast_en
        return cls(config=config, model_dir=local_path)

    def parse(self, image: str | Path | Image.Image, **kwargs: Any) -> dict[str, Any]:
        return self.engine.parse(image, **kwargs)

    def ocr(self, image: str | Path | Image.Image, **kwargs: Any) -> str:
        return self.engine.ocr(image, **kwargs)

    def detect_page(self, image: str | Path | Image.Image, **kwargs: Any) -> dict[str, Any]:
        return self.engine.detect_page(image, **kwargs)

    def recognize_line(self, image: str | Path | Image.Image, **kwargs: Any) -> dict[str, Any]:
        return self.engine.recognize_line(image, **kwargs)

    def parse_table(self, image: str | Path | Image.Image) -> dict[str, Any]:
        return self.engine.parse_table(image)

    def parse_chart(self, image: str | Path | Image.Image) -> dict[str, Any]:
        return self.engine.parse_chart(image)

    def parse_math(self, image: str | Path | Image.Image) -> dict[str, Any]:
        return self.engine.parse_math(image)

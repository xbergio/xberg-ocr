"""Hugging Face AutoConfig definition for NebulaOCR prod_v1."""

from __future__ import annotations

try:
    from transformers import PretrainedConfig
except ImportError:  # Allow importing without transformers installed
    class PretrainedConfig:  # type: ignore[no-redef]
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)


class NebulaOCRConfig(PretrainedConfig):
    model_type = "nebula_ocr"

    def __init__(
        self,
        version: str = "prod_v1",
        intra_op_num_threads: int = 1,
        inter_op_num_threads: int = 1,
        fast_en: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.version = version
        self.intra_op_num_threads = intra_op_num_threads
        self.inter_op_num_threads = inter_op_num_threads
        self.fast_en = fast_en

"""Automated Hugging Face Hub publisher for MIEU-M1-Nano and MIEU-M1-Mini."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any


def build_hf_model_card(
    model_name: str,
    backbone: str,
    params_str: str,
    eval_summary: dict[str, Any] | None = None,
) -> str:
    """Generate structured Hugging Face README.md model card for MIEU variants."""
    eval_block = json.dumps(eval_summary, indent=2) if eval_summary else "{}"
    return f"""---
license: apache-2.0
library_name: transformers
tags:
  - mieu
  - agent-memory
  - bi-temporal
  - onnx
  - gguf
---

# {model_name}

**{model_name}** is part of the **MIEU** open-weight bi-temporal agent memory model family.

## Model Details
- **Model Family**: MIEU
- **Model Variant**: {model_name}
- **Backbone**: `{backbone}`
- **Parameters**: {params_str}
- **License**: Apache-2.0

## Export Formats
- Root: Native Hugging Face weights (`model.safetensors`, `config.json`, tokenizer)
- `fp32/`: Full-precision weights
- `fp16/`: Half-precision weights
- `onnx-int8/`: ONNX FP32 & INT8 quantized graphs (`MIEU-M1-Nano`)
- `gguf/`: GGUF `Q4_K_M` and `Q8_0` (`MIEU-M1-Mini`)
- `evaluation/` & `logs/`: Benchmark reports and training history

## Evaluation Summary
```json
{eval_block}
```
"""


def upload_folder_with_retry(
    api: Any,
    folder_path: Path,
    repo_id: str,
    path_in_repo: str = ".",
    max_retries: int = 3,
) -> None:
    for attempt in range(1, max_retries + 1):
        try:
            api.upload_folder(
                folder_path=str(folder_path),
                repo_id=repo_id,
                path_in_repo=path_in_repo,
                repo_type="model",
            )
            return
        except Exception as exc:
            if attempt == max_retries:

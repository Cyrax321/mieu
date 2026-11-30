"""Multi-format exporter for MIEU-M1-Nano (FP32, FP16, ONNX/INT8) & MIEU-M1-Mini (FP32, FP16, GGUF)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from deployment.export_onnx import export_memgate_to_onnx


def export_mieu_m1_nano_variants(
    checkpoint_dir: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    """Export MIEU-M1-Nano native HF root + FP32, FP16, ONNX FP32, and ONNX INT8."""
    from mieu.memgate import MemGateModel

    out_root = Path(output_root)
    fp32_dir = out_root / "fp32"
    fp16_dir = out_root / "fp16"
    onnx_dir = out_root / "onnx-int8"
    fp32_dir.mkdir(parents=True, exist_ok=True)

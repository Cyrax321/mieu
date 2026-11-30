"""Export MIEU-M1-Nano Stage 1a (encode), 1.5 (conflict), and 1b (state_gate) to ONNX + INT8."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from mieu.memgate import (
    MemGateModel,
    ONNXMemGate,
    ONNXMemGateConflictWrapper,
    ONNXMemGateEncodeWrapper,
    ONNXMemGateStateWrapper,
)


def export_memgate_to_onnx(
    model: MemGateModel,
    output_dir: str | Path,
    seq_len: int = 128,
    quantize_int8: bool = True,
) -> dict[str, float]:
    """Export encode, conflict, and state_gate ONNX graphs (FP32 + INT8)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    encode_wrapper = ONNXMemGateEncodeWrapper(model)
    conflict_wrapper = ONNXMemGateConflictWrapper(model)
    state_wrapper = ONNXMemGateStateWrapper(model)

    dummy_ids = torch.randint(0, 100, (1, seq_len), dtype=torch.long)
    dummy_mask = torch.ones((1, seq_len), dtype=torch.long)
    dummy_state = torch.tensor([[0.5, 0.8, 0.1, 0.2]], dtype=torch.float32)

    with torch.inference_mode():
        pt_logit, pt_emb = encode_wrapper(dummy_ids, dummy_mask)
        pt_prob = torch.sigmoid(pt_logit).numpy()
        pt_emb_np = pt_emb.numpy()
        pt_conf_prob = torch.sigmoid(conflict_wrapper(dummy_ids, dummy_mask)).numpy()

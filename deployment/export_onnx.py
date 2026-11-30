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
        pt_state_prob = torch.sigmoid(state_wrapper(dummy_state)).numpy()

    enc_path = out_dir / "mieu_m1_nano_encode_fp32.onnx"
    conf_path = out_dir / "mieu_m1_nano_conflict_fp32.onnx"
    state_path = out_dir / "mieu_m1_nano_state_gate.onnx"

    dynamic_axes = {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}}
    torch.onnx.export(
        encode_wrapper,
        (dummy_ids, dummy_mask),
        str(enc_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["admission_logit", "embedding"],
        dynamic_axes={**dynamic_axes, "admission_logit": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
    )
    torch.onnx.export(
        conflict_wrapper,
        (dummy_ids, dummy_mask),
        str(conf_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["conflict_logit"],
        dynamic_axes={**dynamic_axes, "conflict_logit": {0: "batch"}},
        opset_version=17,
    )
    torch.onnx.export(
        state_wrapper,
        (dummy_state,),
        str(state_path),
        input_names=["state_features"],
        output_names=["write_logit"],
        dynamic_axes={"state_features": {0: "batch"}, "write_logit": {0: "batch"}},
        opset_version=17,
    )

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        enc_int8 = out_dir / "mieu_m1_nano_encode_int8.onnx"
        conf_int8 = out_dir / "mieu_m1_nano_conflict_int8.onnx"
        quantize_dynamic(str(enc_path), str(enc_int8), weight_type=QuantType.QInt8)
        quantize_dynamic(str(conf_path), str(conf_int8), weight_type=QuantType.QInt8)
        enc_target, conf_target = enc_int8, conf_int8
    else:

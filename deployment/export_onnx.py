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
        enc_target, conf_target = enc_path, conf_path

    ort_gate = ONNXMemGate(enc_target, conf_target, state_path)
    for _ in range(3):
        ort_gate.predict(dummy_ids.numpy(), dummy_mask.numpy())
        ort_gate.predict_conflict(dummy_ids.numpy(), dummy_mask.numpy())
        ort_gate.predict_state_change(dummy_state.numpy())

    latencies = []
    ort_prob, ort_emb, ort_conf, ort_state = None, None, None, None
    for _ in range(20):
        t0 = time.perf_counter()
        ort_prob, _, ort_emb = ort_gate.predict(dummy_ids.numpy(), dummy_mask.numpy())
        ort_conf = ort_gate.predict_conflict(dummy_ids.numpy(), dummy_mask.numpy())
        ort_state = ort_gate.predict_state_change(dummy_state.numpy())
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "encode_size_mb": enc_target.stat().st_size / (1024 * 1024),
        "conflict_size_mb": conf_target.stat().st_size / (1024 * 1024),
        "state_gate_size_kb": state_path.stat().st_size / 1024.0,
        "prob_max_abs_diff": float(np.max(np.abs(pt_prob - ort_prob))),
        "conflict_max_abs_diff": float(np.max(np.abs(pt_conf_prob - ort_conf))),
        "state_max_abs_diff": float(np.max(np.abs(pt_state_prob - ort_state))),
        "embedding_cosine_sim": float(np.sum(pt_emb_np[0] * ort_emb[0])),
        "cpu_p50_ms": float(np.percentile(latencies, 50)),
        "cpu_p95_ms": float(np.percentile(latencies, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MIEU-M1-Nano to ONNX INT8")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/memgate-149m/best")
    parser.add_argument("--output-dir", type=str, default="outputs/mieu_m1_nano_onnx")
    parser.add_argument("--no-int8", action="store_true")
    args = parser.parse_args()

    model = MemGateModel.from_pretrained(args.checkpoint, map_location="cpu")
    stats = export_memgate_to_onnx(model, args.output_dir, quantize_int8=not args.no_int8)
    print("[export_onnx] Verification:", stats)


if __name__ == "__main__":
    main()

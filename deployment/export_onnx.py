"""Export MIEU-M1-Nano Stage 1a (encode), 1.5 (conflict), and 1b (state_gate) to ONNX + INT8."""

from __future__ import annotations

import argparse
import inspect
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from mieu.memgate import (
    MemGateModel,
    ONNXMemGate,
    ONNXMemGateConflictWrapper,
    ONNXMemGateEncodeWrapper,
    ONNXMemGateStateWrapper,
)


@contextmanager
def _eager_encoder_attention(model: MemGateModel) -> Iterator[None]:
    """Temporarily use eager encoder attention so ONNX tracing avoids unpadding/aten::index."""
    encoder = getattr(model, "encoder", None)
    enc_cfg = getattr(encoder, "config", None)
    prev_attn = (
        getattr(enc_cfg, "_attn_implementation", None)
        or getattr(enc_cfg, "attn_implementation", None)
        or getattr(getattr(model, "config", None), "attn_implementation", None)
    )
    switched_dynamic = False
    replaced_encoder = False
    orig_encoder = encoder

    if encoder is not None and prev_attn not in (None, "eager"):
        backbone = getattr(getattr(model, "config", None), "backbone", None)
        is_modernbert = "ModernBert" in type(encoder).__name__
        if hasattr(encoder, "set_attn_implementation") and not is_modernbert:
            try:
                encoder.set_attn_implementation("eager")
                if getattr(getattr(encoder, "config", None), "_attn_implementation", None) == "eager":
                    switched_dynamic = True
            except Exception:
                switched_dynamic = False

        if not switched_dynamic and backbone:
            try:
                from transformers import AutoModel

                eager_enc = AutoModel.from_pretrained(
                    backbone,
                    attn_implementation="eager",
                    torch_dtype=torch.float32,
                )
                eager_enc.load_state_dict(encoder.state_dict(), strict=True)
                eager_enc.eval()
                model.encoder = eager_enc
                replaced_encoder = True
            except Exception as exc:
                print(f"[export_onnx] Could not reload {backbone} with eager attention ({exc}); continuing as-is")
    try:
        yield
    finally:
        if replaced_encoder and orig_encoder is not None:
            model.encoder = orig_encoder
        elif switched_dynamic and prev_attn is not None and orig_encoder is not None:
            try:
                orig_encoder.set_attn_implementation(prev_attn)
            except Exception:
                pass


def _export_onnx_graph(
    wrapper: torch.nn.Module,
    inputs: tuple[torch.Tensor, ...],
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    parity_fn: Any | None = None,
) -> None:
    """Export wrapper in eval mode; prefer legacy TorchScript ONNX and verify parity."""
    wrapper.eval()
    supports_dynamo = "dynamo" in inspect.signature(torch.onnx.export).parameters
    kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
    }
    if not supports_dynamo:
        torch.onnx.export(wrapper, inputs, str(out_path), opset_version=17, **kwargs)
        return

    try:
        torch.onnx.export(wrapper, inputs, str(out_path), opset_version=17, dynamo=False, **kwargs)
        if parity_fn is not None:
            parity_fn(out_path)
    except Exception as exc:
        print(f"[export_onnx] Legacy dynamo=False export failed check for {out_path.name} ({exc}); retrying dynamo=True @ opset 18")
        torch.onnx.export(wrapper, inputs, str(out_path), opset_version=18, dynamo=True, **kwargs)
        if parity_fn is not None:
            try:
                parity_fn(out_path)
            except Exception as exc2:
                print(f"[export_onnx] WARNING: {out_path.name} FP32 parity check after dynamo=True: {exc2}")


def _verify_ort_loadable(onnx_path: Path) -> None:
    """Verify ONNX Runtime can load the serialized graph without SSA or schema errors."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _quantize_int8_safe(
    fp32_path: Path,
    int8_path: Path,
    parity_fn: Any | None = None,
) -> Path:
    """Pre-process and dynamically quantize an ONNX model to INT8, verifying ORT loadability and parity."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    prep_path = fp32_path.with_name(f"{fp32_path.stem}_prep.onnx")
    quant_src = fp32_path
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        for skip_sym in (False, True):
            try:
                quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=skip_sym)
                if prep_path.exists():
                    quant_src = prep_path
                    break
            except Exception:
                continue
    except ImportError:
        pass

    attempts: list[tuple[Path, list[str] | None]] = [
        (quant_src, None),
        (fp32_path, ["MatMul", "Gemm"]),
    ]
    if quant_src != fp32_path:
        attempts.insert(1, (quant_src, ["MatMul", "Gemm"]))

    last_exc: Exception | None = None
    try:
        for src, op_types in attempts:
            if int8_path.exists():
                int8_path.unlink()
            try:
                quantize_dynamic(
                    str(src),
                    str(int8_path),
                    op_types_to_quantize=op_types,
                    weight_type=QuantType.QInt8,
                )
                _verify_ort_loadable(int8_path)
                if parity_fn is not None:
                    parity_fn(int8_path)
                return int8_path
            except Exception as exc:
                last_exc = exc
                if int8_path.exists():
                    int8_path.unlink()
    finally:
        if prep_path.exists():
            prep_path.unlink()
        prep_data = Path(f"{prep_path}.data")
        if prep_data.exists():
            prep_data.unlink()

    print(f"[export_onnx] WARNING: INT8 quantization failed verification ({last_exc}); using FP32 {fp32_path.name}")
    return fp32_path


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

    encode_wrapper = ONNXMemGateEncodeWrapper(model).eval()
    conflict_wrapper = ONNXMemGateConflictWrapper(model).eval()
    state_wrapper = ONNXMemGateStateWrapper(model).eval()

    vocab_hi = int(getattr(getattr(getattr(model, "encoder", None), "config", None), "vocab_size", 100) or 100)
    vocab_lo = 100 if vocab_hi > 1000 else 0
    dummy_ids = torch.randint(vocab_lo, min(vocab_hi, 2000), (1, seq_len), dtype=torch.long)
    dummy_mask = torch.ones((1, seq_len), dtype=torch.long)
    dummy_state = torch.tensor([[0.5, 0.8, 0.1, 0.2]], dtype=torch.float32)

    enc_path = out_dir / "mieu_m1_nano_encode_fp32.onnx"
    conf_path = out_dir / "mieu_m1_nano_conflict_fp32.onnx"
    state_path = out_dir / "mieu_m1_nano_state_gate.onnx"

    def _check_encode_parity(cand_path: Path) -> None:
        g = ONNXMemGate(cand_path)
        prob, _, emb = g.predict(dummy_ids.numpy(), dummy_mask.numpy())
        p_diff = float(np.max(np.abs(pt_prob - prob)))
        cos_sim = float(np.sum(pt_emb_np[0] * emb[0]))
        if cos_sim < 0.95 or p_diff > 0.15:
            raise ValueError(f"ONNX encode parity drift: cos_sim={cos_sim:.4f}, prob_diff={p_diff:.4f}")

    def _check_conflict_parity(cand_path: Path) -> None:
        g = ONNXMemGate(enc_path, cand_path)
        c_prob = g.predict_conflict(dummy_ids.numpy(), dummy_mask.numpy())
        c_diff = float(np.max(np.abs(pt_conf_prob - c_prob)))
        if c_diff > 0.15:
            raise ValueError(f"ONNX conflict parity drift: prob_diff={c_diff:.4f}")

    dynamic_axes = {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}}
    with _eager_encoder_attention(model):
        with torch.inference_mode():
            pt_logit, pt_emb = encode_wrapper(dummy_ids, dummy_mask)
            pt_prob = torch.sigmoid(pt_logit).numpy()
            pt_emb_np = pt_emb.numpy()
            pt_conf_prob = torch.sigmoid(conflict_wrapper(dummy_ids, dummy_mask)).numpy()
            pt_state_prob = torch.sigmoid(state_wrapper(dummy_state)).numpy()

        _export_onnx_graph(
            encode_wrapper,
            (dummy_ids, dummy_mask),
            enc_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["admission_logit", "embedding"],
            dynamic_axes={**dynamic_axes, "admission_logit": {0: "batch"}, "embedding": {0: "batch"}},
            parity_fn=_check_encode_parity,
        )
        _export_onnx_graph(
            conflict_wrapper,
            (dummy_ids, dummy_mask),
            conf_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["conflict_logit"],
            dynamic_axes={**dynamic_axes, "conflict_logit": {0: "batch"}},
            parity_fn=_check_conflict_parity,
        )
        _export_onnx_graph(
            state_wrapper,
            (dummy_state,),
            state_path,
            input_names=["state_features"],
            output_names=["write_logit"],
            dynamic_axes={"state_features": {0: "batch"}, "write_logit": {0: "batch"}},
        )

    if quantize_int8:
        enc_target = _quantize_int8_safe(enc_path, out_dir / "mieu_m1_nano_encode_int8.onnx", parity_fn=_check_encode_parity)
        conf_target = _quantize_int8_safe(conf_path, out_dir / "mieu_m1_nano_conflict_int8.onnx", parity_fn=_check_conflict_parity)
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

    model = MemGateModel.from_pretrained(args.checkpoint, map_location="cpu", attn_implementation="eager")
    stats = export_memgate_to_onnx(model, args.output_dir, quantize_int8=not args.no_int8)
    print("[export_onnx] Verification:", stats)


if __name__ == "__main__":
    main()

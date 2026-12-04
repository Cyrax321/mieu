"""Multi-format exporter for MIEU-M1-Nano (FP32, FP16, ONNX/INT8) & MIEU-M1-Mini (FP32, FP16, GGUF)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

# Pure PyTorch/ONNX export: prevent transformers from loading broken/unused TF/Flax backends.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("USE_TORCH", "1")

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
    fp16_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)

    model = MemGateModel.from_pretrained(checkpoint_dir, map_location="cpu")
    if hasattr(model.encoder, "save_pretrained"):
        model.encoder.save_pretrained(str(out_root))
    for tok_file in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "merges.txt"):
        src_tok = Path(checkpoint_dir) / tok_file
        if src_tok.exists():
            shutil.copy2(src_tok, out_root / tok_file)
    model.save_pretrained(out_root)
    (out_root / "calibrated_thresholds.json").write_text(
        json.dumps(
            {
                "salience_threshold": model.config.salience_threshold,
                "calibrated_threshold": model.config.calibrated_threshold,
                "conflict_threshold": model.config.conflict_threshold,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    model.float().save_pretrained(fp32_dir)
    model.half().save_pretrained(fp16_dir)
    model.float()

    onnx_stats = export_memgate_to_onnx(model, onnx_dir, quantize_int8=True)
    return {
        "variant": "MIEU-M1-Nano",
        "fp32_dir": str(fp32_dir),
        "fp16_dir": str(fp16_dir),
        "onnx_dir": str(onnx_dir),
        "onnx_stats": onnx_stats,
    }


def export_mieu_m1_mini_variants(
    checkpoint_dir: str | Path,
    output_root: str | Path,
    llama_cpp_dir: str | Path = "./llama.cpp",
) -> dict[str, Any]:
    """Export MIEU-M1-Mini native HF root + FP32, FP16, and GGUF (Q4_K_M, Q8_0)."""
    import torch
    from transformers import AutoModelForCausalLM
    from mieu.memcore import load_causal_tokenizer

    ckpt = Path(checkpoint_dir)
    out_root = Path(output_root)
    fp32_dir = out_root / "fp32"
    fp16_dir = out_root / "fp16"
    gguf_dir = out_root / "gguf"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    fp16_dir.mkdir(parents=True, exist_ok=True)
    gguf_dir.mkdir(parents=True, exist_ok=True)

    is_merged_hf = (
        (ckpt / "model.safetensors").exists()
        or (ckpt / "pytorch_model.bin").exists()
        or (ckpt / "model.safetensors.index.json").exists()
    )
    if is_merged_hf:
        base_model = AutoModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.float16)
    elif (ckpt / "adapter_config.json").exists():
        from peft import AutoPeftModelForCausalLM

        base_model = AutoPeftModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.float16).merge_and_unload()
    else:
        base_model = AutoModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.float16)

    tok = load_causal_tokenizer(ckpt)
    base_model.save_pretrained(str(out_root))
    tok.save_pretrained(str(out_root))
    base_model.save_pretrained(str(fp16_dir))
    tok.save_pretrained(str(fp16_dir))
    base_model.float().save_pretrained(str(fp32_dir))
    tok.save_pretrained(str(fp32_dir))
    # Free the 2.4 GB FP32 weights from CPU RAM before launching GGUF subprocesses
    del base_model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gguf_status: dict[str, Any] = {"exported": False, "files": [], "error": None}
    llama_dir = Path(llama_cpp_dir)
    convert_script = llama_dir / "convert_hf_to_gguf.py"
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"

    if not convert_script.exists():
        gguf_status["error"] = (
            f"llama.cpp conversion script not found at {convert_script}. "
            "Clone llama.cpp and build llama-quantize to enable GGUF export."
        )
    else:
        f16_gguf = gguf_dir / "MIEU-M1-Mini-f16.gguf"
        subprocess.run(
            ["python3", str(convert_script), str(fp16_dir), "--outfile", str(f16_gguf), "--outtype", "f16"],
            check=True,
        )
        gguf_status["files"].append(str(f16_gguf))
        if quant_bin.exists():
            for qtype in ("Q4_K_M", "Q8_0"):
                q_out = gguf_dir / f"MIEU-M1-Mini-{qtype}.gguf"
                subprocess.run([str(quant_bin), str(f16_gguf), str(q_out), qtype], check=True)
                gguf_status["files"].append(str(q_out))
            gguf_status["exported"] = True
        else:
            gguf_status["error"] = (
                f"llama-quantize binary missing at {quant_bin}; exported F16 GGUF only."
            )

    return {
        "variant": "MIEU-M1-Mini",
        "fp32_dir": str(fp32_dir),
        "fp16_dir": str(fp16_dir),
        "gguf_dir": str(gguf_dir),
        "gguf_status": gguf_status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export all MIEU deployment variants")
    parser.add_argument("--nano-checkpoint", type=str, default="checkpoints/memgate-149m/best")
    parser.add_argument("--mini-checkpoint", type=str, default="checkpoints/memcore-600m-dpo/final")
    parser.add_argument("--output-dir", type=str, default="outputs/mieu_release")
    parser.add_argument("--llama-cpp-dir", type=str, default="./llama.cpp")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}

    if Path(args.nano_checkpoint).exists():
        nano_info = export_mieu_m1_nano_variants(args.nano_checkpoint, out / "MIEU-M1-Nano")
        manifest["MIEU-M1-Nano"] = nano_info
        (out / "MIEU-M1-Nano" / "manifest.json").write_text(
            json.dumps({"MIEU-M1-Nano": nano_info}, indent=2), encoding="utf-8"
        )
        gc.collect()
    if Path(args.mini_checkpoint).exists():
        mini_info = export_mieu_m1_mini_variants(
            args.mini_checkpoint, out / "MIEU-M1-Mini", args.llama_cpp_dir
        )
        manifest["MIEU-M1-Mini"] = mini_info
        (out / "MIEU-M1-Mini" / "manifest.json").write_text(
            json.dumps({"MIEU-M1-Mini": mini_info}, indent=2), encoding="utf-8"
        )

    if Path("LICENSE").exists():
        shutil.copy2("LICENSE", out / "LICENSE")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

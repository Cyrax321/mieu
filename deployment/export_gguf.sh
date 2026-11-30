#!/usr/bin/env bash
# Merge LoRA adapter (if present) and export MIEU-M1-Mini to GGUF (Q8_0 & Q4_K_M) via llama.cpp.
set -euo pipefail

CKPT_DIR="${1:-checkpoints/memcore-600m-dpo/final}"
MERGED_DIR="${2:-outputs/mieu_m1_mini_merged}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-./llama.cpp}"

python3 - <<PY
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ckpt = Path("${CKPT_DIR}")
out = Path("${MERGED_DIR}")
out.mkdir(parents=True, exist_ok=True)

if (ckpt / "adapter_config.json").exists():
    from peft import AutoPeftModelForCausalLM
    print(f"Merging LoRA adapter from {ckpt} -> {out}")
    model = AutoPeftModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.float16)
    model = model.merge_and_unload()
else:
    print(f"Copying full model from {ckpt} -> {out}")
    model = AutoModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.float16)

tok = AutoTokenizer.from_pretrained(str(ckpt))
model.save_pretrained(str(out))
tok.save_pretrained(str(out))
PY

if [ ! -d "${LLAMA_CPP_DIR}" ]; then
  git clone --depth 1 https://github.com/ggerganov/llama.cpp "${LLAMA_CPP_DIR}"
fi

python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${MERGED_DIR}" --outfile outputs/MIEU-M1-Mini-f16.gguf --outtype f16
if [ -x "${LLAMA_CPP_DIR}/build/bin/llama-quantize" ]; then
  "${LLAMA_CPP_DIR}/build/bin/llama-quantize" outputs/MIEU-M1-Mini-f16.gguf outputs/MIEU-M1-Mini-Q4_K_M.gguf Q4_K_M
  "${LLAMA_CPP_DIR}/build/bin/llama-quantize" outputs/MIEU-M1-Mini-f16.gguf outputs/MIEU-M1-Mini-Q8_0.gguf Q8_0
fi
echo "GGUF export complete -> outputs/"

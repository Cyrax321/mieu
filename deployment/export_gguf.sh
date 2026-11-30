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

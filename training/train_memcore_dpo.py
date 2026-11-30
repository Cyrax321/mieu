"""Train MemCore-600M with Contrastive Bi-Temporal DPO + SFT Regularization (T4-safe)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from mieu.data.datasets import load_jsonl
from mieu.losses import dpo_with_sft_loss
from mieu.memcore import format_chat_messages
from mieu.schema import MemoryAtom


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dpo_model_and_ref(
    sft_checkpoint: str | Path,
    dpo_cfg: dict,
    dtype: torch.dtype,
    device: str,
):
    """Materialize pi_SFT before attaching fresh DPO LoRA so disable_adapter() == pi_SFT."""
    ckpt_path = Path(sft_checkpoint)
    has_adapter = (ckpt_path / "adapter_config.json").exists()

    if dpo_cfg.get("use_lora", False):
        from peft import AutoPeftModelForCausalLM, LoraConfig, get_peft_model

        if has_adapter:
            sft_peft = AutoPeftModelForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=dtype)
            base_sft = sft_peft.merge_and_unload()
        else:
            base_sft = AutoModelForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=dtype)

        dpo_lora_cfg = LoraConfig(
            r=dpo_cfg.get("lora_r", 16),
            lora_alpha=dpo_cfg.get("lora_alpha", 32),
            lora_dropout=dpo_cfg.get("lora_dropout", 0.05),
            target_modules=dpo_cfg.get(
                "lora_target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_sft, dpo_lora_cfg).to(device)
        return model, None

    if has_adapter:
        from peft import AutoPeftModelForCausalLM

        model = AutoPeftModelForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=dtype).merge_and_unload().to(device)
        ref_model = AutoPeftModelForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=dtype).merge_and_unload().to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=dtype).to(device)
        ref_model = AutoModelForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=dtype).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    return model, ref_model


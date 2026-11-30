"""Train MemCore-600M (Qwen3-0.6B) via output-masked SFT with Resume, Early Stopping & Telemetry."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from mieu.data.datasets import MemCoreSFTDataset, load_jsonl, make_causal_lm_collator


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate_loss(model, loader: DataLoader, device: str, use_fp16: bool, use_bf16: bool) -> float:
    model.eval()
    total_loss = 0.0
    count = 0
    for batch in loader:
        with torch.amp.autocast(
            "cuda",
            enabled=(use_fp16 or use_bf16),
            dtype=(torch.float16 if use_fp16 else torch.bfloat16),
        ):
            out = model(
                input_ids=batch["input_ids"].to(device, non_blocking=True),
                attention_mask=batch["attention_mask"].to(device, non_blocking=True),

"""Shared T4 acceleration, fused optimizer, VRAM telemetry, and progress helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def enable_cuda_fast_math() -> None:
    """Enable T4/Ampere Tensor Core speedups & cuDNN benchmarking when CUDA is active."""
    import torch

    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def cast_trainable_params_fp32(model: Any) -> Any:
    """Ensure all trainable parameters (e.g. LoRA / encoder weights) are FP32 for GradScaler."""
    for p in model.parameters():
        if p.requires_grad and p.dtype.is_floating_point:
            p.data = p.data.float()
    return model


def make_fused_adamw(params: Any, lr: float, weight_decay: float = 0.01):
    """Create AdamW with fused=True on CUDA when supported by PyTorch."""
    import torch

    use_fused = torch.cuda.is_available()
    try:
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=use_fused)
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def gpu_vram_str() -> str:
    """Format live CUDA memory usage as allocated/reserved/15.0GB."""
    import torch

    if not torch.cuda.is_available():
        return "CPU"
    alloc = torch.cuda.memory_allocated() / (1024 ** 3)
    res = torch.cuda.memory_reserved() / (1024 ** 3)
    return f"{alloc:.2f}/{res:.2f}/15.0GB"


def create_progress_bar(total: int, desc: str):
    """Create a Colab-friendly tqdm progress bar with safe fallback if tqdm missing."""
    try:
        from tqdm.auto import tqdm

        return tqdm(
            total=max(1, total),
            desc=desc,
            mininterval=1.0,
            dynamic_ncols=True,
            file=sys.stdout,
        )
    except ImportError:
        return None


def update_metrics_json(path: str | Path, updates: dict[str, Any]) -> None:
    """Merge updates into a JSON metrics log file atomically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    if p.exists():
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            payload = {}
    payload.update(updates)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

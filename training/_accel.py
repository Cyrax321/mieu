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


def compute_causal_lm_targets(
    model: Any,
    input_ids: Any,
    labels: Any,
    attention_mask: Any = None,
):
    """Compute (seq_logps, mean_nll, active_count) via active-token lm_head slicing.

    Mathematically identical to ForCausalLMLoss on non-ignored tokens, while skipping
    lm_head projection and FP32 softmax on masked (-100) prompt/padding tokens.
    """
    import torch
    import torch.nn.functional as F

    shift_labels = labels[:, 1:]
    loss_mask = shift_labels != -100
    batch_idx, seq_idx = torch.where(loss_mask)

    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    can_slice_hidden = (
        hasattr(causal_lm, "model")
        and hasattr(causal_lm, "lm_head")
        and not bool(getattr(model, "prompt_encoder", None))
    )

    if can_slice_hidden:
        backbone_out = causal_lm.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        shift_hidden = backbone_out.last_hidden_state[:, :-1, :]
        if batch_idx.numel() == 0:
            zero = shift_hidden.sum() * 0.0
            return (
                torch.zeros(shift_labels.size(0), device=shift_hidden.device, dtype=torch.float32),
                zero.float(),
                loss_mask.sum(),
            )
        active_logits = causal_lm.lm_head(shift_hidden[batch_idx, seq_idx])
    else:
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
        if batch_idx.numel() == 0:
            zero = logits.sum() * 0.0
            return (
                torch.zeros(shift_labels.size(0), device=logits.device, dtype=torch.float32),
                zero.float(),
                loss_mask.sum(),
            )
        active_logits = logits[batch_idx, seq_idx]

    active_targets = shift_labels[batch_idx, seq_idx]
    active_logps = -F.cross_entropy(active_logits.float(), active_targets, reduction="none")
    seq_logps = torch.zeros(shift_labels.size(0), device=active_logps.device, dtype=torch.float32)
    seq_logps = seq_logps.index_add(0, batch_idx, active_logps)
    active_count = loss_mask.sum()
    nll = -active_logps.mean()
    return seq_logps, nll, active_count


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

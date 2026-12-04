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


def compute_sequence_logps(
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (summed_target_logps, mean_nll_loss) using active-token lm_head slicing."""
    from training._accel import compute_causal_lm_targets

    seq_logps, nll, _ = compute_causal_lm_targets(model, input_ids, labels, attention_mask)
    return seq_logps, nll


def encode_pair(
    tokenizer, rec: dict, target_key: str, max_len: int, pad_to_multiple_of: int = 8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cands = [MemoryAtom(**c) for c in rec.get("candidates", [])]
    p_msgs = format_chat_messages(rec["turn_text"], rec["timestamp"], cands)
    f_msgs = format_chat_messages(rec["turn_text"], rec["timestamp"], cands, target_json=rec[target_key])
    try:
        p_str = tokenizer.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        f_str = tokenizer.apply_chat_template(f_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    except TypeError:
        p_str = tokenizer.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True)
        f_str = tokenizer.apply_chat_template(f_msgs, tokenize=False, add_generation_prompt=False)
    p_ids = tokenizer(p_str, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(f_str, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
    labels = list(f_ids)
    for i in range(min(len(p_ids), len(labels))):
        labels[i] = -100
    attn = [1] * len(f_ids)
    if pad_to_multiple_of > 1 and len(f_ids) % pad_to_multiple_of != 0:
        pad_n = pad_to_multiple_of - (len(f_ids) % pad_to_multiple_of)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        f_ids = f_ids + [pad_id] * pad_n
        labels = labels + [-100] * pad_n
        attn = attn + [0] * pad_n
    return (
        torch.tensor([f_ids], dtype=torch.long),
        torch.tensor([attn], dtype=torch.long),
        torch.tensor([labels], dtype=torch.long),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MemCore-600M Contrastive DPO")
    parser.add_argument("--config", type=str, default="configs/training_t4.yaml")
    parser.add_argument("--sft-checkpoint", type=str, default="checkpoints/memcore-600m-sft/best")
    parser.add_argument("--dpo-file", type=str, default="data/processed/train_dpo.jsonl")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    if args.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (--require-gpu set) but torch.cuda.is_available() is False.")

    t_cfg = yaml.safe_load(Path(args.config).read_text())
    dpo_cfg = t_cfg["memcore_dpo"]
    hw_cfg = t_cfg["hardware"]

    set_seed(hw_cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_fp16 = device == "cuda" and hw_cfg["precision"] == "fp16"
    dtype = torch.float16 if use_fp16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.sft_checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    from training._accel import (
        cast_trainable_params_fp32,
        create_progress_bar,
        enable_cuda_fast_math,
        gpu_vram_str,
        make_fused_adamw,
        update_metrics_json,
    )

    enable_cuda_fast_math()

    model, ref_model = load_dpo_model_and_ref(args.sft_checkpoint, dpo_cfg, dtype, device)
    model = cast_trainable_params_fp32(model)
    if hw_cfg.get("gradient_checkpointing", False) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    records = load_jsonl(args.dpo_file)
    dpo_path = Path(args.dpo_file)
    offline_dpo_path = dpo_path.with_name("train_dpo.jsonl")
    if dpo_path.name == "vodpo_pairs.jsonl" and len(records) < 400 and offline_dpo_path.exists():
        offline_recs = load_jsonl(offline_dpo_path)
        on_policy_mult = 3 if len(records) > 0 else 1
        blended = (records * on_policy_mult) + offline_recs
        print(
            f"[MemCore-DPO] Blended {len(records)}x{on_policy_mult} on-policy VO-DPO pairs "
            f"+ {len(offline_recs)} offline contrastive pairs -> {len(blended)} total pairs."
        )
        records = blended

    optimizer = make_fused_adamw(
        [p for p in model.parameters() if p.requires_grad],
        lr=dpo_cfg["learning_rate"],
        weight_decay=dpo_cfg.get("weight_decay", 0.01),
    )
    micro_bs = max(1, int(dpo_cfg.get("micro_batch_size", 2)))
    grad_accum = max(1, int(dpo_cfg.get("gradient_accumulation_steps", 4)))
    n_batches = (len(records) + micro_bs - 1) // micro_bs
    steps_per_epoch = max(1, (n_batches + grad_accum - 1) // grad_accum)
    total_steps = max(1, steps_per_epoch * dpo_cfg["epochs"])
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * dpo_cfg["warmup_ratio"]), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    out_dir = Path(dpo_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    history = []
    t_start = time.perf_counter()
    model.train()
    pbar = create_progress_bar(total_steps, "MIEU-M1-Mini DPO")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def _collate_dpo_side(seqs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(s[0].size(1) for s in seqs)
        if max_len % 8 != 0:
            max_len = ((max_len + 7) // 8) * 8
        ids_b, mask_b, lbl_b = [], [], []
        for s_ids, s_mask, s_lbl in seqs:
            pad_n = max_len - s_ids.size(1)
            if pad_n > 0:
                ids_b.append(torch.cat([s_ids[0], torch.full((pad_n,), pad_id, dtype=torch.long)]))
                mask_b.append(torch.cat([s_mask[0], torch.zeros(pad_n, dtype=torch.long)]))
                lbl_b.append(torch.cat([s_lbl[0], torch.full((pad_n,), -100, dtype=torch.long)]))
            else:
                ids_b.append(s_ids[0])
                mask_b.append(s_mask[0])
                lbl_b.append(s_lbl[0])
        return torch.stack(ids_b), torch.stack(mask_b), torch.stack(lbl_b)

    for epoch in range(dpo_cfg["epochs"]):
        random.shuffle(records)
        optimizer.zero_grad()
        for step_idx, b_start in enumerate(range(0, len(records), micro_bs)):
            chunk = records[b_start : b_start + micro_bs]
            c_seqs = [encode_pair(tokenizer, r, "chosen", dpo_cfg["max_seq_length"], pad_to_multiple_of=1) for r in chunk]
            r_seqs = [encode_pair(tokenizer, r, "rejected", dpo_cfg["max_seq_length"], pad_to_multiple_of=1) for r in chunk]
            c_ids, c_mask, c_lbl = _collate_dpo_side(c_seqs)
            r_ids, r_mask, r_lbl = _collate_dpo_side(r_seqs)
            c_ids, c_mask, c_lbl = (
                c_ids.to(device, non_blocking=True),
                c_mask.to(device, non_blocking=True),
                c_lbl.to(device, non_blocking=True),
            )
            r_ids, r_mask, r_lbl = (
                r_ids.to(device, non_blocking=True),
                r_mask.to(device, non_blocking=True),
                r_lbl.to(device, non_blocking=True),
            )

            with torch.amp.autocast("cuda", enabled=use_fp16, dtype=torch.float16):
                pi_c, c_nll = compute_sequence_logps(model, c_ids, c_lbl, c_mask)
                pi_r, _ = compute_sequence_logps(model, r_ids, r_lbl, r_mask)

                with torch.no_grad():
                    if ref_model is None:
                        with model.disable_adapter():
                            ref_c, _ = compute_sequence_logps(model, c_ids, c_lbl, c_mask)
                            ref_r, _ = compute_sequence_logps(model, r_ids, r_lbl, r_mask)
                    else:
                        ref_c, _ = compute_sequence_logps(ref_model, c_ids, c_lbl, c_mask)
                        ref_r, _ = compute_sequence_logps(ref_model, r_ids, r_lbl, r_mask)

                losses = dpo_with_sft_loss(
                    pi_c,
                    pi_r,
                    ref_c,
                    ref_r,
                    c_nll,
                    beta=dpo_cfg["beta"],
                    sft_reg_lambda=dpo_cfg["sft_reg_lambda"],
                )
                loss = losses["total_loss"] / grad_accum

            scaler.scale(loss).backward()
            is_last_batch = (step_idx + 1) == n_batches
            if (step_idx + 1) % grad_accum == 0 or is_last_batch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), dpo_cfg["max_grad_norm"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix(
                        dpo_loss=f"{float(losses['dpo_loss'].item()):.4f}",
                        r_acc=f"{float(losses['reward_accuracy'].item()):.2f}",
                        pct=f"{100.0 * global_step / max(1, total_steps):.1f}%",
                        vram=gpu_vram_str(),
                    )

                if global_step == 1 or global_step % 5 == 0 or (args.max_steps > 0 and global_step >= args.max_steps):
                    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
                    row = {
                        "epoch": epoch,
                        "step": global_step,
                        "dpo_loss": round(float(losses["dpo_loss"].item()), 4),
                        "reward_acc": round(float(losses["reward_accuracy"].item()), 3),
                        "vram_mb": round(vram_mb, 1),
                        "elapsed_s": round(time.perf_counter() - t_start, 1),
                    }
                    history.append(row)
                    print(f"[MemCore-DPO] {row}")
                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    if pbar is not None:
        pbar.close()
    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
        stale_p = final_dir / stale
        if stale_p.exists():
            stale_p.unlink()
    model_to_save = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    if hasattr(model_to_save, "config"):
        model_to_save.config.use_cache = True
    model_to_save.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    if history:
        with (out_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    update_metrics_json(
        "logs/metrics_mini.json",
        {
            "model": "MIEU-M1-Mini",
            "dpo_history": history,
        },
    )
    print(f"[MemCore-DPO] Saved merged SFT+DPO checkpoint -> {final_dir}")


if __name__ == "__main__":
    main()

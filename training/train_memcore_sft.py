"""Train MemCore-600M (Qwen3-0.6B) via output-masked SFT with Resume, Early Stopping & Telemetry."""

from __future__ import annotations

import argparse
import csv
import gc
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

from mieu.data.datasets import BucketedBatchSampler, MemCoreSFTDataset, load_jsonl, make_causal_lm_collator


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate_loss(model, loader: DataLoader, device: str, use_fp16: bool, use_bf16: bool) -> float:
    from training._accel import compute_causal_lm_targets

    if device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    model.eval()
    total_loss = 0.0
    count = 0
    for batch in loader:
        with torch.amp.autocast(
            "cuda",
            enabled=(use_fp16 or use_bf16),
            dtype=(torch.float16 if use_fp16 else torch.bfloat16),
        ):
            _, batch_loss, _ = compute_causal_lm_targets(
                model,
                batch["input_ids"].to(device, non_blocking=True),
                batch["labels"].to(device, non_blocking=True),
                batch["attention_mask"].to(device, non_blocking=True),
            )
        total_loss += float(batch_loss.item())
        del batch_loss
        count += 1
    model.train()
    if device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    return total_loss / max(1, count)


def _save_latest_checkpoint(
    out_dir: Path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    global_step: int,
    best_val_loss: float,
) -> None:
    latest_dir = out_dir / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
        },
        latest_dir / "trainer_state.pt",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MemCore-600M SFT")
    parser.add_argument("--config", type=str, default="configs/training_t4.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model.yaml")
    parser.add_argument("--train-file", type=str, default="data/processed/train_sft.jsonl")
    parser.add_argument("--val-file", type=str, default="data/processed/val_sft.jsonl")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument("--patience", type=int, default=4, help="Early stopping eval intervals")
    parser.add_argument("--require-gpu", action="store_true", help="Abort if CUDA GPU unavailable")
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    if args.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (--require-gpu set) but torch.cuda.is_available() is False.")

    t_cfg = yaml.safe_load(Path(args.config).read_text())
    m_cfg = yaml.safe_load(Path(args.model_config).read_text())
    core_cfg = m_cfg["memcore"]
    train_cfg = t_cfg["memcore_sft"]
    hw_cfg = t_cfg["hardware"]

    set_seed(hw_cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_fp16 = device == "cuda" and hw_cfg["precision"] == "fp16"
    use_bf16 = device == "cuda" and hw_cfg["precision"] == "bf16"
    model_dtype = torch.float16 if use_fp16 else (torch.bfloat16 if use_bf16 else torch.float32)
    pin_mem = device == "cuda"
    workers = 2 if device == "cuda" else 0

    tokenizer = AutoTokenizer.from_pretrained(core_cfg["backbone"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        core_cfg["backbone"],
        torch_dtype=model_dtype,
        attn_implementation=hw_cfg.get("attn_implementation", "sdpa"),
    )
    from training._accel import (
        cast_trainable_params_fp32,
        compute_causal_lm_targets,
        create_progress_bar,
        enable_cuda_fast_math,
        gpu_vram_str,
        make_fused_adamw,
        update_metrics_json,
    )

    enable_cuda_fast_math()

    use_grad_ckpt = bool(train_cfg.get("gradient_checkpointing", hw_cfg.get("gradient_checkpointing", False)))
    if use_grad_ckpt:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    else:
        model.config.use_cache = False

    if train_cfg.get("use_lora", False):
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=train_cfg["lora_r"],
            lora_alpha=train_cfg["lora_alpha"],
            lora_dropout=train_cfg["lora_dropout"],
            target_modules=train_cfg["lora_target_modules"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    model = cast_trainable_params_fp32(model).to(device)

    train_records = load_jsonl(args.train_file)
    val_records = load_jsonl(args.val_file)
    train_ds = MemCoreSFTDataset(train_records, tokenizer, train_cfg["max_seq_length"])
    val_ds = MemCoreSFTDataset(val_records, tokenizer, train_cfg["max_seq_length"])
    collator = make_causal_lm_collator(tokenizer.pad_token_id, pad_to_multiple_of=8)

    loader_kwargs = {"prefetch_factor": 4} if workers > 0 else {}
    train_sampler = BucketedBatchSampler(
        train_ds.lengths, batch_size=train_cfg["micro_batch_size"], seed=hw_cfg["seed"]
    )
    train_loader = DataLoader(
        train_ds, batch_sampler=train_sampler,
        collate_fn=collator, pin_memory=pin_mem, num_workers=workers,
        persistent_workers=(workers > 0), **loader_kwargs,
    )
    val_bs = min(4, max(1, int(train_cfg["micro_batch_size"])))
    val_sampler = BucketedBatchSampler(
        val_ds.lengths, batch_size=val_bs, seed=hw_cfg["seed"]
    )
    val_loader = DataLoader(
        val_ds, batch_sampler=val_sampler,
        collate_fn=collator, pin_memory=pin_mem, num_workers=workers,
        persistent_workers=(workers > 0), **loader_kwargs,
    )

    optimizer = make_fused_adamw(
        [p for p in model.parameters() if p.requires_grad],
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )
    grad_accum = train_cfg["gradient_accumulation_steps"]
    total_steps = max(1, (len(train_loader) // grad_accum) * train_cfg["epochs"])
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * train_cfg["warmup_ratio"]), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    out_dir = Path(train_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    start_epoch = 0
    global_step = 0
    no_improve_count = 0

    if args.resume_from_checkpoint and (Path(args.resume_from_checkpoint) / "trainer_state.pt").exists():
        state = torch.load(Path(args.resume_from_checkpoint) / "trainer_state.pt", map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"]
        global_step = state["global_step"]
        best_val_loss = state.get("best_val_loss", float("inf"))
        print(f"[MemCore-SFT] Resumed from {args.resume_from_checkpoint} at epoch={start_epoch}, step={global_step}")

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    stop_early = False
    model.train()
    pbar = create_progress_bar(total_steps, "MIEU-M1-Mini SFT")
    if pbar is not None and global_step > 0:
        pbar.update(global_step)

    save_steps = max(1, int(train_cfg.get("save_steps", train_cfg["eval_steps"])))
    steps_per_epoch = max(1, len(train_loader) // grad_accum)

    for epoch in range(start_epoch, train_cfg["epochs"]):
        if global_step >= total_steps:
            break
        optimizer.zero_grad()
        skip_batches = (
            max(0, global_step - epoch * steps_per_epoch) * grad_accum
            if epoch == start_epoch and global_step > 0
            else 0
        )
        for step, batch in enumerate(train_loader):
            if step < skip_batches:
                continue
            with torch.amp.autocast(
                "cuda",
                enabled=(use_fp16 or use_bf16),
                dtype=(torch.float16 if use_fp16 else torch.bfloat16),
            ):
                _, raw_loss, _ = compute_causal_lm_targets(
                    model,
                    batch["input_ids"].to(device, non_blocking=True),
                    batch["labels"].to(device, non_blocking=True),
                    batch["attention_mask"].to(device, non_blocking=True),
                )
                loss = raw_loss / grad_accum

            scaler.scale(loss).backward()
            step_loss = float(raw_loss.item())
            del raw_loss, loss
            if (step + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["max_grad_norm"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                step_lr = float(scheduler.get_last_lr()[0])
                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix(
                        loss=f"{step_loss:.4f}",
                        lr=f"{step_lr:.2e}",
                        pct=f"{100.0 * global_step / max(1, total_steps):.1f}%",
                        vram=gpu_vram_str(),
                    )

                if global_step == 1 or global_step % 10 == 0 or (args.max_steps > 0 and global_step >= args.max_steps):
                    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
                    elapsed = time.perf_counter() - t_start
                    row = {
                        "epoch": epoch,
                        "step": global_step,
                        "train_loss": round(step_loss, 4),
                        "val_loss": None,
                        "lr": round(float(scheduler.get_last_lr()[0]), 8),
                        "vram_mb": round(vram_mb, 1),
                        "elapsed_s": round(elapsed, 1),
                    }
                    history.append(row)
                    print(f"[MemCore-SFT] {row}")

                do_eval = (
                    global_step % train_cfg["eval_steps"] == 0
                    or (args.max_steps > 0 and global_step >= args.max_steps)
                    or global_step >= total_steps
                )
                do_save = (global_step % save_steps == 0) or do_eval

                if do_save:
                    _save_latest_checkpoint(
                        out_dir, model, optimizer, scheduler, scaler,
                        epoch, global_step, best_val_loss,
                    )

                if do_eval:
                    val_loss = evaluate_loss(model, val_loader, device, use_fp16, use_bf16)
                    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
                    history.append({
                        "epoch": epoch,
                        "step": global_step,
                        "train_loss": None,
                        "val_loss": round(val_loss, 4),
                        "lr": round(float(scheduler.get_last_lr()[0]), 8),
                        "vram_mb": round(vram_mb, 1),
                        "elapsed_s": round(time.perf_counter() - t_start, 1),
                    })
                    print(f"[MemCore-SFT Eval] step={global_step} val_loss={val_loss:.4f}")

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        no_improve_count = 0
                        model.save_pretrained(out_dir / "best")
                        tokenizer.save_pretrained(out_dir / "best")
                        _save_latest_checkpoint(
                            out_dir, model, optimizer, scheduler, scaler,
                            epoch, global_step, best_val_loss,
                        )
                    else:
                        no_improve_count += 1

                    if no_improve_count >= args.patience:
                        print(f"[MemCore-SFT] Early stopping triggered at step={global_step}")
                        stop_early = True
                        break

                if global_step >= total_steps or (args.max_steps > 0 and global_step >= args.max_steps):
                    break
        if stop_early or global_step >= total_steps or (args.max_steps > 0 and global_step >= args.max_steps):
            break

    if pbar is not None:
        pbar.close()
    model.save_pretrained(out_dir / "final")
    tokenizer.save_pretrained(out_dir / "final")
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
            "sft_history": history,
            "sft_best_val_loss": None if best_val_loss == float("inf") else round(best_val_loss, 4),
        },
    )
    print(f"[MemCore-SFT] Complete. Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()

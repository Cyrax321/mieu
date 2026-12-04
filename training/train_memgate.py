"""Train MIEU-M1-Nano (MemGate-149M v2) via Two-Phase Training with Resume & Telemetry."""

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
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from mieu.data.datasets import MemGateDataset, load_jsonl, make_memgate_collator
from mieu.losses import AsymmetricFocalLoss, MemGateMultiTaskLoss
from mieu.memgate import MemGateConfig, MemGateModel
from mieu.schema import format_gate_input


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calibrate_admission_threshold(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    target_recall: float = 0.97,
) -> tuple[float, dict[str, float]]:
    """Select highest threshold tau* achieving >= target_recall (maximizing NOOP skip rate)."""
    probs = np.asarray(val_probs, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)
    total_pos = int(labels.sum())
    if total_pos == 0 or len(probs) == 0:
        return 0.50, {"recall": 0.0, "precision": 0.0, "skip_rate": 0.0}

    candidates = np.unique(np.concatenate([probs, [0.0, 0.5, 1.0]]))
    best_tau = 0.0
    best_metrics = {"recall": 1.0, "precision": float(total_pos / len(probs)), "skip_rate": 0.0}

    for tau in np.sort(candidates)[::-1]:
        preds = (probs >= tau).astype(np.int64)
        tp = int(((preds == 1) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        recall = tp / total_pos
        if recall >= target_recall:
            best_tau = float(tau)
            precision = tp / max(1, tp + fp)
            skip_rate = float((preds == 0).sum() / len(probs))
            best_metrics = {"recall": recall, "precision": precision, "skip_rate": skip_rate}
            break

    return best_tau, best_metrics


@torch.inference_mode()
def precompute_teacher_cls(
    model: MemGateModel,
    loader: DataLoader,
    device: str,
    use_fp16: bool = True,
    cache_path: Path | None = None,
) -> torch.Tensor:
    """Precompute frozen pretrained 768-d CLS embeddings indexed by dataset row."""
    from training._accel import create_progress_bar, gpu_vram_str

    n_samples = len(loader.dataset)
    hidden_size = model.config.hidden_size
    if cache_path is not None and cache_path.exists():
        try:
            cached = torch.load(cache_path, map_location="cpu")
            if isinstance(cached, torch.Tensor) and tuple(cached.shape) == (n_samples, hidden_size):
                print(f"[MIEU-M1-Nano] Loaded cached teacher CLS embeddings -> {cache_path}")
                return cached
        except Exception:
            pass

    model.eval()
    teacher_cls = torch.zeros((n_samples, hidden_size), dtype=torch.float16)
    use_amp = str(device).startswith("cuda") and use_fp16
    pbar = create_progress_bar(len(loader), "Precomputing Teacher CLS")
    for batch in loader:
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            cls_emb = model.encode_pooled(
                batch["input_ids"].to(device, non_blocking=True),
                batch["attention_mask"].to(device, non_blocking=True),
            )
        teacher_cls[batch["indices"]] = cls_emb.half().cpu()
        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix(vram=gpu_vram_str())
    if pbar is not None:
        pbar.close()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(teacher_cls, cache_path)
    model.train()
    return teacher_cls


@torch.inference_mode()
def extract_phase_b_features(
    model: MemGateModel,
    records: list[dict[str, Any]],
    tokenizer: Any,
    device: str,
    max_length: int = 1024,
    batch_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract REAL [salience_logit, max_dense_sim, max_conflict_prob, sim_gap] from Phase-A model (batched)."""
    from training._accel import create_progress_bar, gpu_vram_str

    model.eval()
    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
    n = len(records)

    def _tok_batch(texts: list[str]):
        try:
            return tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                pad_to_multiple_of=8,
                return_tensors="pt",
            )
        except TypeError:
            return tokenizer(
                texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )

    turn_strs = [
        format_gate_input(rec["turn_text"], rec.get("timestamp", ""), prev_turns=rec.get("prev_turns"))
        for rec in records
    ]
    sal_logits_all: list[float] = []
    turn_embs_all: list[torch.Tensor] = []

    pbar = create_progress_bar(n, "Phase B Turns")
    for start in range(0, n, max(1, batch_size)):
        chunk_texts = turn_strs[start : start + max(1, batch_size)]
        enc = _tok_batch(chunk_texts)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            out = model(
                input_ids=enc["input_ids"].to(device, non_blocking=True),
                attention_mask=enc["attention_mask"].to(device, non_blocking=True),
            )
        sal_logits_all.extend(float(v) for v in out["salience_logit"].detach().float().cpu().tolist())
        turn_embs_all.extend(out["embedding"].detach().float().cpu())
        if pbar is not None:
            pbar.update(len(chunk_texts))
            pbar.set_postfix(vram=gpu_vram_str())
    if pbar is not None:
        pbar.close()

    # Flatten candidates & turn-candidate pairs across records that have candidates
    cand_texts_flat: list[str] = []
    pair_texts_flat: list[str] = []
    cand_slices: dict[int, tuple[int, int]] = {}
    for idx, rec in enumerate(records):
        cands = rec.get("candidates", [])
        if cands:
            start_idx = len(cand_texts_flat)
            c_strs = [
                f"{c.get('entity', '')} | {c.get('relation', '')} | {c.get('value', '')}"
                for c in cands[:5]
            ]
            cand_texts_flat.extend(c_strs)
            pair_texts_flat.extend(f"Turn: {turn_strs[idx]} [SEP] Candidate: {ct}" for ct in c_strs)
            cand_slices[idx] = (start_idx, len(cand_texts_flat))

    cand_embs_flat: list[torch.Tensor] = []
    conf_probs_flat: list[float] = []
    if cand_texts_flat:
        pbar_c = create_progress_bar(len(cand_texts_flat), "Phase B Candidates & Pairs")
        for start in range(0, len(cand_texts_flat), max(1, batch_size)):
            c_chunk = cand_texts_flat[start : start + max(1, batch_size)]
            p_chunk = pair_texts_flat[start : start + max(1, batch_size)]
            c_enc = _tok_batch(c_chunk)
            p_enc = _tok_batch(p_chunk)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                c_out = model(
                    input_ids=c_enc["input_ids"].to(device, non_blocking=True),
                    attention_mask=c_enc["attention_mask"].to(device, non_blocking=True),
                )
                p_pooled = model.encode_pooled(
                    p_enc["input_ids"].to(device, non_blocking=True),
                    p_enc["attention_mask"].to(device, non_blocking=True),
                )
                c_probs = torch.sigmoid(model.conflict_head(p_pooled).squeeze(-1))
            cand_embs_flat.extend(c_out["embedding"].detach().float().cpu())
            conf_probs_flat.extend(float(v) for v in c_probs.detach().float().cpu().tolist())
            if pbar_c is not None:
                pbar_c.update(len(c_chunk))
                pbar_c.set_postfix(vram=gpu_vram_str())
        if pbar_c is not None:
            pbar_c.close()

    feats: list[list[float]] = []
    sal_labels: list[float] = []
    sg_labels: list[float] = []
    for idx, rec in enumerate(records):
        sal_logit = sal_logits_all[idx]
        if idx in cand_slices:
            s_i, e_i = cand_slices[idx]
            c_stack = torch.stack(cand_embs_flat[s_i:e_i], dim=0)
            sims = torch.matmul(c_stack, turn_embs_all[idx]).tolist()
            sims_sorted = sorted(sims, reverse=True)
            max_sim = float(sims_sorted[0])
            sim_gap = float(sims_sorted[0] - sims_sorted[1]) if len(sims_sorted) > 1 else max_sim
            max_conf = float(max(conf_probs_flat[s_i:e_i]))
        else:
            max_sim = 0.0
            sim_gap = 0.0
            max_conf = 0.0

        feats.append([sal_logit, max_sim, max_conf, sim_gap])
        sal_labels.append(float(rec.get("salience_label", rec["is_write"])))
        sg_labels.append(float(rec.get("state_change_label", rec["is_write"])))

    return (
        torch.tensor(feats, dtype=torch.float32),
        torch.tensor(sal_labels, dtype=torch.float32),
        torch.tensor(sg_labels, dtype=torch.float32),
    )


def train_phase_b_state_gate(
    model: MemGateModel,
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    val_feats: torch.Tensor,
    val_labels: torch.Tensor,
    val_sal_labels: torch.Tensor,
    device: str,
    focal_alpha: float = 0.65,
    focal_gamma: float = 2.0,
    epochs: int = 15,
    lr: float = 1e-2,
) -> tuple[float, float, dict[str, float]]:
    """Freeze Phase-A parameters and train only state_gate_head on real extracted features."""
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("state_gate_head"))

    model.state_gate_head.train()
    opt = torch.optim.AdamW(model.state_gate_head.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = AsymmetricFocalLoss(alpha=focal_alpha, gamma=focal_gamma)
    ds = TensorDataset(train_feats, train_labels)
    loader = DataLoader(ds, batch_size=min(256, max(1, len(ds))), shuffle=True)

    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            logits = model.forward_state_gate(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.inference_mode():
        val_sal_probs = torch.sigmoid(val_feats[:, 0]).numpy()
        val_sg_probs = torch.sigmoid(model.forward_state_gate(val_feats.to(device))).cpu().numpy()

    sal_tau, sal_m = calibrate_admission_threshold(
        val_sal_probs, val_sal_labels.numpy(), target_recall=0.97
    )
    sg_tau, sg_m = calibrate_admission_threshold(
        val_sg_probs, val_labels.numpy(), target_recall=0.97
    )
    sg_preds = (val_sg_probs >= sg_tau).astype(np.int64)
    sg_y = val_labels.numpy().astype(np.int64)
    val_acc = float((sg_preds == sg_y).mean()) if len(sg_y) else 0.0
    p_val, r_val = sg_m["precision"], sg_m["recall"]
    sg_f1 = (2.0 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
    metrics = {
        "salience_threshold": sal_tau,
        "salience_skip_rate": sal_m["skip_rate"],
        "calibrated_threshold": sg_tau,
        "state_gate_recall": r_val,
        "state_gate_precision": p_val,
        "state_gate_f1": sg_f1,
        "val_accuracy": val_acc,
        "state_gate_skip_rate": sg_m["skip_rate"],
    }
    return sal_tau, sg_tau, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MIEU-M1-Nano (Two-Phase)")
    parser.add_argument("--config", type=str, default="configs/training_t4.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model.yaml")
    parser.add_argument("--train-file", type=str, default="data/processed/train_sft.jsonl")
    parser.add_argument("--val-file", type=str, default="data/processed/val_sft.jsonl")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument("--require-gpu", action="store_true", help="Abort instead of falling back to CPU")
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    if args.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (--require-gpu set) but torch.cuda.is_available() is False.")

    t_cfg = yaml.safe_load(Path(args.config).read_text())
    m_cfg = yaml.safe_load(Path(args.model_config).read_text())
    gate_cfg = m_cfg["memgate"]
    train_cfg = t_cfg["memgate_sft"]
    hw_cfg = t_cfg["hardware"]

    set_seed(hw_cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_fp16 = device == "cuda" and hw_cfg["precision"] == "fp16"
    use_bf16 = device == "cuda" and hw_cfg["precision"] == "bf16"
    pin_mem = device == "cuda"
    workers = 2 if device == "cuda" else 0

    tokenizer = AutoTokenizer.from_pretrained(gate_cfg["backbone"])
    train_records = load_jsonl(args.train_file)
    val_records = load_jsonl(args.val_file)

    train_ds = MemGateDataset(train_records, tokenizer, gate_cfg["max_seq_length"])
    collator = make_memgate_collator(tokenizer, gate_cfg["max_seq_length"], pad_to_multiple_of=8)

    precomp_loader = DataLoader(
        train_ds, batch_size=train_cfg["micro_batch_size"] * 4, shuffle=False,
        collate_fn=collator, pin_memory=pin_mem, num_workers=workers,
        persistent_workers=(workers > 0),
    )
    train_loader = DataLoader(
        train_ds, batch_size=train_cfg["micro_batch_size"], shuffle=True,
        collate_fn=collator, pin_memory=pin_mem, num_workers=workers,
        persistent_workers=(workers > 0),
    )

    from training._accel import (
        cast_trainable_params_fp32,
        create_progress_bar,
        enable_cuda_fast_math,
        gpu_vram_str,
        make_fused_adamw,
        update_metrics_json,
    )

    enable_cuda_fast_math()

    model = cast_trainable_params_fp32(
        MemGateModel(
            MemGateConfig(
                backbone=gate_cfg["backbone"],
                hidden_size=gate_cfg["hidden_size"],
                embedding_dim=gate_cfg["embedding_dim"],
                max_seq_length=gate_cfg["max_seq_length"],
                pooling_mode=gate_cfg.get("pooling_mode", "cls"),
                use_embedding_proj=gate_cfg.get("use_embedding_proj", True),
                use_conflict_reranker=gate_cfg.get("use_conflict_reranker", True),
                use_state_conditioned_gate=gate_cfg.get("use_state_conditioned_gate", True),
                attn_implementation=gate_cfg.get("attn_implementation", "sdpa"),
                reference_compile=gate_cfg.get("reference_compile", False),
                projection_dropout=gate_cfg["projection_dropout"],
            )
        )
    ).to(device)

    out_dir = Path(train_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    use_anchor = gate_cfg.get("use_embedding_anchor", True)
    anchor_weight = gate_cfg.get("anchor_weight", 0.25) if use_anchor else 0.0
    teacher_cls_tensor = (
        precompute_teacher_cls(
            model,
            precomp_loader,
            device,
            use_fp16=use_fp16,
            cache_path=out_dir / "teacher_cls.pt",
        )
        if use_anchor
        else None
    )

    loss_fn = MemGateMultiTaskLoss(
        focal_alpha=gate_cfg["focal_alpha"],
        focal_gamma=gate_cfg["focal_gamma"],
        infonce_temp=gate_cfg["infonce_temperature"],
        w_admission=train_cfg["loss_weights"]["admission_focal"],
        w_state_gate=0.0,
        w_conflict=train_cfg["loss_weights"]["conflict_bce"],
        w_retrieval=train_cfg["loss_weights"]["retrieval_infonce"],
        anchor_weight=anchor_weight,
    )

    optimizer = make_fused_adamw(
        [p for n, p in model.named_parameters() if not n.startswith("state_gate_head")],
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

    start_epoch = 0
    global_step = 0

    if args.resume_from_checkpoint and (Path(args.resume_from_checkpoint) / "trainer_state.pt").exists():
        state = torch.load(Path(args.resume_from_checkpoint) / "trainer_state.pt", map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"]
        global_step = state["global_step"]
        print(f"[MIEU-M1-Nano] Resumed from {args.resume_from_checkpoint} at epoch={start_epoch}, step={global_step}")

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    model.train()
    pbar = create_progress_bar(total_steps, "MIEU-M1-Nano Phase A")
    if pbar is not None and global_step > 0:
        pbar.update(global_step)

    for epoch in range(start_epoch, train_cfg["epochs"]):
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            t_cls = (
                teacher_cls_tensor[batch["indices"]].to(device, dtype=torch.float32, non_blocking=True)
                if teacher_cls_tensor is not None
                else None
            )
            with torch.amp.autocast(
                "cuda",
                enabled=(use_fp16 or use_bf16),
                dtype=(torch.float16 if use_fp16 else torch.bfloat16),
            ):
                out = model(
                    input_ids=batch["input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                    conflict_input_ids=batch["conflict_input_ids"].to(device, non_blocking=True),
                    conflict_attention_mask=batch["conflict_attention_mask"].to(device, non_blocking=True),
                )
                losses = loss_fn(
                    admission_logits=out["salience_logit"],
                    admission_targets=batch["salience_label"].to(device, non_blocking=True),
                    conflict_logits=out["conflict_logit"],
                    conflict_targets=batch["has_conflict"].to(device, non_blocking=True),
                    cls_hidden=out["cls_hidden"],
                    teacher_cls_hidden=t_cls,
                )
                loss = losses["total_loss"] / grad_accum

            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["max_grad_norm"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1
                step_loss = float(loss.item() * grad_accum)
                step_lr = float(scheduler.get_last_lr()[0])
                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix(
                        loss=f"{step_loss:.4f}",
                        lr=f"{step_lr:.2e}",
                        pct=f"{100.0 * global_step / max(1, total_steps):.1f}%",
                        vram=gpu_vram_str(),
                    )

                if global_step == 1 or global_step % 25 == 0 or (args.max_steps > 0 and global_step >= args.max_steps):
                    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
                    elapsed = time.perf_counter() - t_start
                    row = {
                        "epoch": epoch,
                        "step": global_step,
                        "loss": round(step_loss, 4),
                        "lr": round(step_lr, 8),
                        "vram_mb": round(vram_mb, 1),
                        "elapsed_s": round(elapsed, 1),
                    }
                    history.append(row)
                    print(f"[MIEU-M1-Nano Phase A] {row}")

                if global_step % train_cfg.get("save_steps", 250) == 0:
                    ckpt_dir = out_dir / "latest"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "scaler": scaler.state_dict(),
                            "epoch": epoch,
                            "global_step": global_step,
                        },
                        ckpt_dir / "trainer_state.pt",
                    )

                if global_step >= total_steps or (args.max_steps > 0 and global_step >= args.max_steps):
                    break
        if global_step >= total_steps or (args.max_steps > 0 and global_step >= args.max_steps):
            break

    if pbar is not None:
        pbar.close()
    phase_a_dir = out_dir / "phase_a_latest"
    phase_a_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": train_cfg["epochs"],
            "global_step": global_step,
        },
        phase_a_dir / "trainer_state.pt",
    )
    print("[MIEU-M1-Nano Phase B] Extracting real encoder features & training state_gate_head...")
    tr_x, _, tr_sg_y = extract_phase_b_features(
        model, train_records, tokenizer, device, gate_cfg["max_seq_length"]
    )
    va_x, va_sal_y, va_sg_y = extract_phase_b_features(
        model, val_records, tokenizer, device, gate_cfg["max_seq_length"]
    )
    sal_tau, sg_tau, metrics = train_phase_b_state_gate(
        model, tr_x, tr_sg_y, va_x, va_sg_y, va_sal_y, device,
        focal_alpha=gate_cfg["focal_alpha"], focal_gamma=gate_cfg["focal_gamma"],
    )
    metrics["train_duration_s"] = round(time.perf_counter() - t_start, 2)
    print(f"[MIEU-M1-Nano Phase B Eval] {metrics}")

    model.config.salience_threshold = sal_tau
    model.config.calibrated_threshold = sg_tau
    for sub in ("best", "final"):
        model.save_pretrained(out_dir / sub)
        tokenizer.save_pretrained(out_dir / sub)
        (out_dir / sub / "metrics.json").write_text(json.dumps(metrics, indent=2))

    if history:
        with (out_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    update_metrics_json(
        "logs/metrics_nano.json",
        {
            "model": "MIEU-M1-Nano",
            "phase_a_history": history,
            "phase_b_metrics": metrics,
        },
    )


if __name__ == "__main__":
    main()

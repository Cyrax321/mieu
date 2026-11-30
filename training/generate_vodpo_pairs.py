"""On-Policy Verifier-Guided DPO (VO-DPO) Pair Generator for MemCore-600M."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mieu.data.datasets import load_jsonl
from mieu.memcore import MemCoreConfig, MemCoreEngine
from mieu.schema import (
    MemoryAtom,
    parse_memory_operations,
    validate_temporal_consistency,
)


def classify_vodpo_candidate(
    raw_output: str,
    existing_atoms: dict[str, MemoryAtom],
    turn_timestamp: str,
    gold_json: str,
) -> tuple[bool, str | None]:
    """Score one on-policy candidate against verifier & gold transition."""
    try:
        cand_batch = parse_memory_operations(raw_output)
    except ValueError:
        return False, "json_invalid"

    gold_batch = parse_memory_operations(gold_json)
    temp_errs = validate_temporal_consistency(existing_atoms, cand_batch, turn_timestamp)
    if temp_errs:
        joined = " ".join(temp_errs)
        if "duplicates active triple" in joined:
            return False, "duplicate_add"
        if "unknown target_id" in joined or "already-invalidated" in joined:
            return False, "wrong_target_id"
        return False, "json_invalid"

    gold_ops = [op.op for op in gold_batch.operations]
    cand_ops = [op.op for op in cand_batch.operations]

    if "DELETE" in cand_ops and "DELETE" not in gold_ops:
        return False, "hallucinated_delete"
    if "UPDATE" in gold_ops and "UPDATE" not in cand_ops:
        if "ADD" in cand_ops:
            return False, "duplicate_add"
        return False, "missing_update"

    def _sig(batch) -> list[tuple]:
        return [
            (
                o.op,
                o.target_id,
                o.entity.lower(),
                o.relation.lower(),
                o.value.lower(),
                o.t_valid,
            )
            for o in batch.operations
        ]

    if _sig(cand_batch) != _sig(gold_batch):
        if any(o.op == "UPDATE" for o in cand_batch.operations) and any(
            o.op == "UPDATE" for o in gold_batch.operations
        ):
            return False, "wrong_target_id"
        return False, "missing_update"

    return True, None


def build_vodpo_pair(
    rec: dict[str, Any],
    candidates_raw: list[str],
) -> dict[str, Any] | None:
    """Select the worst on-policy error as rejected and gold_json as chosen."""
    existing = {
        (c.get("atom_id") or f"c_{i}"): MemoryAtom(**c)
        for i, c in enumerate(rec.get("candidates", []))
    }
    gold_json = rec["target_json"]
    ts = rec["timestamp"]

    priority = {
        "json_invalid": 5,
        "wrong_target_id": 4,
        "duplicate_add": 3,
        "hallucinated_delete": 2,
        "missing_update": 1,
    }
    worst_err: str | None = None
    worst_raw: str | None = None
    worst_score = -1

    for raw in candidates_raw:
        ok, err_type = classify_vodpo_candidate(raw, existing, ts, gold_json)
        if not ok and err_type is not None:
            sc = priority.get(err_type, 0)
            if sc > worst_score:
                worst_score = sc
                worst_err = err_type
                worst_raw = raw

    if worst_raw is None:
        return None

    return {
        "conv_id": rec.get("conv_id", "unknown"),
        "timestamp": ts,
        "turn_text": rec["turn_text"],
        "candidates": rec.get("candidates", []),
        "chosen": gold_json,
        "rejected": worst_raw,
        "error_type": worst_err,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate On-Policy VO-DPO pairs")
    parser.add_argument("--sft-checkpoint", type=str, required=True)
    parser.add_argument("--sft-file", type=str, default="data/processed/train_sft.jsonl")
    parser.add_argument("--output", type=str, default="data/processed/vodpo_pairs.jsonl")
    parser.add_argument("--max-samples", type=int, default=3000)
    parser.add_argument("--num-rollouts", type=int, default=4)
    args = parser.parse_args()

    import torch

    engine = MemCoreEngine(
        args.sft_checkpoint,
        MemCoreConfig(backbone=args.sft_checkpoint, max_new_tokens=320, temperature=0.7),
    )
    records = load_jsonl(args.sft_file)[: args.max_samples]
    pairs: list[dict[str, Any]] = []

    for rec in records:
        cands = [MemoryAtom(**c) for c in rec.get("candidates", [])]
        prompt = engine._render_prompt(rec["turn_text"], rec["timestamp"], cands)
        inputs = engine.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=engine.config.max_seq_length
        ).to(engine.device)
        with torch.inference_mode():
            gen_ids = engine.model.generate(
                **inputs,
                max_new_tokens=320,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                num_return_sequences=args.num_rollouts,
                pad_token_id=engine.tokenizer.pad_token_id,
            )
        p_len = inputs["input_ids"].shape[1]
        raws = [
            engine.tokenizer.decode(row[p_len:], skip_special_tokens=True).strip()
            for row in gen_ids
        ]
        pair = build_vodpo_pair(rec, raws)
        if pair is not None:
            pairs.append(pair)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[generate_vodpo_pairs] Emitted {len(pairs)} VO-DPO pairs -> {out}")


if __name__ == "__main__":
    main()

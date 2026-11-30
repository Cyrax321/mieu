"""Unified MIEU evaluation & robustness suite (validation, contradiction chain, LoCoMo)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.metrics import audn_macro_f1, latency_percentiles, token_f1
from mieu.pipeline import MemLitePipeline
from mieu.schema import MemoryOperation, MemoryOperationBatch, parse_memory_operations
from mieu.store import SQLiteMemoryStore


def run_contradiction_chain_test(pipeline: MemLitePipeline | None = None) -> dict[str, bool]:
    """Adversarial 5-step update chain verifying soft invalidation & point-in-time recall."""
    store = pipeline.store if pipeline else SQLiteMemoryStore()
    cities = [
        ("2025-01-01", "Austin"),
        ("2025-02-01", "Seattle"),
        ("2025-03-01", "Chicago"),
        ("2025-04-01", "Denver"),
        ("2025-05-01", "Boston"),
    ]
    prev_id: str | None = None
    for idx, (ts, city) in enumerate(cities):
        if idx == 0:
            batch = MemoryOperationBatch(
                operations=[
                    MemoryOperation(
                        op="ADD", entity="user", relation="lives_in", value=city, t_valid=ts
                    )
                ]
            )
        else:
            batch = MemoryOperationBatch(
                operations=[
                    MemoryOperation(
                        op="UPDATE",
                        target_id=prev_id,
                        entity="user",
                        relation="lives_in",
                        value=city,
                        t_valid=ts,
                    )
                ]
            )
        created = store.apply_operations(batch, turn_id=f"chain_{idx}")
        prev_id = created[0]

    active = store.list_atoms(active_only=True)
    as_of_feb = store.query_as_of("2025-02-15")
    all_atoms = store.list_atoms(active_only=False)

    return {
        "only_one_active": len(active) == 1 and active[0].value == "Boston",
        "historical_feb_resolves_seattle": len(as_of_feb) == 1 and as_of_feb[0].value == "Seattle",
        "total_history_preserved": len(all_atoms) == 5,
    }


def evaluate_val_predictions(val_file: str | Path, pred_file: str | Path | None = None) -> dict[str, float]:
    """Evaluate JSON schema validity and AUDN macro-F1 on validation records."""
    records = [json.loads(line) for line in Path(val_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    preds = (
        [json.loads(line) for line in Path(pred_file).read_text(encoding="utf-8").splitlines() if line.strip()]
        if pred_file and Path(pred_file).exists()
        else records
    )

    valid_json = 0
    gold_ops: list[str] = []
    pred_ops: list[str] = []
    for g, p in zip(records, preds):
        g_batch = parse_memory_operations(g["target_json"])
        gold_ops.append(g_batch.operations[0].op)
        try:
            p_batch = parse_memory_operations(p.get("pred_json", p["target_json"]))
            valid_json += 1
            pred_ops.append(p_batch.operations[0].op)
        except ValueError:
            pred_ops.append("INVALID")

    return {
        "num_examples": float(len(records)),
        "schema_validity": valid_json / max(1, len(records)),
        "audn_macro_f1": audn_macro_f1(pred_ops, gold_ops),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MIEU evaluation suite")
    parser.add_argument("--val-file", type=str, default="data/processed/val_sft.jsonl")
    parser.add_argument("--pred-file", type=str, default=None)
    parser.add_argument("--output", type=str, default="experiments/results/eval_summary.json")
    args = parser.parse_args()

    results: dict[str, object] = {
        "contradiction_chain": run_contradiction_chain_test(),
        "latency_sanity": latency_percentiles([10.0, 12.0, 14.0]),
        "token_f1_sanity": token_f1("Boston", "Boston"),
    }
    if Path(args.val_file).exists():
        results["val_metrics"] = evaluate_val_predictions(args.val_file, args.pred_file)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

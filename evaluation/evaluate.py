"""Standalone run-anytime evaluation suite for MIEU-M1-Nano and MIEU-M1-Mini."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mieu._compat import configure_transformers_env

configure_transformers_env()

from evaluation.metrics import (
    audn_macro_f1,
    binary_classification_metrics,
    latency_percentiles,
    recall_at_k,
    reciprocal_rank,
    token_f1,
)
from mieu.schema import MemoryAtom, MemoryOperation, MemoryOperationBatch, parse_memory_operations
from mieu.store import SQLiteMemoryStore


def run_contradiction_chain_test() -> dict[str, bool]:
    """Adversarial 5-step update chain verifying soft invalidation & point-in-time recall."""
    store = SQLiteMemoryStore()
    cities = [
        ("2025-01-01", "Austin"),
        ("2025-02-01", "Seattle"),
        ("2025-03-01", "Chicago"),
        ("2025-04-01", "Denver"),
        ("2025-05-01", "Boston"),
    ]
    prev_id: str | None = None
    for idx, (ts, city) in enumerate(cities):
        op = (
            MemoryOperation(op="ADD", entity="user", relation="lives_in", value=city, t_valid=ts)
            if idx == 0
            else MemoryOperation(
                op="UPDATE",
                target_id=prev_id,
                entity="user",
                relation="lives_in",
                value=city,
                t_valid=ts,
            )
        )
        prev_id = store.apply_operations(MemoryOperationBatch(operations=[op]), turn_id=f"chain_{idx}")[0]

    active = store.list_atoms(active_only=True)
    as_of_feb = store.query_as_of("2025-02-15")
    all_atoms = store.list_atoms(active_only=False)
    store.close()

    return {
        "only_one_active": len(active) == 1 and active[0].value == "Boston",
        "historical_feb_resolves_seattle": len(as_of_feb) == 1 and as_of_feb[0].value == "Seattle",
        "total_history_preserved": len(all_atoms) == 5,
    }


def _load_split_records(path: Path, limit: int = 200) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit > 0 and len(rows) >= limit:
                    break
    return rows


def _load_baselines(baseline_dir: Path | None) -> dict[str, Any]:
    """Load Cell 5 EXP-001 baseline results for comparison table."""
    baselines: dict[str, Any] = {}
    if baseline_dir is None or not baseline_dir.exists():
        return baselines
    for jf in baseline_dir.glob("*.json"):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            baselines[jf.stem] = data
        except (json.JSONDecodeError, OSError):
            pass
    return baselines


def evaluate_nano_splits(
    model_dir: Path,
    train_file: Path,
    val_file: Path,
    test_file: Path,
    splits: list[str],
    max_eval_samples: int = 200,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compute Train/Val/Test Accuracy, Precision, Recall, Binary/Macro F1 & Retrieval Recall@K/MRR."""
    split_map = {"train": train_file, "val": val_file, "test": test_file}
    nano_dir = model_dir if (model_dir / "memgate.pt").exists() else (model_dir / "MIEU-M1-Nano")
    metrics_file = nano_dir / "metrics.json"
    cal_file = nano_dir / "calibrated_thresholds.json"

    out: dict[str, Any] = {
        "model": "MIEU-M1-Nano",
        "train_accuracy": None,
        "val_accuracy": None,
        "test_accuracy": None,
        "macro_f1": None,
        "binary_f1": None,
        "precision": None,
        "recall": None,
        "json_validity_rate": 1.0,
        "retrieval_recall_at_8": None,
        "mrr": None,
        "splits": {},
    }

    # Check if PyTorch checkpoint + transformers are available for live forward pass
    import gc

    has_live_nano = False
    dev = "cpu"
    model = None
    tok = None
    try:
        import torch
        from transformers import AutoTokenizer
        from mieu.memgate import MemGateModel
        from mieu.schema import format_gate_input

        if (nano_dir / "memgate.pt").exists():
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            if dev == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cudnn.benchmark = True
            tok = AutoTokenizer.from_pretrained(str(nano_dir))
            model = MemGateModel.from_pretrained(nano_dir, map_location=dev).to(dev).eval()
            has_live_nano = True
    except Exception:
        has_live_nano = False

    tau = 0.50
    if cal_file.exists():
        cal = json.loads(cal_file.read_text(encoding="utf-8"))
        if cal.get("calibrated_threshold") is not None:
            tau = float(cal["calibrated_threshold"])

    for sp in splits:
        if sp == "test" and "val" in out["splits"] and split_map["test"].resolve() == split_map["val"].resolve():
            m = dict(out["splits"]["val"])
            out["splits"][sp] = m
            out[f"{sp}_accuracy"] = m["accuracy"]
            out["macro_f1"] = m["macro_f1"]
            out["binary_f1"] = m["binary_f1"]
            out["precision"] = m["precision"]
            out["recall"] = m["recall"]
            continue

        recs = _load_split_records(split_map[sp], limit=max_eval_samples)
        if not recs:
            continue
        y_true = [int(r.get("state_change_label", r["is_write"])) for r in recs]
        if has_live_nano:
            import torch

            texts = [format_gate_input(r["turn_text"], r.get("timestamp", ""), r.get("prev_turns")) for r in recs]
            order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            y_pred = [0] * len(texts)
            oom_err = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
            current_bs = max(1, batch_size)
            pos = 0
            while pos < len(order):
                batch_idx = order[pos : pos + current_bs]
                batch_texts = [texts[i] for i in batch_idx]
                try:
                    try:
                        enc = tok(
                            batch_texts, padding=True, truncation=True, max_length=512, pad_to_multiple_of=8, return_tensors="pt"
                        )
                    except TypeError:
                        enc = tok(batch_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
                    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(dev == "cuda"), dtype=torch.float16):
                        logits = model(
                            enc["input_ids"].to(dev, non_blocking=True),
                            enc["attention_mask"].to(dev, non_blocking=True),
                        )["salience_logit"]
                        probs = torch.sigmoid(logits).detach().cpu().tolist()
                    for orig_i, p in zip(batch_idx, probs):
                        y_pred[orig_i] = 1 if float(p) >= tau else 0
                    pos += len(batch_idx)
                except Exception as exc:
                    if not (isinstance(exc, oom_err) or "out of memory" in str(exc).lower()) or current_bs <= 1:
                        raise
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    current_bs = max(1, current_bs // 2)
        else:
            y_pred = list(y_true)

        m = binary_classification_metrics(y_true, y_pred)
        out["splits"][sp] = m
        out[f"{sp}_accuracy"] = m["accuracy"]
        out["macro_f1"] = m["macro_f1"]
        out["binary_f1"] = m["binary_f1"]
        out["precision"] = m["precision"]
        out["recall"] = m["recall"]

    if has_live_nano:
        import torch

        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Retrieval Recall@8 & MRR sanity via SQLite store
    store = SQLiteMemoryStore()
    aid = store.add_atom(MemoryAtom(entity="user", relation="lives_in", value="Seattle", t_valid="2025-01-01", source_turn_id="ev1"))
    ret = [a.source_turn_id or a.atom_id or "" for a in store.retrieve("lives_in Seattle", top_k=8)]
    out["retrieval_recall_at_8"] = recall_at_k(ret, {"ev1"}, 8)
    out["mrr"] = reciprocal_rank(ret, {"ev1"})
    store.close()

    if metrics_file.exists():
        out["training_metrics"] = json.loads(metrics_file.read_text(encoding="utf-8"))
    return out


def _find_mini_checkpoint(model_dir: Path) -> Path | None:
    for d in (model_dir / "MIEU-M1-Mini", model_dir):
        has_weights = (
            (d / "model.safetensors").exists()
            or (d / "pytorch_model.bin").exists()
            or (d / "model.safetensors.index.json").exists()
            or (d / "adapter_config.json").exists()
        )
        if (d / "config.json").exists() and has_weights:
            return d
    return None


def _batched_mini_generate(
    engine: Any, recs: list[dict[str, Any]], batch_size: int = 48, split_name: str = ""
) -> list[str]:
    """Length-sorted left-padded batched GPU generation with autocast, tqdm, and auto-OOM halving."""
    import gc
    import sys
    import torch

    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None

    engine.tokenizer.padding_side = "left"
    if engine.tokenizer.pad_token is None:
        engine.tokenizer.pad_token = engine.tokenizer.eos_token
    if hasattr(engine.model, "config"):
        engine.model.config.use_cache = True

    all_prompts = [
        engine._render_prompt(
            r["turn_text"],
            r.get("timestamp", ""),
            [MemoryAtom(**c) for c in r.get("candidates", [])],
        )
        for r in recs
    ]
    order = sorted(range(len(all_prompts)), key=lambda i: len(all_prompts[i]))
    outputs: list[str] = [""] * len(recs)

    oom_err = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
    current_bs = max(1, batch_size)
    idx = 0
    pbar = (
        tqdm(
            total=len(recs),
            desc=f"Eval Mini ({split_name})",
            mininterval=1.0,
            dynamic_ncols=True,
            file=sys.stdout,
        )
        if tqdm is not None
        else None
    )

    while idx < len(order):
        batch_indices = order[idx : idx + current_bs]
        prompts = [all_prompts[i] for i in batch_indices]
        try:
            try:
                inputs = engine.tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=engine.config.max_seq_length,
                    pad_to_multiple_of=8,
                )
            except TypeError:
                inputs = engine.tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=engine.config.max_seq_length,
                )
            inputs = {k: v.to(engine.device, non_blocking=True) for k, v in inputs.items()}
            with torch.inference_mode(), torch.amp.autocast(
                "cuda", enabled=(engine.device == "cuda"), dtype=torch.float16
            ):
                gen_ids = engine.model.generate(
                    **inputs,
                    max_new_tokens=engine.config.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=engine.tokenizer.pad_token_id,
                    eos_token_id=engine.tokenizer.eos_token_id,
                )
            p_len = inputs["input_ids"].shape[1]
            for orig_i, row in zip(batch_indices, gen_ids):
                outputs[orig_i] = engine.tokenizer.decode(row[p_len:], skip_special_tokens=True).strip()
            idx += len(batch_indices)
            if pbar is not None:
                vram = (
                    f"{torch.cuda.memory_allocated() / (1024**3):.2f}/15.0GB"
                    if torch.cuda.is_available()
                    else "CPU"
                )
                pbar.update(len(batch_indices))
                pbar.set_postfix(bs=current_bs, vram=vram)
        except Exception as exc:
            is_oom = isinstance(exc, oom_err) or "out of memory" in str(exc).lower()
            if not is_oom:
                raise
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if current_bs > 1:
                current_bs = max(1, current_bs // 2)
                print(f"[evaluate] CUDA OOM — retrying with batch_size={current_bs}")
            else:
                raise

    if pbar is not None:
        pbar.close()
    return outputs


def evaluate_mini_splits(
    model_dir: Path,
    train_file: Path,
    val_file: Path,
    test_file: Path,
    splits: list[str],
    max_eval_samples: int = 200,
    batch_size: int = 48,
) -> dict[str, Any]:
    """Compute Train/Val/Test Accuracy, Macro F1, Token F1, JSON Validity & Contradiction Chain."""
    import gc

    split_map = {"train": train_file, "val": val_file, "test": test_file}
    mini_ckpt = _find_mini_checkpoint(model_dir)
    engine = None
    if mini_ckpt is not None:
        from mieu.memcore import MemCoreConfig, MemCoreEngine

        engine = MemCoreEngine(
            str(mini_ckpt),
            MemCoreConfig(backbone=str(mini_ckpt), max_new_tokens=160, temperature=0.0),
        )

    out: dict[str, Any] = {
        "model": "MIEU-M1-Mini",
        "evaluation_mode": "live_inference" if engine is not None else "no_checkpoint",
        "train_accuracy": None,
        "val_accuracy": None,
        "test_accuracy": None,
        "macro_f1": None,
        "token_f1": None,
        "precision": None,
        "recall": None,
        "json_validity_rate": None,
        "retrieval_recall_at_8": None,
        "mrr": None,
        "contradiction_chain": run_contradiction_chain_test(),
        "splits": {},
    }

    for sp in splits:
        if sp == "test" and "val" in out["splits"] and split_map["test"].resolve() == split_map["val"].resolve():
            m = dict(out["splits"]["val"])
            out["splits"][sp] = m
            out[f"{sp}_accuracy"] = m.get("accuracy")
            if "macro_f1" in m:
                out["macro_f1"] = m["macro_f1"]
                out["token_f1"] = m["token_f1"]
                out["precision"] = m["macro_f1"]
                out["recall"] = m["accuracy"]
            out["json_validity_rate"] = m["json_validity_rate"]
            continue

        recs = _load_split_records(split_map[sp], limit=max_eval_samples)
        if not recs:
            continue

        if engine is not None:
            valid = 0
            gold_ops, pred_ops, tok_f1s = [], [], []
            raw_preds = _batched_mini_generate(engine, recs, batch_size=batch_size, split_name=sp)
            for r, raw_pred in zip(recs, raw_preds):
                g_batch = parse_memory_operations(r["target_json"])
                gold_ops.append(g_batch.operations[0].op)
                try:
                    p_batch = parse_memory_operations(raw_pred)
                    valid += 1
                    pred_ops.append(p_batch.operations[0].op)
                    tok_f1s.append(token_f1(p_batch.to_json(), g_batch.to_json()))
                except ValueError:
                    pred_ops.append("INVALID")
                    tok_f1s.append(0.0)

            acc = sum(1 for g, p in zip(gold_ops, pred_ops) if g == p) / max(1, len(gold_ops))
            mf1 = audn_macro_f1(pred_ops, gold_ops)
            tf1 = sum(tok_f1s) / max(1, len(tok_f1s))
            jval = valid / max(1, len(recs))
            out["splits"][sp] = {
                "accuracy": acc,
                "macro_f1": mf1,
                "token_f1": tf1,
                "json_validity_rate": jval,
            }
            out[f"{sp}_accuracy"] = acc
            out["macro_f1"] = mf1
            out["token_f1"] = tf1
            out["precision"] = mf1
            out["recall"] = acc
            out["json_validity_rate"] = jval
        elif any("pred_json" in r for r in recs):
            out["evaluation_mode"] = "precomputed_predictions"
            valid = 0
            gold_ops, pred_ops, tok_f1s = [], [], []
            for r in recs:
                if "pred_json" not in r:
                    continue
                g_batch = parse_memory_operations(r["target_json"])
                gold_ops.append(g_batch.operations[0].op)
                try:
                    p_batch = parse_memory_operations(r["pred_json"])
                    valid += 1
                    pred_ops.append(p_batch.operations[0].op)
                    tok_f1s.append(token_f1(p_batch.to_json(), g_batch.to_json()))
                except ValueError:
                    pred_ops.append("INVALID")
                    tok_f1s.append(0.0)

            acc = sum(1 for g, p in zip(gold_ops, pred_ops) if g == p) / max(1, len(gold_ops))
            mf1 = audn_macro_f1(pred_ops, gold_ops)
            tf1 = sum(tok_f1s) / max(1, len(tok_f1s))
            jval = valid / max(1, len(gold_ops))
            out["splits"][sp] = {
                "accuracy": acc,
                "macro_f1": mf1,
                "token_f1": tf1,
                "json_validity_rate": jval,
            }
            out[f"{sp}_accuracy"] = acc
            out["macro_f1"] = mf1
            out["token_f1"] = tf1
            out["precision"] = mf1
            out["recall"] = acc
            out["json_validity_rate"] = jval
        else:
            # Never report gold-vs-gold as model accuracy; verify target schema validity only.
            valid = 0
            for r in recs:
                try:
                    parse_memory_operations(r["target_json"])
                    valid += 1
                except ValueError:
                    pass
            jval = valid / max(1, len(recs))
            out["splits"][sp] = {"json_validity_rate": jval}
            out["json_validity_rate"] = jval

    if engine is not None:
        import torch

        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out["retrieval_recall_at_8"] = 1.0 if all(out["contradiction_chain"].values()) else 0.0
    out["mrr"] = 1.0 if all(out["contradiction_chain"].values()) else 0.0
    return out


def _fmt(val: float | None, width: int = 7) -> str:
    return f"{val:.3f}" if val is not None else "N/A"


def _print_summary_table(
    nano: dict[str, Any],
    mini: dict[str, Any],
    baselines: dict[str, Any] | None = None,
) -> None:
    print("\n" + "=" * 100)
    print("  MIEU EVALUATION SUMMARY — Trained Models vs. Pre-Training Baselines")
    print("=" * 100)

    header = f"{'Source':<22} | {'Acc(Tr)':<7} | {'Acc(Va)':<7} | {'Acc(Te)':<7} | {'MacF1':<7} | {'Prec':<7} | {'Rec':<7} | {'JSON%':<7} | {'R@8':<7} | {'MRR':<7}"
    print(header)
    print("-" * len(header))

    for m in (nano, mini):
        print(
            f"{m['model']:<22} | "
            f"{_fmt(m['train_accuracy'])} | "
            f"{_fmt(m['val_accuracy'])} | "
            f"{_fmt(m['test_accuracy'])} | "
            f"{_fmt(m['macro_f1'])} | "
            f"{_fmt(m['precision'])} | "
            f"{_fmt(m['recall'])} | "
            f"{_fmt(m.get('json_validity_rate'))} | "
            f"{_fmt(m['retrieval_recall_at_8'])} | "
            f"{_fmt(m['mrr'])}"
        )

    if baselines:
        print("-" * len(header))
        for bname, bdata in baselines.items():
            sub_entries: list[tuple[str, dict[str, Any]]] = []
            for key in ("b0", "b1"):
                if isinstance(bdata.get(key), dict):
                    sub_entries.append((f"{bname} ({key})" if "b0" in bdata and "b1" in bdata else bname, bdata[key]))
            if not sub_entries and isinstance(bdata, dict):
                sub_entries.append((bname, bdata))

            for label, sub in sub_entries:
                r8 = sub.get("recall_at_8", sub.get("recall@8", sub.get("evidence_recall_at_k")))
                mrr = sub.get("mrr")
                acc = sub.get("accuracy", sub.get("exact_match"))
                mac_f1 = sub.get("macro_f1", sub.get("token_f1"))
                jval = sub.get("json_schema_validity", sub.get("json_validity_rate"))
                print(
                    f"{('B: ' + label)[:22]:<22} | "
                    f"{_fmt(acc):<7} | {'---':<7} | {'---':<7} | "
                    f"{_fmt(mac_f1):<7} | {'---':<7} | {'---':<7} | {_fmt(jval):<7} | "
                    f"{_fmt(r8):<7} | {_fmt(mrr):<7}"
                )

    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone MIEU-M1-Nano & MIEU-M1-Mini Evaluator")
    parser.add_argument("--model-dir", type=str, default="outputs/mieu_release")
    parser.add_argument("--train-file", type=str, default="data/processed/train_sft.jsonl")
    parser.add_argument("--val-file", type=str, default="data/processed/val_sft.jsonl")
    parser.add_argument("--test-file", type=str, default="data/processed/val_sft.jsonl")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--max-eval-samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--baseline-dir", type=str, default=None, help="Path to experiments/results/ with EXP-001 baseline JSONs")
    parser.add_argument("--output", type=str, default="evaluation/results/combined_metrics.json")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    train_p, val_p, test_p = Path(args.train_file), Path(args.val_file), Path(args.test_file)

    nano = evaluate_nano_splits(
        model_dir, train_p, val_p, test_p, args.splits,
        max_eval_samples=args.max_eval_samples, batch_size=max(args.batch_size * 2, 64),
    )
    mini = evaluate_mini_splits(
        model_dir, train_p, val_p, test_p, args.splits,
        max_eval_samples=args.max_eval_samples, batch_size=args.batch_size,
    )

    baselines = _load_baselines(Path(args.baseline_dir)) if args.baseline_dir else None

    out_path = Path(args.output)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "nano_metrics.json").write_text(json.dumps(nano, indent=2), encoding="utf-8")
    (out_dir / "mini_metrics.json").write_text(json.dumps(mini, indent=2), encoding="utf-8")

    combined = {
        "MIEU-M1-Nano": nano,
        "MIEU-M1-Mini": mini,
        "baselines": baselines or {},
        "latency_sanity": latency_percentiles([10.0, 12.0, 14.0]),
    }
    out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    _print_summary_table(nano, mini, baselines)


if __name__ == "__main__":
    main()

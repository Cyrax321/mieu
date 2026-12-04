"""Prepare real-heavy MIEU training/validation splits with 13-gram contamination firewall."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mieu.data.contamination import ContaminationFirewall
from mieu.data.datasets import split_by_conversation
from mieu.data.memsynth import generate_memsynth_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MIEU training datasets")
    parser.add_argument("--num-conversations", type=int, default=350, help="MemSynth conversations (~20%% supplement)")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--eval-dir", type=str, default="data/raw")
    parser.add_argument("--include-real-datasets", action="store_true", help="Mix ~40%% MSC, ~25%% PersonaChat, ~15%% Memalpha-full, ~20%% MemSynth")
    parser.add_argument("--mock-real-data", action="store_true", help="Offline fixture mode for MSC/PersonaChat")
    parser.add_argument("--include-memalpha", action="store_true", help="Include YuWangX/Memalpha-full")
    parser.add_argument("--memalpha-parquet", type=str, default=None)
    parser.add_argument("--memalpha-max-samples", type=int, default=3000)
    parser.add_argument("--msc-max-samples", type=int, default=8000)
    parser.add_argument("--pc-max-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    firewall = ContaminationFirewall(ngram_size=13)
    eval_path = Path(args.eval_dir)
    eval_texts: list[str] = []
    if eval_path.exists():
        for p in eval_path.glob("*.json*"):
            try:
                eval_texts.append(p.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                pass
    if eval_texts:
        n_ngrams = firewall.index_eval_texts(eval_texts)
        print(f"[prepare_data] Indexed {n_ngrams} 13-grams from {args.eval_dir}")

    print(f"[prepare_data] Generating MemSynth ({args.num_conversations} conversations)...")
    synth_sft, dpo_recs, stats = generate_memsynth_dataset(
        num_conversations=args.num_conversations, seed=args.seed
    )
    for r in synth_sft:
        r["source"] = "memsynth"

    synth_sft, rem_synth = firewall.filter_examples(synth_sft, text_key="turn_text")
    dpo_recs, rem_dpo = firewall.filter_examples(dpo_recs, text_key="turn_text")

    all_sft = list(synth_sft)
    counts = {"memsynth": len(synth_sft), "msc": 0, "personachat": 0, "memalpha": 0}
    drops = {"memsynth_dropped": rem_synth, "dpo_dropped": rem_dpo, "msc_dropped": 0, "pc_dropped": 0, "memalpha_dropped": 0}

    if args.include_real_datasets or args.mock_real_data:
        from mieu.data.real_dialogue_loader import load_real_dialogue_datasets

        msc_recs, pc_recs, real_drops = load_real_dialogue_datasets(
            msc_max=args.msc_max_samples,
            pc_max=args.pc_max_samples,
            firewall=firewall,
            mock_real_data=args.mock_real_data,
        )
        counts["msc"] = len(msc_recs)
        counts["personachat"] = len(pc_recs)
        drops["msc_dropped"] = real_drops["msc_dropped"]
        drops["pc_dropped"] = real_drops["pc_dropped"]
        if args.include_real_datasets and not args.mock_real_data:
            if counts["msc"] == 0:
                raise RuntimeError("Real dataset enforcement failed: 0 records from nayohan/multi_session_chat.")
            if counts["personachat"] == 0:
                raise RuntimeError("Real dataset enforcement failed: 0 records from AlekseyKorshuk/persona-chat.")
        all_sft.extend(msc_recs)
        all_sft.extend(pc_recs)

    if args.include_memalpha or (args.include_real_datasets and not args.mock_real_data):
        from mieu.data.memalpha_loader import load_memalpha_sft

        ma_recs, rem_ma = load_memalpha_sft(
            max_samples=args.memalpha_max_samples,
            parquet_path=args.memalpha_parquet,
            firewall=firewall,
        )
        counts["memalpha"] = len(ma_recs)
        drops["memalpha_dropped"] = rem_ma
        if args.include_real_datasets and not args.mock_real_data and counts["memalpha"] == 0:
            raise RuntimeError("Real dataset enforcement failed: 0 records from YuWangX/Memalpha-full.")
        all_sft.extend(ma_recs)

    write_pct = 100.0 * stats.write_turns / max(1, stats.total_turns)
    chitchat_pct = 100.0 * stats.noop_chitchat_turns / max(1, stats.total_turns)
    redundant_pct = 100.0 * stats.noop_redundant_turns / max(1, stats.total_turns)
    print(
        f"[prepare_data] MemSynth turns={stats.total_turns} | "
        f"WRITE={stats.write_turns} ({write_pct:.1f}%) | "
        f"NOOP_chitchat={stats.noop_chitchat_turns} ({chitchat_pct:.1f}%) | "
        f"NOOP_redundant={stats.noop_redundant_turns} ({redundant_pct:.1f}%) | "
        f"ADD={stats.add_ops} | UPDATE={stats.update_ops} | DELETE={stats.delete_ops} | "
        f"DPO_pairs={stats.dpo_pairs} | Verifier_rejections={stats.rejected_by_verifier}"
    )
    source_breakdown = {
        "multi_session_chat": counts["msc"],
        "persona-chat": counts["personachat"],
        "Memalpha-full": counts["memalpha"],
        "MemSynth": counts["memsynth"],
    }
    print(f"[prepare_data] Per-source counts: {source_breakdown} | Firewall drops: {drops}")

    train_sft, val_sft = split_by_conversation(all_sft, val_ratio=0.1, seed=args.seed)
    assert not ({r["conv_id"] for r in train_sft} & {r["conv_id"] for r in val_sft}), "Conversation leakage!"
    train_dpo, val_dpo = split_by_conversation(dpo_recs, val_ratio=0.1, seed=args.seed)

    for name, data in [
        ("train_sft.jsonl", train_sft),
        ("val_sft.jsonl", val_sft),
        ("train_dpo.jsonl", train_dpo),
        ("val_dpo.jsonl", val_dpo),
    ]:
        with (out_dir / name).open("w", encoding="utf-8") as f:
            for rec in data:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[prepare_data] Wrote {len(data)} records -> {out_dir / name}")

    stats_payload = {
        "sources": source_breakdown,
        "firewall_drops": drops,
        "splits": {
            "train_sft": len(train_sft),
            "val_sft": len(val_sft),
            "train_dpo": len(train_dpo),
            "val_dpo": len(val_dpo),
        },
        "memsynth_stats": {
            "total_turns": stats.total_turns,
            "write_turns": stats.write_turns,
            "noop_chitchat_turns": stats.noop_chitchat_turns,
            "noop_redundant_turns": stats.noop_redundant_turns,
            "add_ops": stats.add_ops,
            "update_ops": stats.update_ops,
            "delete_ops": stats.delete_ops,
        },
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")
    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "dataset_stats.json").write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

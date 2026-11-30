"""Tests for MemSynth, 13-gram firewall, real dialogue loaders, VO-DPO, DriveSync & HF dry-run."""

from mieu.data.contamination import ContaminationFirewall
from mieu.data.datasets import split_by_conversation
from mieu.data.memalpha_loader import is_allowed_memalpha_source, load_memalpha_sft
from mieu.data.memsynth import generate_memsynth_dataset
from mieu.data.real_dialogue_loader import load_real_dialogue_datasets
from mieu.schema import MemoryAtom, parse_memory_operations


def test_memsynth_generation_and_schema_validity():
    sft_recs, dpo_recs, stats = generate_memsynth_dataset(num_conversations=10, seed=123)
    assert stats.total_turns == 120
    write_ratio = stats.write_turns / stats.total_turns
    assert 0.25 <= write_ratio <= 0.35
    assert stats.update_ops == 10
    assert stats.dpo_pairs == 10
    assert stats.rejected_by_verifier == 0

    for rec in sft_recs:
        batch = parse_memory_operations(rec["target_json"])
        assert len(batch.operations) >= 1

    for dpo in dpo_recs:
        c_batch = parse_memory_operations(dpo["chosen"])
        r_batch = parse_memory_operations(dpo["rejected"])
        assert c_batch.operations[0].op == "UPDATE"
        assert r_batch.operations[0].op == "ADD"


def test_contamination_firewall_blocks_13gram_overlap():
    eval_text = (
        "Last summer I moved from Austin Texas to Seattle Washington to start my new engineering role."
    )
    fw = ContaminationFirewall(ngram_size=13)
    n_indexed = fw.index_eval_texts([eval_text])
    assert n_indexed > 0

    examples = [
        {"turn_text": "Last summer I moved from Austin Texas to Seattle Washington to start my new engineering role!"},
        {"turn_text": "I enjoy drinking espresso in the morning before work."},
    ]
    clean, removed = fw.filter_examples(examples)
    assert removed == 1
    assert len(clean) == 1
    assert "espresso" in clean[0]["turn_text"]


def test_conversation_level_split_has_zero_overlap():
    sft_recs, _, _ = generate_memsynth_dataset(num_conversations=20, seed=42)

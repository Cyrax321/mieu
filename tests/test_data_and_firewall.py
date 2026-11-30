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

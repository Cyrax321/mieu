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
    train_recs, val_recs = split_by_conversation(sft_recs, val_ratio=0.2, seed=42)
    train_convs = {r["conv_id"] for r in train_recs}
    val_convs = {r["conv_id"] for r in val_recs}
    assert len(train_convs & val_convs) == 0
    assert len(val_convs) == 4


def test_vodpo_pair_scorer_and_error_tagger():
    from training.generate_vodpo_pairs import build_vodpo_pair, classify_vodpo_candidate

    existing = {
        "c_0": {
            "atom_id": "c_0",
            "entity": "user",
            "relation": "lives_in",
            "value": "Austin",
            "t_valid": "2025-01-10",
        }
    }
    rec = {
        "conv_id": "conv_1",
        "timestamp": "2025-04-18",
        "turn_text": "I moved to Seattle yesterday.",
        "candidates": [existing["c_0"]],
        "target_json": '[{"op": "UPDATE", "target_id": "c_0", "entity": "user", "relation": "lives_in", "value": "Seattle", "t_valid": "2025-04-17"}]',
    }
    bad_json = "{not valid json"
    dup_add = '[{"op": "ADD", "entity": "user", "relation": "lives_in", "value": "Seattle", "t_valid": "2025-04-17"}]'
    wrong_id = '[{"op": "UPDATE", "target_id": "unknown_id", "entity": "user", "relation": "lives_in", "value": "Seattle", "t_valid": "2025-04-17"}]'
    halluc_del = '[{"op": "DELETE", "target_id": "c_0", "t_valid": "2025-04-17", "t_invalid": "2025-04-17"}]'

    ex_atoms = {"c_0": MemoryAtom(**existing["c_0"])}
    assert classify_vodpo_candidate(rec["target_json"], ex_atoms, rec["timestamp"], rec["target_json"]) == (True, None)
    assert classify_vodpo_candidate(bad_json, ex_atoms, rec["timestamp"], rec["target_json"]) == (False, "json_invalid")
    assert classify_vodpo_candidate(dup_add, ex_atoms, rec["timestamp"], rec["target_json"]) == (False, "duplicate_add")
    assert classify_vodpo_candidate(wrong_id, ex_atoms, rec["timestamp"], rec["target_json"]) == (False, "wrong_target_id")
    assert classify_vodpo_candidate(halluc_del, ex_atoms, rec["timestamp"], rec["target_json"]) == (False, "hallucinated_delete")

    pair = build_vodpo_pair(rec, [dup_add, bad_json])
    assert pair is not None
    assert pair["error_type"] == "json_invalid"
    assert pair["chosen"] == rec["target_json"]
    assert pair["rejected"] == bad_json


def test_memsynth_redundant_fact_distribution():
    sft_recs, _, stats = generate_memsynth_dataset(num_conversations=100, seed=42)
    write_ratio = stats.write_turns / stats.total_turns
    chitchat_ratio = stats.noop_chitchat_turns / stats.total_turns
    redundant_ratio = stats.noop_redundant_turns / stats.total_turns

    assert 0.25 <= write_ratio <= 0.35
    assert 0.50 <= chitchat_ratio <= 0.60
    assert 0.12 <= redundant_ratio <= 0.20
    assert stats.rejected_by_verifier == 0

    redundant_recs = [r for r in sft_recs if r.get("skip_type") == "redundant_fact"]
    assert len(redundant_recs) == stats.noop_redundant_turns
    assert all(r["salience_label"] == 1 and r["state_change_label"] == 0 for r in redundant_recs)


def test_real_dialogue_loaders_and_memalpha_filter():
    fw = ContaminationFirewall(ngram_size=13)
    msc_recs, pc_recs, drops = load_real_dialogue_datasets(
        msc_max=100, pc_max=100, firewall=fw, mock_real_data=True
    )
    assert len(msc_recs) == 6
    assert len(pc_recs) == 5
    assert any(r["skip_type"] == "redundant_fact" for r in msc_recs)
    assert any(r["is_write"] == 1 for r in pc_recs)
    assert drops == {"msc_dropped": 0, "pc_dropped": 0}

    assert is_allowed_memalpha_source("perltqa") is True
    assert is_allowed_memalpha_source("icl_trec") is False
    assert is_allowed_memalpha_source("lme_longmemeval") is False

    ma_rows = [
        {"data_source": "icl_sst2", "turn_text": "great movie", "summary": "pos"},
        {"data_source": "lme_s", "turn_text": "leaked eval", "summary": "leak"},
        {"data_source": "perltqa", "turn_text": "Alice lives in Paris.", "summary": "Alice lives in Paris."},
    ]
    ma_recs, rem = load_memalpha_sft(max_samples=10, firewall=fw, rows_override=ma_rows)
    assert len(ma_recs) == 1
    assert rem == 0
    assert ma_recs[0]["source"] == "memalpha"


def test_drive_sync_and_hf_publish_dry_run(tmp_path, monkeypatch):
    from deployment.publish_hf import build_hf_model_card, publish_mieu_to_hf
    from training.drive_sync import DriveSyncManager

    monkeypatch.delenv("HF_TOKEN", raising=False)
    sync = DriveSyncManager(run_id="test_run", local_fallback_root=tmp_path)
    src_file = tmp_path / "sample.txt"
    src_file.write_text("hello mieu", encoding="utf-8")
    copied = sync.sync_path(src_file, "logs/sample.txt")
    assert copied.exists()
    assert copied.read_text(encoding="utf-8") == "hello mieu"

    card = build_hf_model_card("MIEU-M1-Nano", "Alibaba-NLP/gte-modernbert-base", "149M")
    assert "MIEU-M1-Nano" in card
    assert "apache-2.0" in card

    res = publish_mieu_to_hf("test_org", release_dir=tmp_path)
    assert res["status"] == "skipped_no_token"


def test_isolated_hf_staging_and_standalone_eval(tmp_path):
    from deployment.publish_hf import stage_isolated_hf_bundle
    from evaluation.evaluate import evaluate_mini_splits, evaluate_nano_splits

    rel = tmp_path / "release"
    (rel / "MIEU-M1-Nano" / "onnx-int8").mkdir(parents=True)
    (rel / "MIEU-M1-Nano" / "onnx-int8" / "mieu_m1_nano_encode_int8.onnx").write_text("nano")
    (rel / "MIEU-M1-Mini" / "gguf").mkdir(parents=True)
    (rel / "MIEU-M1-Mini" / "gguf" / "MIEU-M1-Mini-Q4_K_M.gguf").write_text("mini")

    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "nano_metrics.json").write_text('{"model":"MIEU-M1-Nano"}')
    (eval_dir / "mini_metrics.json").write_text('{"model":"MIEU-M1-Mini"}')

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "train_nano.log").write_text("nano log")
    (logs_dir / "train_mini_sft.log").write_text("mini log")

    nano_stage = stage_isolated_hf_bundle("MIEU-M1-Nano", rel, eval_dir=eval_dir, logs_dir=logs_dir)
    mini_stage = stage_isolated_hf_bundle("MIEU-M1-Mini", rel, eval_dir=eval_dir, logs_dir=logs_dir)

    assert (nano_stage / "logs" / "train_nano.log").exists()
    assert not (nano_stage / "logs" / "train_mini_sft.log").exists()
    assert not (nano_stage / "gguf").exists()
    assert (nano_stage / "evaluation" / "nano_metrics.json").exists()
    assert not (nano_stage / "evaluation" / "mini_metrics.json").exists()

    assert (mini_stage / "logs" / "train_mini_sft.log").exists()
    assert not (mini_stage / "logs" / "train_nano.log").exists()
    assert not (mini_stage / "onnx-int8").exists()
    assert (mini_stage / "evaluation" / "mini_metrics.json").exists()
    assert not (mini_stage / "evaluation" / "nano_metrics.json").exists()

    # Standalone eval smoke on val_sft.jsonl if present
    sft_recs, _, _ = generate_memsynth_dataset(num_conversations=4, seed=42)
    val_p = tmp_path / "val.jsonl"
    import json
    val_p.write_text("\n".join(json.dumps(r) for r in sft_recs), encoding="utf-8")
    nano_m = evaluate_nano_splits(rel, val_p, val_p, val_p, ["train", "val", "test"])
    mini_m = evaluate_mini_splits(rel, val_p, val_p, val_p, ["train", "val", "test"])
    assert nano_m["val_accuracy"] == 1.0
    assert mini_m["json_validity_rate"] == 1.0
    assert mini_m["evaluation_mode"] == "no_checkpoint"
    assert mini_m["val_accuracy"] is None


def test_longmemeval_b0_and_nested_baseline_table(capsys):
    from evaluation.evaluate import _print_summary_table
    from evaluation.run_benchmarks import _hash_dense_embed, evaluate_b0_longmemeval_s

    samples = [
        {
            "question": "Which city did the user move to?",
            "answer": "Seattle",
            "haystack_session_ids": ["s_other", "s_gold"],
            "haystack_dates": ["2025-01-01", "2025-04-15"],
            "haystack_sessions": [
                [{"role": "user", "content": "I like drinking espresso every morning."}],
                [{"role": "user", "content": "I moved to Seattle for a new engineering job."}],
            ],
            "answer_session_ids": ["s_gold"],
        }
    ]
    res = evaluate_b0_longmemeval_s(samples, _hash_dense_embed, vector_dim=256, top_k=8)
    assert res["num_questions"] == 1
    assert res["recall_at_8"] == 1.0
    assert res["mrr"] > 0.0

    baselines = {
        "exp001_longmemeval_b0_100": {"dataset": "longmemeval_s", "b0": res},
        "exp001_locomo_b1_2conv": {"dataset": "locomo", "b1": {"evidence_recall_at_k": 0.75, "json_schema_validity": 0.92}},
    }
    dummy_m = {
        "model": "MIEU-M1-Nano",
        "train_accuracy": 0.9,
        "val_accuracy": 0.88,
        "test_accuracy": None,
        "macro_f1": 0.85,
        "precision": 0.86,
        "recall": 0.84,
        "json_validity_rate": 1.0,
        "retrieval_recall_at_8": 1.0,
        "mrr": 1.0,
    }
    _print_summary_table(dummy_m, {**dummy_m, "model": "MIEU-M1-Mini"}, baselines=baselines)
    captured = capsys.readouterr().out
    assert "0.750" in captured
    assert "0.920" in captured
    assert "1.000" in captured

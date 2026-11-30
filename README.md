# MIEU (`MIEU-M1-Nano` & `MIEU-M1-Mini`)

**MIEU** is an open-weight, Apache-2.0 bi-temporal agent memory model family designed for consumer CPU and edge deployment.

## Models

| Model | Params | Backbone | Role |
| :--- | :---: | :--- | :--- |
| **`MIEU-M1-Nano`** | 149M | `Alibaba-NLP/gte-modernbert-base` (CLS) | Stage-1a salience gate, Stage-1.5 conflict reranker, Stage-1b state-conditioned novelty gate, 256-d retriever |
| **`MIEU-M1-Mini`** | 0.75B total | `MIEU-M1-Nano` + `Qwen/Qwen3-0.6B` | End-to-end bi-temporal memory consolidator emitting `ADD \| UPDATE \| DELETE \| NOOP` in canonical `E-R-V-T` schema |

## Hugging Face Repository Structure

`MIEU-M1-Nano` and `MIEU-M1-Mini` are published to **two strictly isolated Hugging Face repositories**:

- **`<namespace>/MIEU-M1-Nano`**:
  - Root: Native HF weights (`model.safetensors`, `config.json`, tokenizer, `memgate.pt`, `calibrated_thresholds.json`), `manifest.json`, `LICENSE`, `README.md`
  - Subfolders: `fp32/`, `fp16/`, `onnx-int8/` (`mieu_m1_nano_encode_fp32.onnx`, `mieu_m1_nano_encode_int8.onnx`, `mieu_m1_nano_conflict_fp32.onnx`, `mieu_m1_nano_conflict_int8.onnx`, `mieu_m1_nano_state_gate.onnx`), `evaluation/` (`nano_metrics.json`), `logs/`, `configs/`
- **`<namespace>/MIEU-M1-Mini`**:
  - Root: Native HF weights (`model.safetensors`, `config.json`, tokenizer, `generation_config.json`), `manifest.json`, `LICENSE`, `README.md`
  - Subfolders: `fp32/`, `fp16/`, `gguf/` (`MIEU-M1-Mini-Q4_K_M.gguf`, `MIEU-M1-Mini-Q8_0.gguf`), `evaluation/` (`mini_metrics.json`), `logs/`, `configs/`

## Export Formats

| Format | Nano | Mini |
|:-------|:----:|:----:|
| Native HF (`model.safetensors`) | ✅ | ✅ |
| FP32 | ✅ | ✅ |
| FP16 | ✅ | ✅ |
| ONNX INT8 | ✅ | — |
| GGUF (Q4_K_M, Q8_0) | — | ✅ |

## Training Dataset Mixture

Protected by a 13-gram `ContaminationFirewall` against held-out benchmarks (`LoCoMo`, `LongMemEval`, `MemoryAgentBench`):
- ~40% `nayohan/multi_session_chat` (`train`)
- ~25% `AlekseyKorshuk/persona-chat` (`train`)
- ~15% `YuWangX/Memalpha-full` (`train`, excluding `icl_*` and `lme_*`)
- ~20% `MemSynth` (surgical `UPDATE`, soft `DELETE`, relative-to-absolute date resolution, redundant-fact `NOOP`s)

## Colab T4 Training Pipeline

The 10-cell [notebooks/mieu_m1_colab_t4.ipynb](notebooks/mieu_m1_colab_t4.ipynb) runs the complete pipeline on a free Colab T4:

1. Mount Drive & configure secrets
2. Clone repo & install deps
3. Unit tests & real-dataset smoke test
4. Full dataset preparation (350 convs, real + synthetic)
5. Pre-training baselines (EXP-001: B0/B1 on LoCoMo, LongMemEval-S)
6. Train MIEU-M1-Nano (Phase A encoder + Phase B state_gate)
7. Train MIEU-M1-Mini (SFT → VO-DPO pairs → DPO)
8. Setup `llama.cpp` & export all formats (Native HF, FP32, FP16, ONNX-INT8, GGUF)
9. Full evaluation with baseline comparison table
10. Automated HF Hub publishing (two isolated repos)

All artifacts (checkpoints, outputs, logs, evaluation, experiments, configs, code_snapshot) are synced to Google Drive via `DriveSyncManager`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cyrax321/mieu/blob/main/notebooks/mieu_m1_colab_t4.ipynb)

## Quickstart

```bash
pip install -e ".[train,export,eval,dev]"

# Standalone Evaluation (run anytime, with baseline comparison)
PYTHONPATH=src:. python3 evaluation/evaluate.py \
  --model-dir outputs/mieu_release \
  --splits train val test \
  --baseline-dir experiments/results \
  --output evaluation/results/combined_metrics.json

# CLI Usage
mieu --db memory.sqlite add --relation lives_in --value Seattle --t-valid 2025-04-01
mieu --db memory.sqlite query "Where does the user live?" --active-only
```

## License

Apache-2.0

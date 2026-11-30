# MIEU (`MIEU-M1-Mini`)

**MIEU-M1-Mini** is an Apache-2.0, sub-1B active-parameter bi-temporal agent memory system designed for local CPU and edge deployment.

## Architecture

MIEU-M1-Mini decouples memory admission from atomic state consolidation:

1. **Stage 1 — MIEU-M1-Nano (`MemGate-149M`)** (`Alibaba-NLP/gte-modernbert-base`, CLS pooling): Runs on every conversational turn (<15 ms on CPU in ONNX INT8) with Stage-1a salience gating, Stage-1.5 conflict reranking, and Stage-1b state-conditioned novelty gating.
2. **Stage 2 — `MemCore-600M`** (`Qwen/Qwen3-0.6B`, non-thinking mode): Triggered only on state-changing `WRITE` turns. Emits schema-constrained `ADD | UPDATE | DELETE | NOOP` operations in the canonical `E-R-V-T` schema.
3. **Storage — Embedded SQLite Hybrid Store**: Zero-dependency SQLite with Porter-stemmed FTS5 BM25 + dense cosine similarity fused via Reciprocal Rank Fusion (`k=60`) and soft bi-temporal invalidation (`t_invalid`).

## Installation

```bash
pip install -e ".[train,export,eval,dev]"
```

For lightweight CPU inference only (no PyTorch required when using ONNX/GGUF):

```bash
pip install -e .
```

## Quick Start (Colab T4 16 GB)

Open [notebooks/mieu_m1_colab_t4.ipynb](notebooks/mieu_m1_colab_t4.ipynb) in Google Colab with a **T4 GPU**.

## CLI Usage

```bash
mieu --db memory.sqlite add --relation lives_in --value Seattle --t-valid 2025-04-01
mieu --db memory.sqlite query "Where does the user live?" --active-only
mieu --db memory.sqlite stats
```

## License

Apache-2.0 (compatible with `Alibaba-NLP/gte-modernbert-base`, `Qwen/Qwen3-0.6B`, and `YuWangX/Memalpha-full`).
